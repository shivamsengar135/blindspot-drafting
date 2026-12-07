"""LLM backends with one interface: batched chat generation, JSON outputs, token accounting and
Yes/No probabilities.

- "vllm": fastest. Needs a C compiler (gcc) because Triton JIT-builds a launcher library.
- "hf":   Hugging Face Transformers + PyTorch SDPA on the GPU; needs no compiler. Models that are
          not in use are parked in system RAM and swapped onto the GPU on demand (see GPUPool).
make_llm() picks vllm when gcc exists, otherwise hf (override with SPECPATH_BACKEND)."""
import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field


@dataclass
class Gen:
    text: str
    prompt_tokens: int
    gen_tokens: int
    mean_logprob: float = 0.0
    p_yes: float | None = None
    data: dict = field(default_factory=dict)


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    a = re.search(r'"answer"\s*:\s*"([^"]*)"', text)
    return {"answer": a.group(1) if a else text.strip().splitlines()[-1] if text.strip() else ""}


def _convs(prompts, system):
    return [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
            for p in prompts]


class _Base:
    def _count(self, res, n):
        for g in res:
            self.stats["prompt_tokens"] += g.prompt_tokens
            self.stats["gen_tokens"] += g.gen_tokens
        self.stats["calls"] += n

    def generate_json(self, prompts, schema, max_tokens=384, system=None, logprobs=False):
        res = self._gen(prompts, max_tokens, system, schema=schema, logprobs=logprobs)
        for g in res:
            g.data = parse_json(g.text)
        return res

    def generate(self, prompts, max_tokens=256, system=None):
        return self._gen(prompts, max_tokens, system)


# --------------------------------------------------------------------------- vLLM
class VLLM(_Base):
    def __init__(self, model, gpu_mem, quantization=None, max_model_len=8192, kv_gb=None, **_):
        from vllm import LLM as _V
        self.name, self.backend = model, "vllm"
        # With two engines on one GPU, vLLM's utilization-based profiling miscounts the other
        # process's memory; an explicit KV-cache size (kv_gb) avoids that.
        kw = {"kv_cache_memory_bytes": int(kv_gb * 2**30)} if kv_gb else {}
        self.llm = _V(model=model, quantization=quantization, gpu_memory_utilization=gpu_mem,
                      max_model_len=max_model_len, enable_prefix_caching=True, seed=0, **kw)
        self.stats = {"calls": 0, "prompt_tokens": 0, "gen_tokens": 0}

    def _sp(self, **kw):
        from vllm import SamplingParams
        schema = kw.pop("schema", None)
        if schema is not None:
            try:
                from vllm.sampling_params import StructuredOutputsParams
                kw["structured_outputs"] = StructuredOutputsParams(json=schema)
            except ImportError:
                from vllm.sampling_params import GuidedDecodingParams
                kw["guided_decoding"] = GuidedDecodingParams(json=schema)
        return SamplingParams(temperature=0, **kw)

    def _run(self, prompts, sp, system):
        # enable_thinking=False: hybrid-reasoning templates (e.g. SmolLM3) otherwise open a <think> block;
        # templates without the flag (Qwen2.5, Mistral, ...) ignore it, so their prompts are unchanged.
        outs = self.llm.chat(_convs(prompts, system), sampling_params=sp, use_tqdm=True,
                             chat_template_kwargs={"enable_thinking": False})
        res = []
        for o in outs:
            c = o.outputs[0]
            n = max(1, len(c.token_ids))
            g = Gen(c.text, len(o.prompt_token_ids), len(c.token_ids),
                    (c.cumulative_logprob or 0.0) / n if c.cumulative_logprob is not None else 0.0)
            g._lp = c.logprobs
            res.append(g)
        self._count(res, len(prompts))
        return res

    def _gen(self, prompts, max_tokens, system, schema=None, logprobs=False):
        return self._run(prompts, self._sp(max_tokens=max_tokens, logprobs=1 if logprobs else None, schema=schema), system)

    def yes_prob(self, prompts, system=None):
        res = self._run(prompts, self._sp(max_tokens=1, logprobs=20), system)
        for g in res:
            py = pn = 0.0
            for lp in (g._lp[0].values() if g._lp else []):
                tok = (lp.decoded_token or "").strip().lower()
                py += math.exp(lp.logprob) if tok == "yes" else 0.0
                pn += math.exp(lp.logprob) if tok == "no" else 0.0
            g.p_yes = py / (py + pn) if py + pn > 0 else 0.5
        return res


# --------------------------------------------------------------------------- HF Transformers
class _GreedyLogprob:
    """Logits processor that records log P(chosen token) per step. Decoding is greedy, so the
    chosen token is the argmax; this avoids storing full-vocabulary scores (GBs per batch)."""

    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        import torch
        self.steps.append(torch.log_softmax(scores.float(), -1).max(-1).values.cpu())
        return scores


class GPUPool:
    """Keeps at most one big model on the GPU; the rest wait in (pinned) system RAM."""
    active = None

    @classmethod
    def acquire(cls, m):
        import torch
        if cls.active is m:
            return
        if cls.active is not None:
            cls.active.model.to("cpu")
            torch.cuda.empty_cache()
        m.model.to("cuda")
        cls.active = m


class HFLLM(_Base):
    def __init__(self, model, gpu_mem=None, quantization=None, max_model_len=8192, batch_tokens=None, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.backend, self.max_len = model, "hf", max_model_len
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        nparams = sum(p.numel() for p in self.model.parameters())
        # token budget per batch (prompt+generated) sized from KV-cache cost on a 20 GB card
        self.batch_tokens = batch_tokens or (24000 if nparams > 4e9 else 96000)
        eos = self.model.generation_config.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        self.yes_ids = {self.tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes")}
        self.no_ids = {self.tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no")}
        self.stats = {"calls": 0, "prompt_tokens": 0, "gen_tokens": 0}

    def _encode(self, prompts, system):
        texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for c in _convs(prompts, system)]
        return [self.tok(t, add_special_tokens=False)["input_ids"][-(self.max_len - 64):] for t in texts]

    def _batches(self, ids, max_new):
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        batch, cur = [], 0
        for i in order:
            cost = len(ids[i]) + max_new
            if batch and (len(batch) + 1) * max(cur, cost) > self.batch_tokens:
                yield batch
                batch, cur = [], 0
            batch.append(i)
            cur = max(cur, cost)
        if batch:
            yield batch

    def _pad(self, seqs):
        import torch
        L = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), L), self.tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            inp[r, L - len(s):] = torch.tensor(s)
            att[r, L - len(s):] = 1
        return inp.cuda(), att.cuda()

    def _gen(self, prompts, max_tokens, system, schema=None, logprobs=False):
        import torch
        from tqdm import tqdm
        GPUPool.acquire(self)
        ids = self._encode(prompts, system)
        res = [None] * len(prompts)
        batches = list(self._batches(ids, max_tokens))
        for b in tqdm(batches, desc=f"{self.name.split('/')[-1]} gen", leave=False):
            self._gen_batch(b, ids, max_tokens, logprobs, res)
        self._count(res, len(prompts))
        return res

    def _gen_batch(self, b, ids, max_tokens, logprobs, res):
        import torch
        try:
            inp, att = self._pad([ids[i] for i in b])
            from transformers import LogitsProcessorList
            rec = _GreedyLogprob()
            with torch.inference_mode():
                out = self.model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_tokens, do_sample=False,
                                          eos_token_id=self.eos, pad_token_id=self.tok.pad_token_id,
                                          logits_processor=LogitsProcessorList([rec] if logprobs else []))
            new = out[:, inp.shape[1]:]
            lp = torch.stack(rec.steps, 1) if logprobs and rec.steps else None  # [batch, steps]
            for r, i in enumerate(b):
                toks = new[r].tolist()
                n = next((k + 1 for k, t in enumerate(toks) if t in self.eos), len(toks))
                mlp = float(lp[r, :n].mean()) if lp is not None else 0.0
                res[i] = Gen(self.tok.decode(toks[:n], skip_special_tokens=True), len(ids[i]), n,
                             mlp if math.isfinite(mlp) else -10.0)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(b) == 1:
                raise
            self.batch_tokens = int(self.batch_tokens * 0.7)
            h = len(b) // 2
            self._gen_batch(b[:h], ids, max_tokens, logprobs, res)
            self._gen_batch(b[h:], ids, max_tokens, logprobs, res)

    def yes_prob(self, prompts, system=None):
        """One forward pass; P(Yes)/(P(Yes)+P(No)) from the next-token distribution."""
        import torch
        GPUPool.acquire(self)
        ids = self._encode(prompts, system)
        res = [None] * len(prompts)
        yes, no = list(self.yes_ids), list(self.no_ids)
        for b in self._batches(ids, 1):
            inp, att = self._pad([ids[i] for i in b])
            with torch.inference_mode():
                logits = self.model(input_ids=inp, attention_mask=att, logits_to_keep=1).logits[:, -1].float()
            p = torch.softmax(logits, -1)
            py, pn = p[:, yes].sum(-1), p[:, no].sum(-1)
            for r, i in enumerate(b):
                s = float(py[r] + pn[r])
                g = Gen("", len(ids[i]), 1)
                g.p_yes = float(py[r]) / s if s > 0 else 0.5
                res[i] = g
        self._count(res, len(prompts))
        return res


def make_llm(model, gpu_mem=0.5, quantization=None, max_model_len=8192, kv_gb=None):
    backend = os.environ.get("SPECPATH_BACKEND") or ("vllm" if shutil.which("gcc") else "hf")
    cls = VLLM if backend == "vllm" else HFLLM
    print(f"[llm] {model} -> backend={backend}", flush=True)
    return cls(model, gpu_mem=gpu_mem, quantization=quantization, max_model_len=max_model_len, kv_gb=kv_gb)


LLM = make_llm  # backwards-compatible name used by the scripts
