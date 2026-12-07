"""LoRA-distil the 3B drafter on teacher rationales (loss on the assistant JSON only), then merge
and save a standalone model that vLLM can load (with FP8 online quantization) as --drafter.
Example: python -m scripts.train_drafter --data runs/distill/*.jsonl --out runs/drafter_distilled"""
import argparse
import glob
import json
import math
import random
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default="runs/drafter_distilled")
    ap.add_argument("--max-examples", type=int, default=6000)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--tok-per-step", type=int, default=24000, help="tokens per optimizer step (grad accumulation)")
    ap.add_argument("--rank", type=int, default=16)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for p in a.data for f in glob.glob(p) for l in open(f, encoding="utf-8")]
    random.Random(0).shuffle(rows)
    rows = rows[: a.max_examples]
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # end-of-turn marker of the base's chat template (ChatML "<|im_end|>" for Qwen and SmolLM3)
    EOT = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
    data = []
    for r in rows:
        conv = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}]
        p = tok(tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                add_special_tokens=False)["input_ids"]
        t = tok(r["target"] + EOT, add_special_tokens=False)["input_ids"]
        p = p[-(a.max_len - len(t)):]
        data.append((p + t, len(p)))
    print(f"{len(data)} examples, mean len {sum(len(x) for x, _ in data) / len(data):.0f} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)

    # micro-batches of similar length (<= 8k tokens incl. padding); optimizer step every ~tok_per_step tokens
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    micro, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(data[i][0]) > 8192:
            micro.append(cur)
            cur = []
        cur.append(i)
    micro.append(cur)
    total_tok = sum(len(x) for x, _ in data)
    steps = max(1, int(math.ceil(a.epochs * total_tok / a.tok_per_step)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.05, 1 - s / steps))
    rng = random.Random(1)
    n_micro = int(a.epochs * len(micro))
    seq = [m for _ in range(int(math.ceil(a.epochs))) for m in rng.sample(micro, len(micro))][:n_micro]
    model.train()
    acc_tok, step, t0, run_loss = 0, 0, time.time(), []
    for k, mb in enumerate(seq):
        L = max(len(data[i][0]) for i in mb)
        ids = torch.full((len(mb), L), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(mb), L), -100, dtype=torch.long)
        att = torch.zeros((len(mb), L), dtype=torch.long)
        for j, i in enumerate(mb):
            x, pl = data[i]
            ids[j, :len(x)] = torch.tensor(x)
            lab[j, pl:len(x)] = torch.tensor(x[pl:])
            att[j, :len(x)] = 1
        out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda())
        ntok = sum(len(data[i][0]) for i in mb)
        (out.loss * ntok / a.tok_per_step).backward()
        run_loss.append(out.loss.item())
        acc_tok += ntok
        if acc_tok >= a.tok_per_step or k == len(seq) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            acc_tok, step = 0, step + 1
            if step % 10 == 0 or k == len(seq) - 1:
                el = time.time() - t0
                print(f"step {step}/{steps} loss {sum(run_loss) / len(run_loss):.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{el / 60:.1f} min, eta {el / (k + 1) * (len(seq) - k - 1) / 60:.1f} min", flush=True)
                run_loss = []
    model = model.merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
