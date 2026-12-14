"""Official LightRAG (lightrag-hku 1.5.8) baseline on our test splits, with the same local Qwen2.5-7B (vLLM
OpenAI-compatible server) and Contriever embeddings used for HippoRAG 2 / PropRAG.
Indexes runs/index/<ds>/corpus.jsonl into runs/lightrag/<ds>/ and answers the 1,000 test questions in
"hybrid" mode with a short-answer response type. Writes runs/lightrag_<ds>_pred.jsonl.
Runs in ~/venvs/lightrag. Usage: python scripts/lightrag_run.py --ds musique_1000 [--port 8011]"""
import argparse
import asyncio
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True)
ap.add_argument("--port", type=int, default=8011)
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--mode", default="hybrid")
ap.add_argument("--conc", type=int, default=16)
ap.add_argument("--par", type=int, default=2, help="documents indexed in parallel (LightRAG max_parallel_insert)")
a = ap.parse_args()

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer

WD = f"runs/lightrag/{a.ds}"
OUT = f"runs/lightrag_{a.ds}_pred.jsonl"
os.makedirs(WD, exist_ok=True)
BASE = f"http://localhost:{a.port}/v1"


async def llm(prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kw):
    kw.pop("hashing_kv", None)
    return await openai_complete_if_cache(a.model, prompt, system_prompt=system_prompt, history_messages=history_messages,
                                          base_url=BASE, api_key="EMPTY", **kw)


ST = SentenceTransformer("facebook/contriever", device="cuda")


async def embed(texts):
    return np.asarray(ST.encode(list(texts), batch_size=64, normalize_embeddings=False, show_progress_bar=False))


async def main():
    rag = LightRAG(working_dir=WD, llm_model_func=llm, llm_model_name=a.model, llm_model_max_async=a.conc, max_parallel_insert=a.par,
                   embedding_func=EmbeddingFunc(embedding_dim=768, max_token_size=512, func=embed))
    await rag.initialize_storages()
    try:
        from lightrag.kg.shared_storage import initialize_pipeline_status
        await initialize_pipeline_status()
    except Exception:
        pass
    flag = f"{WD}/indexed.done"
    if not os.path.exists(flag):
        docs = [json.loads(l) for l in open(f"runs/index/{a.ds}/corpus.jsonl", encoding="utf-8")]
        texts = [f"{d['title']}\n{d['text']}" for d in docs]
        ids = [f"doc-{d['id']}" for d in docs]
        for s in range(0, len(texts), 500):
            await rag.ainsert(texts[s:s + 500], ids=ids[s:s + 500])
            print(f"[lightrag {a.ds}] inserted {min(s + 500, len(texts))}/{len(texts)}", flush=True)
        open(flag, "w").write("ok")
    qs = [json.loads(l) for l in open(f"runs/index/{a.ds}/questions.jsonl", encoding="utf-8")]
    done = {}
    if os.path.exists(OUT):
        done = {json.loads(l)["id"]: json.loads(l) for l in open(OUT, encoding="utf-8")}
    sem = asyncio.Semaphore(a.conc)
    p = QueryParam(mode=a.mode, response_type="A short phrase only (an entity, date, number, or yes/no), no explanation")

    async def one(q):
        async with sem:
            try:
                ans = await rag.aquery(q["question"], param=p)
            except Exception as e:
                ans = f"ERROR {e}"
            return {"id": q["id"], "question": q["question"], "answer": str(ans).strip(), "gold": q["answers"]}

    todo = [q for q in qs if q["id"] not in done]
    with open(OUT, "a", encoding="utf-8") as f:
        for s in range(0, len(todo), 64):
            for r in await asyncio.gather(*[one(q) for q in todo[s:s + 64]]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[lightrag {a.ds}] answered {len(done) + s + len(todo[s:s + 64])}/{len(qs)}", flush=True)
    await rag.finalize_storages()


asyncio.run(main())
