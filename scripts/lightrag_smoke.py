"""Smoke test of the LightRAG wiring used by lightrag_run.py, with a stub LLM (no server needed): insert 3 docs and run
one query. Checks the API (initialize_storages, ainsert with ids, aquery with QueryParam) and the Contriever embedding.
Usage (in ~/venvs/lightrag): python scripts/lightrag_smoke.py"""
import asyncio
import json
import shutil

import numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer

WD = "/tmp/lightrag_smoke"
shutil.rmtree(WD, ignore_errors=True)
ST = SentenceTransformer("facebook/contriever", device="cpu")


async def llm(prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kw):
    if keyword_extraction or "keywords" in (prompt or "").lower()[:4000]:
        return json.dumps({"high_level_keywords": ["film"], "low_level_keywords": ["director"]})
    return "Swedish"


async def embed(texts):
    return np.asarray(ST.encode(list(texts), show_progress_bar=False))


async def main():
    rag = LightRAG(working_dir=WD, llm_model_func=llm, llm_model_name="stub",
                   embedding_func=EmbeddingFunc(embedding_dim=768, max_token_size=512, func=embed))
    await rag.initialize_storages()
    try:
        from lightrag.kg.shared_storage import initialize_pipeline_status
        await initialize_pipeline_status()
    except Exception as e:
        print("no initialize_pipeline_status:", e)
    docs = ["The Tower of Lies\nThe Tower of Lies is a 1925 film directed by Victor Sjostrom.",
            "Victor Sjostrom\nVictor Sjostrom was a Swedish film director.", "Fort Deposit\nFort Deposit is a town in Lowndes County."]
    await rag.ainsert(docs, ids=["doc-0", "doc-1", "doc-2"])
    ans = await rag.aquery("What nationality is the director of The Tower of Lies?",
                           param=QueryParam(mode="hybrid", response_type="A short phrase only"))
    print("SMOKE OK, answer:", repr(ans)[:200])
    await rag.finalize_storages()


asyncio.run(main())
