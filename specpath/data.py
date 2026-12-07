"""Benchmark loaders. Each returns (questions, corpus) where the corpus is the union of all
candidate paragraphs of the sampled questions (the HippoRAG-style open-corpus setting)."""
import glob
import json
import os
import random

import pandas as pd
from huggingface_hub import hf_hub_download

HUB = os.path.expanduser("~/.cache/huggingface/hub")


def _hotpotqa():
    p = hf_hub_download("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet", repo_type="dataset")
    for r in pd.read_parquet(p).itertuples():
        paras = [(t, " ".join(s).strip()) for t, s in zip(r.context["title"], r.context["sentences"])]
        yield {"id": r.id, "question": r.question, "answers": [r.answer], "type": r.type}, paras


def _2wiki():
    files = glob.glob(f"{HUB}/datasets--xanhho--2WikiMultihopQA/snapshots/*/dev.parquet")
    p = files[0] if files else hf_hub_download("xanhho/2WikiMultihopQA", "dev.parquet", repo_type="dataset")
    for r in pd.read_parquet(p).itertuples():
        ctx = json.loads(r.context) if isinstance(r.context, str) else r.context
        paras = [(t, " ".join(s).strip()) for t, s in ctx]
        yield {"id": r._1, "question": r.question, "answers": [r.answer], "type": r.type}, paras


def _musique():
    p = hf_hub_download("dgslibisey/MuSiQue", "musique_ans_v1.0_dev.jsonl", repo_type="dataset")
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            paras = [(x["title"], x["paragraph_text"].strip()) for x in r["paragraphs"]]
            answers = [r["answer"]] + list(r.get("answer_aliases", []))
            yield {"id": r["id"], "question": r["question"], "answers": answers, "type": "musique"}, paras


LOADERS = {"hotpotqa": _hotpotqa, "2wiki": _2wiki, "musique": _musique}


STD = os.path.expanduser("~/baselines/PropRAG/reproduce/dataset")
STD_NAMES = {"std_musique": "musique", "std_2wiki": "2wikimultihopqa", "std_hotpotqa": "hotpotqa"}


def _std(name, n):
    """HippoRAG/PropRAG standard benchmark: 1000 fixed questions + a shared corpus (with distractors),
    so our numbers are comparable to the published HippoRAG 2 / PropRAG setting."""
    ds = STD_NAMES[name]
    qs = json.load(open(f"{STD}/{ds}.json", encoding="utf-8"))[:n]
    corpus = [{"id": i, "title": c["title"], "text": c["text"]}
              for i, c in enumerate(json.load(open(f"{STD}/{ds}_corpus.json", encoding="utf-8")))]
    questions = []
    for q in qs:
        al = q.get("answer_aliases") or []
        al = json.loads(al) if isinstance(al, str) else al
        questions.append({"id": q.get("id") or q.get("_id"), "question": q["question"],
                          "answers": [q["answer"]] + list(al), "type": q.get("type", ds)})
    return questions, corpus


def load(name: str, n: int, seed: int = 0, offset: int = 0):
    """Shuffle once with a fixed seed and take rows [offset, offset+n). Test sets use offset 0
    (first 1000); the tuning/dev set uses offset 1000 so it never overlaps the test questions."""
    if name in STD_NAMES:
        return _std(name, n)
    rows = list(LOADERS[name]())
    random.Random(seed).shuffle(rows)
    rows = rows[offset:offset + n]
    corpus, key2id, questions = [], {}, []
    for q, paras in rows:
        for title, text in paras:
            key = (title, text)
            if key not in key2id:
                key2id[key] = len(corpus)
                corpus.append({"id": len(corpus), "title": title, "text": text})
        questions.append(q)
    return questions, corpus
