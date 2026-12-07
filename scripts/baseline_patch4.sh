#!/usr/bin/env bash
# HippoRAG/PropRAG main.py discard rag_qa's output, so no per-question predictions survive.
# Patch both to dump predictions (jsonl) + overall metrics; path from $PRED_OUT or <save_dir>/predictions.jsonl.
set -e
for M in ~/baselines/HippoRAG/main.py ~/baselines/PropRAG/main.py; do
  [ -f $M.orig4 ] || cp $M $M.orig4
  ~/venvs/specpath/bin/python - "$M" <<'EOF'
import re, sys
p = sys.argv[1]; s = open(p).read()
if "PATCHED_PRED_DUMP" in s:
    print("already patched", p); sys.exit()
m = re.search(r"^(\s*)(\w+)\.rag_qa\(queries=(\w+), gold_docs=gold_docs, gold_answers=gold_answers\)\n", s, re.M)
assert m, p
ind, obj, qv = m.group(1), m.group(2), m.group(3)
new = f'''{ind}_out = {obj}.rag_qa(queries={qv}, gold_docs=gold_docs, gold_answers=gold_answers)  # PATCHED_PRED_DUMP
{ind}import os as _os, json as _json
{ind}_path = _os.environ.get("PRED_OUT") or _os.path.join(config.save_dir, "predictions.jsonl")
{ind}with open(_path, "w") as _f:
{ind}    for _i, _q in enumerate(_out[0]):
{ind}        _f.write(_json.dumps({{"idx": _i, "question": getattr(_q, "question", None), "answer": getattr(_q, "answer", None),
{ind}                              "gold": list(getattr(_q, "gold_answers", None) or [])}}) + "\\n")
{ind}print("PRED_DUMP", _path, "QA_METRICS", _out[-1] if len(_out) >= 5 else None, "RETRIEVAL", _out[-2] if len(_out) >= 5 else None, flush=True)
'''
s = s[:m.start()] + new + s[m.end():]
open(p, "w").write(s); print("patched", p)
EOF
  ~/venvs/specpath/bin/python -c "import ast,sys; ast.parse(open(sys.argv[1]).read()); print('syntax ok')" $M
done
grep -n "config = \|config=" ~/baselines/PropRAG/main.py | head -n 3
