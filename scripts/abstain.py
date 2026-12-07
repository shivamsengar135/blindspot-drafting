"""How much of the reasoning gap is abstention? For the single 7B read (code key chainrag)."""
import json
import sys

from specpath.metrics import normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}
for d in sys.argv[1:]:
    ret = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/retrieval.jsonl", encoding="utf-8")}
    rows = [json.loads(l) for l in open(f"{d}/chainrag.jsonl", encoding="utf-8")]
    ab = [r for r in rows if normalize(r["pred"]) in AB or "not " in r["pred"].lower()[:12]]
    inev = [r for r in ab if ret[r["id"]]["chain_evidence"]]
    print(f"{d}: abstain {100 * len(ab) / len(rows):.1f}% of questions; of those, gold in evidence {100 * len(inev) / max(len(ab), 1):.0f}%"
          f" -> ceiling +{100 * len(inev) / len(rows):.1f} EM if all those were answered right")
