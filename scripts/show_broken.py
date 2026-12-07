"""Print a few broken reader outputs (raw JSON/reasoning instead of a short answer) for one results root,
plus the raw reader output fields stored in chainrag.jsonl, to find where the parse fails.
Usage: python -m scripts.show_broken <results_root> [dataset] [n]"""
import json
import sys

root = sys.argv[1]
ds = sys.argv[2] if len(sys.argv) > 2 else "2wiki_1000"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
rows = [json.loads(l) for l in open(f"{root}/{ds}/chainrag.jsonl", encoding="utf-8")]
bad = [r for r in rows if '"reasoning"' in r["pred"] or len(r["pred"]) > 200]
print(f"{len(bad)}/{len(rows)} broken; keys: {sorted(rows[0].keys())}")
for r in bad[:n]:
    print("---- pred[:300]:", repr(r["pred"][:300]))
    print("     pred[-200:]:", repr(r["pred"][-200:]))
    for k in r:
        if k not in ("pred", "gold", "id", "question") and isinstance(r[k], str):
            print(f"     {k}[:200]:", repr(r[k][:200]))
