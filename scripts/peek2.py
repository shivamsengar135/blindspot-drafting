import json
import sys

for p in sys.argv[1:]:
    r = json.loads(open(p, encoding="utf-8").readline())
    print("==", p)
    for k, v in r.items():
        s = json.dumps(v, ensure_ascii=False)
        print("  ", k, "->", s[:300])
