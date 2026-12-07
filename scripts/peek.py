import json
import sys

d = json.loads(open(sys.argv[1], encoding="utf-8").readline())
for k, v in d.items():
    print(k, "->", (v[:4] if isinstance(v, list) else v))
