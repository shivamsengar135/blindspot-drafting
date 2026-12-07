import glob
import json
import os

D = os.path.expanduser("~/baselines/HippoRAG/reproduce/dataset")
print(sorted(os.path.basename(p) for p in glob.glob(D + "/*")))
q = json.load(open(f"{D}/musique.json"))
print(len(q), json.dumps(q[0])[:800])
c = json.load(open(f"{D}/musique_corpus.json"))
print(len(c), json.dumps(c[0])[:300])
import subprocess
print(subprocess.run(["grep", "-n", "dataset\\|corpus\\|gold_docs\\|answer", os.path.expanduser("~/baselines/HippoRAG/main.py")], capture_output=True, text=True).stdout[:3000])
