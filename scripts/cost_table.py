"""Cost per question on the Qwen2.5-7B test sets (standard drafter): reader-only path retrieval vs the full method.
- reader: chainrag (summary.json of runs/results/<N>)
- drafting: specpath_nofallback (runs/results_distilled/<N>): 3B drafter tokens + reader P(Yes) scoring tokens
- selection: MC-CoT choose call (token totals parsed from the job logs, "wrote .../choose.jsonl | verifier tokens")
- lazy selection: the rule only needs the MC-CoT choice when the reader abstains or no draft agrees with it
Usage: python -m scripts.cost_table"""
import ast
import glob
import json
import re

from scripts import gate_explore as G
from specpath.metrics import normalize

tok_log = {}
for lg in sorted(glob.glob("runs/jobs/*.log")):
    for line in open(lg, encoding="utf-8", errors="ignore"):
        m = re.search(r"wrote (runs/results/\S+/choose\.jsonl) \| verifier tokens (\{.*\})", line)
        if m:
            tok_log[m.group(1)] = ast.literal_eval(m.group(2))

print(f"{'set':14s} {'reader tok':>10s} {'s/q':>5s} | {'draft tok(3B)':>13s} {'score tok(7B)':>13s} {'s/q':>5s} | "
      f"{'select tok':>10s} | {'need MC-CoT %':>13s} {'lazy total 7B tok':>17s} {'x reader':>8s}")
for N in G.TEST:
    s = json.load(open(f"runs/results/{N}/summary.json"))["results"]["chainrag"]
    d = json.load(open(f"runs/results_distilled/{N}/summary.json"))["results"]["specpath_nofallback"]
    n = 1000
    st = tok_log.get(f"runs/results/{N}/choose.jsonl")
    sel = (st["prompt_tokens"] + st["gen_tokens"]) / n if st else float("nan")
    rows = G.load(N, "")
    need = sum(G.is_ab(c["reader"]) or not any(normalize(x["answer"]) == normalize(c["reader"]) for x in dr) for c, _, dr in rows)
    frac = need / len(rows)
    lazy7 = s["verifier_tok_per_q"] + d["verifier_tok_per_q"] + frac * sel
    print(f"{N:14s} {s['verifier_tok_per_q']:10.0f} {s['sec_per_q']:5.2f} | {d['drafter_tok_per_q']:13.0f} "
          f"{d['verifier_tok_per_q']:13.0f} {d['sec_per_q']:5.2f} | {sel:10.0f} | {100 * frac:13.1f} {lazy7:17.0f} "
          f"{lazy7 / s['verifier_tok_per_q']:8.2f}")
