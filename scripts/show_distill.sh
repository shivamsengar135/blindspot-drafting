#!/usr/bin/env bash
cd "$(dirname "$0")/.."
L=runs/distill_all.log
tr '\r' '\n' < $L | grep -aE '^\[|kept|examples, mean|^step .*(/| )|saved|dev n=|best:|fallback +[0-9]+-|bootstrap|Traceback|Error' | grep -vE '^step [0-9]*[1-9]0?/' | tail -60
for f in runs/results_distilled/*/summary.json; do echo "== $f"; ~/venvs/specpath/bin/python - "$f" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))["results"]
for m, r in s.items():
    print(f"{m:22s} EM {r['EM']:5.1f} F1 {r['F1']:5.1f} s/q {r['sec_per_q']:.2f} V-tok {r['verifier_tok_per_q']:.0f} D-tok {r['drafter_tok_per_q']:.0f} FB {r.get('fallback_rate', 0):.1f}")
EOF
done
cat configs/tuned_distilled.json
