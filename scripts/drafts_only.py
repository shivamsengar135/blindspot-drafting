"""Drafts-only EM (specpath_nofallback: drafts verified by the reader, no fallback to the reader's own read) per drafter."""
import json

for d in ("results_distilled", "results_comp", "results_xfam"):
    em = [json.load(open(f"runs/{d}/{n}_1000/summary.json"))["results"]["specpath_nofallback"]["EM"]
          for n in ("2wiki", "musique", "hotpotqa")]
    print(d, " / ".join(f"{x:.1f}" for x in em))
