"""Check that the greedy reader answer is identical in choose.jsonl and choose_self.jsonl (same reader, same read).
Usage: python -m scripts.check_reader_consistency <RES root>"""
import sys

from scripts import gate_explore as G

G.RES = sys.argv[1].rstrip("/")
for n in G.DEV + G.TEST:
    a = G.L(f"{G.RES}/{n}/choose.jsonl")
    b = G.L(f"{G.RES}/{n}/choose_self.jsonl")
    diff = [i for i in a if i in b and a[i]["reader"] != b[i]["reader"]]
    print(f"{n}: {len(a)} vs {len(b)} questions, reader differs on {len(diff)}"
          + (f" e.g. {a[diff[0]]['reader']!r} vs {b[diff[0]]['reader']!r}" if diff else ""))
