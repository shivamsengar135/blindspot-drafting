"""Offline analyses for the TKDE version (no GPU), standard drafter, frozen rule, test sets.
 A. Gate sensitivity: mean BSD - A2D gain (EM points, 3 test sets) over a (k, j) grid, per reader.
 B. Gain by question type (2Wiki type, MuSiQue hop count, HotpotQA type), pooled over readers.
 C. Where the gain comes from: abstention path vs override path; override precision.
Usage: python -m scripts.offline_analyses > runs/offline_analyses.txt"""
import json
from collections import defaultdict

from scripts import gate_explore as G
from specpath.metrics import em

READERS = {"Mistral-7B": "runs/r2/results", "OLMo-3-7B": "runs/rd_olmo3_7b/results",
           "Falcon3-7B": "runs/rd_falcon3_7b/results", "Qwen2.5-7B": "runs/results",
           "Granite-4.2-8B": "runs/rd_granite42_8b_long/results", "Qwen2.5-14B": "runs/rd_qwen25_14b/results"}
import os  # noqa: E402

if os.environ.get("WITH_QWEN3"):  # seventh reader (job 70); off by default so old outputs reproduce
    READERS["Qwen3-8B"] = "runs/rd_qwen3_8b/results"
GRID = [(k, j) for k in (1, 2, 3) for j in (0, 1, 2)]


def qtype(ds, q):
    if ds.startswith("musique"):
        return "MuSiQue " + q["id"].split("__")[0].replace("hop1", "hop").replace("hop2", "hop").replace("hop3", "hop")
    if ds.startswith("2wiki"):
        return "2Wiki " + q.get("type", "?")
    return "HotpotQA " + q.get("type", "?")


QT = {}
for ds in G.TEST:
    for l in open(f"runs/index/{ds}/questions.jsonl", encoding="utf-8"):
        q = json.loads(l)
        QT[q["id"]] = qtype(ds, q)

print("A. Gate sensitivity: mean BSD - A2D (EM pts over the 3 test sets), ab_mode=cot")
print(f"{'reader':15s} " + " ".join(f"k{k}j{j:<3d}" for k, j in GRID))
rows = {}
for name, res in READERS.items():
    G.RES = res
    data = [x for ds in G.TEST for x in G.load(ds, "")]
    n = len(data)
    a2d = sum(em(G.a2d(c, f, d), c["gold"]) for c, f, d in data)
    vals = []
    for k, j in GRID:
        b = sum(em(G.rule(c, f, d, k, j, "cot"), c["gold"]) for c, f, d in data)
        vals.append(100 * (b - a2d) / n)
    rows[name] = vals
    print(f"{name:15s} " + " ".join(f"{v:+6.2f}" for v in vals))
print(f"{'mean':15s} " + " ".join(f"{sum(r[i] for r in rows.values()) / len(rows):+6.2f}" for i in range(len(GRID))))

print("\nB. Gain by question type (pooled over 6 readers): n questions, A2D EM, BSD EM, gain")
agg = defaultdict(lambda: [0, 0, 0])
for name, res in READERS.items():
    G.RES = res
    for ds in G.TEST:
        for c, f, d in G.load(ds, ""):
            t = QT.get(c["id"], "?")
            agg[t][0] += 1
            agg[t][1] += em(G.a2d(c, f, d), c["gold"])
            agg[t][2] += em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"])
for t in sorted(agg):
    n, a, b = agg[t]
    print(f"   {t:28s} n={n // len(READERS):4d}/reader  A2D {100 * a / n:5.1f}  BSD {100 * b / n:5.1f}  gain {100 * (b - a) / n:+5.2f}")

print("\nC. Gain decomposition and override precision (test, all 3 sets)")
print(f"{'reader':15s} {'abst%':>6s} {'abst-gain':>9s} {'overrides':>9s} {'fixed':>6s} {'broke':>6s} {'prec%':>6s} {'ovr-gain':>8s}")
for name, res in READERS.items():
    G.RES = res
    data = [x for ds in G.TEST for x in G.load(ds, "")]
    n = len(data)
    ab = [x for x in data if G.is_ab(x[0]["reader"])]
    ab_gain = sum(em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) - em(G.a2d(c, f, d), c["gold"]) for c, f, d in ab)
    ov = fx = br = 0
    for c, f, d in data:
        if G.is_ab(c["reader"]):
            continue
        out = G.rule(c, f, d, *G.FIXED_RULE)
        if out != c["reader"]:
            ov += 1
            g, r = em(out, c["gold"]), em(c["reader"], c["gold"])
            fx += g and not r
            br += r and not g
    fx, br = int(fx), int(br)
    print(f"{name:15s} {100 * len(ab) / n:6.1f} {100 * ab_gain / n:+9.2f} {ov:9d} {fx:6d} {br:6d} "
          f"{100 * fx / max(fx + br, 1):6.1f} {100 * (fx - br) / n:+8.2f}")
