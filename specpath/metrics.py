"""SQuAD-style EM / F1 and containment accuracy, max over gold aliases."""
import re
import string
from collections import Counter


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred, golds):
    return float(any(normalize(pred) == normalize(g) for g in golds))


def f1(pred, golds):
    best = 0.0
    p = normalize(pred).split()
    for g in golds:
        gt = normalize(g).split()
        common = sum((Counter(p) & Counter(gt)).values())
        if common == 0:
            continue
        pr, rc = common / len(p), common / len(gt)
        best = max(best, 2 * pr * rc / (pr + rc))
    return best


def acc(pred, golds):
    return float(any(normalize(g) and normalize(g) in normalize(pred) for g in golds))
