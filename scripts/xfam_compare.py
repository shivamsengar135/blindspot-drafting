"""Same-family (Qwen2.5-3B) vs cross-family (SmolLM3-3B) drafter with the Qwen2.5-7B reader, test sets:
overlap stats (rescue / echo) and paired bootstrap of the global rule with each drafter.
Usage: python -m scripts.xfam_compare"""
from scripts import gate_explore as G
from specpath.metrics import em, normalize


def stats(tag):
    err = resc = echo = 0
    for ds in G.TEST:
        for c, _, drafts in G.load(ds, tag):
            r = c["reader"]
            if G.is_ab(r) or em(r, c["gold"]):
                continue
            ans = [d["answer"] for d in drafts]
            err += 1
            resc += any(em(a, c["gold"]) for a in ans)
            echo += any(normalize(a) == normalize(r) for a in ans)
    return err, 100 * resc / err, 100 * echo / err


for tag, name in (("", "Qwen2.5-3B (same family)"), ("_comp", "Qwen2.5-3B complementary"), ("_xfam", "SmolLM3-3B (cross-family)")):
    e, rs, ec = stats(tag)
    print(f"{name:28s} errors {e} rescue {rs:.1f}% echo {ec:.1f}%")
print("paired: rule(xfam) - rule(std)")
for ds in G.TEST:
    a = G.evaluate([ds], "_xfam", lambda c, f, d: G.rule(c, f, d, *G.FIXED_RULE))
    b = G.evaluate([ds], "", lambda c, f, d: G.rule(c, f, d, *G.FIXED_RULE))
    print(f"   {ds}: xfam {100 * sum(a) / len(a):.1f} std {100 * sum(b) / len(b):.1f} "
          f"p(xfam>std)={G.boot([x - y for x, y in zip(a, b)]):.3f}")
