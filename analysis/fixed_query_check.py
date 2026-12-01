#!/usr/bin/env python3
"""Fixed-query check for the k=3 quadrant effect (Appendix E): follow the queries of each
k=3 quadrant across k=1,2,3 and report their in-app gain over k=0 (4B).
Reuses the loaders and helpers of review_checks.py. Writes fixed_query_check.md.
Usage: python3 fixed_query_check.py
"""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "review_checks.py"), encoding="utf-8").read()
G = {"__file__": os.path.join(here, "review_checks.py")}
exec(src[:src.index("# ---------------- C1")], G)
test, INAPP, M, boot, gain, fd = (G[k] for k in ("test", "INAPP", "M", "boot", "gain", "fd"))
Q = lambda e: ("UISH" if e["avg_ui_similarity"] >= 0.9447 else "UISL") + "·" + ("ActSH" if e["avg_action_similarity"] >= 0.9015 else "ActSL")
v = M["4B"]
out = ["# Fixed-query check (Qwen3-VL-4B q8_0)", "",
       "Queries fixed to their k=3 quadrant; in-app gain over k=0 in points (95% episode-bootstrap CI, 5,000 resamples).", "",
       "| k=3 quadrant | queries | in-app steps | k=1 | k=2 | k=3 |", "|---|---|---|---|---|---|"]
for o in ["UISH·ActSH", "UISL·ActSH", "UISH·ActSL", "UISL·ActSL"]:
    qs = {q for (q, k), e in test.items() if k == 3 and Q(e) == o}
    ki = [s for s in INAPP if s[0] in qs]
    out.append(f"| {o} | {len(qs)} | {len(ki)} | " + " | ".join(fd(boot(ki, gain(v, f"k{kk}"))) for kk in (1, 2, 3)) + " |")
open(os.path.join(here, "fixed_query_check.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
