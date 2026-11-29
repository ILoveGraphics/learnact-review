#!/usr/bin/env python3
"""All numbers for the report appendix, for both local models. Writes appendix_numbers.md.
Usage: python3 appendix_numbers.py
"""
import collections
import json
import os
import re

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(here, "data")
out = []


def log(s=""):
    print(s)
    out.append(s)


def load(*names):
    d = {}
    for n in names:
        p = os.path.join(D, "results", n + ".jsonl")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                d[(r["episode_id"], r["step_id"])] = r
    return d


M = {"4B": {"tag": "qwen3vl4b-q8"}, "8B": {"tag": "qwen3vl8b-q8"}}
for m, v in M.items():
    t = v["tag"]
    v["k0"] = load(f"{t}_k0") or load(f"{t}_k0_launch", f"{t}_k0_inapp")
    v["k1"] = load(f"{t}_k1") or load(f"{t}_k1_launch", f"{t}_k1_inapp")
    v["k2"] = load(f"{t}_k2")
    v["k3"] = load(f"{t}_k3")
    v["rm"] = load(f"{t}_k1_nolaunch_launch")
    v["fl"] = load(f"{t}_k1_flip_launch")

g = json.load(open(os.path.join(D, "ablation", "step_groups.json")))
LAUNCH = [tuple(k) for k in g["launch"]]
INAPP = [tuple(k) for k in g["inapp"]]
ALL = sorted(LAUNCH + INAPP)
qcut = collections.defaultdict(int)
for e, s in LAUNCH:
    qcut[e] = max(qcut[e], s)
PRE = [k for k in LAUNCH if k[1] < qcut[k[0]]]
ICON = [k for k in LAUNCH if k[1] == qcut[k[0]]]
ts = json.load(open(os.path.join(D, "task_split.json"), encoding="utf-8"))
test = {(e["query"]["episode_id"], e["k_shot"]): e for e in ts if e["split"] == "test"}
flip_in = load_in = {}
for line in open(os.path.join(D, "ablation", "k1_flip_launch.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    flip_in[(r["episode_id"], r["step_id"])] = r
fpath = {e: r["metadata"]["demo_prelaunch_path_flipped"] for (e, s), r in flip_in.items()}
UNF = {"SWIPE[UP]": "SWIPE[LEFT]", "SWIPE[LEFT]": "SWIPE[UP]"}
dpath = {e: [UNF.get(a, a) for a in p] for e, p in fpath.items()}
act = lambda a: re.sub(r"\s+", "", a or "").upper().strip('"')
typ = lambda a: act(a).split("[")[0]


def boot(keys, f, n=5000):
    eps = np.array([k[0] for k in keys])
    vals = np.array([f(k) for k in keys], float)
    u = np.unique(eps)
    idx = {e: np.where(eps == e)[0] for e in u}
    r = np.random.default_rng(0)
    bs = [vals[np.concatenate([idx[e] for e in r.choice(u, len(u))])].mean() for _ in range(n)]
    return vals.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100


A = lambda d, ks: np.mean([d[k]["action_fully_correct"] for k in ks]) * 100
T = lambda d, ks: np.mean([d[k]["action_type_correct"] for k in ks]) * 100
fmt = lambda x: f"{x[0]:.1f} [{x[1]:.1f}, {x[2]:.1f}]"
fmtd = lambda x: f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"
apps = collections.defaultdict(list)
for k in ALL:
    apps[M["4B"]["k1"][k]["metadata"]["app"]].append(k)

log("# Appendix numbers (Qwen3-VL-4B / 8B, q8_0, LearnGUI-Offline test split)\n")
log("## B1. Overall accuracy (Type / Full; step-avg and app-avg)\n")
log("| model | k | n | Type step-avg | Full step-avg | Full app-avg |")
log("|---|---|---|---|---|---|")
for m, v in M.items():
    for k in ("k0", "k1", "k2", "k3"):
        d = v[k]
        if len(d) != len(ALL):
            continue
        aa = np.mean([A(d, ks) for ks in apps.values()])
        log(f"| {m} | {k[1]} | {len(d)} | {T(d, ALL):.1f} | {A(d, ALL):.1f} | {aa:.1f} |")
log("")

log("## B2. Per-app Full accuracy\n")
log("| app | steps | launch steps | 4B k0 | 4B k1 | 4B k2 | 4B k3 | 8B k0 | 8B k1 |")
log("|---|---|---|---|---|---|---|---|---|")
for app, ks in sorted(apps.items(), key=lambda x: -len(x[1])):
    nl = sum(1 for k in ks if k in qcut and k[1] <= qcut[k[0]]) if False else sum(1 for k in ks if k[1] <= qcut[k[0]])
    row = [f"{A(M['4B'][k], ks):.1f}" for k in ("k0", "k1", "k2", "k3")] + [f"{A(M['8B'][k], ks):.1f}" for k in ("k0", "k1")]
    log(f"| {app} | {len(ks)} | {nl} | " + " | ".join(row) + " |")
log("")

log("## B3. Launch / in-app split by k (Full %, gain over k=0 with 95% episode-bootstrap CI)\n")
log("| model | k | launch | launch gain | in-app | in-app gain | share of gain from launch |")
log("|---|---|---|---|---|---|---|")
for m, v in M.items():
    for k in ("k1", "k2", "k3"):
        d, z = v[k], v["k0"]
        if len(d) != len(ALL):
            continue
        gl = boot(LAUNCH, lambda q: d[q]["action_fully_correct"] - z[q]["action_fully_correct"])
        gi = boot(INAPP, lambda q: d[q]["action_fully_correct"] - z[q]["action_fully_correct"])
        share = gl[0] * len(LAUNCH) / (A(d, ALL) - A(z, ALL)) / len(ALL) * 100
        log(f"| {m} | {k[1]} | {A(z, LAUNCH):.1f}→{A(d, LAUNCH):.1f} | {fmtd(gl)} | {A(z, INAPP):.1f}→{A(d, INAPP):.1f} | {fmtd(gi)} | {share:.0f}% |")
log("")

log("## C. Launch steps\n")
log(f"- launch steps {len(LAUNCH)} = {len(PRE)} pre-icon swipes + {len(ICON)} icon taps; episodes {len(qcut)}; "
    f"launch steps per episode median {np.median([qcut[e] for e in qcut]):.0f}, range {min(qcut.values())}–{max(qcut.values())}")
paths = collections.Counter(tuple(dpath[e][:0]) for e in [])
qpath = collections.defaultdict(list)
for k in sorted(PRE):
    qpath[k[0]].append(act(flip_in[(k[0], k[1])]["response"]))
pc = collections.Counter(" ".join(p) for p in qpath.values())
log("- pre-icon swipe sequences of test queries: " + "; ".join(f"{p} ×{c}" for p, c in pc.most_common(6)))
pp = collections.defaultdict(set)
for e, p in qpath.items():
    pp[M["4B"]["k1"][(e, 1)]["metadata"]["app"]].add(" ".join(p))
log("- distinct pre-icon sequences per app: " + ", ".join(f"{a} {len(s)}" for a, s in sorted(pp.items())))
gtpath = {e: p for e, p in qpath.items()}
same = sum(1 for e in qcut if gtpath.get(e, []) == dpath.get(e, [])[:len(gtpath.get(e, []))] and len(dpath.get(e, [])) == len(gtpath.get(e, [])))
log(f"- query and its 1-shot demo have identical pre-icon sequences: {same}/{len(qcut)}")
log("")

log("## D. Causal ablation on the pre-icon swipes and icon taps\n")
for name, ks in (("pre-icon swipes", PRE), ("icon taps", ICON)):
    log(f"### {name} (n={len(ks)})\n")
    log("| condition | 4B Full [CI] | 4B Δ vs k0 [CI] | 8B Full [CI] | 8B Δ vs k0 [CI] |")
    log("|---|---|---|---|---|")
    for lab, key in (("0-shot", "k0"), ("1-shot", "k1"), ("demo launch removed", "rm"), ("demo up/left swapped", "fl")):
        cells = []
        for m, v in M.items():
            d, z = v[key], v["k0"]
            cells.append(fmt(boot(ks, lambda q: d[q]["action_fully_correct"])))
            cells.append("—" if key == "k0" else fmtd(boot(ks, lambda q: d[q]["action_fully_correct"] - z[q]["action_fully_correct"])))
        log(f"| {lab} | " + " | ".join(cells) + " |")
    log("")
rule = np.mean([act(flip_in[k]["response"]) == (dpath[k[0]][k[1] - 1] if k[1] - 1 < len(dpath[k[0]]) else None) for k in PRE]) * 100
log(f"- rule 'copy the demo's pre-icon swipe at the same position': {rule:.1f}% of {len(PRE)}")
for m, v in M.items():
    def cp(d, path):
        ks = [k for k in PRE if k[1] - 1 < len(path[k[0]])]
        return np.mean([act(d[k]["prediction"]) == path[k[0]][k[1] - 1] for k in ks]) * 100, len(ks)
    c1, n = cp(v["k1"], dpath)
    cf, _ = cp(v["fl"], fpath)
    c0, _ = cp(v["k0"], fpath)
    ph0 = sum(act(v["k0"][k]["prediction"]) == "PRESS_HOME" for k in PRE)
    phr = sum(act(v["rm"][k]["prediction"]) == "PRESS_HOME" for k in PRE)
    phr1 = sum(act(v["rm"][k]["prediction"]) == "PRESS_HOME" and k[1] == 1 for k in PRE)
    rest = [k for k in PRE if act(v["rm"][k]["prediction"]) != "PRESS_HOME"]
    log(f"- {m}: copies original demo swipe {c1:.1f}% (n={n}); with swapped demo copies swapped swipe {cf:.1f}% "
        f"(0-shot coincides {c0:.1f}%); PRESS_HOME predictions 0-shot {ph0}, launch-removed {phr} ({phr1} at step 1); "
        f"launch-removed vs 0-shot on the other {len(rest)} swipes: {A(v['rm'], rest):.1f} vs {A(v['k0'], rest):.1f}; "
        f"share of 1-shot swipe gain removed: {(A(v['k1'], PRE) - A(v['rm'], PRE)) / (A(v['k1'], PRE) - A(v['k0'], PRE)) * 100:.0f}%")
    for dgt in ("SWIPE[UP]", "SWIPE[LEFT]"):
        ks = [k for k in PRE if act(flip_in[k]["response"]) == dgt and k[1] - 1 < len(fpath[k[0]])]
        log(f"  - ground truth {dgt} (n={len(ks)}): k0 {A(v['k0'], ks):.1f}, k1 {A(v['k1'], ks):.1f}, "
            f"launch removed {A(v['rm'], ks):.1f}, swapped {A(v['fl'], ks):.1f}")
log("")

log("## E1. Gain by instruction similarity of the 1-shot demo\n")
log("| bin | queries | 4B all | 4B in-app | 8B all | 8B in-app |")
log("|---|---|---|---|---|---|")
sim = {q: test[(q, 1)]["avg_similarity"] for (q, k) in test if k == 1}
for lo, hi in ((0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
    ka = [k for k in ALL if lo <= sim[k[0]] < hi]
    ki = [k for k in INAPP if lo <= sim[k[0]] < hi]
    cells = []
    for m, v in M.items():
        for ks in (ka, ki):
            cells.append(fmtd(boot(ks, lambda q: v["k1"][q]["action_fully_correct"] - v["k0"][q]["action_fully_correct"])))
    log(f"| {lo:.1f}–{min(hi, 1):.1f} | {len({k[0] for k in ka})} | " + " | ".join(cells) + " |")
def rk(x):
    """average ranks (ties share the mean rank), as in Spearman's rho"""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r
for m, v in M.items():
    for name, ks in (("all", ALL), ("in-app", INAPP)):
        ep = collections.defaultdict(list)
        for k in ks:
            ep[k[0]].append(v["k1"][k]["action_fully_correct"] - v["k0"][k]["action_fully_correct"])
        s = np.array([sim[e] for e in ep])
        gg = np.array([np.mean(x) for x in ep.values()])
        log(f"- {m} {name}: episode-level Spearman rho(similarity, gain) = {np.corrcoef(rk(s), rk(gg))[0, 1]:.2f}")
log("")

log("## E2. Quadrants (thresholds UI 0.9447, action 0.9015 from the paper's App. B.3)\n")
Q = lambda e: ("UISH" if e["avg_ui_similarity"] >= 0.9447 else "UISL") + "·" + ("ActSH" if e["avg_action_similarity"] >= 0.9015 else "ActSL")
order = ["UISH·ActSH", "UISH·ActSL", "UISL·ActSH", "UISL·ActSL"]
for kk in (1, 2, 3):
    c = collections.Counter(Q(e) for (q, k), e in test.items() if k == kk)
    log(f"- k={kk} counts: " + ", ".join(f"{o} {c[o]}" for o in order))
log("\n| quadrant | 4B k=1 gain | 4B k=3 gain | 8B k=1 gain |")
log("|---|---|---|---|")
for o in order:
    cells = []
    for m, k in (("4B", 1), ("4B", 3), ("8B", 1)):
        v = M[m]
        ks = [q for q in ALL if Q(test[(q[0], k)]) == o]
        cells.append(f"{fmtd(boot(ks, lambda q: v[f'k{k}'][q]['action_fully_correct'] - v['k0'][q]['action_fully_correct']))} ({len({q[0] for q in ks})})")
    log(f"| {o} | " + " | ".join(cells) + " |")
q1 = {q: Q(e) for (q, k), e in test.items() if k == 1}
q3 = {q: Q(e) for (q, k), e in test.items() if k == 3}
log(f"\n- queries changing quadrant k=1→k=3: {sum(q1[q] != q3[q] for q in q1)}/{len(q1)}; "
    f"UISH·ActSH at k=1 still there at k=3: {sum(q1[q] == q3[q] == 'UISH·ActSH' for q in q1)}/{sum(v == 'UISH·ActSH' for v in q1.values())}")
log("")

log("## E3. In-app 1-shot gain by ground-truth action type\n")
log("| action | n | 4B k0→k1 | 8B k0→k1 |")
log("|---|---|---|---|")
bt = collections.defaultdict(list)
for k in INAPP:
    bt[typ(M["4B"]["k1"][k]["ground_truth"])].append(k)
for t, ks in sorted(bt.items(), key=lambda x: -len(x[1])):
    if len(ks) < 20:
        continue
    log(f"| {t} | {len(ks)} | " + " | ".join(f"{A(v['k0'], ks):.1f}→{A(v['k1'], ks):.1f}" for v in M.values()) + " |")
sw = [k for k in INAPP if act(M["8B"]["k1"][k]["ground_truth"]) == "SWIPE[UP]"]
for m, v in M.items():
    log(f"- {m}: in-app SWIPE[UP] ground truth predicted as SWIPE[DOWN]: k0 {sum(act(v['k0'][k]['prediction']) == 'SWIPE[DOWN]' for k in sw)}, "
        f"k1 {sum(act(v['k1'][k]['prediction']) == 'SWIPE[DOWN]' for k in sw)} (of {len(sw)})")
log("")

log("## E4. TASK_COMPLETE with an answer (k=1 completions judged correct)\n")
ans = [k for k in ALL if re.match(r"TASK_COMPLETE\[.+\]", act(M["4B"]["k1"][k]["ground_truth"]))]
log(f"- steps whose ground truth carries an answer: {len(ans)}")
for m, v in M.items():
    ok = [k for k in ans if v["k1"][k]["action_fully_correct"]]
    log(f"- {m}: accepted {len(ok)}")
    for k in ok:
        log(f"  - gt `{v['k1'][k]['ground_truth'][:70]}` | pred `{v['k1'][k]['prediction'][:70]}`")
open(os.path.join(here, "appendix_numbers.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
