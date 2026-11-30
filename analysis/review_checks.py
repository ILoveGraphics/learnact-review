#!/usr/bin/env python3
"""Checks requested by the AI review (2026-11-30). Writes review_checks.md.
C1 quadrant gains split into launch / in-app; C2 same-subset ablation; C3 identical-instruction pairs;
C4 outputs that only the relaxed parser accepts; C5 pre-icon swipe directions.
Usage: python3 review_checks.py
"""
import collections, json, os, re
import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(here, "data"); out = []
def log(s=""): print(s); out.append(s)
def load(*names):
    d = {}
    for n in names:
        p = os.path.join(D, "results", n + ".jsonl")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line); d[(r["episode_id"], r["step_id"])] = r
    return d
M = {"4B": {"tag": "qwen3vl4b-q8"}, "8B": {"tag": "qwen3vl8b-q8"}}
FILES = {}
for m, v in M.items():
    t = v["tag"]
    v["k0"] = load(f"{t}_k0") or load(f"{t}_k0_launch", f"{t}_k0_inapp")
    v["k1"] = load(f"{t}_k1") or load(f"{t}_k1_launch", f"{t}_k1_inapp")
    v["k2"] = load(f"{t}_k2"); v["k3"] = load(f"{t}_k3")
    v["rm"] = load(f"{t}_k1_nolaunch_launch"); v["fl"] = load(f"{t}_k1_flip_launch")
g = json.load(open(os.path.join(D, "ablation", "step_groups.json")))
LAUNCH = [tuple(k) for k in g["launch"]]; INAPP = [tuple(k) for k in g["inapp"]]; ALL = sorted(LAUNCH + INAPP)
qcut = collections.defaultdict(int)
for e, s in LAUNCH: qcut[e] = max(qcut[e], s)
PRE = [k for k in LAUNCH if k[1] < qcut[k[0]]]
ts = json.load(open(os.path.join(D, "task_split.json"), encoding="utf-8"))
test = {(e["query"]["episode_id"], e["k_shot"]): e for e in ts if e["split"] == "test"}
act = lambda a: re.sub(r"\s+", "", a or "").upper().strip('"')
F = lambda d, k: float(d[k]["action_fully_correct"])
A = lambda d, ks: np.mean([F(d, k) for k in ks]) * 100
def boot(keys, f, n=5000):
    eps = np.array([k[0] for k in keys]); vals = np.array([f(k) for k in keys], float)
    u = np.unique(eps); idx = {e: np.where(eps == e)[0] for e in u}; r = np.random.default_rng(0)
    bs = [vals[np.concatenate([idx[e] for e in r.choice(u, len(u))])].mean() for _ in range(n)]
    return vals.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100
fd = lambda x: f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"
gain = lambda v, k: (lambda q: F(v[k], q) - F(v["k0"], q))

# ---------------- C1
Q = lambda e: ("UISH" if e["avg_ui_similarity"] >= 0.9447 else "UISL") + "·" + ("ActSH" if e["avg_action_similarity"] >= 0.9015 else "ActSL")
order = ["UISH·ActSH", "UISH·ActSL", "UISL·ActSH", "UISL·ActSL"]
log("# Review checks (Qwen3-VL-4B / 8B q8_0, LearnGUI-Offline test split)\n")
log("## C1. Quadrant gains split into launch and in-app steps\n")
log("Gain over k=0 in points (95% episode-bootstrap CI); q = queries, n = steps.\n")
log("| model, k | quadrant | q | all (n) | launch (n) | in-app (n) |"); log("|---|---|---|---|---|---|")
v4 = M["4B"]
for m, kk in (("4B", 1), ("4B", 3), ("8B", 1)):
    v = M[m]
    for o in order:
        qs = {q for (q, k), e in test.items() if k == kk and Q(e) == o}
        ka = [s for s in ALL if s[0] in qs]; kl = [s for s in LAUNCH if s[0] in qs]; ki = [s for s in INAPP if s[0] in qs]
        log(f"| {m}, k={kk} | {o} | {len(qs)} | {fd(boot(ka, gain(v, f'k{kk}')))} ({len(ka)}) | {fd(boot(kl, gain(v, f'k{kk}')))} ({len(kl)}) | {fd(boot(ki, gain(v, f'k{kk}')))} ({len(ki)}) |")
log("")
# permutation test: step-weighted gain of the k=3 UISH·ActSH queries vs random sets of the same number of queries
r = np.random.default_rng(1)
eps = sorted({s[0] for s in ALL})
for name, ks in (("all", ALL), ("in-app", INAPP)):
    per = collections.defaultdict(list)
    for s in ks: per[s[0]].append(gain(v4, "k3")(s))
    tot = {e: (sum(x), len(x)) for e, x in per.items()}
    for o in ("UISH·ActSH", "UISL·ActSH"):
        qs = [q for (q, k), e in test.items() if k == 3 and Q(e) == o and q in tot]
        obs = sum(tot[q][0] for q in qs) / sum(tot[q][1] for q in qs)
        keys = list(tot); null = []
        for _ in range(20000):
            pick = r.choice(len(keys), len(qs), replace=False)
            null.append(sum(tot[keys[i]][0] for i in pick) / sum(tot[keys[i]][1] for i in pick))
        p = (np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)
        log(f"- permutation (4B k=3, {name} steps): {o} ({len(qs)} queries) gain {obs*100:+.1f} vs random query sets mean {np.mean(null)*100:+.1f}; one-sided p = {p:.4f}")
log("")
log("k=3 UISH·ActSH queries (4B): per-query gain, demo similarity, identical instruction to any of its 3 demos\n")
log("| query | app | steps | launch gain | in-app gain | avg MiniLM sim | max sim | identical goal | k=1 quadrant |"); log("|---|---|---|---|---|---|---|---|---|")
norm = lambda s: re.sub(r"\s+", " ", (s or "").strip().lower())
for (q, k), e in sorted(test.items()):
    if k != 3 or Q(e) != "UISH·ActSH": continue
    sl = [s for s in LAUNCH if s[0] == q]; si = [s for s in INAPP if s[0] == q]
    gl = np.mean([gain(v4, "k3")(s) for s in sl]) * 100 if sl else float("nan")
    gi = np.mean([gain(v4, "k3")(s) for s in si]) * 100 if si else float("nan")
    sims = [x["similarity"] for x in e["support"]]
    ident = sum(norm(x["episode"]["goal"]) == norm(e["query"]["goal"]) for x in e["support"])
    log(f"| {q[:8]} | {e['app']} | {len(sl)+len(si)} | {gl:+.1f} | {gi:+.1f} | {e['avg_similarity']:.3f} | {max(sims):.3f} | {ident}/3 | {Q(test[(q,1)])} |")
log("")

# ---------------- C2
log("## C2. Launch-removed ablation on one common subset of the 458 pre-icon swipes\n")
log("Subset: swipes where neither k=0, original 1-shot nor launch-removed predicts PRESS_HOME.\n")
log("| model | n | k=0 | original | launch removed | share of original gain that needs the launch steps |"); log("|---|---|---|---|---|---|")
for m, v in M.items():
    for lab, ks in (("all 458", PRE), ("subset", [s for s in PRE if all(act(v[c][s]["prediction"]) != "PRESS_HOME" for c in ("k0", "k1", "rm"))])):
        a0, a1, ar = A(v["k0"], ks), A(v["k1"], ks), A(v["rm"], ks)
        log(f"| {m} ({lab}) | {len(ks)} | {a0:.1f} | {a1:.1f} | {ar:.1f} | {(a1-ar)/(a1-a0)*100:.0f}% |")
    # bootstrap of the share on the subset
    ks = [s for s in PRE if all(act(v[c][s]["prediction"]) != "PRESS_HOME" for c in ("k0", "k1", "rm"))]
    epsl = np.array([s[0] for s in ks]); u = np.unique(epsl); idx = {e: np.where(epsl == e)[0] for e in u}
    f0 = np.array([F(v["k0"], s) for s in ks]); f1 = np.array([F(v["k1"], s) for s in ks]); fr = np.array([F(v["rm"], s) for s in ks])
    rr = np.random.default_rng(0); sh = []
    for _ in range(5000):
        i = np.concatenate([idx[e] for e in rr.choice(u, len(u))]); d = f1[i].mean() - f0[i].mean()
        if d > 0: sh.append((f1[i].mean() - fr[i].mean()) / d)
    log(f"  - {m} subset share CI: [{np.percentile(sh,2.5)*100:.0f}%, {np.percentile(sh,97.5)*100:.0f}%]")
for m, v in M.items():
    log(f"- {m}: PRESS_HOME predictions on the 458 swipes: k=0 {sum(act(v['k0'][s]['prediction'])=='PRESS_HOME' for s in PRE)}, "
        f"original {sum(act(v['k1'][s]['prediction'])=='PRESS_HOME' for s in PRE)}, launch removed {sum(act(v['rm'][s]['prediction'])=='PRESS_HOME' for s in PRE)}")
log("")

# ---------------- C3
log("## C3. Queries whose 1-shot demonstration has the identical instruction\n")
ident = [q for (q, k), e in test.items() if k == 1 and norm(e["support"][0]["episode"]["goal"]) == norm(e["query"]["goal"])]
mutual = [q for q in ident if norm(test[(test[(q,1)]["support"][0]["episode"]["episode_id"],1)]["support"][0]["episode"]["goal"]) == norm(test[(q,1)]["query"]["goal"]) ] if ident else []
log(f"- queries with an identical-instruction 1-shot demo: {len(ident)}/251 (sim ≥0.95: {sum(test[(q,1)]['avg_similarity']>=0.95 for (q,k) in test if k==1)}, ≥0.9: {sum(test[(q,1)]['avg_similarity']>=0.9 for (q,k) in test if k==1)})")
for q in ident[:20]:
    log(f"  - {test[(q,1)]['app']}: \"{test[(q,1)]['query']['goal'][:90]}\" (sim {test[(q,1)]['avg_similarity']:.3f})")
ids = set(ident)
log("\n| model | steps | gain, all queries | gain, identical-instruction queries | gain without them | share of total gain points |"); log("|---|---|---|---|---|---|")
for m, v in M.items():
    for name, ks in (("all", ALL), ("in-app", INAPP)):
        kin = [s for s in ks if s[0] in ids]; kout = [s for s in ks if s[0] not in ids]
        tot = sum(gain(v, "k1")(s) for s in ks); part = sum(gain(v, "k1")(s) for s in kin)
        log(f"| {m} | {name} | {fd(boot(ks, gain(v,'k1')))} | {fd(boot(kin, gain(v,'k1'))) if kin else '—'} ({len(kin)} steps) | {fd(boot(kout, gain(v,'k1')))} | {part/tot*100 if tot else float('nan'):.0f}% |")
log("")

# ---------------- C4
log("## C4. Outputs that only the relaxed parser accepts\n"); log('> **Superseded (2026-11-30):** C4 below approximates the official parser with a regex and counts multi-line responses as wrong. The authoritative numbers come from re-scoring with the official code itself: see `strict_rescore.py` / `strict_rescore.md` (8B: k=0 55.8, k=1 73.8, gain +18.0; 4B unchanged).\n')
log("Strict = the released parser's format: coordinates as integers with no spaces (`CLICK[x,y]`), one action per response. "
    "Under the strict parser such outputs would be unparseable and scored wrong. Failed API calls are not recorded in the outputs "
    "(the patched script leaves them unrecorded and retries on rerun), so their number cannot be recovered from the results.\n")
log("| model | k | steps | coordinate with space/decimal | multi-line | of which scored correct | Full (relaxed) | Full (strict) |"); log("|---|---|---|---|---|---|---|---|")
bad = lambda raw: bool(re.search(r"\[\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*\]", raw) and re.search(r"\[[^\]]*(\s|\.)[^\]]*\]", re.sub(r"(TYPE|TASK_COMPLETE)\[.*?\]", "", raw)))
strict = {}
for m, v in M.items():
    for k in ("k0", "k1", "k2", "k3"):
        d = v[k]
        if len(d) != len(ALL): continue
        sp = [s for s in ALL if bad(d[s]["raw_response"].strip())]; ml = [s for s in ALL if "\n" in d[s]["raw_response"].strip()]
        badset = set(sp) | set(ml); okbad = sum(F(d, s) for s in badset)
        st = np.mean([0.0 if s in badset else F(d, s) for s in ALL]) * 100
        strict[(m, k)] = (badset, st)
        log(f"| {m} | {k[1]} | {len(ALL)} | {len(sp)} | {len(ml)} | {okbad:.0f} | {A(d, ALL):.1f} | {st:.1f} |")
for m in M:
    if (m, "k0") in strict and (m, "k1") in strict:
        r0 = A(M[m]["k0"], ALL); r1 = A(M[m]["k1"], ALL); s0 = strict[(m, "k0")][1]; s1 = strict[(m, "k1")][1]
        log(f"- {m}: 1-shot gain relaxed {r1-r0:+.1f}, strict {s1-s0:+.1f}")
        for name, ks in (("launch", LAUNCH), ("in-app", INAPP)):
            b0, b1 = strict[(m, "k0")][0], strict[(m, "k1")][0]
            st0 = np.mean([0.0 if s in b0 else F(M[m]["k0"], s) for s in ks]) * 100
            st1 = np.mean([0.0 if s in b1 else F(M[m]["k1"], s) for s in ks]) * 100
            log(f"  - {name}: malformed k=0 {sum(s in b0 for s in ks)}, k=1 {sum(s in b1 for s in ks)} (of {len(ks)}); "
                f"relaxed {A(M[m]['k0'], ks):.1f}→{A(M[m]['k1'], ks):.1f} ({A(M[m]['k1'], ks)-A(M[m]['k0'], ks):+.1f}), strict {st0:.1f}→{st1:.1f} ({st1-st0:+.1f})")
log("")

# ---------------- C5
log("## C5. Directions of the 458 pre-icon swipes\n")
gt = collections.Counter(act(M["4B"]["k1"][s]["ground_truth"]) for s in PRE)
log("- ground truth: " + ", ".join(f"{a} {c}" for a, c in gt.most_common()))
for m, v in M.items():
    log(f"- {m} k=1 accuracy by direction: " + ", ".join(f"{a} {A(v['k1'], [s for s in PRE if act(v['k1'][s]['ground_truth'])==a]):.1f} (n={c})" for a, c in gt.most_common()))
open(os.path.join(here, "review_checks.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
