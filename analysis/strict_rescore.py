#!/usr/bin/env python3
"""Re-score our outputs with the OFFICIAL (HEAD, commit 5ad6c32) clean_response/parse_action.
Our pipeline = official clean_response -> coord_adapter.adapt_prediction (accepts 'CLICK[x, y]' and decimals) -> official parse/score.
Official pipeline = official clean_response -> official parse/score. The only difference is whether the cleaned
prediction parses under the official regex; if it does not, official parse_action returns (raw_string,), whose type
never equals the ground-truth type, so is_action_match returns (False, False).
Writes strict_rescore.md. Usage: python3 strict_rescore.py
"""
import collections, json, os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "orig_code", "HEAD", "utils"))
import offline_infer_utils as O  # official HEAD version
D = os.path.join(here, "data"); out = []
def log(s=""): print(s); out.append(s)
KNOWN = {"CLICK", "SWIPE", "TYPE", "PRESS_BACK", "PRESS_HOME", "PRESS_ENTER", "TASK_COMPLETE", "TASK_IMPOSSIBLE"}
def load(*names):
    d = {}
    for n in names:
        p = os.path.join(D, "results", n + ".jsonl")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line); d[(r["episode_id"], r["step_id"])] = r
    return d
g = json.load(open(os.path.join(D, "ablation", "step_groups.json")))
LAUNCH = [tuple(k) for k in g["launch"]]; INAPP = [tuple(k) for k in g["inapp"]]; ALL = sorted(LAUNCH + INAPP)
runs = {("4B", 0): load("qwen3vl4b-q8_k0"), ("4B", 1): load("qwen3vl4b-q8_k1"), ("4B", 2): load("qwen3vl4b-q8_k2"), ("4B", 3): load("qwen3vl4b-q8_k3"),
        ("8B", 0): load("qwen3vl8b-q8_k0_launch", "qwen3vl8b-q8_k0_inapp"), ("8B", 1): load("qwen3vl8b-q8_k1_launch", "qwen3vl8b-q8_k1_inapp")}
log("# Official-parser re-scoring of our outputs\n")
log("Official code: `analysis/orig_code/HEAD/utils/offline_infer_utils.py` (commit 5ad6c32). "
    "`clean_response` extracts the first action matching `CLICK\\[\\d+,\\d+\\]|SWIPE\\[\\w+\\]|...`; `parse_action` matches "
    "`CLICK\\[(\\d+),(\\d+)\\]`. A click written with a space or a decimal matches neither, so `parse_action` returns the raw string as the "
    "action type and `is_action_match` returns (False, False): the step counts as wrong in both Full and Type accuracy. "
    "Multi-line responses are reduced to their first action by both pipelines, so they are unaffected.\n")
S = {}
log("| model | k | steps | unparseable by official code | of which correct under our parser | Type ours → official | Full ours → official |")
log("|---|---|---|---|---|---|---|")
ex = collections.Counter()
for (m, k), d in runs.items():
    assert len(d) == len(ALL), (m, k, len(d))
    bad = set()
    for s in ALL:
        p = O.parse_action(O.clean_response(d[s]["raw_response"]))
        if p is None or (len(p) == 1 and p[0] not in KNOWN):
            bad.add(s); ex[(O.clean_response(d[s]["raw_response"])[:5])] += 1
    fo = {s: (0.0 if s in bad else float(d[s]["action_fully_correct"])) for s in ALL}
    to = {s: (0.0 if s in bad else float(d[s]["action_type_correct"])) for s in ALL}
    S[(m, k)] = fo
    F = np.mean([d[s]["action_fully_correct"] for s in ALL]) * 100; T = np.mean([d[s]["action_type_correct"] for s in ALL]) * 100
    log(f"| {m} | {k} | {len(ALL)} | {len(bad)} | {sum(d[s]['action_fully_correct'] for s in bad)} | {T:.1f} → {np.mean(list(to.values()))*100:.1f} | {F:.1f} → {np.mean(list(fo.values()))*100:.1f} |")
log("\nUnparseable predictions by first characters: " + ", ".join(f"`{a}` {c}" for a, c in ex.most_common(5)) + "\n")
def boot(keys, f, n=5000):
    eps = np.array([q[0] for q in keys]); vals = np.array([f(q) for q in keys], float)
    u = np.unique(eps); idx = {e: np.where(eps == e)[0] for e in u}; r = np.random.default_rng(0)
    bs = [vals[np.concatenate([idx[e] for e in r.choice(u, len(u))])].mean() for _ in range(n)]
    return vals.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100
fd = lambda x: f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"
log("## Gain over k=0 (points, 95% episode-bootstrap CI)\n")
log("| model | k | steps | our parser | official parser |"); log("|---|---|---|---|---|")
for m, k in (("4B", 1), ("4B", 2), ("4B", 3), ("8B", 1)):
    d, z = runs[(m, k)], runs[(m, 0)]
    for name, ks in (("all", ALL), ("launch", LAUNCH), ("in-app", INAPP)):
        ours = boot(ks, lambda s: float(d[s]["action_fully_correct"]) - float(z[s]["action_fully_correct"]))
        off = boot(ks, lambda s: S[(m, k)][s] - S[(m, 0)][s])
        log(f"| {m} | {k} | {name} | {fd(ours)} | {fd(off)} |")
open(os.path.join(here, "strict_rescore.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
