#!/usr/bin/env python3
"""Sanity checks for similarity_bins.py (critique #1).

0. Alignment: every k-shot step pairs with a 0-shot step with the same ground truth,
   and app-averaged Full accuracy reproduces the evaluator's numbers (68.8/77.3/78.2/78.2).
1. Sample size per similarity bin.
2. Launch vs in-app gain inside each similarity bin.
3. Why 0-shot fails launch steps, and whether the demo's launch sequence matches the query's.
Usage: python3 sanity_checks.py [--tag qwen3vl4b-q8]   -> writes sanity_checks.md
"""
import argparse
import collections
import json
import os
import re

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="qwen3vl4b-q8")
args = ap.parse_args()
D = os.path.join(here, "data")
rng = np.random.default_rng(0)
out = []


def log(s=""):
    print(s)
    out.append(s)


def load(k):
    d = {}
    with open(os.path.join(D, "results", f"{args.tag}_k{k}.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            d[(r["episode_id"], r["step_id"])] = r
    return d


R = {k: load(k) for k in range(4)}
ts = json.load(open(os.path.join(D, "task_split.json"), encoding="utf-8"))
lli = json.load(open(os.path.join(D, "low_level_instructions.json"), encoding="utf-8"))
test = {(e["query"]["episode_id"], e["k_shot"]): e for e in ts if e["split"] == "test"}
BINS = [(0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
lab = lambda lo, hi: f"{lo:.1f}-{min(hi, 1.0):.1f}"
open_pat = re.compile(r"(to open|open(s|ing)? the app|launch)", re.I)


def launch_cut(steps):
    """steps: list of (step_id, action_description). Last step id of the launch phase."""
    return next((s for s, d in sorted(steps) if open_pat.search(d)), 0)


cut = {}
by_ep = collections.defaultdict(list)
for (e, s), r in R[1].items():
    by_ep[e].append((s, r["action_description"]))
for e, st in by_ep.items():
    cut[e] = launch_cut(st)


def ci(eps, d):
    eps = np.array(eps)
    d = np.asarray(d, float)
    u = np.unique(eps)
    idx = {e: np.where(eps == e)[0] for e in u}
    bs = [d[np.concatenate([idx[e] for e in rng.choice(u, len(u))])].mean() for _ in range(2000)]
    return np.percentile(bs, [2.5, 97.5]) * 100


# ------------------------------------------------------------------ 0
log(f"# Sanity checks ({args.tag})\n")
log("## 0. Alignment and totals\n")
for k in range(4):
    keys = set(R[k])
    miss = len(keys ^ set(R[0]))
    gt_bad = sum(1 for key in keys & set(R[0]) if R[k][key]["ground_truth"] != R[0][key]["ground_truth"])
    per_app = collections.defaultdict(list)
    for r in R[k].values():
        per_app[r["metadata"]["app"]].append(r["action_fully_correct"])
    app_avg = np.mean([np.mean(v) for v in per_app.values()]) * 100
    step_avg = np.mean([r["action_fully_correct"] for r in R[k].values()]) * 100
    log(f"- k={k}: {len(keys)} steps, unmatched vs 0-shot {miss}, ground-truth mismatches {gt_bad}, "
        f"Full app-avg {app_avg:.1f}, step-avg {step_avg:.1f}")
log("")

# ------------------------------------------------------------------ 1 + 2
log("## 1-2. Sample size and launch / in-app gain inside each similarity bin\n")
log("Gain = k-shot minus 0-shot Full accuracy on the same steps; 95% CI is an episode bootstrap.\n")
for k in (1, 2, 3):
    log(f"### k = {k}\n")
    log("| bin | queries | steps (launch / in-app) | launch 0→k | launch gain | in-app 0→k | in-app gain [95% CI] |")
    log("|---|---|---|---|---|---|---|")
    for lo, hi in BINS:
        rows = [(e, s <= cut[e], R[0][(e, s)]["action_fully_correct"], r["action_fully_correct"])
                for (e, s), r in R[k].items() if lo <= test[(e, k)]["avg_similarity"] < hi]
        if not rows:
            continue
        L = [x for x in rows if x[1]]
        I = [x for x in rows if not x[1]]
        acc = lambda xs, j: np.mean([x[j] for x in xs]) * 100
        lo_i, hi_i = ci([x[0] for x in I], [x[3] - x[2] for x in I])
        log(f"| {lab(lo, hi)} | {len({x[0] for x in rows})} | {len(L)} / {len(I)} | "
            f"{acc(L, 2):.1f}→{acc(L, 3):.1f} | {acc(L, 3) - acc(L, 2):+.1f} | "
            f"{acc(I, 2):.1f}→{acc(I, 3):.1f} | {acc(I, 3) - acc(I, 2):+.1f} [{lo_i:+.1f}, {hi_i:+.1f}] |")
    # in-app only rank correlation at episode level
    eps = collections.defaultdict(list)
    for (e, s), r in R[k].items():
        if s > cut[e]:
            eps[e].append(r["action_fully_correct"] - R[0][(e, s)]["action_fully_correct"])
    sims = np.array([test[(e, k)]["avg_similarity"] for e in eps])
    gains = np.array([np.mean(v) for v in eps.values()])
    rank = lambda x: np.argsort(np.argsort(x))
    log(f"\nIn-app only, episode-level Spearman rho(similarity, gain) = "
        f"{np.corrcoef(rank(sims), rank(gains))[0, 1]:.3f} (n = {len(eps)}).\n")

# ------------------------------------------------------------------ 3
log("## 3. Why 0-shot fails launch steps\n")
act = lambda a: re.sub(r"\s+", "", a).upper()
kind = lambda a: act(a).split("[")[0]
err = collections.Counter()
pos = collections.Counter()
n_launch = collections.Counter()
for (e, s), r in R[0].items():
    if s > cut[e]:
        continue
    gt, pr = act(r["ground_truth"]), act(r["prediction"])
    g = "icon CLICK" if s == cut[e] else f"{kind(gt)} before icon"
    n_launch[g] += 1
    if not r["action_fully_correct"]:
        err[(g, gt, pr if kind(pr) == "SWIPE" else kind(pr))] += 1
        pos[g] += 1
log("0-shot accuracy by launch sub-step:\n")
for g in n_launch:
    k1 = np.mean([R[1][(e, s)]["action_fully_correct"] for (e, s) in R[1]
                  if s <= cut[e] and (("icon CLICK" if s == cut[e] else f"{kind(R[1][(e, s)]['ground_truth'])} before icon") == g)])
    log(f"- {g}: n={n_launch[g]}, 0-shot wrong {pos[g]} ({pos[g] / n_launch[g] * 100:.0f}%), 1-shot accuracy {k1 * 100:.1f}%")
log("\nMost common 0-shot launch errors (ground truth → prediction):\n")
for (g, gt, pr), c in err.most_common(10):
    log(f"- {c}× [{g}] {gt} → {pr}")

# where is the target app at the start? compare query vs demo launch sequences
log("\nLaunch path of query vs its 1-shot demo (actions before the icon click, as recorded in the dataset):\n")
seq = {}
for eid, v in lli.items():
    st = [(x["step_id"], x["action_description"]) for x in v["steps"]]
    c = launch_cut(st)
    seq[eid] = tuple(act(x["action"]) for x in v["steps"] if x["step_id"] < c)
same, total = 0, 0
paths = collections.Counter()
for (q, k), e in test.items():
    if k != 1:
        continue
    d = e["support"][0]["episode"]["episode_id"]
    total += 1
    same += seq.get(q) == seq.get(d)
    paths[seq.get(q)] += 1
log(f"- identical pre-icon swipe sequence in query and demo: {same}/{total} ({same / total * 100:.0f}%)")
log("- most common pre-icon sequences among test queries: " +
    "; ".join(f"{' '.join(p) or '(none)'} ×{c}" for p, c in paths.most_common(5)))

with open(os.path.join(here, "sanity_checks.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print("\nWrote", os.path.join(here, "sanity_checks.md"))
