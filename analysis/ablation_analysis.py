#!/usr/bin/env python3
"""Analyse the launch / in-app split and the causal ablation (see make_ablation.py).

Works with whatever runs exist. For a tag, results are read from data/results/:
  0-shot : {tag}_k0.jsonl, or the parts {tag}_k0_launch.jsonl + {tag}_k0_inapp.jsonl
  1-shot : {tag}_k1.jsonl, or the parts {tag}_k1_launch.jsonl + {tag}_k1_inapp.jsonl
  ablation: {tag}_k1_nolaunch_launch.jsonl, {tag}_k1_flip_launch.jsonl, {tag}_k1_nolaunch_inapp.jsonl
Step groups come from the ablation inputs in data/ablation/, so partial runs are fine.
Usage: python3 ablation_analysis.py [--tag qwen3vl4b-q8]
  -> ablation_results.md for the 4B tag, ablation_results_{tag}.md otherwise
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
out = []


def log(s=""):
    print(s)
    out.append(s)


def load(*paths):
    d = {}
    for p in paths:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    d[(r["episode_id"], r["step_id"])] = r
    return d or None


res = lambda name: os.path.join(D, "results", f"{args.tag}_{name}.jsonl")
R = {"0-shot": load(res("k0")) or load(res("k0_launch"), res("k0_inapp")),
     "1-shot": load(res("k1")) or load(res("k1_launch"), res("k1_inapp")),
     "1-shot, demo launch removed": load(res("k1_nolaunch_launch")),
     "1-shot, demo launch flipped": load(res("k1_flip_launch")),
     "1-shot, demo launch removed (in-app run)": load(res("k1_nolaunch_inapp"))}
inp = {v: load(os.path.join(D, "ablation", f"k1_{v}.jsonl"))
       for v in ("nolaunch_launch", "flip_launch", "nolaunch_inapp")}

act = lambda a: re.sub(r"\s+", "", a or "").upper().strip('"')

# step groups from the generated inputs (model-independent)
qcut = collections.defaultdict(int)
for e, s in inp["nolaunch_launch"]:
    qcut[e] = max(qcut[e], s)
group = {}
for (e, s) in inp["nolaunch_launch"]:
    group[(e, s)] = "icon click" if s == qcut[e] else "pre-icon swipe"
for k in inp["nolaunch_inapp"]:
    group[k] = "in-app"
gt = {k: act(r["response"]) for d in inp.values() for k, r in d.items()}
flip_path = {e: r["metadata"]["demo_prelaunch_path_flipped"] for (e, s), r in inp["flip_launch"].items()}
UNFLIP = {"SWIPE[UP]": "SWIPE[LEFT]", "SWIPE[LEFT]": "SWIPE[UP]"}
demo_path = {e: [UNFLIP.get(a, a) for a in p] for e, p in flip_path.items()}


def boot(eps, vals):
    eps, vals = np.array(eps), np.asarray(vals, float)
    u = np.unique(eps)
    idx = {e: np.where(eps == e)[0] for e in u}
    r = np.random.default_rng(0)  # same seed per call: a CI depends only on its own steps
    bs = [vals[np.concatenate([idx[e] for e in r.choice(u, len(u))])].mean() for _ in range(5000)]
    return np.percentile(bs, [2.5, 97.5]) * 100


def have(name, keys):
    d = R[name]
    return [k for k in keys if d and k in d]


def acc(name, keys):
    return np.mean([R[name][k]["action_fully_correct"] for k in keys]) * 100


def row(name, keys, ref=None):
    h = have(name, keys)
    if not h:
        return f"| {name} | 0/{len(keys)} | pending | — |"
    vals = [R[name][k]["action_fully_correct"] for k in h]
    lo, hi = boot([k[0] for k in h], vals)
    s = f"| {name} | {len(h)}/{len(keys)} | {np.mean(vals) * 100:.1f} [{lo:.1f}, {hi:.1f}] |"
    hr = [k for k in h if ref and R[ref] and k in R[ref]]
    if hr:
        diff = [R[name][k]["action_fully_correct"] - R[ref][k]["action_fully_correct"] for k in hr]
        dl, dh = boot([k[0] for k in hr], diff)
        s += f" {np.mean(diff) * 100:+.1f} [{dl:+.1f}, {dh:+.1f}] |"
    else:
        s += " — |"
    return s


def follow(name, path_of, keys):
    """share of predictions equal to the demo's pre-icon action at the same position"""
    hits, n = 0, 0
    for (e, s) in have(name, keys):
        p = path_of.get(e, [])
        if s - 1 < len(p):
            n += 1
            hits += act(R[name][(e, s)]["prediction"]) == p[s - 1]
    return f"{hits / n * 100:.1f}% (n={n})" if n else "pending"


log(f"# Causal ablation: is the 1-shot gain launch navigation? ({args.tag})\n")
log("Same steps, same screenshots, same query history; only the demo text differs. "
    "Accuracy = Full (type + argument). 95% CIs are episode-level bootstraps; "
    "Δ columns are paired differences on identical steps.\n")

# ---------------------------------------------------------------- overview (Table 2 of the report)
allk = sorted(group)
lk = [k for k in allk if group[k] != "in-app"]
ik = [k for k in allk if group[k] == "in-app"]
log("## Overview: launch vs in-app (report Table 2 layout)\n")
log("| steps | n | 0-shot | 1-shot | gain | steps run (0/1-shot) |")
log("|---|---|---|---|---|---|")
for name, ks in (("Launch", lk), ("In-app", ik), ("All", allk)):
    both = [k for k in ks if R["0-shot"] and R["1-shot"] and k in R["0-shot"] and k in R["1-shot"]]
    if both:
        a0, a1 = acc("0-shot", both), acc("1-shot", both)
        log(f"| {name} | {len(ks)} | {a0:.1f} | {a1:.1f} | {a1 - a0:+.1f} | {len(both)}/{len(ks)} |")
    else:
        log(f"| {name} | {len(ks)} | — | — | — | 0/{len(ks)} |")
if R["0-shot"] and R["1-shot"] and all(k in R["0-shot"] and k in R["1-shot"] for k in allk):
    apps = collections.defaultdict(list)
    for k in allk:
        apps[R["1-shot"][k]["metadata"]["app"]].append(k)
    aa = lambda n: np.mean([acc(n, v) for v in apps.values()])
    g_all = acc("1-shot", allk) - acc("0-shot", allk)
    g_l = (acc("1-shot", lk) - acc("0-shot", lk)) * len(lk) / len(allk)
    log(f"\nFull test set: step-avg {acc('0-shot', allk):.1f} → {acc('1-shot', allk):.1f}, "
        f"app-avg {aa('0-shot'):.1f} → {aa('1-shot'):.1f}. Launch steps carry {g_l / g_all * 100:.0f}% of the step-avg gain.")
    d = [R["1-shot"][k]["action_fully_correct"] - R["0-shot"][k]["action_fully_correct"] for k in ik]
    lo, hi = boot([k[0] for k in ik], d)
    log(f"In-app gain {np.mean(d) * 100:+.1f} [{lo:+.1f}, {hi:+.1f}].")
log("")

for g, conds in [("pre-icon swipe", ["1-shot, demo launch removed", "1-shot, demo launch flipped"]),
                 ("icon click", ["1-shot, demo launch removed", "1-shot, demo launch flipped"]),
                 ("in-app", ["1-shot, demo launch removed (in-app run)"])]:
    keys = sorted(k for k, v in group.items() if v == g)
    log(f"## {g} steps (n = {len(keys)})\n")
    log("| condition | steps run | Full % [95% CI] | Δ vs 0-shot [95% CI] |")
    log("|---|---|---|---|")
    log(row("0-shot", keys))
    log(row("1-shot", keys, "0-shot"))
    for c in conds:
        log(row(c, keys, "0-shot"))
    if g == "pre-icon swipe":
        p = lambda k: demo_path[k[0]][k[1] - 1] if k[1] - 1 < len(demo_path[k[0]]) else None
        rule = [gt[k] == p(k) for k in keys]
        log(f"\nNo-model rule \"copy the demo's pre-icon path\": {np.mean(rule) * 100:.1f}% (n={len(rule)}; "
            f"{sum(p(k) is None for k in keys)} steps where the demo path is shorter count as wrong).\n")
        log("Share of predictions that copy the demo's action at the same position:\n")
        log(f"- 1-shot, original demo path: {follow('1-shot', demo_path, keys)}")
        log(f"- 1-shot, flipped demo → copies the flipped path: "
            f"{follow('1-shot, demo launch flipped', flip_path, keys)}")
        log(f"- 0-shot, coincides with the flipped path (chance reference): {follow('0-shot', flip_path, keys)}")
        log("\nWhat the wrong predictions are (pre-icon swipe steps):\n")
        for name in ("0-shot", "1-shot", "1-shot, demo launch removed", "1-shot, demo launch flipped"):
            h = have(name, keys)
            if not h:
                continue
            c = collections.Counter(act(R[name][k]["prediction"]) for k in h if not R[name][k]["action_fully_correct"])
            log(f"- {name} ({sum(c.values())} wrong of {len(h)}): " + ", ".join(f"{a} ×{v}" for a, v in c.most_common(5)))
        names = ("0-shot", "1-shot", "1-shot, demo launch removed", "1-shot, demo launch flipped")
        if all(len(have(n, keys)) == len(keys) for n in names):
            Z, O, N, F = names
            ph = [k for k in keys if act(R[N][k]["prediction"]) == "PRESS_HOME"]
            rest = [k for k in keys if k not in ph]
            log(f"\nDemo launch removed: {len(ph)} PRESS_HOME predictions, {sum(k[1] == 1 for k in ph)} of them at step 1 "
                f"(the trimmed demo now opens with an in-app \"On Home Screen\" click). On the other {len(rest)} steps: "
                f"removed {acc(N, rest):.1f} vs 0-shot {acc(Z, rest):.1f}.\n")
            log("Flip, by ground-truth direction:\n")
            log("| ground truth | steps | 0-shot | 1-shot | flipped demo | copies flipped direction |")
            log("|---|---|---|---|---|---|")
            for d in ("SWIPE[UP]", "SWIPE[LEFT]"):
                ks = [k for k in keys if gt[k] == d and k[1] - 1 < len(flip_path[k[0]])]
                cp = np.mean([act(R[F][k]["prediction"]) == flip_path[k[0]][k[1] - 1] for k in ks]) * 100
                log(f"| {d} | {len(ks)} | {acc(Z, ks):.1f} | {acc(O, ks):.1f} | {acc(F, ks):.1f} | {cp:.1f}% |")
            w = len(keys) / len(group)
            log(f"\nContribution of these {len(keys)} steps to whole-test step-avg gain over 0-shot "
                f"(weight {w:.3f}): 1-shot {(acc(O, keys) - acc(Z, keys)) * w:+.2f} pts, "
                f"demo launch removed {(acc(N, keys) - acc(Z, keys)) * w:+.2f} pts.")
    log("")

fn = "ablation_results.md" if args.tag == "qwen3vl4b-q8" else f"ablation_results_{args.tag}.md"
with open(os.path.join(here, fn), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(out) + "\n")
print("Wrote", fn)
