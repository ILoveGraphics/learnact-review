#!/usr/bin/env python3
"""Critique #1 evidence: does the k-shot gain depend on how close the demo is to the query?

Inputs (copied by probe_schema.py into ./data):
  data/task_split.json, data/low_level_instructions.json,
  data/results/<tag>_k0.jsonl ... <tag>_k3.jsonl
Usage:
  python3 similarity_bins.py [--tag qwen3vl4b-q8]
Writes similarity_bins.md next to this script. Needs only numpy.
"""
import argparse
import collections
import difflib
import json
import os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="qwen3vl4b-q8")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
D = os.path.join(here, "data")
rng = np.random.default_rng(0)
out = []


def log(s=""):
    print(s)
    out.append(s)


def load_results(k):
    res = {}
    with open(os.path.join(D, "results", f"{args.tag}_k{k}.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            res[(r["episode_id"], r["step_id"])] = (bool(r["action_fully_correct"]), r["metadata"]["app"])
    return res


ts = json.load(open(os.path.join(D, "task_split.json"), encoding="utf-8"))
lli = json.load(open(os.path.join(D, "low_level_instructions.json"), encoding="utf-8"))
test = {(e["query"]["episode_id"], e["k_shot"]): e for e in ts if e["split"] == "test"}
goal = {eid: v["instruction"] for eid, v in lli.items()}

# ------------------------------------------------------------------ 1. dataset facts
log(f"# Similarity-binned analysis ({args.tag})\n")
log("## 1. What the released split contains\n")
queries = {e["query"]["episode_id"] for e in ts}
supports = {s["episode"]["episode_id"] for e in ts for s in e["support"]}
log(f"- low_level_instructions.json: {len(lli)} episodes, {len({v['app'] for v in lli.values()})} apps")
log(f"- episodes used as queries: {len(queries)}; episodes that appear only as supports, never as queries: "
    f"{len(supports - queries)}")
for sp in ("train", "test"):
    ent = [e for e in ts if e["split"] == sp]
    log(f"- {sp}: {len({e['query']['episode_id'] for e in ent})} queries, {len({e['app'] for e in ent})} apps, "
        f"min avg_similarity = {min(e['avg_similarity'] for e in ent):.3f}")
sup_split = collections.Counter(s["episode"]["split"] for e in ts if e["split"] == "test" for s in e["support"])
log(f"- split of the supports used by test queries: {dict(sup_split)}")
selfsup = sum(1 for e in ts for s in e["support"] if s["episode"]["episode_id"] == e["query"]["episode_id"])
log(f"- query used as its own support: {selfsup}")
pairs1 = {(e["query"]["episode_id"], e["support"][0]["episode"]["episode_id"]) for (q, k), e in test.items() if k == 1}
mutual = sum(1 for a, b in pairs1 if (b, a) in pairs1) // 2
log(f"- test 1-shot: mutual pairs (A is B's demo and B is A's demo): {mutual} pairs, "
    f"covering {2 * mutual} of {len(pairs1)} test queries")
log("")

# ------------------------------------------------------------------ 2. how close are the demos?
log("## 2. How close is the 1-shot demo to the test query?\n")
s1 = np.array([test[(q, 1)]["avg_similarity"] for (q, k) in test if k == 1])
qs = [q for (q, k) in test if k == 1]
lex = np.array([difflib.SequenceMatcher(None, goal[q], goal[test[(q, 1)]["support"][0]["episode"]["episode_id"]]).ratio()
                for q in qs])
log(f"- MiniLM instruction similarity (n={len(s1)} test queries): median {np.median(s1):.3f}, "
    f"IQR {np.percentile(s1, 25):.3f}-{np.percentile(s1, 75):.3f}")
for t in (0.8, 0.85, 0.9, 0.95):
    log(f"  - share with similarity >= {t}: {np.mean(s1 >= t) * 100:.1f}%")
log(f"- character-level overlap of the two instructions (difflib ratio): median {np.median(lex):.3f}; "
    f">= 0.8 for {np.mean(lex >= 0.8) * 100:.1f}% of queries")
log("\nClosest five pairs:\n")
for i in np.argsort(-s1)[:5]:
    q = qs[i]
    sid = test[(q, 1)]["support"][0]["episode"]["episode_id"]
    log(f"- sim {s1[i]:.3f} | Q: {goal[q]}\n  D: {goal[sid]}")
log("\nFive pairs nearest the median:\n")
for i in np.argsort(np.abs(s1 - np.median(s1)))[:5]:
    q = qs[i]
    sid = test[(q, 1)]["support"][0]["episode"]["episode_id"]
    log(f"- sim {s1[i]:.3f} | Q: {goal[q]}\n  D: {goal[sid]}")
log("")

# ------------------------------------------------------------------ 3. gain by similarity bin
r0 = load_results(0)
BINS = [(0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]


def boot_ci(eps, acc0, acck):
    """Episode-clustered bootstrap CI of (k-shot acc - 0-shot acc), step-averaged."""
    eps = np.array(eps)
    uniq = np.unique(eps)
    idx = {e: np.where(eps == e)[0] for e in uniq}
    d = acck.astype(float) - acc0.astype(float)
    stats = []
    for _ in range(args.boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[e] for e in pick])
        stats.append(d[ii].mean())
    return np.percentile(stats, [2.5, 97.5]) * 100


log("## 3. k-shot gain by demo similarity\n")
log("Bins use the split's own `avg_similarity` for that k (mean MiniLM similarity of the k demos). "
    "Accuracy is step-level Full match; CI is a 95% bootstrap over episodes.\n")
summary = {}
for k in (1, 2, 3):
    rk = load_results(k)
    rows = []
    for (eid, sid), (ck, app) in rk.items():
        if (eid, sid) not in r0:
            continue
        rows.append((eid, app, test[(eid, k)]["avg_similarity"], r0[(eid, sid)][0], ck))
    log(f"### k = {k}\n")
    log("| similarity bin | queries | steps | Booking share | 0-shot | k-shot | gain | 95% CI |")
    log("|---|---|---|---|---|---|---|---|")
    for lo, hi in BINS:
        sel = [r for r in rows if lo <= r[2] < hi]
        if not sel:
            continue
        eps = [r[0] for r in sel]
        a0 = np.array([r[3] for r in sel])
        ak = np.array([r[4] for r in sel])
        lo_ci, hi_ci = boot_ci(eps, a0, ak)
        book = np.mean([r[1] == "booking" for r in sel]) * 100
        lab = f"{lo:.1f}-{min(hi, 1.0):.1f}"
        log(f"| {lab} | {len(set(eps))} | {len(sel)} | {book:.0f}% | {a0.mean() * 100:.1f} | {ak.mean() * 100:.1f} | "
            f"{(ak.mean() - a0.mean()) * 100:+.1f} | {lo_ci:+.1f} to {hi_ci:+.1f} |")
        summary[(k, lab)] = (ak.mean() - a0.mean()) * 100

    # within-app check: split each app's queries into low/high similarity halves
    per_app = collections.defaultdict(list)
    for r in rows:
        per_app[r[1]].append(r)
    lows, highs = [], []
    for app, rs in per_app.items():
        eps_sim = {r[0]: r[2] for r in rs}
        med = np.median(list(eps_sim.values()))
        lows += [r for r in rs if eps_sim[r[0]] < med]
        highs += [r for r in rs if eps_sim[r[0]] >= med]
    g = lambda rs: (np.mean([r[4] for r in rs]) - np.mean([r[3] for r in rs])) * 100
    log(f"\nWithin-app median split (removes app mix as a confound): "
        f"lower-similarity half gain {g(lows):+.1f} (steps {len(lows)}), "
        f"upper half gain {g(highs):+.1f} (steps {len(highs)}).")

    # episode-level rank correlation between similarity and gain
    by_ep = collections.defaultdict(list)
    for r in rows:
        by_ep[r[0]].append(r)
    sims = np.array([v[0][2] for v in by_ep.values()])
    gains = np.array([np.mean([x[4] for x in v]) - np.mean([x[3] for x in v]) for v in by_ep.values()])
    rank = lambda x: np.argsort(np.argsort(x))
    rho = np.corrcoef(rank(sims), rank(gains))[0, 1]
    log(f"Episode-level Spearman rho(similarity, gain) = {rho:.3f} (n = {len(sims)} episodes).\n")

# ------------------------------------------------------------------ 4. where does the gain come from?
import re  # noqa: E402

log("## 4. Where does the gain come from: launching the app vs. in-app steps\n")
log("Launch steps = every step up to and including the first step whose `action_description` says it opens "
    "the app (home screen / app drawer navigation plus the icon click). Everything after is in-app.\n")
open_pat = re.compile(r"(to open|open(s|ing)? the app|launch)", re.I)
r1_full = {}
with open(os.path.join(D, "results", f"{args.tag}_k1.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        r1_full[(r["episode_id"], r["step_id"])] = r
steps_by_ep = collections.defaultdict(dict)
for (e, s), r in r1_full.items():
    steps_by_ep[e][s] = r["action_description"]
cut = {}
for e, steps in steps_by_ep.items():
    cut[e] = next((s for s in sorted(steps) if open_pat.search(steps[s])), 0)
log(f"Episodes without an explicit open step: {sum(1 for v in cut.values() if v == 0)} of {len(cut)}; "
    f"median launch steps per episode: {np.median(list(cut.values())):.0f}.\n")
log("| k | part | steps | 0-shot | k-shot | gain | 95% CI | share of total gain |")
log("|---|---|---|---|---|---|---|---|")
for k in (1, 2, 3):
    rk = load_results(k)
    rows = [(e, s <= cut[e], r0[(e, s)][0], ck) for (e, s), (ck, _) in rk.items()]
    total = sum(x[3] - x[2] for x in rows)
    for lab in (True, False):
        sel = [x for x in rows if x[1] == lab]
        a0 = np.array([x[2] for x in sel])
        ak = np.array([x[3] for x in sel])
        lo_ci, hi_ci = boot_ci([x[0] for x in sel], a0, ak)
        share = (ak.sum() - a0.sum()) / total * 100
        log(f"| {k} | {'launch' if lab else 'in-app'} | {len(sel)} | {a0.mean() * 100:.1f} | {ak.mean() * 100:.1f} | "
            f"{(ak.mean() - a0.mean()) * 100:+.1f} | {lo_ci:+.1f} to {hi_ci:+.1f} | {share:.0f}% |")
fixed = collections.Counter()
for (e, s), r in r1_full.items():
    if s <= cut[e] and r["action_fully_correct"] and not r0[(e, s)][0]:
        fixed["type right, SWIPE direction fixed" if r["ground_truth"].startswith("SWIPE") else "other"] += 1
log(f"\nLaunch steps that 1-shot fixes: {dict(fixed)}")
log("")

with open(os.path.join(here, "similarity_bins.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print("\nWrote", os.path.join(here, "similarity_bins.md"))
