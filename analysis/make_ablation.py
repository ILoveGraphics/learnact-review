#!/usr/bin/env python3
"""Causal ablation inputs for critique #1 (launch navigation vs task knowledge).

Takes the k=1 records of data/task_split_test.jsonl and edits only the demo text inside
the prompt. Screenshots, query history and the rest of the prompt are untouched.

Variants
  nolaunch : drop the demo's launch phase (every step up to and including the app-icon
             click) and renumber the remaining demo steps from Step-1.
  flip     : keep the demo, but in its pre-icon steps swap SWIPE[UP] <-> SWIPE[LEFT]
             (action and the "swipe up/left" words in the description). Counterfactual:
             if the model copies the demo's path, accuracy on these steps should fall
             below 0-shot; if it reads the screen, it should stay near 0-shot or above.

Step subsets (by the query's own launch phase, same rule as sanity_checks.py)
  launch : query steps up to and including its icon click (709 steps)
  inapp  : the remaining steps (2,760 steps)

Usage: python3 make_ablation.py   -> writes data/ablation/k1_{variant}_{subset}.jsonl
"""
import collections
import json
import os
import re

here = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(here, "data", "task_split_test.jsonl")
OUT = os.path.join(here, "data", "ablation")
os.makedirs(OUT, exist_ok=True)

open_pat = re.compile(r"(to open|open(s|ing)? the app|launch)", re.I)  # same as sanity_checks.py
step_line = re.compile(r"^Step-(\d+): Action: (.*?) Action Description: (.*)$")
HEAD, TAIL = "Steps taken in this example:\n", "### Background"
FLIP = {"UP": "LEFT", "LEFT": "UP"}


def split_demo(q):
    a = q.index(HEAD) + len(HEAD)
    b = q.index(TAIL)
    assert q.count(HEAD) == 1, "expected exactly one demo (k=1)"
    return q[:a], q[a:b], q[b:]


def demo_cut(block):
    for line in block.split("\n"):
        m = step_line.match(line)
        if m and open_pat.search(m.group(3)):
            return int(m.group(1))
    return 0


def nolaunch(block, cut):
    out = []
    for line in block.split("\n"):
        m = re.match(r"^Step-(\d+):", line)
        if m:
            n = int(m.group(1))
            if n <= cut:
                continue
            line = f"Step-{n - cut}:" + line[m.end():]
        out.append(line)
    return "\n".join(out)


def flip(block, cut):
    out, path = [], []
    for line in block.split("\n"):
        m = step_line.match(line)
        if m and int(m.group(1)) < cut:
            act, desc = m.group(2), m.group(3)
            d = re.fullmatch(r"SWIPE\[(\w+)\]", act.strip())
            if d and d.group(1).upper() in FLIP:
                new = FLIP[d.group(1).upper()]
                act = f"SWIPE[{new}]"
                desc = re.sub(r"(?i)swipe (up|left)",
                              lambda x: "swipe " + FLIP[x.group(1).upper()].lower(), desc)
            path.append(re.sub(r"\s+", "", act).upper())
            line = f"Step-{m.group(1)}: Action: {act} Action Description: {desc}"
        out.append(line)
    return "\n".join(out), path


recs = []
with open(SRC, encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        if r["metadata"]["k_shot"] == 1:
            recs.append(r)

# query launch cut from its own step descriptions
by_ep = collections.defaultdict(list)
for r in recs:
    by_ep[r["episode_id"]].append((r["step_id"], r["action_description"]))
qcut = {e: next((s for s, d in sorted(st) if open_pat.search(d)), 0) for e, st in by_ep.items()}

files = {}
stats = collections.Counter()
for r in recs:
    pre, block, post = split_demo(r["query"])
    cut = demo_cut(block)
    assert cut > 0, r["episode_id"]
    subset = "launch" if r["step_id"] <= qcut[r["episode_id"]] else "inapp"
    for variant in ("nolaunch", "flip"):
        if variant == "flip" and subset == "inapp":
            continue  # the flip only matters for launch steps
        if variant == "nolaunch":
            nb, info = nolaunch(block, cut), {"demo_launch_steps_removed": cut}
        else:
            nb, path = flip(block, cut)
            info = {"demo_prelaunch_path_flipped": path}
        assert nb != block or variant == "flip"
        new = dict(r)
        new["query"] = pre + nb + post
        new["metadata"] = dict(r["metadata"], ablation=variant, step_subset=subset, **info)
        key = f"k1_{variant}_{subset}"
        files.setdefault(key, []).append(new)
        stats[key] += 1
        stats[f"{key}_changed"] += nb != block

for key, rows in files.items():
    with open(os.path.join(OUT, key + ".jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
for k in sorted(stats):
    print(k, stats[k])

# show one edited example
ex = files["k1_nolaunch_launch"][0]
print("\n--- nolaunch example demo block ---\n" + split_demo(ex["query"])[1][:600])
ex = files["k1_flip_launch"][0]
print("--- flip example demo block ---\n" + split_demo(ex["query"])[1][:500])
