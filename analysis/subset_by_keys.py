#!/usr/bin/env python3
"""Split a test jsonl into launch / in-app step subsets using data/ablation/step_groups.json.
Usage: python subset_by_keys.py <input.jsonl> <step_groups.json> <out_prefix>
Writes <out_prefix>_launch.jsonl and <out_prefix>_inapp.jsonl (Python 3.8+, stdlib only)."""
import json
import sys

src, groups, prefix = sys.argv[1:4]
g = json.load(open(groups, encoding="utf-8"))
which = {}
for name in ("launch", "inapp"):
    for e, s in g[name]:
        which[(e, s)] = name
outs = {name: open(prefix + "_" + name + ".jsonl", "w", encoding="utf-8", newline="\n") for name in ("launch", "inapp")}
n = {"launch": 0, "inapp": 0, "skipped": 0}
with open(src, encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        name = which.get((r["episode_id"], r["step_id"]))
        if name is None:
            n["skipped"] += 1
            continue
        outs[name].write(line if line.endswith("\n") else line + "\n")
        n[name] += 1
print(n)
assert n["launch"] == len(g["launch"]) and n["inapp"] == len(g["inapp"]), "step counts do not match step_groups.json"
