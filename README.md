# Reproduction and analysis code for "A Critical Review of LearnAct"

This repository contains everything behind the reproduction numbers in our review of
LearnAct (Liu et al., Findings of ACL 2026): the fixes to the official offline evaluation
code, the scripts that build the causal-ablation inputs, the per-step outputs of both
models, and the analysis scripts that turn those outputs into every number and table
in the report's Section 5 and Appendices A–F.

The model outputs are included, so **all analyses can be rerun on a CPU in a few minutes
without running any model**. Rerunning the models themselves is described further below.

## Layout

```
analysis/
  appendix_numbers.py      -> appendix_numbers.md   single source for Appendix B–E tables and numbers
  ablation_analysis.py     -> ablation_results*.md  causal ablation (Table 2 lower rows, Appendix D)
  sanity_checks.py         -> sanity_checks.md      alignment with the paper's setup, launch-step statistics
  similarity_bins.py       -> similarity_bins.md    gain vs. query–demonstration similarity
  review_checks.py         -> review_checks.md      quadrant launch/in-app split, ablation on a common subset,
                                                    identical-instruction pairs, swipe directions (Appendices D, E)
  fixed_query_check.py     -> fixed_query_check.md  k=3 quadrant queries followed across k = 1, 2, 3 (Appendix E)
  strict_rescore.py        -> strict_rescore.md     re-scoring with the released parser (Appendix A)
  make_ablation.py         builds the edited-demonstration prompts (launch removed / up-left swapped)
  subset_by_keys.py        splits a prompt file into launch and in-app steps
  run_ablation.sh          runs one ablation condition with the patched official code (4B)
  run_model2.sh            runs the second model (8B): launch/in-app x {0-shot, 1-shot} + ablations
  data/results/            per-step model outputs (see "Result files")
  data/ablation/           ablation inputs (prompt text removed, see below) and step_groups.json
patches/                   changes to the official LearnAct offline code (report Table 3)
configs/                   example environment files for the two models
```

## Rerunning the analyses (no model needed)

1. Python 3 with `numpy`.
2. Download the LearnGUI data from the official project (<https://github.com/lgy0404/LearnAct>,
   <https://lgy0404.github.io/LearnAct/>) and copy `task_split.json` and
   `low_level_instructions.json` into `analysis/data/`. We do not redistribute the dataset.
3. From `analysis/`:
   ```bash
   python3 appendix_numbers.py
   python3 ablation_analysis.py                      # 4B
   python3 ablation_analysis.py --tag qwen3vl8b-q8   # 8B
   python3 sanity_checks.py
   python3 similarity_bins.py
   python3 review_checks.py
   python3 fixed_query_check.py
   python3 strict_rescore.py   # needs the official parser, see step 4
   ```
   Each script overwrites its `.md` file; the committed `.md` files are the outputs used in
   the report, and a rerun reproduces them byte for byte. Bootstrap intervals use fixed seeds.
4. `strict_rescore.py` scores the outputs with the official, unpatched parser. Copy
   `utils/offline_infer_utils.py` from the official repository at commit `5ad6c32` to
   `analysis/orig_code/HEAD/utils/offline_infer_utils.py` (not redistributed here).

## Result files

`analysis/data/results/{tag}_{condition}.jsonl`, one line per test step (3,469 steps per full run):

| tag | conditions |
|---|---|
| `qwen3vl4b-q8` (Qwen3-VL-4B-Instruct, Q8_0) | `k0`, `k1`, `k2`, `k3` (all steps); `k1_nolaunch_launch`, `k1_flip_launch` (709 launch steps) |
| `qwen3vl8b-q8` (Qwen3-VL-8B-Instruct, Q8_0) | `k0_launch`, `k1_launch`, `k1_nolaunch_launch`, `k1_flip_launch` (709 steps); `k0_inapp`, `k1_inapp` (2,760 steps) |

Each record has `episode_id`, `step_id`, `response` (ground-truth action), `action_description`,
`images` (screenshot file name in the LearnGUI release), `metadata` (app, k, support ids and
similarities, ...), `prediction`, `raw_response`, `coord_mode`, `action_type_correct` and
`action_fully_correct`. The full prompt text (`query`) is removed to keep the repository small
and to avoid redistributing dataset content; it is not needed by any analysis script.

## Rerunning the models

1. Clone the official repository (<https://github.com/lgy0404/LearnAct>), apply the changes in
   `patches/`, and build the k-shot prompts with its scripts (this produces
   `data/processed/task_split_test.jsonl`). The zero-shot prompts are the same prompts without the
   demonstration block (`data/processed_k0/task_split_test.jsonl`, see `patches/`).
2. Serve the model with Ollama (`qwen3-vl:4b-instruct-q8_0` or `qwen3-vl:8b-instruct-q8_0`),
   temperature 0, context 16,384 tokens; coordinates use the 0–1000 grid
   (`LEARNACT_COORD_MODE=norm1000`). See `configs/`.
3. Copy `task_split_test.jsonl` to `analysis/data/` and run `python3 make_ablation.py`. This
   regenerates the full ablation prompts in `analysis/data/ablation/` (replacing the
   text-free copies shipped here).
4. Set `WORKDIR` to the patched clone, load an env file from `configs/`, and run
   `analysis/run_ablation.sh <condition>` (4B) or `analysis/run_model2.sh A|B` (8B). Runs resume
   after interruption and retry failed steps. On one 16 GB consumer GPU a step takes about 5 s
   (4B) or 9 s (8B).
