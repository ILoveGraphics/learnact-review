#!/usr/bin/env bash
# Run one causal-ablation condition with the same model/settings as the main results.
# In WSL, first:  conda activate learnact; set -a; source <repo>/configs/learnact-4b.env; set +a
# Then:           bash <repo>/analysis/run_ablation.sh nolaunch_launch
# Conditions:     nolaunch_launch (709 steps, ~1 h)  flip_launch (709, ~1 h)  nolaunch_inapp (2760, ~3.6 h)
# Re-running the same command resumes and retries failed steps.
set -euo pipefail
COND="${1:?usage: run_ablation.sh nolaunch_launch|flip_launch|nolaunch_inapp [--limit N]}"; shift || true
TAG="${TAG:-qwen3vl4b-q8}"
EXPECT_MODEL="qwen3-vl:4b-instruct-q8_0"
WIN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # this analysis/ folder
REPO="${WORKDIR:?set WORKDIR to your patched clone of the official LearnAct repo}"

[ "${MODEL:-}" = "$EXPECT_MODEL" ] || { echo "MODEL is '${MODEL:-unset}', main results used $EXPECT_MODEL. Fix learnact.env (or set TAG for another model)."; [ "$TAG" = "qwen3vl4b-q8" ] && exit 1; }
[ "${LEARNACT_COORD_MODE:-}" = "norm1000" ] || { echo "LEARNACT_COORD_MODE must be norm1000 (as in the main runs)"; exit 1; }

mkdir -p "$REPO/data/processed_ablation" "$REPO/data/results"
cp "$WIN/data/ablation/k1_${COND}.jsonl" "$REPO/data/processed_ablation/"
cd "$REPO"
OUT="data/results/${TAG}_k1_${COND}.jsonl"
python offline_infer.py --input_file "data/processed_ablation/k1_${COND}.jsonl" \
  --output_file "$OUT" --model "$MODEL" --k_shot 1 --workers "${WORKERS:-3}" "$@"
cp "$OUT" "$WIN/data/results/"
echo "Copied $OUT to $WIN/data/results/. Done: $(wc -l < "$OUT") steps."
