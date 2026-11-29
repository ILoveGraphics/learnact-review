#!/usr/bin/env bash
# Second-model replication (default: Qwen3-VL-8B q8 via Ollama) of the launch / in-app split
# and the causal ablation. Same inputs as the 4B runs; results go to analysis/data/results/${TAG}_*.jsonl.
#
# In WSL, first:  conda activate learnact; set -a; source <repo>/configs/learnact-8b.env; set +a
# Stage A (~7 h):  bash <repo>/analysis/run_model2.sh A
#   709 launch steps x {0-shot, 1-shot, demo launch removed, demo launch flipped}
# Stage B (~13 h): bash <repo>/analysis/run_model2.sh B
#   2,760 in-app steps x {0-shot, 1-shot}
# Extra arguments go to offline_infer.py (e.g. --limit 20). Re-running resumes and retries failed steps.
set -euo pipefail
STAGE="${1:?usage: run_model2.sh A|B [offline_infer args]}"; shift || true
TAG="${TAG:-qwen3vl8b-q8}"
WIN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # this analysis/ folder
REPO="${WORKDIR:?set WORKDIR to your patched clone of the official LearnAct repo}"
P=data/processed_model2

[ -n "${MODEL:-}" ] || { echo "MODEL is not set: source the env file first"; exit 1; }
[ "${LEARNACT_COORD_MODE:-}" = "norm1000" ] || { echo "LEARNACT_COORD_MODE must be norm1000 (as in the 4B runs)"; exit 1; }
case "$MODEL" in *4b*) [ "$TAG" = "qwen3vl8b-q8" ] && { echo "MODEL is $MODEL but TAG is $TAG; set TAG or load the 8B env"; exit 1; };; esac
echo "MODEL=$MODEL  TAG=$TAG  WORKERS=${WORKERS:-2}  stage $STAGE"

cd "$REPO"
mkdir -p "$P" data/results
[ -s "$P/k0_inapp.jsonl" ] || python "$WIN/subset_by_keys.py" data/processed_k0/task_split_test.jsonl "$WIN/data/ablation/step_groups.json" "$P/k0"
for f in k1_launch k1_inapp k1_nolaunch_launch k1_flip_launch; do
  [ -s "$P/$f.jsonl" ] || cp "$WIN/data/ablation/$f.jsonl" "$P/"
done

run() {  # run <input name> [--k_shot 1]
  local cond="$1"; shift
  local out="data/results/${TAG}_${cond}.jsonl"
  echo; echo "=== $cond ($(date '+%H:%M')) ==="
  python offline_infer.py --input_file "$P/$cond.jsonl" --output_file "$out" \
    --model "$MODEL" --workers "${WORKERS:-2}" "$@" $EXTRA
  cp "$out" "$WIN/data/results/"
}
EXTRA="$*"
case "$STAGE" in
  A) run k0_launch; run k1_launch --k_shot 1; run k1_nolaunch_launch --k_shot 1; run k1_flip_launch --k_shot 1 ;;
  B) run k0_inapp; run k1_inapp --k_shot 1 ;;
  *) echo "stage must be A or B"; exit 1 ;;
esac
echo; echo "Stage $STAGE done ($(date '+%H:%M')). Results are in $WIN/data/results/."
