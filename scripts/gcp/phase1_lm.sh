#!/usr/bin/env bash
# Phase 1 LM tuning, unattended. Run ON THE VM from the repo root (e.g. in a tmux window):
#   bash scripts/gcp/phase1_lm.sh
# Waits for the 9 main-table runs of launch_phase1.sh, then
#   1. tunes lm_weight x insertion_bonus on the whole val session for each model's seed-1501 checkpoint
#      (3 models in parallel; TDS is slowest: 4x the frames of the stride-4 models),
#   2. decodes seeds 1502/1503 at the parameters chosen for that model.
# Results: logs/phase1/<run>/lm_tuning/results{,_fixed}.json; logs: logs/phase1/lm_<run>.log
set -euo pipefail

declare -A MODEL=(
  [tds]="tds_conv_ctc"
  [cnn_lstm_s4]="cnn_lstm_ctc module.conv_stride=4"
  [cnn_tf_s4]="cnn_transformer_ctc"
)
SEEDS=(1501 1502 1503)

best_ckpt() { ls "logs/phase1/$1/checkpoints/"epoch=*.ckpt | head -1; }

for m in "${!MODEL[@]}"; do
  for s in "${SEEDS[@]}"; do
    until [[ -f "logs/phase1/${m}_100ep_s$s.done" ]]; do sleep 120; done
  done
done
echo "$(date +%T) all main-table runs finished"

pids=()
for m in "${!MODEL[@]}"; do
  run="${m}_100ep_s1501"
  # shellcheck disable=SC2086
  python scripts/tune_lm.py "$(best_ckpt "$run")" ${MODEL[$m]} > "logs/phase1/lm_$run.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "$(date +%T) grids done"

pids=()
for m in "${!MODEL[@]}"; do
  read -r w b < <(python -c "import json,sys; r=json.load(open(sys.argv[1]))['best_val']; print(r['lm_weight'], r['insertion_bonus'])" \
    "logs/phase1/${m}_100ep_s1501/lm_tuning/results.json")
  for s in 1502 1503; do
    run="${m}_100ep_s$s"
    # shellcheck disable=SC2086
    python scripts/tune_lm.py "$(best_ckpt "$run")" ${MODEL[$m]} --fixed "$w" "$b" > "logs/phase1/lm_$run.log" 2>&1 &
    pids+=($!)
  done
done
for p in "${pids[@]}"; do wait "$p"; done
echo "$(date +%T) phase-1 LM decoding done"
grep -h "test at best" logs/phase1/lm_*.log
