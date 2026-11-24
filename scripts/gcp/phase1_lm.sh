#!/usr/bin/env bash
# Phase 1 LM tuning, unattended. Run ON THE VM from the repo root (e.g. in a tmux window):
#   bash scripts/gcp/phase1_lm.sh
# Per model (the 3 models in parallel), as soon as the runs of launch_phase1.sh finish:
#   1. tunes lm_weight x insertion_bonus on the whole val session for the seed-1501 checkpoint
#      (TDS is slowest: 4x the frames of the stride-4 models),
#   2. decodes seeds 1502/1503 at the parameters chosen for that model.
# Results: logs/phase1/<run>/lm_tuning/results{,_fixed}.json; logs: logs/phase1/lm_<run>.log
set -euo pipefail

declare -A MODEL=(
  [tds]="tds_conv_ctc"
  [cnn_lstm_s4]="cnn_lstm_ctc module.conv_stride=4"
  [cnn_tf_s4]="cnn_transformer_ctc"
)

best_ckpt() { ls "logs/phase1/$1/checkpoints/"epoch=*.ckpt | head -1; }

wait_done() { until [[ -f "logs/phase1/$1.done" ]]; do sleep 120; done; }

tune_model() { # $1 = model key; grid on seed 1501 as soon as it is done, then the other seeds
  local m=$1 w b s run
  run="${m}_100ep_s1501"; wait_done "$run"
  # shellcheck disable=SC2086
  python scripts/tune_lm.py "$(best_ckpt "$run")" ${MODEL[$m]} > "logs/phase1/lm_$run.log" 2>&1
  read -r w b < <(python -c "import json,sys; r=json.load(open(sys.argv[1]))['best_val']; print(r['lm_weight'], r['insertion_bonus'])" \
    "logs/phase1/$run/lm_tuning/results.json")
  echo "$(date +%T) $m: grid done, best lm_weight=$w insertion_bonus=$b"
  for s in 1502 1503; do
    run="${m}_100ep_s$s"; wait_done "$run"
    # shellcheck disable=SC2086
    python scripts/tune_lm.py "$(best_ckpt "$run")" ${MODEL[$m]} --fixed "$w" "$b" > "logs/phase1/lm_$run.log" 2>&1
  done
  echo "$(date +%T) $m: all seeds decoded"
}

pids=()
for m in "${!MODEL[@]}"; do tune_model "$m" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
echo "$(date +%T) phase-1 LM decoding done"
grep -h "test at best" logs/phase1/lm_*.log
