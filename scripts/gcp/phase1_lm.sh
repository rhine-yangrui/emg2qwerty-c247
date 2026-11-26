#!/usr/bin/env bash
# Phase 1 LM tuning, unattended. Run ON THE VM from the repo root (e.g. in a tmux window):
#   bash scripts/gcp/phase1_lm.sh [MODEL_KEY...]   # default: tds cnn_lstm_s4 cnn_tf_s4
# Per model (the 3 models in parallel), as soon as the runs of launch_phase1.sh finish:
#   1. tunes lm_weight x insertion_bonus on the whole val session for the seed-1501 checkpoint,
#      extending insertion_bonus while the best point is on the grid edge (TDS is slowest: 4x the frames),
#   2. decodes seeds 1502/1503 at the parameters chosen for that model (skipped if already done).
# Safe to re-run: finished grid points and matching seed decodes are reused.
# Results: logs/phase1/<run>/lm_tuning/results{,_fixed}.json; logs: logs/phase1/lm_<run>.log
set -euo pipefail

declare -A MODEL=(
  [tds]="tds_conv_ctc"
  [cnn_lstm_s4]="cnn_lstm_ctc module.conv_stride=4"
  [cnn_tf_s4]="cnn_transformer_ctc"
  [cnn_tds_s4]="cnn_tds_ctc"
  [cnn_lstm_s4_uni]="cnn_lstm_ctc module.conv_stride=4 module.bidirectional=false"
  [lstm]="lstm_ctc"
  [cnn_lstm_s4_uni_h448]="cnn_lstm_ctc module.conv_stride=4 module.bidirectional=false module.hidden_size=448"
)
declare -A OTHER_SEEDS=([cnn_lstm_s4_uni]="" [cnn_lstm_s4_uni_h448]="")  # seeds decoded at the seed-1501 parameters; default 1502 1503

best_ckpt() { ls "logs/phase1/$1/checkpoints/"epoch=*.ckpt | head -1; }

wait_done() { until [[ -f "logs/phase1/$1.done" ]]; do sleep 120; done; }

best_params() { python -c "import json,sys; r=json.load(open(sys.argv[1]))['best_val']; print(r['lm_weight'], r['insertion_bonus'])" "$1"; }

tune_model() { # $1 = model key
  local m=$1 run w b s bonuses="1 2 3" max
  run="${m}_100ep_s1501"; wait_done "$run"
  # Grid on seed 1501; extend insertion_bonus while the best point sits on its upper edge.
  # Forwards run on CPU: GPU memory is taken by training runs (an LM forward OOM'd there).
  while true; do
    # shellcheck disable=SC2086
    python scripts/tune_lm.py "$(best_ckpt "$run")" ${MODEL[$m]} --device cpu \
      --lm-weights 1 2 3 --insertion-bonuses $bonuses >> "logs/phase1/lm_$run.log" 2>&1
    read -r w b < <(best_params "logs/phase1/$run/lm_tuning/results.json")
    max=${bonuses##* }
    awk -v a="$b" -v m="$max" 'BEGIN { exit !(a == m && m < 6) }' || break
    bonuses="$bonuses $((max + 1))"
  done
  echo "$(date +%T) $m: grid done, best lm_weight=$w insertion_bonus=$b"
  for s in ${OTHER_SEEDS[$m]-1502 1503}; do
    run="${m}_100ep_s$s"; wait_done "$run"
    if [[ -f "logs/phase1/$run/lm_tuning/results_fixed.json" ]] && \
       [[ "$(best_params "logs/phase1/$run/lm_tuning/results_fixed.json")" == "$w $b" ]]; then continue; fi
    # shellcheck disable=SC2086
    python scripts/tune_lm.py "$(best_ckpt "$run")" ${MODEL[$m]} --device cpu --fixed "$w" "$b" \
      >> "logs/phase1/lm_$run.log" 2>&1
  done
  echo "$(date +%T) $m: all seeds decoded"
}

pids=()
models=("$@"); (( ${#models[@]} )) || models=(tds cnn_lstm_s4 cnn_tf_s4)
for m in "${models[@]}"; do tune_model "$m" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
echo "$(date +%T) phase-1 LM decoding done"
grep -h "test at best" logs/phase1/lm_*_s15??.log
