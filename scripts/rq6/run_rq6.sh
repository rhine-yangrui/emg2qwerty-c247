#!/usr/bin/env bash
# RQ6 (data efficiency) runs on one GPU VM (1x L4, 16 vCPU). Run ON THE VM from the repo root:
#   bash scripts/rq6/run_rq6.sh smoke            # 2 train + 2 val batches + full-session test on the smallest subset
#   bash scripts/rq6/run_rq6.sh run [NAME...]    # start the runs at once, one tmux window each (default: all subsets)
#   bash scripts/rq6/run_rq6.sh lm [NAME...]     # beam+LM at the anchor's (2, 2) on whole val/test sessions (+ the anchor)
#   bash scripts/rq6/run_rq6.sh summary          # greedy + LM val/test CER of every run
#   bash scripts/rq6/run_rq6.sh all [GRACE_MIN]  # unattended: run all, wait, lm, summary, stop the VM (default grace 20 min)
# Subsets and their step-matched budgets: scripts/rq6/subsets.tsv (from scripts/rq6/make_subsets.py).
# Outputs: logs/rq6/<name>_s1501/ (Hydra dir, checkpoints, lm_tuning/), logs/rq6/<name>_s1501.{out,done}, logs/rq6/summary.txt
set -uo pipefail

SEED=1501
# The anchor (tag `anchor`): CNN+biLSTM stride 4 + grad clipping, as in its results.csv row; only the data differ.
ANCHOR="num_workers=1 +trainer.track_grad_norm=2 model=cnn_lstm_ctc module.conv_stride=4 +trainer.gradient_clip_val=1.0"
ANCHOR_DIR=logs/phase1/cnn_lstm_s4_clip1_40ep_s1501  # the 16-session point of the curve
TSV=scripts/rq6/subsets.tsv

names() { tail -n +2 "$TSV" | cut -f1; }
overrides_for() { # subset name -> all train overrides
  local row; row=$(awk -F'\t' -v n="$1" '$1 == n' "$TSV")
  [[ -n $row ]] || { echo "unknown subset: $1 (see $TSV)" >&2; return 1; }
  IFS=$'\t' read -r _ _ _ _ _ _ val_every max_epochs warmup _ <<< "$row"
  echo "user=rq6_$1 $ANCHOR trainer.max_epochs=$max_epochs lr_scheduler.scheduler.warmup_epochs=$warmup +trainer.check_val_every_n_epoch=$val_every seed=$SEED"
}

start_runs() {
  mkdir -p logs/rq6
  tmux has-session -t rq6 2>/dev/null || tmux new-session -d -s rq6 -n monitor "watch -n 30 nvidia-smi"
  for name in "$@"; do
    local run="${name}_s$SEED"
    if [[ -e "logs/rq6/$run" ]]; then echo "$run: logs/rq6/$run exists, skipped"; continue; fi
    local cmd="source ~/venv/bin/activate && python -m emg2qwerty.train $(overrides_for "$name") hydra.run.dir=logs/rq6/$run"
    echo "$run: $cmd"
    tmux new-window -d -t rq6 -n "$run" "$cmd > logs/rq6/$run.out 2>&1; echo \$? > logs/rq6/$run.done; bash"
    sleep 60  # let each run allocate GPU memory before the next one starts
  done
}

lm_one() { # run dir -> beam+LM at (2, 2), whole sessions
  local ckpt; ckpt=$(ls "$PWD/$1"/checkpoints/epoch=*.ckpt 2>/dev/null | head -1)
  [[ -n $ckpt ]] || { echo "$1: no checkpoint" >&2; return 1; }
  python scripts/tune_lm.py "$ckpt" cnn_lstm_ctc module.conv_stride=4 --fixed 2 2 --workers 1 > "$1.lm.out" 2>&1
}

mode="${1:-}"; shift || true
case "$mode" in
  smoke)
    ov=$(overrides_for n1) || exit 1
    ov=$(sed -E 's/check_val_every_n_epoch=[0-9]+/check_val_every_n_epoch=1/' <<< "$ov")  # 1 epoch must validate
    # shellcheck disable=SC2086
    python -m emg2qwerty.train $ov trainer.max_epochs=1 +trainer.limit_train_batches=2 +trainer.limit_val_batches=2 \
      hydra.run.dir=logs/rq6_smoke/n1 > logs/rq6_smoke.out 2>&1 \
      && echo "OK $(grep -aoE "'test/CER': [0-9.]+" logs/rq6_smoke.out | tail -1)" \
      || { echo "FAILED"; tail -20 logs/rq6_smoke.out; exit 1; }
    ;;
  run)
    (( $# )) || set -- $(names)
    for n in "$@"; do overrides_for "$n" > /dev/null || exit 1; done
    start_runs "$@"
    ;;
  lm)
    (( $# )) || set -- $(names)
    dirs=("$ANCHOR_DIR"); for n in "$@"; do dirs+=("logs/rq6/${n}_s$SEED"); done
    for d in "${dirs[@]}"; do  # one CPU process each; each holds its GPU memory until it exits: > 3 OOM the 24 GB L4
      [[ -f $d/lm_tuning/results_fixed.json ]] && { echo "$d: LM done, skipped"; continue; }
      while (( $(jobs -rp | wc -l) >= 3 )); do sleep 10; done
      lm_one "$d" & sleep 60
    done
    wait
    ;;
  summary)
    printf "%-12s %4s %9s %9s %9s %9s %9s\n" run exit val test test_DER val_LM test_LM
    for d in "$ANCHOR_DIR" logs/rq6/*_s$SEED; do
      [[ -d $d ]] || continue
      out="$d.out"
      get() { grep -aoE "'$1': [0-9.]+" "$out" 2>/dev/null | tail -1 | grep -oE "[0-9.]+$" || echo "-"; }
      lm=$(python3 -c "import json,sys; r=json.load(open('$d/lm_tuning/results_fixed.json')); print(r['best_val']['CER'], r['test']['CER'])" 2>/dev/null || echo "- -")
      printf "%-12s %4s %9s %9s %9s %9s %9s\n" "$(basename "$d")" "$(cat "$d.done" 2>/dev/null || echo "-")" \
        "$(get val/CER)" "$(get test/CER)" "$(get test/DER)" $lm
    done
    ;;
  all)
    grace=${1:-20}
    deadline=$(( $(date +%s) + 8 * 3600 ))
    bash "$0" run
    for n in $(names); do
      until [[ -f "logs/rq6/${n}_s$SEED.done" ]] || (( $(date +%s) > deadline )); do sleep 120; done
    done
    echo "$(date +%T) training done" >> logs/rq6/finish.log
    bash "$0" lm
    bash "$0" summary > logs/rq6/summary.txt 2>&1
    echo "$(date +%T) LM + summary done; stopping the VM in $grace min" >> logs/rq6/finish.log
    sleep $(( grace * 60 ))
    sudo shutdown -h now
    ;;
  *)
    sed -n 2,9p "$0"; exit 1 ;;
esac
