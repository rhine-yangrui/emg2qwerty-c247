#!/usr/bin/env bash
# RQ4 (sampling rate) runs on one GPU VM (1x L4). Run ON THE VM from the repo root:
#   bash scripts/rq4/run_rq4.sh smoke              # 2 train + 2 val batches + full-session test per rate (~2-3 min each)
#   bash scripts/rq4/run_rq4.sh run NAME...        # start the named runs at once, one tmux window each (session "rq4")
#   bash scripts/rq4/run_rq4.sh summary            # val/test CER, IER, DER, SER of every finished run
#   bash scripts/rq4/run_rq4.sh lm NAME...         # beam + LM at the anchor's fixed (2, 2), for the curve's endpoints
# Run names are fs<Hz>_s<seed>, Hz in {2000, 1000, 500, 250}. fs2000 is the anchor itself (rerun on this VM).
# A _nofm suffix (fs2000_s1501_nofm) turns SpecAugment frequency masking off: control for the README's known issue.
#   batch 1: bash scripts/rq4/run_rq4.sh run fs2000_s1501 fs1000_s1501 fs500_s1501 fs250_s1501
# STOP_WHEN_DONE=1 in front of `run` powers the VM off 20 min after the last of those runs finishes
# (hard stop after MAX_HOURS, default 6). Billing stops with the VM; disk and logs are kept.
# Outputs: logs/rq4/<name>/ (Hydra dir, checkpoints), logs/rq4/<name>.out, logs/rq4/<name>.done (exit code)
set -euo pipefail

# The anchor (git tag `anchor`): CNN+biLSTM stride 4 + grad-norm clipping 1.0, 40 epochs.
# Same overrides as its row in results.csv (cnn_lstm_k4s4_bi2x256_clip1_40ep); max_epochs is added per mode.
ANCHOR="user=single_user num_workers=1 +trainer.track_grad_norm=2 model=cnn_lstm_ctc module.conv_stride=4 +trainer.gradient_clip_val=1.0"

fs_overrides() { # sampling rate -> transforms config + model input size, in_features = (n_fft // 2 + 1) * 16
  case "$1" in
    2000) echo "" ;;  # default log_spectrogram transforms, in_features 528
    1000) echo "transforms=log_spectrogram_fs1000 module.in_features=272" ;;
    500)  echo "transforms=log_spectrogram_fs500 module.in_features=144" ;;
    250)  echo "transforms=log_spectrogram_fs250 module.in_features=80" ;;
    *) echo "unknown sampling rate: $1" >&2; return 1 ;;
  esac
}

overrides_for() { # fs1000_s1501[_nofm] -> all overrides except max_epochs / run dir
  local extra
  [[ $1 =~ ^fs([0-9]+)_s([0-9]+)(_nofm)?$ ]] || { echo "bad run name: $1 (expected fs<Hz>_s<seed>[_nofm])" >&2; return 1; }
  extra=$(fs_overrides "${BASH_REMATCH[1]}") || return 1
  echo "$ANCHOR $extra seed=${BASH_REMATCH[2]}${BASH_REMATCH[3]:+ specaug.n_freq_masks=0}"
}

mode="${1:-}"
case "$mode" in
  smoke)
    mkdir -p logs/rq4_smoke
    for fs in 2000 1000 500 250; do
      ov=$(overrides_for "fs${fs}_s1501")
      echo "==> smoke fs$fs"
      # shellcheck disable=SC2086
      if python -m emg2qwerty.train $ov trainer.max_epochs=1 \
          +trainer.limit_train_batches=2 +trainer.limit_val_batches=2 \
          hydra.run.dir="logs/rq4_smoke/fs$fs" > "logs/rq4_smoke/fs$fs.out" 2>&1; then
        echo "    OK  $(grep -aoE "'test/CER': [0-9.]+" "logs/rq4_smoke/fs$fs.out" | tail -1)"
      else
        echo "    FAILED - see logs/rq4_smoke/fs$fs.out"; tail -20 "logs/rq4_smoke/fs$fs.out"; exit 1
      fi
    done
    ;;
  run)
    shift; (( $# )) || { echo "usage: $0 run NAME..."; exit 1; }
    for name in "$@"; do overrides_for "$name" > /dev/null; done  # validate all names first
    mkdir -p logs/rq4
    tmux has-session -t rq4 2>/dev/null || tmux new-session -d -s rq4 -n monitor "watch -n 30 nvidia-smi"
    for name in "$@"; do
      if [[ -e "logs/rq4/$name" ]]; then echo "$name: logs/rq4/$name exists, skipped (move it away to rerun)"; continue; fi
      # tmux windows do not reliably inherit the caller's venv: activate explicitly
      cmd="source ~/venv/bin/activate && python -m emg2qwerty.train $(overrides_for "$name") trainer.max_epochs=40 hydra.run.dir=logs/rq4/$name"
      echo "$name: $cmd"
      tmux new-window -t rq4 -n "$name" "$cmd > logs/rq4/$name.out 2>&1; echo \$? > logs/rq4/$name.done; bash"
      sleep 30  # let each run allocate GPU memory before the next one starts
    done
    if [[ "${STOP_WHEN_DONE:-0}" == 1 ]]; then
      tmux new-window -t rq4 -n stopper "bash scripts/rq4/run_rq4.sh stop-when-done $*"
      echo "VM will power off 20 min after: $*"
    fi
    echo "Attach: tmux attach -t rq4 | progress: ls logs/rq4/*.done | results: bash scripts/rq4/run_rq4.sh summary"
    ;;
  stop-when-done)
    shift
    deadline=$(( $(date +%s) + ${MAX_HOURS:-6} * 3600 ))
    for name in "$@"; do
      until [[ -f "logs/rq4/$name.done" ]] || (( $(date +%s) > deadline )); do sleep 120; done
    done
    bash scripts/rq4/run_rq4.sh summary > logs/rq4/summary.txt 2>&1 || true
    echo "$(date +%T) finished: $*; stopping the VM in 20 min" >> logs/rq4/stop.log
    sleep 1200
    sudo shutdown -h now
    ;;
  lm)
    # beam + 6-gram LM at the anchor's LM parameters (2, 2), whole-session val/test decoding (see README)
    shift; (( $# )) || { echo "usage: $0 lm NAME..."; exit 1; }
    for name in "$@"; do
      [[ $name =~ ^fs([0-9]+)_s[0-9]+$ ]] || { echo "bad run name: $name" >&2; exit 1; }
      ckpt=$(ls "$PWD/logs/rq4/$name"/checkpoints/epoch=*.ckpt | head -1)
      echo "==> $name: $ckpt"
      # shellcheck disable=SC2046
      python scripts/tune_lm.py "$ckpt" cnn_lstm_ctc module.conv_stride=4 $(fs_overrides "${BASH_REMATCH[1]}") --fixed 2 2 \
        2>&1 | tee "logs/rq4/$name.lm.out" | tail -5
    done
    ;;
  summary)
    printf "%-14s %4s %8s %8s %8s %8s %8s\n" run exit val_CER test_CER test_IER test_DER test_SER
    for out in logs/rq4/*.out; do
      [[ -e "$out" ]] || continue
      name=$(basename "$out" .out)
      get() { grep -aoE "'$1': [0-9.]+" "$out" | tail -1 | grep -oE "[0-9.]+$" || echo "-"; }
      printf "%-14s %4s %8s %8s %8s %8s %8s\n" "$name" "$(cat "logs/rq4/$name.done" 2>/dev/null || echo run)" \
        "$(get val/CER)" "$(get test/CER)" "$(get test/IER)" "$(get test/DER)" "$(get test/SER)"
    done
    ;;
  *)
    echo "usage: $0 smoke | run NAME... | lm NAME... | summary"; exit 1 ;;
esac
