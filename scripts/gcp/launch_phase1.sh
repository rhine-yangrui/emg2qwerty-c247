#!/usr/bin/env bash
# Phase 1 (pre-branch) runs, all launched at once on one GPU VM (g2-standard-16, 1x L4).
# Run ON THE VM from the repo root:
#   bash scripts/gcp/launch_phase1.sh smoke   # 2-batch train + val + full-session test per config (~2 min each)
#   bash scripts/gcp/launch_phase1.sh run     # the 12 real runs, one tmux window each (session "phase1")
#   bash scripts/gcp/launch_phase1.sh after WAIT1,WAIT2 NAME...   # (re)launch NAMEs once the WAIT runs have
#        finished (frees GPU memory: one L4 fits ~9 of these runs at once, not 12)
# Outputs: logs/phase1/<name>/ (Hydra dir, checkpoints, TensorBoard), logs/phase1/<name>.out, <name>.done
# The VM is NOT shut down afterwards (LM tuning runs on it next).
set -euo pipefail

COMMON="user=single_user num_workers=1 +trainer.track_grad_norm=2"
TDS="model=tds_conv_ctc"
CNN_LSTM="model=cnn_lstm_ctc module.conv_stride=4"
CNN_TF="model=cnn_transformer_ctc"
TF="model=transformer_ctc"
RNN_CLIP="model=rnn_ctc +trainer.gradient_clip_val=1.0"
CNN_RNN_CLIP="model=cnn_lstm_ctc module.cell_type=rnn module.conv_stride=4 +trainer.gradient_clip_val=1.0"

# name|overrides
RUNS=(
  "tds_100ep_s1501|$TDS trainer.max_epochs=100 seed=1501"
  "tds_100ep_s1502|$TDS trainer.max_epochs=100 seed=1502"
  "tds_100ep_s1503|$TDS trainer.max_epochs=100 seed=1503"
  "cnn_lstm_s4_100ep_s1501|$CNN_LSTM trainer.max_epochs=100 seed=1501"
  "cnn_lstm_s4_100ep_s1502|$CNN_LSTM trainer.max_epochs=100 seed=1502"
  "cnn_lstm_s4_100ep_s1503|$CNN_LSTM trainer.max_epochs=100 seed=1503"
  "cnn_tf_s4_100ep_s1501|$CNN_TF trainer.max_epochs=100 seed=1501"
  "cnn_tf_s4_100ep_s1502|$CNN_TF trainer.max_epochs=100 seed=1502"
  "cnn_tf_s4_100ep_s1503|$CNN_TF trainer.max_epochs=100 seed=1503"
  "tf_100ep_s1501|$TF trainer.max_epochs=100 seed=1501"
  "rnn_clip1_40ep_s1501|$RNN_CLIP trainer.max_epochs=40 seed=1501"
  "cnn_rnn_s4_clip1_40ep_s1501|$CNN_RNN_CLIP trainer.max_epochs=40 seed=1501"
  # phase 1b (40 epochs, seed 1501): clipping x downsampling 2x2, clipping on the anchor,
  # causal anchor, and where frame-rate reduction breaks (stride 8/16; CTC still feasible at 16).
  # kernel = stride for 8/16 so every spectrogram frame is still seen (kernel 4 would drop input).
  "rnn_40ep_s1501|model=rnn_ctc trainer.max_epochs=40 seed=1501"
  "cnn_rnn_s4_40ep_s1501|model=cnn_lstm_ctc module.cell_type=rnn module.conv_stride=4 trainer.max_epochs=40 seed=1501"
  "cnn_lstm_s4_clip1_40ep_s1501|$CNN_LSTM +trainer.gradient_clip_val=1.0 trainer.max_epochs=40 seed=1501"
  "cnn_lstm_s4_uni_40ep_s1501|$CNN_LSTM module.bidirectional=false trainer.max_epochs=40 seed=1501"
  "cnn_lstm_s8_40ep_s1501|model=cnn_lstm_ctc module.conv_stride=8 module.conv_kernel=8 trainer.max_epochs=40 seed=1501"
  "cnn_lstm_s16_40ep_s1501|model=cnn_lstm_ctc module.conv_stride=16 module.conv_kernel=16 trainer.max_epochs=40 seed=1501"
  "cnn_tf_s8_40ep_s1501|model=cnn_transformer_ctc module.conv_stride=8 module.conv_kernel=8 module.chunk_len=80 module.chunk_context=15 trainer.max_epochs=40 seed=1501"
  # kernel 8 at stride 4: same conv params as s8k8 (stride effect at fixed kernel) and kernel effect at fixed stride
  "cnn_lstm_s4_k8_40ep_s1501|$CNN_LSTM module.conv_kernel=8 trainer.max_epochs=40 seed=1501"
  # phase 1c (100 epochs, no clipping like the main table): TDS behind the same stride-4 conv front end
  # (encoder vs. downsampling), and the causal stride-4 hybrid (fair streaming comparison with TDS)
  "cnn_tds_s4_100ep_s1501|model=cnn_tds_ctc trainer.max_epochs=100 seed=1501"
  "cnn_tds_s4_100ep_s1502|model=cnn_tds_ctc trainer.max_epochs=100 seed=1502"
  "cnn_tds_s4_100ep_s1503|model=cnn_tds_ctc trainer.max_epochs=100 seed=1503"
  "cnn_lstm_s4_uni_100ep_s1501|$CNN_LSTM module.bidirectional=false trainer.max_epochs=100 seed=1501"
  # phase 1d: complete the encoder x front-end 2x2 at 100 epochs; param-matched causal model
  "lstm_100ep_s1501|model=lstm_ctc trainer.max_epochs=100 seed=1501"
  "lstm_100ep_s1502|model=lstm_ctc trainer.max_epochs=100 seed=1502"
  "lstm_100ep_s1503|model=lstm_ctc trainer.max_epochs=100 seed=1503"
  "cnn_lstm_s4_uni_h448_100ep_s1501|$CNN_LSTM module.bidirectional=false module.hidden_size=448 trainer.max_epochs=100 seed=1501"
)

# One representative per distinct model config for the smoke test.
SMOKE=(
  "tds|$TDS"
  "cnn_lstm_s4|$CNN_LSTM"
  "cnn_tf_s4|$CNN_TF"
  "tf|$TF"
  "rnn_clip|$RNN_CLIP"
  "cnn_rnn_s4_clip|$CNN_RNN_CLIP"
)

launch_one() { # $1=name; starts the run named $1 from RUNS in a new tmux window
  local entry name overrides cmd
  for entry in "${RUNS[@]}"; do
    name="${entry%%|*}"; overrides="${entry#*|}"
    [[ "$name" == "$1" ]] || continue
    # tmux windows do not reliably inherit the caller's activated venv: activate explicitly
    cmd="source ~/venv/bin/activate && python -m emg2qwerty.train $COMMON $overrides hydra.run.dir=logs/phase1/$name"
    echo "$name: $cmd"
    tmux new-window -t phase1 -n "$name" \
      "$cmd > logs/phase1/$name.out 2>&1; echo \$? > logs/phase1/$name.done; bash"
    return 0
  done
  echo "unknown run: $1"; return 1
}

mode="${1:-}"
case "$mode" in
  smoke)
    mkdir -p logs/smoke
    for entry in "${SMOKE[@]}"; do
      name="${entry%%|*}"; overrides="${entry#*|}"
      echo "==> smoke: $name"
      # shellcheck disable=SC2086
      if python -m emg2qwerty.train $COMMON $overrides trainer.max_epochs=1 \
          +trainer.limit_train_batches=2 +trainer.limit_val_batches=2 \
          hydra.run.dir="logs/smoke/$name" > "logs/smoke/$name.out" 2>&1; then
        echo "    OK  $(grep -oE "'test/CER': [0-9.]+" "logs/smoke/$name.out" | tail -1)"
      else
        echo "    FAILED — see logs/smoke/$name.out"; tail -20 "logs/smoke/$name.out"; exit 1
      fi
    done
    ;;
  run)
    mkdir -p logs/phase1
    tmux has-session -t phase1 2>/dev/null && { echo "tmux session 'phase1' already exists"; exit 1; }
    tmux new-session -d -s phase1 -n monitor "watch -n 30 nvidia-smi"
    for entry in "${RUNS[@]:0:12}"; do launch_one "${entry%%|*}"; done
    echo "Launched ${#RUNS[@]} runs. Attach: tmux attach -t phase1 | progress: ls logs/phase1/*.done"
    ;;
  after)
    IFS=, read -ra waits <<< "${2:?comma-separated runs to wait for}"; shift 2
    for w in "${waits[@]}"; do
      until [[ -f "logs/phase1/$w.done" ]]; do sleep 60; done
    done
    for name in "$@"; do
      # Full-session test passes and LM-tuning forwards spike GPU memory; only start a run
      # when >= 6 GB is free, then give it 90 s to allocate before the next one.
      until (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) >= 6000 )); do sleep 30; done
      # move the failed attempt aside so the run starts fresh
      mkdir -p logs/phase1/_failed
      for f in "logs/phase1/$name" "logs/phase1/$name.out" "logs/phase1/$name.done"; do
        [[ -e "$f" ]] && mv "$f" "logs/phase1/_failed/$(basename "$f").$(date +%s)"
      done
      launch_one "$name"
      sleep 90
    done
    ;;
  *)
    echo "usage: $0 smoke|run|after WAITS NAME..."; exit 1 ;;
esac
