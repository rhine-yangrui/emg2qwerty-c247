#!/usr/bin/env bash
# Run ON THE VM from repo root, inside tmux:  bash scripts/experiments/2026-11-23_ablation_beam.sh
# Phase 1: 4 ablation trainings in parallel (40 epochs each).
# Phase 2: re-evaluate every model's best checkpoint with beam search + 6-gram char LM.
# Phase 3: power off the VM (so an idle VM never burns credit).
set -uo pipefail
source ~/venv/bin/activate
OUT=~/exp_2026-11-23; mkdir -p "$OUT"
COMMON="user=single_user trainer.max_epochs=40 num_workers=1"

# ---------- Phase 1: ablations ----------
declare -A TRAIN=(
  [cnn_lstm_s1]="model=cnn_lstm_ctc module.conv_stride=1"        # conv, no downsampling
  [cnn_lstm_s4]="model=cnn_lstm_ctc module.conv_stride=4"        # 125 -> 31.25 Hz
  [cnn_lstm_uni]="model=cnn_lstm_ctc module.bidirectional=false" # causal CNN+LSTM
  [lstm_uni_h448]="model=lstm_uni_ctc module.hidden_size=448"    # param-matched to biLSTM (~4.6M)
)
for name in "${!TRAIN[@]}"; do
  ( /usr/bin/time -f WALL=%e python -m emg2qwerty.train $COMMON ${TRAIN[$name]} > "$OUT/$name.log" 2>&1
    echo EXIT=$? >> "$OUT/$name.log" ) &
  sleep 5
done
wait
echo "phase 1 done $(date)" >> "$OUT/status"

# ---------- Phase 2: beam + LM eval of all best checkpoints ----------
best() { ls "$1"/checkpoints/epoch=*.ckpt | head -1; }
newdir() { grep -ao "logs/[0-9-]*/[0-9-]*" "$OUT/$1.log" | head -1; }
declare -A EVAL=(
  [tds]="model=tds_conv_ctc|logs/2026-11-23/04-55-52"
  [rnn]="model=rnn_ctc|logs/2026-11-23/17-27-52"
  [lstm]="model=lstm_ctc|logs/2026-11-23/17-27-58"
  [gru]="model=gru_ctc|logs/2026-11-23/17-28-04"
  [lstm_uni]="model=lstm_uni_ctc|logs/2026-11-23/19-41-58"
  [cnn_lstm]="model=cnn_lstm_ctc|logs/2026-11-23/19-42-06"
)
for name in "${!TRAIN[@]}"; do EVAL[$name]="${TRAIN[$name]%% *}|$(newdir $name)"; done

n=0
for name in "${!EVAL[@]}"; do
  model="${EVAL[$name]%%|*}"; dir="${EVAL[$name]##*|}"
  ckpt=$(best "$dir")
  # ckpt path is quoted for Hydra: the "=" in "epoch=37-...ckpt" otherwise breaks override parsing
  ( python -m emg2qwerty.train user=single_user $model train=False decoder=ctc_beam \
      "checkpoint=\"$PWD/$ckpt\"" num_workers=1 > "$OUT/beam_$name.log" 2>&1
    echo EXIT=$? >> "$OUT/beam_$name.log" ) &
  n=$((n+1)); (( n % 4 == 0 )) && wait   # 4 evals at a time (beam decoding is CPU-bound)
done
wait
echo "phase 2 done $(date)" >> "$OUT/status"

# ---------- Summary ----------
{
  echo "name,decoder,val_CER,test_CER,ckpt"
  for name in "${!EVAL[@]}"; do
    dir="${EVAL[$name]##*|}"
    for kind in greedy beam; do
      f="$OUT/beam_$name.log"; [[ $kind == greedy ]] && f="$OUT/$name.log"
      [[ -f $f ]] || continue
      v=$(grep -aoE "'val/CER': [0-9.]+" "$f" | tail -1 | grep -oE "[0-9.]+$")
      t=$(grep -aoE "'test/CER': [0-9.]+" "$f" | tail -1 | grep -oE "[0-9.]+$")
      echo "$name,$kind,$v,$t,$(best "$dir")"
    done
  done
} > "$OUT/summary.csv"
echo "all done $(date)" >> "$OUT/status"
sudo shutdown -h +1 "experiments finished"
