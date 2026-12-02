#!/usr/bin/env bash
# Run ON THE VM from the repo root: bash scripts/gcp/lm_channels.sh RUN_NAME...
# Beam+LM (fixed 2, 2) on whole val/test sessions for the given RQ5 runs, one after another.
source ~/venv/bin/activate
for n in "$@"; do
  ckpt=$(grep -oE "'best_checkpoint': '[^']+'" "logs/channels/$n.out" | tail -1 | cut -d"'" -f4)
  ov=$(bash scripts/gcp/launch_channels.sh overrides "$n" | tr ' ' '\n' | grep -E '^(to_tensor|select_electrodes|\+module|module\.in_features)' | tr '\n' ' ')
  echo "$(date +%T) LM $n | $ckpt | $ov"
  # shellcheck disable=SC2086
  python scripts/tune_lm.py "$ckpt" cnn_lstm_ctc module.conv_stride=4 $ov --fixed 2 2 --workers 1 > "logs/channels/$n.lm.out" 2>&1
  grep -E "test at best" "logs/channels/$n.lm.out" || tail -3 "logs/channels/$n.lm.out"
done
echo "$(date +%T) LM done"
