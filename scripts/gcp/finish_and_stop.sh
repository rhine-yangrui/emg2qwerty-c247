#!/usr/bin/env bash
# Run ON THE VM from the repo root (in a tmux window), after starting a batch + its LM pipeline:
#   bash scripts/gcp/finish_and_stop.sh [GRACE_MIN] [MAX_HOURS]
# Waits until logs/phase1/lm_pipeline.log reports "LM decoding done", exports training curves
# (logs/phase1/figures), then stops the VM after GRACE_MIN minutes (default 20) so results can
# be collected first. Stops anyway after MAX_HOURS (default 10) in case the pipeline died.
# Billing stops with the VM; the disk and all logs are kept. Cancel: tmux kill-window.
set -u
GRACE_MIN=${1:-20}
MAX_HOURS=${2:-10}
LOG=logs/phase1/finish.log
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))

echo "$(date +%T) waiting for the LM pipeline (hard stop at $(date -d @$deadline +%T))" >> "$LOG"
until grep -q "LM decoding done" logs/phase1/lm_pipeline.log 2>/dev/null; do
  if (( $(date +%s) > deadline )); then echo "$(date +%T) MAX_HOURS reached" >> "$LOG"; break; fi
  sleep 300
done

source ~/venv/bin/activate
python scripts/export_curves.py --out logs/phase1/figures >> "$LOG" 2>&1
echo "$(date +%T) done; stopping the VM in $GRACE_MIN min" >> "$LOG"
sleep $(( GRACE_MIN * 60 ))
echo "$(date +%T) shutdown" >> "$LOG"
sudo shutdown -h now
