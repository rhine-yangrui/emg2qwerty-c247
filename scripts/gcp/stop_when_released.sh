#!/usr/bin/env bash
# Stop the VM once the RQ5 batch has been reviewed and its results pushed. Run ON THE VM, repo root,
# in tmux:   bash scripts/gcp/stop_when_released.sh [GRACE_MIN] [MAX_HOURS]
# Waits for the flag file logs/channels/RELEASE, which is created by hand (over ssh) only after
# the self-review is done and results/channels.csv + README are synced back and pushed. Then
# stops the VM after GRACE_MIN minutes (default 10). MAX_HOURS (default 36, keep >= 24) is a
# safety cap in case nobody releases it; disks and logs survive a stop. Cancel: tmux kill-window.
set -u
GRACE_MIN=${1:-10}
MAX_HOURS=${2:-36}
(( MAX_HOURS >= 24 )) || { echo "MAX_HOURS must be >= 24"; exit 1; }
LOG=logs/channels/stop.log
FLAG=logs/channels/RELEASE
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
mkdir -p logs/channels

echo "$(date '+%F %T') waiting for $FLAG (hard stop at $(date -d @$deadline '+%F %T'))" >> "$LOG"
until [[ -f "$FLAG" ]]; do
  if (( $(date +%s) > deadline )); then echo "$(date '+%F %T') MAX_HOURS reached" >> "$LOG"; break; fi
  sleep 120
done
echo "$(date '+%F %T') released; stopping the VM in $GRACE_MIN min" >> "$LOG"
sleep $(( GRACE_MIN * 60 ))
echo "$(date '+%F %T') shutdown" >> "$LOG"
sudo shutdown -h now
