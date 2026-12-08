#!/usr/bin/env bash
# RQ5 (channel ablation) runs on one GPU VM. Run ON THE VM from the repo root:
#   bash scripts/gcp/launch_channels.sh add NAME...     # append runs to the queue (logs/channels/queue.txt)
#   bash scripts/gcp/launch_channels.sh lanes N         # start N parallel workers (tmux session "channels");
#                                                       # QUEUE=<file> before add/lanes: separate queue
#   bash scripts/gcp/launch_channels.sh overrides NAME  # print the Hydra overrides of a run
# Run names: ch_<setting>_40ep_s<seed>, setting = both<k>[c][s<start>][r0] (both hands, k evenly spaced electrodes
# per band, k in 16/8/4/2/1; c = contiguous block instead; s<start> = first electrode; r0 = no band-rotation
# augmentation), left or right (one band, all 16 electrodes, no temporal jitter).
# Base = the anchor (CNN+biLSTM s4 + grad clipping), 40 epochs. Each worker pops the next queued
# run, trains it, then runs scripts/channel_analysis.py (greedy CER split by keyboard half) on the
# best checkpoint. Outputs: logs/channels/<name>/ (Hydra dir), <name>.out, <name>.done (exit code),
# <name>.analysis.out. Workers exit when the queue is empty; `add` more and start a new lane.
set -euo pipefail

Q=${QUEUE:-logs/channels/queue.txt}  # QUEUE=<file> for an independent queue (e.g. a lane with newer code)
ANCHOR="user=single_user model=cnn_lstm_ctc module.conv_stride=4 +trainer.gradient_clip_val=1.0 num_workers=1"

data_overrides() { # $1=setting -> transform/module overrides (shared by training and analysis)
  case "$1" in
    left)   echo "to_tensor.fields=[emg_left] +module.num_bands=1" ;;
    right)  echo "to_tensor.fields=[emg_right] +module.num_bands=1" ;;
    both16) echo "" ;;
    both*)  # both<k>[c][s<start>][r0]: k electrodes per band, evenly spaced (default) or a contiguous
            # block (c), first electrode <start> (default 0); r0 = band rotation off (offsets [0])
            [[ "$1" =~ ^both([0-9]+)(c?)(s([0-9]+))?(r0)?$ ]] || { echo "bad setting: $1" >&2; return 1; }
            local k=${BASH_REMATCH[1]} c=${BASH_REMATCH[2]} s=${BASH_REMATCH[4]:-0} r=${BASH_REMATCH[5]}
            local ov=("select_electrodes.num_channels=$k" "+module.electrode_channels=$k" "module.in_features=$((33 * k))")
            [[ -n $c ]] && ov+=("select_electrodes.contiguous=true")
            [[ $s != 0 ]] && ov+=("select_electrodes.start=$s")
            [[ -n $r ]] && ov+=("band_rotation.transform.offsets=[0]")
            echo "${ov[*]}" ;;
    *)      echo "unknown setting: $1" >&2; return 1 ;;
  esac
}

overrides() { # $1=name
  local name=$1 rest setting epochs seed
  rest=${name#ch_}; setting=${rest%%_*}; rest=${rest#*_}
  epochs=${rest%%ep_*}; seed=${rest##*_s}
  echo "$ANCHOR trainer.max_epochs=$epochs seed=$seed $(data_overrides "$setting")"
}

pop() { # prints and removes the first queued name (flock: lanes share the queue)
  exec 9>"$Q.lock"; flock 9
  local name; name=$(head -1 "$Q" 2>/dev/null || true)
  [[ -n "$name" ]] && sed -i 1d "$Q"
  flock -u 9; echo "$name"
}

worker() {
  source ~/venv/bin/activate
  local name ov setting ckpt
  while name=$(pop) && [[ -n "$name" ]]; do
    ov=$(overrides "$name"); setting=${name#ch_}; setting=${setting%%_*}
    echo "$(date +%T) start $name: $ov"
    # shellcheck disable=SC2086
    # exact code version: commit + any uncommitted changes in the synced tree
    { git rev-parse --short HEAD; git status --porcelain -- emg2qwerty config scripts; } > "logs/channels/$name.commit" 2>&1 || true
    local rc=0
    python -m emg2qwerty.train $ov hydra.run.dir="logs/channels/$name" > "logs/channels/$name.out" 2>&1 || rc=$?
    echo $rc > "logs/channels/$name.done"
    ckpt=$(grep -oE "'best_checkpoint': '[^']+'" "logs/channels/$name.out" | tail -1 | cut -d"'" -f4 || true)
    if [[ -n "$ckpt" ]]; then
      # shellcheck disable=SC2046
      python scripts/channel_analysis.py "$ckpt" cnn_lstm_ctc module.conv_stride=4 $(data_overrides "$setting") \
        > "logs/channels/$name.analysis.out" 2>&1 || echo "analysis failed: $name"
    fi
    echo "$(date +%T) done $name (exit $(cat "logs/channels/$name.done"))"
  done
}

mkdir -p logs/channels
case "${1:-}" in
  add) shift; for n in "$@"; do overrides "$n" > /dev/null && echo "$n" >> "$Q"; done; cat "$Q" ;;
  lanes)
    tmux has-session -t channels 2>/dev/null || tmux new-session -d -s channels -n monitor "watch -n 30 nvidia-smi"
    for i in $(seq 1 "${2:?N}"); do
      tmux new-window -t channels -n "lane$i-$(date +%s)" "QUEUE=$Q bash $0 worker 2>&1 | tee -a logs/channels/lanes.log; bash"
      sleep 60  # stagger start-up (data loading / GPU memory spikes)
    done ;;
  worker) worker ;;
  overrides) overrides "${2:?NAME}" ;;
  *) echo "usage: $0 add NAME... | lanes N | overrides NAME"; exit 1 ;;
esac
