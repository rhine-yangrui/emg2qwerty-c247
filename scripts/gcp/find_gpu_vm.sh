#!/usr/bin/env bash
# Find a zone with free GPU capacity and create a VM there — robust to stockouts.
#
# Strategy: probe each zone with a tiny throwaway VM (≈15 s/zone). When a probe gets a GPU,
# KEEP it (it holds the slot) while the real boot disk is built in that zone, then swap
# probe -> real VM in seconds. (Deleting the probe first loses the slot while the disk builds.)
#
# Usage:
#   bash scripts/gcp/find_gpu_vm.sh                        # fresh VM from Deep Learning VM image
#   SNAPSHOT=my-snap bash scripts/gcp/find_gpu_vm.sh       # move an existing VM: boot disk from snapshot
# Env overrides:
#   VM_NAME (nndl-vm)  DISK_GB (100)  ROUNDS (3)
#   GPUS ("nvidia-tesla-t4:n1-standard-4 nvidia-l4:g2-standard-4")  — tried in order, gpu:machine pairs
#   ZONE_PREFIX ("")  — e.g. "us-" to restrict; empty = all zones
# Prereqs: gcloud logged in, `gcloud config set project <id>`, GPU quota ≥ 1 (GPUS_ALL_REGIONS + per-type regional).
set -uo pipefail

VM_NAME="${VM_NAME:-nndl-vm}"
DISK_GB="${DISK_GB:-100}"
ROUNDS="${ROUNDS:-3}"
GPUS="${GPUS:-nvidia-tesla-t4:n1-standard-4 nvidia-l4:g2-standard-4}"
ZONE_PREFIX="${ZONE_PREFIX:-}"
SNAPSHOT="${SNAPSHOT:-}"
PROBE="${VM_NAME}-probe"
IMAGE_PROJECT=deeplearning-platform-release

if gcloud compute instances list --filter="name=$VM_NAME" --format='value(name)' | grep -q .; then
  echo "VM '$VM_NAME' already exists:"; gcloud compute instances list --filter="name=$VM_NAME"; exit 0
fi

if [[ -n "$SNAPSHOT" ]]; then
  DISK_SRC=(--source-snapshot "$SNAPSHOT"); echo "Boot disk from snapshot: $SNAPSHOT"
else
  IMAGE_FAMILY="${IMAGE_FAMILY:-$(gcloud compute images list --project "$IMAGE_PROJECT" --no-standard-images \
    --filter="family~'^common-cu12.*ubuntu-2204' AND NOT family~'arm64'" \
    --sort-by=~creationTimestamp --format='value(family)' --limit=1)}"
  [[ -z "$IMAGE_FAMILY" ]] && { echo "Could not resolve Deep Learning VM image family; set IMAGE_FAMILY."; exit 1; }
  DISK_SRC=(--image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT"); echo "Boot disk from image: $IMAGE_FAMILY"
fi

try_gpu() { # $1=gpu $2=machine
  local gpu=$1 machine=$2 z out
  for z in $(gcloud compute accelerator-types list --filter="name:$gpu" --format='value(zone)' 2>/dev/null | sort -u); do
    [[ -n "$ZONE_PREFIX" && "$z" != $ZONE_PREFIX* ]] && continue
    if ! gcloud compute instances create "$PROBE" --zone "$z" --machine-type "$machine" \
        --accelerator "type=$gpu,count=1" --maintenance-policy TERMINATE \
        --image-family debian-12 --image-project debian-cloud --boot-disk-size 10GB --quiet >/dev/null 2>&1; then
      echo "$(date +%T) no   $gpu  $z"; continue
    fi
    echo "$(date +%T) HIT  $gpu  $z — building boot disk while the probe holds the slot"
    if ! gcloud compute disks create "$VM_NAME" --zone "$z" "${DISK_SRC[@]}" \
        --size "${DISK_GB}GB" --type pd-balanced --quiet >/dev/null 2>&1; then
      echo "  disk creation failed in $z"; gcloud compute instances delete "$PROBE" --zone "$z" --quiet >/dev/null 2>&1; continue
    fi
    gcloud compute instances delete "$PROBE" --zone "$z" --quiet >/dev/null 2>&1
    for k in 1 2 3 4 5; do
      if out=$(gcloud compute instances create "$VM_NAME" --zone "$z" --machine-type "$machine" \
          --accelerator "type=$gpu,count=1" --maintenance-policy TERMINATE \
          --metadata install-nvidia-driver=True \
          --disk "name=$VM_NAME,boot=yes,auto-delete=yes" --tags http-server,https-server --quiet 2>&1); then
        echo; echo "✅ Created $VM_NAME ($gpu, $machine) in $z"
        echo "Next: gcloud config set compute/zone $z && gcloud compute ssh $VM_NAME"
        exit 0
      fi
      echo "  swap attempt $k failed: $(echo "$out" | grep -oE '[A-Z_]{8,}' | head -1)"; sleep 10
    done
    echo "  lost the slot; deleting disk, moving on"
    gcloud compute disks delete "$VM_NAME" --zone "$z" --quiet >/dev/null 2>&1
  done
}

for round in $(seq 1 "$ROUNDS"); do
  echo "=== round $round/$ROUNDS"
  for pair in $GPUS; do try_gpu "${pair%%:*}" "${pair##*:}"; done
  [[ $round -lt $ROUNDS ]] && sleep 60
done
echo "❌ No capacity found after $ROUNDS rounds. Retry later (nights/weekends are easier) or add GPU types to GPUS."
exit 1
