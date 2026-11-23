#!/usr/bin/env bash
# Try every zone that offers the requested GPU until a VM is created.
#
# Usage:
#   PROJECT=c247a-final-project-515523 bash scripts/gcp/create_vm.sh
# Optional env overrides:
#   VM_NAME (nndl-final-project-vm)  GPU (nvidia-tesla-t4)  MACHINE (n1-standard-4)
#   DISK_GB (100)  IMAGE_FAMILY (auto: latest Deep Learning VM, CUDA, Ubuntu 22.04)
#   REGION_PREFIXES ("us- northamerica- asia-east1 asia-northeast")  ROUNDS (3)
set -uo pipefail

PROJECT="${PROJECT:?set PROJECT=<project id>}"
VM_NAME="${VM_NAME:-nndl-final-project-vm}"
GPU="${GPU:-nvidia-tesla-t4}"
MACHINE="${MACHINE:-n1-standard-4}"
DISK_GB="${DISK_GB:-100}"
REGION_PREFIXES="${REGION_PREFIXES:-us- northamerica- asia-east1 asia-northeast}"
ROUNDS="${ROUNDS:-3}"
IMAGE_PROJECT=deeplearning-platform-release

gc() { gcloud --project "$PROJECT" --quiet "$@"; }

if gc compute instances describe "$VM_NAME" --zone "$(gc compute instances list --filter="name=$VM_NAME" --format='value(zone.basename())' | head -1)" >/dev/null 2>&1; then
  echo "VM '$VM_NAME' already exists:"; gc compute instances list --filter="name=$VM_NAME"; exit 0
fi

# Resolve the newest Deep Learning VM image family (CUDA, Ubuntu 22.04) unless given.
if [[ -z "${IMAGE_FAMILY:-}" ]]; then
  IMAGE_FAMILY=$(gcloud compute images list --project "$IMAGE_PROJECT" --no-standard-images \
    --filter="family~'^common-cu12.*ubuntu-2204' AND NOT family~'arm64'" \
    --sort-by=~creationTimestamp --format='value(family)' --limit=1)
  [[ -z "$IMAGE_FAMILY" ]] && { echo "Could not resolve a Deep Learning VM image family; set IMAGE_FAMILY."; exit 1; }
fi
echo "Image family: $IMAGE_FAMILY"

# Zones that offer this GPU, filtered to the preferred region prefixes (in that order).
ALL_ZONES=$(gc compute accelerator-types list --filter="name=$GPU" --format='value(zone)' | sort -u)
ZONES=()
for p in $REGION_PREFIXES; do
  while read -r z; do [[ -n "$z" && "$z" == $p* ]] && ZONES+=("$z"); done <<< "$ALL_ZONES"
done
[[ ${#ZONES[@]} -eq 0 ]] && { echo "No zones offer $GPU for prefixes: $REGION_PREFIXES"; exit 1; }
echo "Candidate zones (${#ZONES[@]}): ${ZONES[*]}"

for round in $(seq 1 "$ROUNDS"); do
  for zone in "${ZONES[@]}"; do
    echo "[round $round] trying $zone ..."
    out=$(gc compute instances create "$VM_NAME" \
      --zone "$zone" \
      --machine-type "$MACHINE" \
      --accelerator "type=$GPU,count=1" \
      --maintenance-policy TERMINATE \
      --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT" \
      --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced \
      --metadata install-nvidia-driver=True \
      --tags http-server,https-server 2>&1)
    if [[ $? -eq 0 ]]; then
      echo "$out"
      echo; echo "✅ Created $VM_NAME in $zone"
      echo "SSH:  gcloud compute ssh $VM_NAME --zone $zone --project $PROJECT"
      echo "Stop: gcloud compute instances stop $VM_NAME --zone $zone --project $PROJECT"
      exit 0
    fi
    reason=$(echo "$out" | grep -oE "ZONE_RESOURCE_POOL_EXHAUSTED[A-Z_]*|QUOTA_EXCEEDED|Quota '[A-Z_0-9]+' exceeded[^.]*|does not have enough resources|unavailable" | head -1)
    echo "   ✗ ${reason:-$(echo "$out" | tail -2 | tr '\n' ' ')}"
    # Non-capacity errors (bad config, missing network, permissions) won't fix themselves.
    if ! echo "$out" | grep -qiE "EXHAUSTED|enough resources|unavailable|QUOTA|quota"; then
      echo "Stopping: error is not a capacity/quota issue."; exit 1
    fi
  done
  [[ $round -lt $ROUNDS ]] && { echo "No capacity this round; waiting 60s ..."; sleep 60; }
done
echo "❌ No zone had capacity after $ROUNDS rounds. Try GPU=nvidia-l4 MACHINE=g2-standard-4, or retry later."
exit 1
