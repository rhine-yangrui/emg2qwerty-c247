#!/usr/bin/env bash
# One-time environment setup on a fresh GCP "Deep Learning VM" (Ubuntu 22.04, system Python 3.10).
# Run ON THE VM from the repo root:  bash scripts/gcp/setup_vm.sh
set -euo pipefail

echo "==> System packages (build tools; python3.10-dev is required to compile kenlm)"
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y \
  build-essential cmake zlib1g-dev libbz2-dev liblzma-dev python3.10-venv python3.10-dev unzip >/dev/null

echo "==> Python venv at ~/venv (auto-activated on login)"
[[ -d ~/venv ]] || python3.10 -m venv ~/venv
# shellcheck disable=SC1090
source ~/venv/bin/activate
grep -q "venv/bin/activate" ~/.bashrc || echo "source ~/venv/bin/activate" >> ~/.bashrc
pip install -q --upgrade pip wheel

echo "==> Python deps (kenlm installed separately: it compiles from source and is slow/fragile)"
grep -v kenlm requirements.txt > /tmp/req-no-kenlm.txt
pip install -q -r /tmp/req-no-kenlm.txt
pip install -q https://github.com/kpu/kenlm/archive/master.zip
pip install -q -e .

echo "==> Sanity check"
python - <<'EOF'
import torch, kenlm, pytorch_lightning as pl
import emg2qwerty.decoder  # imports kenlm
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
print("pytorch_lightning", pl.__version__)
EOF

n=$(ls data/*.hdf5 2>/dev/null | wc -l || true)
echo "==> data/: $n .hdf5 files (expect 18 for subject 89335547)"
[[ "$n" -eq 18 ]] || echo "    Upload data: gcloud compute scp 89335547.zip <VM>:~/ ; then unzip so files sit directly in data/"
echo "Done."
