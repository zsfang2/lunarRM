#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${ATTENUATION_RUN_ROOT:-runs/deep_attenuation/seed42}
py=${LUNAR_PYTHON:-python}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU_ID:-7}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$root"
exec 9>"$root/queue.lock"
flock -n 9 || { echo "The attenuation training queue is already active"; exit 1; }
for phase in full fold0 fold1 corrected fixed; do
    mkdir -p "$root/$phase"
    "$py" -u -m experiments.deep_attenuation.train --phase "$phase" --root "$root" >>"$root/$phase/train.log" 2>&1
done
