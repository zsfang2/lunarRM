#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
variant=${1:?select base or angle}
[[ "$variant" == base || "$variant" == angle ]]
root=${BOUNDARY_RUN_ROOT:-runs/boundary_guided/seed42}
py=${LUNAR_PYTHON:-python}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU_ID:-7}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${2:-} == map_signed_grad ]]; then
    [[ "$variant" == angle ]]
    out="$root/$variant/map_signed_grad"
    mkdir -p "$out"
    exec 9>"$out/queue.lock"
    flock -n 9 || { echo "signed-gradient run is already active"; exit 1; }
    exec >>"$out/train.log" 2>&1
    exec 8>"$root/map.lock"
    flock 8
    date -u
    "$py" -u -m experiments.boundary_guided.train --variant "$variant" --phase map_signed_grad --root "$root"
    "$py" -u -m experiments.boundary_guided.compare_map_objectives --root "$root"
    "$py" -u -m experiments.boundary_guided.localized_jumps --run "$root" --map-phase map_signed_grad --output "$out" --device cuda:0
    exit
fi
[[ $# == 1 ]]
mkdir -p "$root/$variant"
exec 9>"$root/$variant/queue.lock"
flock -n 9 || { echo "$variant is already running"; exit 1; }
exec >>"$root/$variant/train.log" 2>&1
for phase in full fold0 fold1 map; do
    if [[ "$phase" == map ]]; then
        # Run at most one W64 optimizer on this GPU at a time.
        exec 8>"$root/map.lock"
        flock 8
    fi
    date -u
    "$py" -u -m experiments.boundary_guided.train --variant "$variant" --phase "$phase" --root "$root"
done
