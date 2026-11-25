#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
group="${1:?choose control, edge, delta, edge-delta, gap or refine}"
shift
args=()
case "$group" in
  control) ;;
  edge) args+=(--edge-loss-weight 0.05) ;;
  delta) args+=(--delta-loss-weight 0.10) ;;
  edge-delta) args+=(--edge-loss-weight 0.05 --delta-loss-weight 0.10) ;;
  gap) args+=(--gap-neighbor-weight 2) ;;
  refine) args+=(--decoder-refinement) ;;
  *) echo "Unknown single-frequency experiment: $group" >&2; exit 2 ;;
esac
exec "${LUNAR_PYTHON:-python}" train.py --config experiments/single_frequency/config.json \
  --output-dir "runs/single_frequency/$group" "${args[@]}" "$@"
