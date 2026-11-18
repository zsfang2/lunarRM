#!/usr/bin/env bash
# 在完整缓存和训练之前，测量无样本特征缓存的单图推理耗时。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source experiments/settings.sh
WARMUPS="${WARMUPS:-5}"
REPEATS="${REPEATS:-20}"
CPU_REPEATS="${CPU_REPEATS:-3}"
PROFILE_DTYPE="${PROFILE_DTYPE:-float64}"
PROFILE_CHUNK_SIZE="${PROFILE_CHUNK_SIZE:-4096}"
OUTPUT_DIR="${OUTPUT_DIR:-reports/path_latency_$(date +%Y%m%d_%H%M%S)_$$}"
normalization="$BASE_NORMALIZATION"
if [[ -f "$PATH_NORMALIZATION" ]]; then normalization="$PATH_NORMALIZATION"; fi
args=()
if [[ -n "$DATA_ROOT" ]]; then args+=(--data-root "$DATA_ROOT"); fi
if [[ -n "${BASELINE_CHECKPOINT:-}" ]]; then args+=(--checkpoint "$BASELINE_CHECKPOINT"); fi
"$PYTHON" -u -m training.path_benchmark --device "cuda:$GPU_ID" \
  --normalization-file "$normalization" --warmups "$WARMUPS" --repeats "$REPEATS" \
  --cpu-repeats "$CPU_REPEATS" --profile-dtype "$PROFILE_DTYPE" \
  --chunk-size "$PROFILE_CHUNK_SIZE" --output-dir "$OUTPUT_DIR" "${args[@]}" "$@"
