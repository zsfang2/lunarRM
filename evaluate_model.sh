#!/usr/bin/env bash
# 激活 lunar 环境后运行：bash evaluate_model.sh runs/你的训练目录
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# ===== 修改这里的验证参数 =====
RUN_DIR="${1:-runs/frequency_film_bfloat16_bs32_lr3e-4_200ep_seed42}"
CHECKPOINT_NAME="best.pt"   # 可改为 last.pt，评价最后一次保存的模型
GPU_ID=0
BATCH_SIZE=16               # 验证 batch size 可与训练不同
NUM_WORKERS=4
DATA_ROOT=""               # 留空使用 checkpoint 保存的数据路径
RUN_DIR="${RUN_DIR%/}"
OUTPUT_JSON="reports/${RUN_DIR##*/}_val.json"
# 重复评价时，可修改 OUTPUT_JSON，保留不同评价结果。
# ===== 参数区结束 =====

if (( $# > 0 )); then
  shift
fi
args=(
  --checkpoint "$RUN_DIR/$CHECKPOINT_NAME"
  --device "cuda:$GPU_ID"
  --batch-size "$BATCH_SIZE" --num-workers "$NUM_WORKERS"
  --output "$OUTPUT_JSON"
)
if [[ -n "$DATA_ROOT" ]]; then
  args+=(--data-root "$DATA_ROOT")
fi

# 完整验证集，FP32 评价；模型和归一化设置自动从 checkpoint 恢复。
exec "${LUNAR_PYTHON:-python}" evaluate.py "${args[@]}" "$@"
