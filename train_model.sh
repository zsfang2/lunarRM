#!/usr/bin/env bash
# 激活 lunar 环境后运行：bash train_model.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# ===== 修改这里的实验参数 =====
EXPERIMENT="frequency_film"  # frequency_film / geometry_residual / geometry_fspl_only
GPU_ID=0
EPOCHS=200
BATCH_SIZE=32               # 双频均衡，使用偶数
LR="3e-4"
WEIGHT_DECAY="1e-4"
NUM_WORKERS=4
SEED=42
PRECISION="bfloat16"        # float32 / float16 / bfloat16
SAVE_EVERY_STEPS=0        # 0：仅按 epoch 和正常停止保存
MAX_SECONDS=86400          # 累计训练时间上限，单位秒

DATA_ROOT=""               # 留空使用 data/paths.py 的默认目录，也可填写实际数据路径
NORMALIZATION_FILE="cache/frequency_train_normalization_v1.json"
OUTPUT_DIR="runs/${EXPERIMENT}_${PRECISION}_bs${BATCH_SIZE}_lr${LR}_${EPOCHS}ep_seed${SEED}"
BACKGROUND=true            # true：后台运行，关闭终端后继续；false：前台运行
LOG_DIR="runs/logs"         # 后台日志及对应的 .pid 文件
# 输出目录或配套状态文件已存在时，自动追加时间戳，保留旧实验。
# ===== 参数区结束 =====

# 命令行指定的输出目录也参与冲突检查。
extra_args=("$@")
for ((i=0; i<${#extra_args[@]}; i++)); do
  case "${extra_args[i]}" in
    --output-dir)
      if (( i + 1 >= ${#extra_args[@]} )); then
        echo "--output-dir 需要一个路径" >&2; exit 2
      fi
      OUTPUT_DIR="${extra_args[i+1]}"
      ;;
    --output-dir=*) OUTPUT_DIR="${extra_args[i]#*=}" ;;
  esac
done
case "$BACKGROUND" in
  true|false) ;;
  *) echo "BACKGROUND 请选择 true 或 false" >&2; exit 2 ;;
esac
OUTPUT_DIR="${OUTPUT_DIR%/}"
if [[ -z "$OUTPUT_DIR" ]]; then
  echo "OUTPUT_DIR 不能为空或根目录" >&2; exit 2
fi
output_exists() {
  local suffix
  for suffix in "" .budget.json .budget.json.identity .budget.json.lock; do
    if [[ -e "${1}${suffix}" || -L "${1}${suffix}" ]]; then
      return 0
    fi
  done
  return 1
}
if output_exists "$OUTPUT_DIR"; then
  original_output="$OUTPUT_DIR"
  run_stamp="$(date +%Y%m%d_%H%M%S)_$$"
  OUTPUT_DIR="${original_output}_${run_stamp}"
  while output_exists "$OUTPUT_DIR"; do
    OUTPUT_DIR="${OUTPUT_DIR}_new"
  done
  printf '已有实验记录，使用新目录：%s\n' "$OUTPUT_DIR"
fi

args=(
  --config "configs/${EXPERIMENT}.json"
  -gpu "$GPU_ID" --execute
  --epochs "$EPOCHS" --batch-size "$BATCH_SIZE"
  --lr "$LR" --weight-decay "$WEIGHT_DECAY"
  --num-workers "$NUM_WORKERS" --seed "$SEED"
  --normalization-file "$NORMALIZATION_FILE"
  --save-every-steps "$SAVE_EVERY_STEPS" --max-seconds "$MAX_SECONDS"
)
if [[ -n "$DATA_ROOT" ]]; then
  args+=(--data-root "$DATA_ROOT")
fi
case "$PRECISION" in
  float32) ;;
  float16|bfloat16) args+=(--amp-dtype "$PRECISION") ;;
  *) echo "PRECISION 请选择 float32、float16 或 bfloat16" >&2; exit 2 ;;
esac

train_command=("${LUNAR_PYTHON:-python}" -u train.py "${args[@]}" "$@" --output-dir "$OUTPUT_DIR")
if [[ "$BACKGROUND" == false ]]; then
  exec "${train_command[@]}"
fi

mkdir -p -- "$LOG_DIR"
LOG_FILE="${LOG_DIR}/${OUTPUT_DIR##*/}_$(date +%Y%m%d_%H%M%S)_$$.log"
# 保留后台进度输出；stdin 脱离终端，stdout/stderr 写入日志。
nohup env LUNAR_PROGRESS=1 "${train_command[@]}" </dev/null >"$LOG_FILE" 2>&1 &
TRAIN_PID=$!
printf '%s\n' "$TRAIN_PID" >"${LOG_FILE}.pid"
printf '训练已提交到后台，PID：%s\n输出目录：%s\n日志：%s\n' "$TRAIN_PID" "$OUTPUT_DIR" "$LOG_FILE"
printf '查看日志：tail -f %q\n查看进程：ps -p %s -o pid,etime,args\n' "$LOG_FILE" "$TRAIN_PID"
printf '训练后验证：bash evaluate_model.sh %q\n' "$OUTPUT_DIR"
