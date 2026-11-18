#!/usr/bin/env bash
# 共享入口：bash experiments/run.sh add_los [train|prepare|evaluate] [参数]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source experiments/settings.sh
NAME="${1:?请提供实验目录名}"
ACTION="${2:-train}"
if (( $# >= 2 )); then shift 2; else shift; fi
case "$NAME" in baseline|add_los|add_clearance|add_fresnel|wider_unet) ;; *) echo "未知实验：$NAME" >&2; exit 2 ;; esac
case "$BACKGROUND" in true|false) ;; *) echo 'BACKGROUND 必须为 true 或 false' >&2; exit 2 ;; esac
data_args=()
if [[ -n "$DATA_ROOT" ]]; then data_args=(--data-root "$DATA_ROOT"); fi
normalization="$BASE_NORMALIZATION"
if [[ "$NAME" == add_* ]]; then normalization="$PATH_NORMALIZATION"; fi

prepare() {
  if [[ ! -f "$BASE_NORMALIZATION" ]]; then
    echo '请先按 README 生成基础训练集归一化文件。' >&2; exit 2
  fi
  "$PYTHON" -m data.path_features "${data_args[@]}" --cache-dir "$PROFILE_CACHE" \
    --normalization-file "$BASE_NORMALIZATION" --output "$PATH_NORMALIZATION" --workers "$PREPARE_WORKERS"
}
evaluate() {
  local run="$1"
  shift
  "$PYTHON" -m training.error_analysis --checkpoint "$run/best.pt" "${data_args[@]}" \
    --cache-dir "$PROFILE_CACHE" --device "cuda:$GPU_ID" --batch-size "$EVAL_BATCH_SIZE" \
    --workers "$NUM_WORKERS" --examples experiments/diagnostic_samples.json \
    --output-dir "$run/evaluation" "$@"
}
case "$ACTION" in
  prepare) prepare; exit ;;
  evaluate) evaluate "${1:?请提供训练目录}" "${@:2}"; exit ;;
  train|worker) ;;
  *) echo "操作为 train、prepare 或 evaluate" >&2; exit 2 ;;
esac

if [[ "$ACTION" == train ]]; then
  # 每次使用独立目录，日志与 checkpoint 同属一个实验版本。
  stamp="$(date +%Y%m%d_%H%M%S)_$$"
  RUN_DIR="${RUN_DIR:-$RUNS_ROOT/$NAME/${stamp}_bs${BATCH_SIZE}_lr${LR}_seed${SEED}}"
  export RUN_DIR
  if [[ -e "$RUN_DIR" || -e "$RUN_DIR.budget.json" ]]; then
    echo "目录已有实验：$RUN_DIR；请选择新 RUN_DIR，续训使用 python train.py --resume。" >&2; exit 2
  fi
  if [[ "$NAME" == add_* && ! -f "$PATH_NORMALIZATION" ]]; then
    echo "先运行：bash experiments/run.sh $NAME prepare" >&2; exit 2
  fi
  if [[ "$BACKGROUND" == true ]]; then
    mkdir -p "$RUNS_ROOT/logs"
    log="$RUNS_ROOT/logs/${NAME}_${stamp}.log"
    nohup env LUNAR_PROGRESS=1 bash experiments/run.sh "$NAME" worker "$@" </dev/null >"$log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" >"$log.pid"
    printf '后台 PID：%s\n实验目录：%s\n日志：%s\n' "$pid" "$RUN_DIR" "$log"
    printf '查看进度：tail -f %q\n' "$log"
    exit
  fi
fi

# 所有版本使用同一训练器；配置文件只描述模型差异。
precision_args=()
case "$PRECISION" in
  float32) ;;
  bfloat16|float16) precision_args=(--amp-dtype "$PRECISION") ;;
  *) echo 'PRECISION 必须为 float32、float16 或 bfloat16' >&2; exit 2 ;;
esac
"$PYTHON" -u train.py --config "experiments/$NAME/config.json" --execute -gpu "$GPU_ID" \
  "${data_args[@]}" --normalization-file "$normalization" --cache-dir "$PROFILE_CACHE" \
  --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --lr "$LR" --weight-decay "$WEIGHT_DECAY" \
  --num-workers "$NUM_WORKERS" --seed "$SEED" --max-seconds "$MAX_SECONDS" \
  --save-every-steps "$SAVE_EVERY_STEPS" "${precision_args[@]}" "$@" --output-dir "${RUN_DIR:?}"
if [[ -f "$RUN_DIR/best.pt" ]]; then
  evaluate "$RUN_DIR"
else
  echo "训练结束但尚无完整验证选出的 best.pt，请检查 $RUN_DIR/result.json" >&2
  exit 1
fi
