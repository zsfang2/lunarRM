#!/usr/bin/env bash
# 所有实验共用的默认设置；也可在命令前用同名环境变量覆盖。
GPU_ID="${GPU_ID:-0}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-3e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED=42
PRECISION="${PRECISION:-bfloat16}"
BACKGROUND="${BACKGROUND:-true}"
DATA_ROOT="${DATA_ROOT:-${LUNAR_DATA_ROOT:-}}"  # 留空使用 data/paths.py
RUNS_ROOT="${RUNS_ROOT:-runs/ablations}"
PROFILE_CACHE="${PROFILE_CACHE:-cache/path_profiles}"
BASE_NORMALIZATION="${BASE_NORMALIZATION:-cache/frequency_train_normalization_v1.json}"
PATH_NORMALIZATION="${PATH_NORMALIZATION:-cache/path_train_normalization_v1.json}"
PREPARE_WORKERS="${PREPARE_WORKERS:-4}"
MAX_SECONDS="${MAX_SECONDS:-604800}"          # 每个实验累计训练时间上限：7 天
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-0}"
PYTHON="${LUNAR_PYTHON:-python}"
