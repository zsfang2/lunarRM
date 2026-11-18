# LunarRM

根据月面地形 DEM、发射机 Tx 和频率，预测 `256×256` 路径损耗图，单位 dB。
当前模型使用共享 U-Net、频率 FiLM 和 FSPL 残差输出，包含 415 MHz 与 5775 MHz 两个频段。
训练使用有效像素 MSE，评价使用两频有效像素 RMSE 的等权平均。

当前 200 epoch 实验的最佳权重位于第 172 轮，完整验证集平均 RMSE 为 **5.133179 dB**。
本轮新增视距、连续净空、菲涅耳净空和模型容量消融，分别保存在 `experiments/` 下。

## 安装环境

在仓库根目录执行，使用 CUDA GPU：

```bash
conda create -n lunar python=3.11 pip -y
conda activate lunar
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## 数据准备

```bash
export LUNAR_DATA_ROOT=/path/to/dataset
python -m data.normalization --data-root "$LUNAR_DATA_ROOT" \
  --output cache/frequency_train_normalization_v1.json
```

将示例路径替换为实际数据目录。目录应包含 `metadata.json`、`train_index.csv`、
`train_hm.npy`、`train_pl415.npy`、`train_pl58.npy`、`train_mask415.npy`、`train_mask58.npy`
及对应的 `val_*` 文件。每频训练样本 25,720 项，验证样本 2,330 项。
同一数据集已有归一化文件时可跳过生成步骤。
`export` 对当前终端及其子进程生效；也可以在实验设置中填写 `DATA_ROOT`。

## 训练与消融

每个版本有独立配置、训练入口和 README。所有版本共用数据加载、训练和评价实现。

| 实验目录 | 输入变化 | 通道数 | width |
|---|---|---:|---:|
| [baseline](experiments/baseline/README.md) | DEM、Tx、dx/dy/dz、距离、频率 + FiLM | 7 | 32 |
| [add_los](experiments/add_los/README.md) | 基线 + 视距 | 8 | 32 |
| [add_clearance](experiments/add_clearance/README.md) | 视距版本 + 最小有符号路径净空 | 9 | 32 |
| [add_fresnel](experiments/add_fresnel/README.md) | 连续净空版本 + 菲涅耳净空比 | 10 | 32 |
| [wider_unet](experiments/wider_unet/README.md) | 基线输入，扩大模型容量 | 7 | 64 |

先修改 [experiments/settings.sh](experiments/settings.sh) 顶部的公共设置：
`GPU_ID`、`BATCH_SIZE`、`LR`、`EPOCHS`、`NUM_WORKERS`、`DATA_ROOT`、`RUNS_ROOT`。
默认 seed=42、200 epochs、batch size=32、lr=3e-4、BF16；验证采用 FP32。

首次训练新增路径特征前，先测包含特征计算的单图推理耗时：

```bash
GPU_ID=0 bash experiments/benchmark_paths.sh
```

该命令直接读取六张固定验证地图，比较 CPU/GPU 路径计算，生成耗时表、CSV 和 PNG。
每次计时从原始 DEM、Tx、频率开始，包含特征计算、模型前向和数据传输；训练缓存不参与计时。
新增结构使用未训练权重，仅用于耗时可行性评估。结果保存在打印出的 `reports/path_latency_*/`。
计算设置和计时边界见 [实验说明](experiments/README.md#推理耗时)。

确认耗时后，设置 `PROFILE_CACHE` 和 `PATH_NORMALIZATION`，生成训练共享缓存：

```bash
bash experiments/run.sh add_los prepare
```

路径缓存由 DEM 和 Tx 计算，两个频段和三个增量版本共用；已有条目自动复用。
该缓存减少训练中的重复计算；依赖当前 DEM、Tx 的路径特征在推理测速时重新生成并计时。
训练集统计在准备完成后保存，并嵌入 checkpoint。完整缓存的未压缩数据约 14 GiB，
实际使用压缩 NPZ；建议缓存所在磁盘留出至少 16 GiB，再另留训练权重空间。
缓存应放在原始数据目录之外。基线和容量对照可直接使用基础归一化文件。

```bash
# 先运行视距消融；完成后再逐项增加特征。
bash experiments/add_los/train.sh
bash experiments/add_clearance/train.sh
bash experiments/add_fresnel/train.sh

# 独立容量对照；需要重跑基线时使用 baseline/train.sh。
bash experiments/wider_unet/train.sh
```

逐条执行这些命令；每条默认在后台启动一个实验，避免同时在同一卡上启动全部实验。
关闭终端后训练继续运行。启动信息会打印 PID、输出目录和日志位置：

```bash
tail -f runs/ablations/logs/实际日志文件.log
```

修改脚本参数或通过环境变量覆盖均可：

```bash
GPU_ID=1 BATCH_SIZE=32 LR=3e-4 bash experiments/add_los/train.sh
BACKGROUND=false bash experiments/baseline/train.sh
```

公平对比时同步修改同一组实验的训练设置。命令行中的 Python 参数也可以追加到 `train.sh` 后面。
各次运行使用独立目录；已存在的实验不会被覆盖。训练有 batch 进度条，每轮打印验证 RMSE，
自动保存 `best.pt`、`last.pt` 和 `metrics.csv`。训练结束后自动评价最佳权重并生成图表。

恢复中断的训练：

```bash
python train.py --resume runs/ablations/add_los/实际训练目录/last.pt --execute
```

续训继承原总轮数、学习率调度和累计时间设置；保留运行目录及旁边的 `.budget.json` 配套文件。
在对应代码版本恢复。已有 `train_model.sh` 和 `evaluate_model.sh` 仍可用于原有实验。

## 查看结果

打开实际训练目录中的 `evaluation/README.md`。其中链接整体指标、区域统计、固定样本 PNG 和训练曲线。
`metrics.csv` 在每轮验证后更新，可在训练过程中直接查看。

单独评价已有实验：

```bash
bash experiments/run.sh add_los evaluate runs/ablations/add_los/实际训练目录
```

已有 `evaluation/` 时，保留旧结果并指定新位置：

```bash
bash experiments/run.sh add_los evaluate runs/ablations/add_los/实际训练目录 \
  --output-dir reports/add_los_recheck
```

比较多个完整结果，首项作为参考：

```bash
python -m training.compare \
  --reports runs/ablations/baseline/实际训练目录/evaluation \
            runs/ablations/add_los/实际训练目录/evaluation \
  --output-dir reports/ablation_comparison
```

输出 `README.md` 和 `comparison.csv`，同时列出训练设置差异。
已有 200 epoch 基线可直接重新评价，命令及比较约定见 [experiments/README.md](experiments/README.md)。

生成完整预测 NPY：

```bash
python predict.py --checkpoint runs/ablations/add_los/实际训练目录/best.pt \
  --data-root "$LUNAR_DATA_ROOT" --split val --device cuda:0 --batch-size 1 \
  --profile-backend torch \
  --output-dir reports/add_los_maps
```

预测只使用 DEM、Tx、频率以及 checkpoint 中的归一化参数；`manifest.json` 记录样本和频段对应关系。
`--profile-backend torch` 在所选设备重新计算路径特征，使用与测速相同的输入适配器。
默认的 NumPy 路径可通过 `--cache-dir` 复用训练缓存。当前本地数据提供公开验证集，独立隐藏测试集尚不可用。

## 文件结构

| 目录 / 文件 | 用途 |
|---|---|
| [data/](data/README.md) | 数据路径、加载器、几何与路径特征、归一化、缓存 |
| [models/](models/README.md) | U-Net、FiLM、模型版本与输出组合 |
| [experiments/](experiments/README.md) | 分版本配置、训练入口、公共超参数、实验说明 |
| [training/](training/README.md) | 共用训练、评价、误差分析和结果比较 |
| `train.py` / `evaluate.py` / `predict.py` | Python 训练、评价、预测入口 |
| [configs/](configs/README.md) | 兼容已有实验的配置 |
| [docs/](docs/README.md) | 数据审计、方案和实验结论 |
| [tests/](tests/README.md) | 开发回归测试 |
| `runs/` / `reports/` / `cache/` | 本地权重、结果和缓存，由 Git 忽略 |

本轮实验目录布局及可追溯要求见 [实验说明](experiments/README.md)，误差依据见
[路径消融记录](docs/path_ablations.md)。
