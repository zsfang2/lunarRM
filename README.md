# LunarRM

输入月面地形 DEM、发射机位置和频率，预测完整的 `256×256` 路径损耗图，单位 dB。
模型使用共享 U-Net 和频率 FiLM，输出为 **FSPL + 网络预测的传播残差**。
数据包含 415 MHz 和 5,775 MHz 两个频段；训练使用有效像素 MSE，
验证使用两频有效像素 RMSE 的等权平均，越低越好。

## 1. 安装环境

以下命令从仓库根目录执行，使用 CUDA GPU 训练。

```bash
conda create -n lunar python=3.11 pip -y
conda activate lunar
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## 2. 准备数据

将数据包解压，然后设置数据目录：

```bash
export LUNAR_DATA_ROOT=/path/to/dataset
```

将 `/path/to/dataset` 换成实际目录，其中应包含 `metadata.json`、
`train_index.csv`、`train_hm.npy`、`train_pl415.npy`、`train_pl58.npy`、
`train_mask415.npy`、`train_mask58.npy`，以及对应的 `val_*` 文件。
训练集每频 25,720 项，验证集每频 2,330 项，沿用发布的数据划分。

首次使用时，生成一次训练集归一化统计，后续实验共用：

```bash
python -m data.normalization --data-root "$LUNAR_DATA_ROOT" \
  --output cache/frequency_train_normalization_v1.json
```

已有同一数据集的统计文件时跳过这一步。几何特征和 FSPL 在加载时自动计算。
数据格式及预处理细节见 [data/README.md](data/README.md)。

## 3. 训练模型

也可以直接修改 [train_model.sh](train_model.sh) 顶部的参数，然后运行：

```bash
conda activate lunar
bash train_model.sh
```

脚本当前设置为 FiLM、200 epochs、batch size 32、学习率 3e-4、BF16、seed 42。
修改 `EXPERIMENT`、`GPU_ID`、`EPOCHS`、`BATCH_SIZE`、`LR` 等变量即可调整实验。
`DATA_ROOT` 留空时使用 `data/paths.py` 的默认数据目录；其他机器可在脚本中填写实际路径。
归一化统计沿用上一步生成的文件。输出目录自动包含模型、精度、batch size、学习率及轮数，
也可直接修改 `OUTPUT_DIR`。目录或配套状态文件已存在时，脚本自动追加时间戳，保留旧实验。

训练脚本默认后台运行，关闭终端或断开 SSH 后继续执行。启动时打印 PID、实际输出目录、
日志路径及验证命令；日志保存在 `runs/logs/`，同名 `.pid` 文件保存进程号。
按启动时打印的路径查看日志：

```bash
tail -f runs/logs/实际日志文件.log
```

`Ctrl+C` 退出日志查看，训练继续运行。后台日志包含训练与验证进度和错误信息；
启动后可通过打印的 `ps` 命令确认进程仍在运行。需要前台训练时，将脚本顶部
`BACKGROUND=true` 改为 `BACKGROUND=false`。

也可直接调用 Python 并传入参数。下面在 GPU 0 上训练带 FiLM 的模型，设置 50 个 epoch：

```bash
python train.py --config configs/frequency_film.json \
  --data-root "$LUNAR_DATA_ROOT" \
  -gpu 0 --execute \
  --epochs 50 --batch-size 4 --num-workers 4 \
  --output-dir runs/frequency_film_50ep_seed42
```

每个 epoch 结束后自动运行完整验证，保存最佳权重 `best.pt` 和续训状态 `last.pt`。
终端显示训练与验证进度条；训练条包含当前 epoch、batch 进度、loss、学习率、速度和预计剩余时间。
断点恢复后从最近保存的 batch 位置继续显示。
所有配置默认 seed 为 42。50 个 epoch 是本例设置，训练轮数可根据验证 RMSE 的收敛情况调整。

通常只需要修改以下参数，命令行设置优先于配置文件：

| 参数 | 用途 |
|---|---|
| `--config` | 选择模型，见下表 |
| `--data-root` | 已解压的数据目录 |
| `-gpu 0` | GPU 编号，例如使用第 4 张卡时写 `-gpu 4` |
| `--epochs 50` | 本次实验的总训练轮数 |
| `--batch-size 4` | 按显存调整为 4、8、16 等偶数，保持双频均衡 |
| `--num-workers 4` | 并行加载数据，自动启用持久 worker 和预取；0 表示主进程加载 |
| `--save-every-steps 500` | 可选每 500 个 batch 额外保存；默认只在每轮结束和正常停止时保存 |
| `--output-dir` | 每个实验使用独立目录，保存权重和运行记录 |

默认学习率为 `3e-4`，可通过 `--lr` 修改。默认 FP32；H100 上可添加
`--amp-dtype bfloat16` 开启 BF16，`--amp` 或 `--amp-dtype float16` 开启 FP16。
验证仍使用 FP32。GPU 数据加载自动启用锁页内存和非阻塞搬运。
意外中断会重做最近保存点之后的 batch；保存间隔按实际需要设置。
当前训练器另有默认 24 小时的累计训练时间上限；更长实验可在首次启动时添加
`--max-seconds 604800`（7 天）。续训沿用首次设置的总轮数和时间上限。

对照实验只需替换配置文件和输出目录，保持其他训练设置一致：

| 配置 | 模型 |
|---|---|
| `configs/frequency_film.json` | 几何残差 U-Net + 频率通道 + FiLM，完整方案 |
| `configs/geometry_residual.json` | 几何残差 U-Net + 频率通道，关闭 FiLM |
| `configs/geometry_fspl_only.json` | 几何残差 U-Net，频率仅参与 FSPL 计算 |

在同一代码和环境下恢复中断的训练：

```bash
python train.py --resume runs/frequency_film_50ep_seed42/last.pt --execute
```

模型配置、GPU 和数据路径自动从 checkpoint 恢复。保留该 run 目录和旁边自动生成的
`.budget.json` 及其配套文件，恢复机制详见 [training/README.md](training/README.md)。

## 4. 验证与预测

使用 [evaluate_model.sh](evaluate_model.sh) 评价训练目录里的 `best.pt`：

```bash
bash evaluate_model.sh runs/frequency_film_bfloat16_bs32_lr3e-4_200ep_seed42
```

将目录换成实际训练目录。验证的 GPU、batch size、worker 数、checkpoint 文件名和
结果路径都可以在脚本顶部修改；默认评价完整验证集，输出到 `reports/训练目录名_val.json`。
修改训练脚本的参数或输出目录后，验证时传入对应目录即可。

评价最佳模型，输出完整验证集的逐频 RMSE 和两频平均 RMSE：

```bash
python evaluate.py --checkpoint runs/frequency_film_50ep_seed42/best.pt \
  --data-root "$LUNAR_DATA_ROOT" --device cuda:0 \
  --output reports/frequency_film_50ep_seed42_val.json
```

生成验证集的完整路径损耗图：

```bash
python predict.py --checkpoint runs/frequency_film_50ep_seed42/best.pt \
  --data-root "$LUNAR_DATA_ROOT" --split val --device cuda:0 \
  --output-dir reports/frequency_film_50ep_seed42_maps
```

预测结果为 float32 NPY 文件，`manifest.json` 记录样本和频段对应关系。
预测只需 DEM、Tx 和频率，归一化参数从 checkpoint 加载。
可添加 `--sample-ids 00016_00 00124_00` 只预测指定样本；
添加 `--template "$LUNAR_DATA_ROOT/sample_submission.csv"` 可同时导出 CSV。
本地模板来自公开验证集，用于检查提交格式；当前数据目录尚无独立测试集。

## 文件结构与实验进展

| 位置 | 内容 |
|---|---|
| [data/](data/README.md) | 数据路径、加载、几何特征和归一化 |
| [models/](models/README.md) | U-Net、FiLM 和输出组合 |
| [configs/](configs/README.md) | 模型选择与训练超参数 |
| [training/](training/README.md) | 训练、损失、指标、恢复和预测实现 |
| `train.py` / `evaluate.py` / `predict.py` | 训练、验证、预测入口 |
| [train_model.sh](train_model.sh) / [evaluate_model.sh](evaluate_model.sh) | 顶部可编辑参数的训练、验证脚本 |
| [docs/](docs/README.md) | 方案、模型说明与实验结果 |
| [tests/](tests/README.md) | 开发回归测试 |
| `runs/` / `reports/` / `cache/` | 本地权重、结果和统计文件，由 Git 忽略 |

新方案已实现并完成短训练、恢复、预测和导出验证，正式训练及完整验证性能待测。
历史 Tiny U-Net 的完整验证集两频平均 RMSE 为 **6.347514 dB**。
原版 RadioLunaDiff 已完成兼容性审计，训练仍缺辅助数据、权重及接口适配。

模型原理见 [模型教程](docs/frequency_model.md)，实际测量和开发验证记录见
[实验结果](docs/results.md)，原版依赖见 [数据与兼容性审计](docs/audit.md)。
