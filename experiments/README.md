# 分版本消融实验

各版本独立保存 `config.json`、`train.sh` 和 README，共用 `data/`、`models/`、`training/`。
这样可以从目录看清实验差异，同时统一数据划分、损失、增强和指标计算。

```text
experiments/
  settings.sh              公共训练与存储参数
  run.sh                   公共运行入口
  benchmark_paths.sh       无特征缓存的 CPU/GPU 端到端测速
  diagnostic_samples.json  固定可视化样本
  baseline/                7 通道，width 32
  add_los/                 8 通道，增加视距
  add_clearance/           9 通道，增加连续净空
  add_fresnel/             10 通道，增加菲涅耳净空比
  wider_unet/              7 通道，width 64
```

## 运行顺序

1. 按根 README 安装环境，准备数据和基础归一化文件。
2. 修改 [settings.sh](settings.sh)。路径缓存和权重可分别放在空间充足的磁盘，原始数据目录保持只读。
3. `GPU_ID=0 bash experiments/benchmark_paths.sh`：核对 GPU 路径特征与 CPU 参考，测量完整单图推理时间。
4. 确认时间预算后，`bash experiments/run.sh add_los prepare` 准备 train/val 缓存及训练统计。中断后重新运行会复用完整条目。
5. 逐个运行各目录的 `train.sh`。每个任务默认后台执行并自动评价最佳权重。
6. 用 `python -m training.compare` 汇总已完成的评价目录。

`prepare` 显示按地图计数的进度条，只读取 DEM、索引、元数据。两个频段和所有 D4 增强
共用一份原始朝向的路径数据。缓存未压缩上界约 14 GiB，实际 NPZ 压缩大小依地形而变。
连续净空和菲涅耳比值采用训练集 RMS 缩放，保留符号、不减均值、不裁剪。LoS 为 0/1。
三项输入均可在推理时从 DEM、Tx、频率计算。

## 推理耗时

依照讨论中提供的官方答复，本项目将依赖当前 DEM、Tx、频率的特征计算纳入每图推理耗时。
训练缓存只用于提高训练吞吐。正式计时采用单图、无样本特征缓存的流程：
内存中的原始输入 → 几何与路径计算 → 归一化 → 网络 → CPU 路径损耗图。
包含必要的 CPU/GPU 传输，并在计时边界同步 CUDA。磁盘读取、模型加载和 CUDA 初始化单独处理。
该本地边界仍需与比赛最终执行环境核对。

```bash
GPU_ID=0 bash experiments/benchmark_paths.sh

# 可选：使用已训练基线权重；新增结构仍只测未训练架构。
GPU_ID=0 BASELINE_CHECKPOINT=runs/已有基线目录/best.pt \
  bash experiments/benchmark_paths.sh
```

脚本在前台显示地图进度和各版本耗时，不启动训练、不生成全量路径缓存。
默认比较 baseline、add_los、add_clearance、add_fresnel，六张地图沿用固定诊断清单。
GPU 路径计算保留 1 m 采样、双线性地形插值、双精度几何和天线高度约定；
结果转为 FP32 输入模型，网络使用 FP32 并关闭 TF32。CPU 路径作为数值参考。

`benchmark_paths.sh` 顶部可调整 `WARMUPS=5`、`REPEATS=20`、`CPU_REPEATS=3`、
`PROFILE_CHUNK_SIZE=4096` 和 `PROFILE_DTYPE=float64`。CPU 完整路径较慢，默认重复三次、预热一次。
`--experiments baseline add_fresnel wider_unet` 可选择要测的版本，`--samples-file` 可换验证样本清单。
`PROFILE_DTYPE=float32` 可用于单独的精度/速度对照；报告会记录连续特征误差和 LoS 翻转像素数。

没有训练路径统计时，工具显式以单位尺度执行新增通道缩放，只用于结构测速，
不会生成训练归一化文件或报告预测精度。有正式路径统计时自动使用 `PATH_NORMALIZATION`。
训练完成后仍需用实际 checkpoint、实际输入适配器重测准确率与耗时。
`predict.py --profile-backend torch --device cuda:0 --batch-size 1` 已接入同一无缓存适配器，
从 checkpoint 读取正式训练统计，逐图重新生成路径通道；该入口不接受 `--cache-dir`。

结果目录包含 `README.md`、`metrics.json`、`per_map.csv` 和 `latency.png`。
记录每次耗时、P95、最大值、数值差异、代码和数据身份；少量地图用于判断可行性，
正式提交前应扩大地图与 Tx 覆盖范围，并在比赛要求的设备上复测。

## 公平比较约定

- 使用同一发布划分、seed=42、200 epochs、batch size=32、AdamW、lr=3e-4、weight decay=1e-4、余弦调度。
- 使用同样的增强、双频均衡 batch、有效像素 MSE、BF16 训练和 FP32 评价。
- 每轮验证全部 4,660 项，用两频 RMSE 等权平均选择最佳权重。比较时同时查看两频和困难区域指标。
- 增量实验共享基线的已有参数初始化；新增输入的卷积权重从零开始，可正常获得梯度。width=64 使用同一 seed 单独初始化。
- 新增通道的缩放只由训练输入拟合，基础 7 通道的缩放与当前基线完全相同。
- 每次从头训练，三个增量版本之间不继承已训练权重。容量对照保持基线输入。
- 初轮固定训练预算，再结合曲线检查收敛。若修改某组 batch size、学习率或轮数，应对对照配置做同样修改。
- 固定 PNG 样本来自先前基线的中等、P90、最差样本；后续版本沿用同一身份、频段和色标。它们用于配对观察，整体指标仍来自完整验证集。

`config.json` 描述模型差异，公共超参数来自 `settings.sh`，追加的 Python 命令行参数优先。
运行时的最终配置保存在 `run.json` 和 checkpoint 中。`comparison.csv` 标出训练控制项差异，
比较前还应核对代码版本和完成状态；不同版本的训练代码变更可通过 Git 审查。

## 结果结构

```text
runs/ablations/add_los/<时间与参数>/
  run.json                 实际设置、Git 状态、源码摘要、参数量
  best.pt                  完整验证选出的最佳权重
  last.pt                  恢复训练所需的完整状态
  metrics.csv              每轮训练 MSE、验证 RMSE/MAE、下一轮学习率
  result.json              停止原因和累计训练量
  evaluation/
    README.md              结果索引
    metrics.json           整体与分区域统计、权重及代码身份
    per_map.csv            每张图的 RMSE、MAE、偏差
    learning_curve.png     训练和验证曲线
    diagnostic_overview.png
    regions_by_band.png
    fresnel_regions.png
    <频段>_<样本>.png/.npz 固定样本图和对应原始数值
```

已有实验目录保持独立。评价输出目录已经存在时，可追加 `--output-dir reports/另一个目录`。
`metrics.csv` 的训练 MSE 是各 batch loss 的算术平均，适合观察优化趋势；
验证 RMSE 使用每频全部有效像素的 SSE/像素数，再等权平均两频 RMSE。
路径区域指标使用每个输入样本 1,024 个固定抽样像素，定义与先前诊断一致。

## 复用已训练基线

已有基线不需要重新训练即可生成同格式结果：

```bash
python -m training.error_analysis --checkpoint runs/已有基线目录/best.pt \
  --device cuda:0 --batch-size 16 --workers 4 \
  --examples experiments/diagnostic_samples.json --output-dir reports/ablations/baseline

python -m training.compare \
  --reports reports/ablations/baseline runs/ablations/add_los/实际训练目录/evaluation \
  --output-dir reports/ablations/comparison
```

历史基线没有 `metrics.csv` 时，重新评价仍会产生区域统计和 PNG；该次结果不生成训练曲线。
单独续训沿用保存的配置和原代码版本；切换分支或修改实现后应先核对对应的 Git 提交。
历史工作区已在 `feat/frequency-film` 的 `9b33c35` 保存，本轮工作位于 `feat/path-clearance-ablations`。
