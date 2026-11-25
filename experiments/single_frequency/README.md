# 单频路径损耗消融

各组从相同随机种子独立训练 Clearance-W64。一次网络调用中的每个样本只提供一个频率，输出一个 dB 通道。训练采样器按 Tx–DEM 配对，两频共用空间增强。默认每步 16 对（32 张单频图），学习率 3e-4，200 轮余弦计划。

四项改动分别对应月面地图的边界跳变、遮挡区频差、缺测邻域和高分辨率解码能力。[问题分析与设计依据](../../docs/single_frequency_pathloss_design.md)

| 组名 | 与 control 的差异 | 推理计算 |
|---|---|---|
| control（逐像素对照组） | 在有效像素上比较预测和真实路径损耗，按频段等权平均平方误差 | W64 |
| edge（跳变监督组） | 保留 control 的全部设置，对真实损耗相差至少 5 dB 的有效水平、竖直邻居，加上 0.05 倍有符号差分 MSE | W64 |
| delta | 在两频掩码交集增加 0.10 倍额外频差 MSE | W64 |
| edge-delta | 同时启用 edge、delta | W64 |
| gap | 距无效像素 ≤2 像素的有效格点权重为 2，其余为 1，逐频归一 | W64 |
| refine | 最后一级解码器后加入零初始化的全分辨率残差块 | W64 加 2,192 个权重 |

### 训练与复现

两组都从相同随机初始化独立训练，输入同一类 Tx、DEM 和单个频率，各输出一张图。例如相邻两格的真值是 100、112 dB，模型预测 103、107 dB：两组都计算各格的预测误差。跳变监督组还比较预测的 +4 dB 与真实的 +12 dB，给跨越边界的 8 dB 幅度误差单独提供训练信号。

各组最多训练 200 轮，每个完整轮结束后用官方验证集两频等权平均 RMSE 选模。严格创新低就保存 `best.pt` 并重置早停计数；连续 30 个完整验证轮没有新低则停止。可统一用 `--early-stopping-patience N` 修改，0 表示关闭。最终比较各组各自的 `best.pt`，并记录最佳轮次、两频 RMSE 与均值；这些字段在 `result.json` 的 `best_validation` 中。固定轮次只用于观察曲线，`last.pt` 用于断点续训。

从仓库根目录运行。路径剖面与训练集归一化沿用净空组。新数据目录的准备步骤见[路径特征说明](../../docs/path_ablations.md)。先比较 control、edge，再比较 delta、edge-delta。gap 与 refine 分别和采用相同损失的对照比较。

```bash
bash experiments/single_frequency/run.sh control --dry-run
bash experiments/single_frequency/run.sh control --execute --device cuda:7 --amp-dtype bfloat16
bash experiments/single_frequency/run.sh edge --execute --device cuda:7 --amp-dtype bfloat16
```

每组默认写入 `runs/single_frequency/<组名>/`。独立种子或叠加消融需指定独立的 `--output-dir`。例如在 edge 对照上添加局部残差块，使用 `run.sh edge --decoder-refinement --output-dir runs/single_frequency/edge-refine` 并传入相同执行参数。使用 `python train.py --resume <运行目录>/last.pt --execute` 恢复原组的训练设置、采样进度及优化器。指标、最优权重和最新权重分别在 `metrics.csv`、`best.pt`、`last.pt`。包含非零辅助监督的训练批在 checkpoint 的 history 中保留各损失分量的 dB²。

### 评估同一批 Tx 与 DEM

```bash
python -m experiments.single_frequency.evaluate \
  --run-dir runs/single_frequency/edge --device cuda:7 \
  --cache-dir cache/path_profiles --pairs-per-batch 4 \
  --time-requests --output runs/single_frequency/edge/comparison.json
```

默认评估完整验证集。选项 `--limit-pairs 2` 可用于接入检查。报告给出逐频及等权平均 RMSE、窄净空边缘 RMSE、遮挡区与开阔区的频差 RMSE、缺测邻域内外和与边缘交叉的误差。跳变统计保留同轴、同方向的原位及 ±2 像素精确率、召回率、原位命中幅度与平坦区假跳变率。所有验证 RMSE 均按原始有效像素统计。可选计时从内存中的原始 Tx、DEM、单个频率重算几何，按六个固定请求汇总中位数、P95 和实测最大延迟，记录设备和各次测量值。

### 比赛单图调用

常驻接口一次加载权重，之后每个请求只计算目标频率。Tx 为从零开始的行、列，DEM 为以米为单位的 256×256 数组，支持 415000000 和 5775000000 Hz。

```python
from training.prediction import SingleFrequencyPredictor

predict = SingleFrequencyPredictor("runs/single_frequency/edge/best.pt", device="cuda:7")
pathloss_db = predict(tx=(row, col), dem=dem_m, frequency_hz=415_000_000)
```

对于发布索引中的样本，也可直接导出一张图。

```bash
python predict.py --checkpoint runs/single_frequency/edge/best.pt \
  --split val --sample-ids 04457_11 --frequency-hz 415000000 \
  --device cuda:7 --profile-backend torch --output-dir runs/single_frequency/pred_04457_11_415
```
