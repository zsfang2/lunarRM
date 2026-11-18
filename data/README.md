# 数据加载

默认目录在 [paths.py](paths.py) 的 `DEFAULT_DATA_ROOT` 中设置；也可用环境变量 `LUNAR_DATA_ROOT` 或训练参数 `--data-root` 覆盖。
通过 `--data-root /path/to/lunarRM` 指向已解压的数据集目录，所有数组以只读方式加载。

支持以下官方合并格式（train 和 val 各一套）：

```text
train_index.csv
train_hm.npy
train_pl415.npy
train_pl58.npy
train_mask415.npy
train_mask58.npy
```

也支持 `train/index.csv`、`train/hm.npy` 等分目录布局。
索引通过 `hm_row` 关联去重地形；mask 为打包布尔有效区域，不可用 `PL == 145` 替代。
数组需为已解压的 NPY；加载器不直接读取 ZIP。

数据包含 DEM、发射机索引、415/5775 MHz 路径损耗和有效 mask。
每图 256×256、1 m/pixel；train 每频 25,720 项，val 每频 2,330 项。
内部频段键为 `415` 和 `58`。当前没有独立 test。

[loader.py](loader.py) 负责读取与特征组装，自动按模型配置计算所需输入；
[features.py](features.py) 为固定物理/几何计算，无可训练参数。
训练和验证自动调用同一特征流程。GT 与有效 mask 用于计算损失和评价指标。
[transforms.py](transforms.py) 管理归一化与训练增强，验证不增强。
可通过 `--cache-dir cache/physics` 启用固定特征缓存。

新频率模型的数据基础提供 `LunarInputDataset(root, split)` 和
`LunarGeometryDataset(root, split)`，均从 `data.loader` 导入。前者只打开 metadata、
索引和 DEM，可读取没有 PL/mask 的 train/val/test 输入；后者显式添加原始 dB 标签和
big-endian 有效 mask，拒绝监督 test。两频使用同一索引行对应样本，不按文件名重排。
输入身份 `input_identity` 与 `supervision_identity` 分离；如其他划分索引存在，
构造时检查 terrain/sample 交集。数组只读 mmap，返回值为独立副本。

[geometry.py](geometry.py) 按栅格局部 x=col、y=row 计算六通道 `raw_geometry`：
`H, tx, dx, dy, dz, log_distance`。空间量以米表示，dz 含 Rx/Tx 天线高差，
log_distance 为自然对数 ln(d/1m)，距离下限 0.001 m；不对发布数组重复 flipud。
数据项还提供 `distance_m`、真实 `frequency_hz`（415e6/5775e6）和 `log_frequency`。
增强先共同变换 DEM/Tx/标签/mask，再重算向量；默认 seed=42，`set_epoch` 可同步持久 worker。
有效位置的非有限标签报错，无效区允许 NaN/Inf，损失层必须先选有效像素再运算。

这些原始视图通过 [normalization.py](normalization.py) 的 `NormalizedDataset` 接入冻结
归一化及七通道拼接。`dataset_from_config`已为新模型选择该适配，`input_only=True`支持
无标签视图，并接受从checkpoint重建的`normalization`对象。旧 `LunarDataset` 及其入口保持兼容。
数据与几何检查见 [tests/README.md](../tests/README.md)。

## 冻结训练归一化

```bash
python -m data.normalization --data-root /path/to/dataset \
  --output cache/frequency_train_normalization_v1.json
```

此命令只扫描train输入，不读PL/mask、不训练，拒绝覆盖已有统计文件或写入数据根目录。
stdout记录统计文件身份、样本数与预处理耗时；stderr显示进度。已有文件通过
`FrozenNormalization.from_file(path)`加载，不自动重新拟合。可将`to_dict()`嵌入checkpoint，
推理通过`FrozenNormalization(artifact)`重建，无需读取train文件。

每个terrain/Tx扫描一次（单频共享几何），每个像素等权；按sample_id排序，使用float64几何、
补偿平方和与分块Welford方差。H除以496并裁剪至[0,1]，Tx保持one-hot，dx/dy/dz除以训练RMS，
ln距离减训练均值并除以标准差；除H外不裁剪。精确零尺度替换为1并在artifact记录。
第七通道广播ln(f_hz/1e9)。输出`features`为float32，`raw_geometry`保留原值。
artifact包含版本、算法、单位/顺序、天线/网格/距离下限、训练输入身份、样本清单、像素计数、
统计及策略；应用时拒绝重复归一化和物理配置不符。包装Dataset时验证当前磁盘输入身份，
`validate_inputs()`供训练/恢复启动边界复核，`set_epoch()`也会复核；不依赖旧Dataset的身份快照。
不会在每个像素/样本处重复哈希全索引；数据根在运行期间仍须保持只读。

```python
from data.loader import LunarInputDataset, LunarGeometryDataset
from data.normalization import FrozenNormalization, NormalizedDataset

norm = FrozenNormalization.from_file("cache/frequency_train_normalization_v1.json")
train = NormalizedDataset(LunarGeometryDataset("/path/to/dataset", "train", augment=True), norm)
val = NormalizedDataset(LunarGeometryDataset("/path/to/dataset", "val"), norm)
inputs = NormalizedDataset(LunarInputDataset("/path/to/dataset", "val"), norm)
```

三种路径使用同一冻结参数。`baseline_db`从未归一化的`distance_m`与真实Hz计算，
不依赖归一化的几何或任何标签。新模型使用1dB/网络单位的有符号残差组合，旧模型208倍头保持原义。

## 路径特征与共享缓存

[path_features.py](path_features.py) 提供三个增量输入：

| 通道 | 物理含义 | 模型输入缩放 |
|---|---|---|
| los | Tx–Rx 直线的内部采样点是否全部高于地形 | 0/1 |
| clearance_m | 直线高度减地形高度的沿途最小值 | 除以训练集 RMS，保留正负号 |
| fresnel | 沿途最小的净空 / 第一菲涅耳区半径 | 除以双频等权训练 RMS，保留正负号 |

路径只用 DEM 和天线几何计算。Tx/Rx 离地高度读取元数据，当前为 3 m / 1 m；
水平采样间隔不超过 1 m，DEM 双线性插值，排除路径端点。
没有内部采样点的短路径设为 LoS，连续净空及菲涅耳比设为 0。
菲涅耳半径使用 `sqrt(lambda × 三维距离 × t × (1−t))`。

缓存只存未增强的连续净空和 1 GHz 参考菲涅耳比，LoS 由净空符号得到，
实际频率的比值为参考值乘 `sqrt(f/1 GHz)`。二者作为标量图随训练的旋转、翻转同步变换；
原有 dx/dy 等向量仍由变换后的 DEM/Tx 重算。
缓存身份包含 DEM 内容摘要、Tx、天线/网格设置、路径采样步长及算法版本。
缓存使用原子写入，完整条目可复用；与目标、mask、频段及增强编号无关。

```bash
python -m data.path_features --data-root /path/to/dataset \
  --cache-dir /path/to/profile_cache \
  --normalization-file cache/frequency_train_normalization_v1.json \
  --output cache/path_train_normalization_v1.json --workers 4
```

准备过程生成 train/val 缓存，只有 train 参与统计，所有像素参与且两频等权。
原基础 7 通道统计原样保留，新增 `path_statistics` 嵌入冻结归一化文件和 checkpoint。
推理可独立重建通道，无需重新读取训练集或外部归一化文件。
缓存缺失时按需计算，正式训练前推荐一次性准备以获得稳定吞吐。

`torch_profiles.py` 提供无缓存的 Torch 路径计算，可在 CUDA 上执行。算法保留同样的
1 m 内部采样、双线性地形插值、天线高度与三维菲涅耳距离；默认调用使用 float64，
在追加输入通道前转换为 float32。`training.benchmark.prepare_from_memory` 可选择
`profile_backend="torch"` 与 `profile_device="cuda:0"`，从原始输入重新生成通道。
常规 Dataset 仍使用 CPU 参考与训练缓存。GPU 计算和缓存读取是不同的执行入口，
推理性能报告必须包含所选入口每张地图所需的特征计算。测速命令见
[experiments/README.md](../experiments/README.md#推理耗时)。
实际预测可使用 `predict.py --profile-backend torch --device cuda:0` 调用同一适配器，
无需外部缓存或训练归一化文件，正式统计从 checkpoint 读取。
