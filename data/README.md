# 数据加载

默认目录在 [paths.py](paths.py) 的 `DEFAULT_DATA_ROOT` 中设置；也可用训练参数 `--data-root` 覆盖。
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
