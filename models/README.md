# 模型

当前模型使用普通 U-Net、频率 FiLM 和 FSPL 残差输出。每个频段分别生成一张 `1×256×256` 路径损耗图，单位 dB。

| 实验目录 | 模型 profile | 输入通道 | 基础宽度 |
|---|---|---:|---:|
| baseline | frequency_film | 7 | 32 |
| add_los | frequency_los | 8 | 32 |
| add_clearance | frequency_clearance | 9 | 32 |
| add_fresnel | frequency_fresnel | 10 | 32 |
| wider_unet | frequency_wide | 7 | 64 |

基础输入顺序为 `H, tx, dx, dy, dz, log_distance, log_frequency`。
增量通道依次追加 `los, clearance_m, fresnel`；输入计算见 [data/README.md](../data/README.md)。

## 实现

- [frequency_unet.py](frequency_unet.py)：FiLM 条件模型，支持 width 32/64；旧 7 通道权重可继续加载。
- [unet.py](unet.py)：共享 U-Net 卷积、下采样、上采样和跳跃连接。
- [presets.py](presets.py)：各模型的有序输入特征。
- [network.py](network.py)：模型工厂、统一前向接口、FSPL 残差组合及历史轻量模型。

编码器宽度为 `w, 2w, 4w, 8w, 16w`，解码器为 `8w, 4w, 2w, w`，使用 GroupNorm。
FiLM 的 32 维 MLP 接收 `ln(f_hz/1e9)`，生成逐通道 gamma/beta，
默认作用于 bottleneck 和前两个解码层；调制位于最后一个归一化层后、SiLU 前。
层选择键保留历史名称 `bottleneck/decoder_256/decoder_128`，width=64 时实际通道数同步扩大。

三个路径特征版本先构造与基线相同的 7 通道网络，再扩展第一层卷积。
已有参数和 FiLM 参数初始化逐值一致，新增通道权重为零且可学习。
这些版本从相同初始预测器开始训练。容量对照使用 seed=42 独立初始化。
所有模型都从头优化，目录之间不自动继承权重。

输出为 `FSPL + signed_residual_db`，每个网络输出单位为 1 dB；输出保留符号，不裁剪。
DEM 几何、LoS、净空、菲涅耳特征和 FSPL 都是固定计算，训练过程中优化 U-Net 和 FiLM。

## 保留的历史模型

`geometry_residual` 关闭 FiLM，`geometry_fspl_only` 同时关闭频率通道和 FiLM，频率通过 FSPL 进入输出。
`geometry_enabled=false` 保留 H/Tx/频率输入，`use_fspl=false` 采用直接 dB 输出。
路径特征版本要求完整几何和频率输入。

`tiny_unet`、`physics_unet` 及其他历史 profile 继续使用原训练接口和输出定义：
直接头为 `20 + 208×网络输出`，残差头为 `FSPL + 208×网络输出`。
相关配置位于 [configs/](../configs/README.md)。外部 RadioLunaDiff 的三阶段流程见 [审计](../docs/audit.md)。

训练入口和比较约定见 [experiments/README.md](../experiments/README.md)。
