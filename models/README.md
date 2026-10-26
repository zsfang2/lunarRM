# 模型

当前B/C共用七通道几何输入、普通U-Net主干和原始dB残差输出：

| 名称 | 学习型频率条件 | 执行 |
|---|---|---|
| `geometry_residual`（B） | 第七通道ln(f_hz/1e9) | 默认检查，显式`--smoke`或`--execute`优化 |
| `frequency_film`（C） | 同一通道 + 频率MLP/FiLM | 与B共用数据/循环/预算规则 |
| `geometry_fspl_only` | 关闭频率通道和FiLM，保留几何残差 | 解析频率对照，尚未实际训练 |

下面是保留兼容的旧profile，继续使用旧训练入口语义及v1 checkpoint：

| 名称 | 含义 |
| --- | --- |
| `physics_unet` | 旧物理特征模型：自动构造物理/地形输入，用轻量 U-Net 预测相对 FSPL 的路径损耗残差 |
| `tiny_unet` | 基础模型：轻量 U-Net 根据高度、发射机位置、频段直接预测路径损耗 |

旧profile只有U-Net可训练；C另外训练MLP/FiLM。固定特征计算和输出组合自动执行。
旧`physics_unet`使用11通道输入，输出`FSPL + 208 × 网络输出`，单位dB。
它不是外部RadioLunaDiff三阶段A。历史Tiny权重的基线/当前数值对照已通过；
physics使用基线生成的临时合成v1权重验证兼容，未声称已训练physics成绩。

[network.py](network.py) 包含轻量 U-Net 和输出组合；[unet.py](unet.py) 是普通 U-Net 容量对照。
[presets.py](presets.py) 定义模型所需特征和输出方式。

`network.compose_pathloss_db` 提供新频率模型的输出契约：`FSPL + signed_residual_db`，
每网络单位为1dB，不使用ReLU或裁剪；关闭FSPL时直接输出dB。
[frequency_unet.py](frequency_unet.py) 已接入共享普通U-Net与可选FiLM，
编码器32/64/128/256/512、解码器256/128/64/32，使用原ConvBlock/UpBlock与GroupNorm。
FiLM在所选block的最后一个归一化层后、SiLU前调制；默认bottleneck、decoder_256、decoder_128，
32维MLP输入ln(f_hz/1e9)，gamma/beta投影零初始化。共有权重先在相同seed的局部随机状态下创建，
之后才创建C专有MLP和投影，B/C共有参数逐值相同。

新配置为`geometry_residual`、`frequency_film`、`geometry_fspl_only`。最后一种仍保留可训练
几何残差，关闭频率通道与FiLM，最终频段差只来自FSPL；不是纯FSPL无网络模型。
`geometry_enabled=false`使用H/tx/log_frequency三通道并保存不同签名，`use_fspl=false`改为直接dB头。
`models.network.forward_batch`统一传入显式Hz及可选baseline。新profile已经接入共同
`frequency_engine`、持久预算及v2 consumed-batch恢复/独立推理，默认仍只做配置检查。
精确恢复要求训练源码/配置/环境身份匹配；推理可重放已验证的旧smoke权重。
详见[频率模型](../docs/frequency_model.md)与[结果记录](../docs/results.md)。
现有旧模型仍使用上述208倍输出定义，不改变旧权重含义。

## 可选对照

以下对照用于分析各项设计的贡献，可按实验目标选用。

| 名称 | 含义 |
| --- | --- |
| `unet` | 普通 U-Net，直接预测 |
| `fspl_residual` | 基础输入加入 FSPL，预测残差 |
| `fspl_direct` | 与上项相同输入，改为直接预测 |
| `geometry_unet` | 残差模型加入相对位置、高差、坡度与曲率代理 |
| `physics_unet_no_los` | 完整模型去掉 LoS 输入 |
| `physics_unet_no_fresnel` | 完整模型去掉 Fresnel 输入 |
| `physics_unet_no_curvature` | 完整模型去掉曲率代理 |
| `physics_unet_direct` | 完整特征，改为直接预测 |
| `physics_unet_mse` | 完整模型改用 MSE 损失 |
| `physics_unet_alpha01` / `physics_unet_alpha05` | NLoS 损失加权系数 0.1 / 0.5 |
| `fspl` | 解析 FSPL，无需训练，只评价 |

`physics_unet_mae` 与 `physics_unet_alpha0` 均等同默认完整模型，可复用同一次运行结果。
老版本数字编号仅在读取已有配置/checkpoint 时兼容；新文档与输出使用描述性名称。

```bash
python evaluate.py --experiment fspl --data-root /path/to/lunarRM --device cpu --output reports/fspl-val.json
```
