# 共享几何残差与频率FiLM

已实现数据视图、冻结归一化、共享普通U-Net/FiLM、物理dB输出、共同预算训练、
v2步边界恢复、独立加载、完整图/模板导出和配对诊断/计时。真实B/C各2步后恢复1步，
结果限定为固定公开val功能子集。完整可移植命令链见[根README](../README.md)，
最终证据、历史Tiny逐值回归和合成physics兼容核验见[结果记录](results.md)。

| 配置 | 学习型频率条件 | 输出 |
| --- | --- | --- |
| geometry_residual | 第七通道ln(f_hz/1e9) | FSPL + signed residual dB |
| frequency_film | 同一第七通道，另加32维MLP/FiLM | 同上 |
| geometry_fspl_only | 频率通道置零，关闭FiLM；几何残差仍训练 | 同上，频段差仅由FSPL产生 |

普通U-Net宽度为32/64/128/256/512与256/128/64/32，GroupNorm支持batch=1。
B/C共有权重完全相同地初始化；C只新增频率MLP和FiLM投影，不增设独立频段网络或输出头。
零初始化投影使初始FiLM恒等；非零调制与先投影、后MLP的梯度传播已通过测试。
输出没有208倍缩放、ReLU或裁剪，允许负残差。

先生成一次训练统计，随后所有视图只应用冻结值：

```bash
python -m data.normalization --data-root /path/to/dataset \
  --output cache/frequency_train_normalization_v1.json
python train.py --config configs/geometry_residual.json --dry-run --device cpu
python train.py --config configs/frequency_film.json --dry-run --device cpu
python train.py --config configs/geometry_fspl_only.json --dry-run --device cpu
```

新profile未指定执行模式或使用`--dry-run`时只打印完整配置与参数量，不创建运行目录、
不读取训练数据/权重、不探测训练CUDA。`--smoke`明确启动固定子集受预算训练，
`--execute`明确启动正式数据遍历；执行与恢复命令及账本规则见[训练说明](../training/README.md)。
旧profile启动方式保持原义。

可在JSON中设置`geometry_enabled`、`frequency_channel`、`film_enabled`、`use_fspl`、
`film_layers`和`condition_dim`。默认FiLM位置为bottleneck、decoder_256、decoder_128；
也允许decoder_64/decoder_32，未知或重复位置报错。关闭geometry时特征顺序改为H/tx/log_frequency；
关闭frequency_channel只清零该通道，若要关闭所有学习频率条件应使用geometry_fspl_only。
新profile要求双频raw-dB MSE；共同训练循环已接入严格loss与评价覆盖门槛。
B/C解析后的公共配置保持一致。损失按每频全部有效像素求均值后等权，不做208²缩放；
缺任一频有效像素时必须跳过更新并记录原因。

评价输出rmse_415mhz、rmse_5775mhz、mean_rmse、SSE/有效像素数及scope。
正式full范围绑定发布metadata/index身份与固定4660对band/sample_id；官方子集和合成夹具
都不能用于正式best选择。初始模型及实际短训练模型的固定single/multi双频捕获预测
均已与独立NumPy参考核对；模型效果仍仅为功能子集记录。详见[训练说明](../training/README.md)。

可复现只读审计命令：

```bash
python -B -m training.audit --data-root /path/to/dataset \
  --baseline-root /path/to/RadioLunaDiff --output reports/frequency_film/audit.json
```

审计记录数据身份、八项官方逐值读取对照、完整800000行模板映射、原版三个入口的跟踪源码、
导入/权重/数据布局依赖。必需检查无法执行则报告失败并退出非零；A前置不足单独标blocked，
不冒充A训练成功，也不阻断B/C开发。不导入原版训练模块，不覆盖报告或写入源数据/原仓库。
评分来源仍为发布文档公式及项目独立参考测试，未声称调用赛事官方评分实现。

本地短训练记录（2026-10-26）：使用`lunar`环境PyTorch 2.5.1+cu124、H100 GPU0、FP32、
batch 2、seed 42、workers 0。固定train为`00000_00`/`00007_00`，val为`00016_00`/`00124_00`，
均含single/multi及双频。各自原分配50步/300秒保持不变，实际各3次有效更新，
合计6步、3.721143秒训练计时；脚本总墙钟28.374094秒包含启动、验证、保存与证据分析。

| 模型 | 实际更新 | 累计训练秒 | 415 MHz RMSE/dB | 5775 MHz RMSE/dB | 两频均值/dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| B geometry_residual | 2+1 | 1.793638 | 12.612845 | 20.974605 | 16.793725 |
| C frequency_film | 2+1 | 1.927506 | 12.612329 | 20.973988 | 16.793159 |

这些是**四项固定val子集的流程验证指标**，不是完整验证、正式训练结果或FiLM收益结论。
同一预测的float64 NumPy指标参考满足1e-8 dB要求；独立无标签重载预测最大差0 dB。
第2步只读证据与第3步结果保存在`reports/frequency_film/round6_smoke/`，包括命令、退出码、
输入身份、参数/FiLM变化、消费游标、预算、指标和预测数组。共享账本已分配，不能删除重跑；
smoke没有生成best.pt。这里的训练秒数不是单图推理延迟；独立推理计时见下文。

公共`predict.py`已用这两个现有checkpoint完成固定val输入专用预测：每方法4张完整
float32 `(1,256,256)` raw-dB图，附身份/哈希/精度清单；每方法20行乱序小模板按C-order
逐行核对，独立manifest导出与预测时导出的CSV完全相同。FP32、AMP/TF32关闭后，
8张图与先前保存的GPU无标签预测最大差0 dB。证据为
`reports/frequency_film/round7_prediction_final/complete.json`，此前68项训练/预算产物哈希未变。
这次没有增加优化，没有执行全800000行模型预测、隐藏test或上传提交。
首次对照因cuDNN默认TF32设置不同出现最大0.002991 dB差异，已统一精度并保留失败产物；
不将该差异解释为模型改善。公共命令与输出约定见[预测说明](../training/README.md#无标签完整图与模板导出)。

固定配对诊断已生成：`reports/frequency_film/round8_diagnostics/`保存两身份的面板、
Tx行205/219剖面、数值NPZ、共享色标、来源身份、纯state_dict、计时输出和`report.json`。
两频GT与误差按各自mask显示，GT频差及差值剖面按交集；完整预测频差另作明确标注。
图仅展示各3步训练的功能子集，不作正式效果或FiLM改善结论。

实际计时使用lunar PyTorch2.5.1+cu124、共享H100 80GB GPU1、CPU单线程、FP32、AMP/TF32关闭。
batch1，每方法四个固定身份/频段组合，各5次预热/20次测量，CUDA前后同步。
下表延迟合并各方法的80次观测，median/p95单位为ms；大小单位为字节。

| 方法 | 参数量 | 纯state_dict字节 | 训练checkpoint字节 | 网络median/p95 | 原始输入至CPU图median/p95 |
|---|---:|---:|---:|---:|---:|
| B | 7,850,753 | 31,420,206 | 94,769,248 | 7.321 / 8.288 | 15.294 / 16.348 |
| C | 7,911,009 | 31,664,208 | 95,504,144 | 7.514 / 8.371 | 15.340 / 16.459 |

网络输入已在GPU；原始输入路径在每次计时中重算geometry/normalization/FSPL，包含搬运与CPU输出。
磁盘/加载/绘图/CSV另计。此为共享设备上的本次观测，500ms只是原定实验目标，
未做独占环境或跨设备性能保证。batch1新预测相对既有保存图最大差B为0、C为7.6294e-6dB，
不将不同batch/device的浮点差异当作指标归约误差。未追加真实训练；公共诊断命令见
[诊断与计时说明](../training/README.md#固定配对诊断与推理计时)。

数据单位/归一化细节见[data/README.md](../data/README.md)，测试命令见[tests/README.md](../tests/README.md)。
