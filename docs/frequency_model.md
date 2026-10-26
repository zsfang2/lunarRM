# 共享几何残差与频率FiLM

当前已实现数据视图、冻结归一化、共享普通U-Net/FiLM、物理dB输出及配置工厂。
共同预算训练、v2步边界续训及独立加载已接入；真实短训练、完整预测导出和诊断尚在实施中，
不把合成夹具训练或随机初始前向当真实训练成绩。
旧Tiny/physics模型及checkpoint定义保持兼容。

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
都不能用于正式best选择。已用固定未训练模型的真实single/multi双频子集核验指标参考，
这是计算正确性检查，不是短训练成绩或性能改善证据。详见[训练说明](../training/README.md)。

可复现只读审计命令：

```bash
python -B -m training.audit --data-root /path/to/dataset \
  --baseline-root /path/to/RadioLunaDiff --output reports/frequency_film/audit.json
```

审计记录数据身份、八项官方逐值读取对照、完整800000行模板映射、原版三个入口的跟踪源码、
导入/权重/数据布局依赖。必需检查无法执行则报告失败并退出非零；A前置不足单独标blocked，
不冒充A训练成功，也不阻断B/C开发。不导入原版训练模块，不覆盖报告或写入源数据/原仓库。
评分来源仍为发布文档公式及项目独立参考测试，未声称调用赛事官方评分实现。

数据单位/归一化细节见[data/README.md](../data/README.md)，测试命令见[tests/README.md](../tests/README.md)。
