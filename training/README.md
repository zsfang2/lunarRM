# 训练与验证

从仓库根目录运行 `python train.py --data-root /path/to/lunarRM -gpu 0`，默认训练完整模型。
训练入口统一调用本目录中的实现。

- `engine.py`：U-Net 参数优化，每轮结束自动完整验证并保存权重。
- `config.py`：合并默认值、模型选择、JSON 与命令行参数，后者优先。
- `losses.py` / `metrics.py`：有效 mask 内训练损失与双频 RMSE/MAE。
- `checkpoint.py`：保存/读取权重、优化器状态和随机状态，支持 epoch 边界续训。
- `evaluation.py` / `reporting.py`：共用验证与可选分组指标计算。
- `provenance.py`：随训练结果记录代码身份，便于复现。

默认 AdamW、学习率 3e-4、权重衰减 1e-4、余弦调度、MAE、20 轮、batch 16、seed 42。
20 轮为初始预算，收敛情况需结合训练与验证曲线判断。验证在原始 dB 空间进行，各频段先累计有效像素误差，
再计算 RMSE/MAE；两频 RMSE 等权平均用于选取 `best.pt`。

比较模型时保持训练预算和 seed 一致，每次使用独立输出目录。固定物理特征随数据自动处理。完整命令和参数见 [根目录 README](../README.md)。

交互终端使用 tqdm 显示每轮训练/验证的 batch 进度、速度与预计剩余时间。
训练显示本轮平均优化 loss 和学习率；每轮结束打印验证及最佳 RMSE。
完整 JSON 指标仍写入 `metrics.jsonl`，非交互输出只保留每轮摘要。

## 新频率模型的损失与评价

`losses.strict_band_mse`先索引有效像素再计算原始dB²误差，两个频段各自按全部有效像素
求均值，再各乘0.5。空样本允许存在，但任一整频段没有有效像素时返回`loss=None`、
`missing_bands`和`skip_reason`，供后续训练循环跳过并累计无进展次数；不回退为单频或除以208²。
有效预测/标签含NaN/Inf时报错，无效区域不影响loss和梯度。旧`masked_band_loss`保持旧profile语义。

`BandMetrics`以float64累计每频SSE/有效像素数，保留原字段并提供`rmse_415mhz`、
`rmse_5775mhz`、`mean_rmse`。最后一项是两个频段RMSE的等权均值，不是混合像素RMSE。
没有有效像素时对应指标为null，不写0。指标不裁剪原始dB。

`validation_population.json`固化已审计的发布val索引/metadata SHA256、2330个sample_id、
两个频段及4660对身份的摘要。新模型或冻结输入适配器的评价只有匹配该发布源、
恰好遍历全部身份且无重复/遗漏时才标`scope=full`。明确限定样本的官方数据标subset，
非该发布源的夹具标synthetic；样本数恰好相同也不能替代身份/源检查。
`selection_score(report, require_official=True)`要求完整证明；带新validation_contract的
报告即使未显式传入此参数也走严格检查，不能用子集成绩选择正式best.pt。
旧profile仍保持原有选择行为。

`evaluate_model(..., indices=[...])`允许预先指定分层小集合，报告明确为非完整范围。
冻结清单证明身份覆盖，不表示对全部大数组做了内容哈希；数据数组仍使用既有只读/身份约定。
固定预测的NumPy参考与不同batch分区通过1e-8dB检查，GPU模型本身的batch数值差异另行处理。
新训练/预算/step checkpoint仍待实现，不能绕过现有训练guard直接调用旧epoch循环。
