# 项目文档

初次了解比赛数据，可从以下两篇读起。

1. DEM 的来源、Tx 与 Rx 的几何、射线追踪参数、缺测处理和评分。[月面路径损耗数据集说明](lunar_dataset_overview.md)
2. 固定地形换 Tx、同位置换频率、窄净空误差、模型消融与射线复核。[本地实验与数据特性判断](lunar_dataset_findings.md)

项目在频率 FiLM 基础上提供路径特征、单频训练监督与解码器容量的消融对照。
从[根README](../README.md)运行可移植命令；实际功能子集、计时及未运行范围见下方结果记录。

- 在同一批月面接收面元上追踪每 Tx 40 亿个方向，核对两个频率的直达分量、额外频差和发布图差额。[逐点射线对照](lunar_rt_face_audit.md)
- 根据请求频率定位深衰减区域，用折外概率训练校正地图，并与固定直达下界做同容量对照。[训练与单频推理](../experiments/deep_attenuation/README.md)
- [月面路径损耗图的生成与物理约束](lunar_power_generation.md)给出直达面积积分的实测偏差、单频路径的生成与功率累加、按 RT 事件核验分量的方法，并保留损耗分区作为精度对照。
- [月面数据、两阶段论文与 Tx–DEM 配对误差](lunar_dataset_methods_tx_dem.md)汇总了仿真和缺测设定、固定地形换 Tx 的实测结果、地平线角裕量对照及下一轮模型验证设计。
- [path_ablations.md](path_ablations.md)：200 epoch 基线误差分析及本轮消融依据。
- [单频路径损耗消融](../experiments/single_frequency/README.md)包含六个训练组的运行命令、分区评估和比赛单图调用示例。
- [prompt.md](prompt.md)：用户原始项目草稿，内容保持不变。
- [plan.md](plan.md)：已审阅的实施计划、验收标准及用户确认的分支调整。
- [audit.md](audit.md)：数据接口、模板、单位、原版三阶段依赖及实施前核验记录。
- [frequency_model.md](frequency_model.md)：模型/冻结输入、训练与预测语义、配对诊断和实际成本。
- [results.md](results.md)：最终A/B/C状态、范围/预算/逐频指标、历史兼容回归、命令/退出码及证据限制。

旧 RLDiff 两阶段扩散方案、相关说明和当时的完整工作区代码保存在
`archive/rldiff-before-frequency-film-20261026` 分支，快照提交为 `451f1c7`。
可通过 `git show archive/rldiff-before-frequency-film-20261026:rldiff/README.md` 阅读历史教程。
历史权重、运行报告和本地开发归档继续由 Git 忽略，分支切换不会将这些文件纳入提交。

原始`plan.md`是冻结的规划快照，其中“待实施”文字保留历史语境；当前支持的接口以根README和模型教程为准。
原版`audit.md`正文保留Round0审计快照，当前状态由`results.md`集中说明。
