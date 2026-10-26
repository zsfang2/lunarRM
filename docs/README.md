# 项目文档

当前开发分支为 `feat/frequency-film`，目标为共享 U-Net、三维几何特征、FSPL 残差预测与频率 FiLM。

- [prompt.md](prompt.md)：用户原始项目草稿，内容保持不变。
- [plan.md](plan.md)：已审阅的实施计划、验收标准及用户确认的分支调整。
- [audit.md](audit.md)：数据接口、模板、单位、原版三阶段依赖及实施前核验记录。
- [frequency_model.md](frequency_model.md)：已实现的共享U-Net/FiLM、冻结输入、配置/审计命令及当前边界。

旧 RLDiff 两阶段扩散方案、相关说明和当时的完整工作区代码保存在
`archive/rldiff-before-frequency-film-20261026` 分支，快照提交为 `451f1c7`。
可通过 `git show archive/rldiff-before-frequency-film-20261026:rldiff/README.md` 阅读历史教程。
历史权重、运行报告和本地开发归档继续由 Git 忽略，分支切换不会将这些文件纳入提交。

新方案的代码、短训练和性能结果按 Humanize RLCR 轮次逐步验证；计划中的待实施命令不代表当前已经支持。
