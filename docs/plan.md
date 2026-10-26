# 月面双频路径损耗：共享几何残差 U-Net 与频率 FiLM 实施计划

## Goal Description

依据 [prompt.md](prompt.md)，在现有 LunarRM 工程中实现共享双频预测器：
三维几何输入 → 共享 U-Net → 频率 FiLM → dB 残差 → 与 FSPL 相加得到完整路径损耗图。
交付数据审计、可复现配置、受预算限制的短训练、独立验证、无标签推理、诊断图和运行说明。
计划已完成 gen-plan 审阅；本次按用户要求将历史方案归档并在干净分支启动后续实施。

### 分支与文档位置调整（2026-10-26）

用户要求将旧 RLDiff 方案保存在归档分支，并在新的干净分支继续 Humanize。
当前完整历史快照为 `archive/rldiff-before-frequency-film-20261026`，提交 `451f1c7`。
新分支为 `feat/frequency-film`，从 `main` 的 `a4af3b4` 建立；原始草稿逐字复制为 `docs/prompt.md`，
本计划位于 `docs/plan.md`。旧 RLDiff 源码、配置和教程在归档分支保留，新分支不包含旧 `rldiff/` 包。
已有 `runs/`、`reports/` 和本地归档不移动，不纳入 Git；原始数据和 RadioLunaDiff 仓库不变。
下文旧 RLDiff 的保留要求通过归档分支满足，新分支只要求兼容原有 Tiny U-Net/physics_unet。

### 已确认的设计与范围

- A 保留用户指定的 RadioLunaDiff 三阶段流程（K² → PMNet → 残差扩散）。本轮只做兼容性审计，缺失前置条件明确列出；不以另一个 U-Net 或单独 PMNet 冒充 A。
- B、C 均采用 **7 通道**：6 个基础/几何通道加 1 个频率通道；C 额外启用 FiLM。该选择经用户确认，替代草稿中 C 为 6 通道的描述。
- B/C 为一次训练完成的确定性预测器；本轮不为其加入 K²、扩散、ASPP、attention、梯度损失或双频配对损失。
- 新分支保留现有 Tiny U-Net、physics_unet 及 checkpoint 兼容性；旧 RLDiff 两阶段扩散实现通过上述归档分支保留。新实验使用描述性名称，避免复用旧 checkpoint 格式含义。
- 训练、采样及示例 seed 为 **42**；官方已经发布的划分直接读取，保留其原始生成 seed=2027 的来源记录，不重新划分数据。
- 100 个优化步或 10 分钟是草稿规定的短训练上限。为控制首次实施成本，按 **B/C 短训练合计最多 100 步、训练墙钟累计最多 600 秒**执行，先达到者停止；默认各分配最多 50 步、300 秒，节余不自动扩展。
- 图像大小、单位、mask 和指标公式是正确性要求；32 起始通道、32 维频率嵌入是初始配置。RMSE 降低、显存和耗时按实测报告，不设未经用户指定的提升门槛。沿用此前确认，500 ms/图记录为实验目标，不作为代码交付硬门槛。
- 长时间正式训练只提供显式命令，本轮不自动启动；不进行提交上传或远程推送。按用户授权完成分支归档，并按 RLCR 要求进行本地轮次提交。

### 规划阶段的本地审计依据

审计日期：2026-10-25。工程 HEAD 为 `a4af3b4`；用户指定的 RadioLunaDiff HEAD 为 `b7014f2`。
规划时工作区中的旧 RLDiff 代码与文档已于 2026-10-26 完整提交到上述归档分支。输入草稿 SHA-256：
`e7bbadec9c0dc5a64634a052870bff01afdff5b979335d233adb8fc294c972f2`。

| 检查项 | 已观察到的事实 | 对实施的影响 |
| --- | --- | --- |
| 官方数据接口 | 数据目录 `lunar_dataset.py` 提供 `LunarRadioMapDataset`，支持 `normalize=False`、`band="both"`、`return_mask`、`return_name` | 作为加载适配的对照；原始 dB 不能经默认裁剪归一化后再冒充原值 |
| 合并数组 | train：6,120 地形、25,720 样本/频段；val：680 地形、2,330 样本/频段；已检查索引地形交集为空 | 使用 `hm_row` 查 DEM、索引行查 PL 和 mask；不按样本重分 train/val |
| 数据类型 | DEM float32；PL float16，加载转 float32；mask uint8，形状每项 8192 字节 | 只读 mmap、按官方 bitorder 解包为 256×256；禁止 `PL==145` 代替 mask |
| 几何与频率 | 1 m/pixel；Tx/Rx 离地 3/1 m；真实频率为 415e6/5775e6 Hz | 距离使用天线高差；内部 `58` 不等于 5800e6 Hz |
| test 输入 | 本地未发现 `test_index.csv`、`test_hm.npy` | 用无标签夹具和 val 的纯输入视图验证推理；不得声称完成隐藏 test 评价 |
| 提交模板 | `sample_submission.csv` 为 `ID,PL`；`manifest.json` 指定 100 个公开 val 样本、每图抽取 4000 像素、双频共 800000 行，用于格式检查 | 输出完整图与模板 CSV 是两个环节；格式板结果不代表隐藏排名，不读取真值填提交 |
| 评分代码 | 发布加载器没有评分函数；本地未找到主办方独立评分脚本；工程 `BandMetrics` 是项目实现 | 独立 NumPy 参考计算核验官方文档公式，明确其来源；不能称为已经调用官方评分实现 |
| 原版入口 | `train_first_UNet.py`、`train_second_UNet.py`、`train_residual_diffusion.py`；没有 `train_challenge` | A 保留三级结构，检查依赖与启动路径，不直接执行脚本中的完整训练 |
| A 的缺口 | 缺原版 K²/滤波地形文件及脚本引用的权重；原始 RM 使用另一数值约定；缺少比赛 mask 适配 | 本轮 A 状态为兼容性审计及明确阻塞记录，真实成绩待测；不能标注完整复现已完成 |
| 当前工程 | `data/loader.py` 的监督 Dataset 拒绝 test；现有损失会除以 208 或 208²；现有续训以 epoch 为边界 | 新增无标签输入路径、新实验使用原始 dB MSE，并支持短训练步边界保存；旧行为保持兼容 |
| 环境快照 | lunar 环境 Python 3.11.17；可定位 torch/numpy/matplotlib/tqdm/pytest；未定位 diffusers/accelerate/torchvision/scipy/skimage | B/C 优先复用当前环境；A 缺依赖逐项报告，不为规划安装软件。GPU 空闲情况实施前重新检查 |

数据发布 README 中部分段落仍使用旧样本数和布局说明，审计以实际索引、数组、metadata 及加载器为准，并记录差异。
“官方模型”的来源按用户指定仓库记录；该仓库 README 自述论文三阶段模型，不额外推断赛事官方背书。

## Acceptance Criteria

以下正向测试应通过；负向测试指非法情况必须被拒绝，或错误实现必须被测试发现。
先为关键行为写最小失败用例，再实现功能；不要求为简单文档修改编写测试。

- **AC-1：形成可追溯审计并保护原始材料。** 修改运行代码前保存审计记录、源文件身份和兼容性缺口。
  - Positive Tests (expected to PASS)：列出数据布局、字段、双频索引、坐标、单位、mask、划分、评分与模板来源；保存环境/依赖/GPU 快照；A 的三个入口及依赖逐项有状态。
  - Negative Tests (expected to FAIL)：用 `competition/` 中本地额外文件冒充原版；将无 K² 的替代模型标注为 A；修改原始数据/原仓库或覆盖已有 checkpoint；缺少 A 前置条件时报告可完整复现。

- **AC-2：官方读取语义一致，双频身份可靠，推理不依赖标签。** 扩展适配层而不复制一套不受控数据定义。
  - Positive Tests：同一真实 train/val 样本与官方 `normalize=False, augment=False` 对照，DEM、Tx、原始 PL、mask、sample_id/频段一致；覆盖每个频段及 single/multi 地形；输入专用 Dataset 在没有 PL/mask 文件时返回合法模型输入。
  - Negative Tests：缺失或重复身份、越界 Tx、错误 hm_row、错误位序、错配两频、数据划分重叠均被检测；有效像素恰为 145 dB 时仍保留；未提供标签时禁止评价但允许推理。

- **AC-3：几何特征的单位、轴向和数据增强正确。** 六通道顺序固定为 `H, tx, dx, dy, dz, log_distance`，附加第七频率通道。
  - Positive Tests：平坦/斜坡 DEM 的距离与手算一致；Tx 像素处 dx=dy=0、dz=-2 m、distance=2 m；旋转/翻转 DEM、Tx、标签和 mask 后重新计算几何，特征与新坐标对齐。
  - Negative Tests：把地面高差代替实际天线高差、混用 row/col、给已 flipud 的发布数据再次翻转、只旋转标量图而未重算向量分量，均被非对称夹具发现；非有限 DEM、非法单位或无效天线配置拒绝。

- **AC-4：归一化仅来自训练信息且可随 checkpoint 重放。** 使用官方声明由 train 得到的 H 尺度；新几何统计由 train 计算或采用显式物理单位换算，禁止逐图 PL min-max。
  - Positive Tests：保存特征顺序、单位、统计方法/权重、train 身份和数值；train/val/predict 共用同一份参数；更改 val/test 数据不影响训练归一化；零方差与越界值处理可复现。
  - Negative Tests：对 val/test 调用 fit、推理重新拟合、归一化两次、缺少或不兼容的统计文件均拒绝；不得从读取顺序中意外改变统计权重。

- **AC-5：FSPL 和输出组合保持物理单位。** FSPL 从未归一化的三维距离与 Hz 计算，网络输出为有符号 dB 残差，初始版本残差尺度固定为 1 dB/网络单位。
  - Positive Tests：与独立 float64 公式一致，float32 实现建议绝对容差 1e-4 dB；距离翻倍增加 `20 log10(2)` dB，同距离两频差为 `20 log10(5775/415)` dB；零残差输出等于 FSPL；负残差可产生低于 FSPL 的预测；合法极小距离保护后有限。
  - Negative Tests：将 MHz 当 Hz、把归一化标签直接加 FSPL、输出端 ReLU、未说明的 208 倍缩放、零/负频率和非有限距离，均被检测或拒绝。

- **AC-6：共享 U-Net 和频率 FiLM 可验证。** B/C 采用相同主干及七通道顺序；两频共享全部网络参数，C 的可训练新增部分仅为频率 MLP/FiLM。
  - Positive Tests：batch=1 和混合双频 batch 输出 `(B,1,256,256)`；频率编码为自然对数 `ln(f_hz/1e9)`，两频输入不同；32 维条件向量和配置层的 gamma/beta 维度正确；零初始化 FiLM 投影满足恒等映射。
  - Positive Tests：同一主干权重在关闭 FiLM 与恒等 FiLM 下结果一致；设置非零调制权重后固定空间输入、只改变频率条件，特征确实改变；真实反向后 FiLM 投影获得梯度，随后条件 MLP 能获得梯度。
  - Negative Tests：为两频建立独立输出头/独立网络、跳跃连接尺寸不符、无效 FiLM 层名、频率被忽略却宣称调制有效，均失败；不能要求零初始化时两频 FiLM 输出已经不同。

- **AC-7：新实验采用严格双频等权的 dB masked MSE。** 双频均衡 batch；每频有效像素内部求均值，再按 0.5/0.5 组合。
  - Positive Tests：两个频段有效像素数不同仍等权；改变 mask=0 处标签为大值或 NaN，不改变损失/梯度；全无效样本不导致 NaN；任一频段整个 batch 无有效像素则跳过该次更新并记录原因，累计无进展时明确停止。
  - Negative Tests：按所有像素混合均值、先计算 NaN 再乘零、逐样本均值代替逐频有效像素均值、静默回退为单频训练、仍除以旧的 208²，都必须被参考测试发现；有效位置 NaN/Inf 直接报错。

- **AC-8：统一配置支持 A/B/C 与必要消融。** A 使用原版兼容性审计入口；B/C 共用训练入口，不复制训练脚本。
  - Positive Tests：配置选择 `geometry_residual`（B）、`frequency_film`（C）、`geometry_fspl_only`（关闭全部学习型频率条件）；支持几何特征开关、FSPL 输出开关、FiLM 位置和频率通道开关；配置打印完整生效值和参数量。
  - Positive Tests：B/C 的数据、损失、增广、batch、初始化中共有权重、优化器和调度保持一致；逐项配置 diff 只显示 FiLM 差异及运行输出名称；关闭学习型频率条件时残差对频率不变，最终图的频段差仅来自 FSPL。
  - Negative Tests：以关闭 FiLM 代替关闭所有学习型频率条件、B/C 使用不同输入或训练预算仍称单因素消融、未知字段静默忽略、把历史 MAE Tiny U-Net 成绩用于归因 FiLM，均失败。

- **AC-9：短训练受明确预算约束，且真实 B/C 前后向可运行。** 使用固定训练小集合和固定验证小集合，各包含双频及 single/multi；仅保存身份清单，不拷贝全量数据。
  - Positive Tests：真实样本读取、一次前向/反向、至少两次连续有效更新、一次有限验证、保存重载均有日志；B/C 分配与累计预算记录；达到步数或墙钟限制即不再启动新 batch；完成当前在途操作和安全保存的额外时间单列。
  - Negative Tests：无参数更新却报告短训练通过；重启程序重新获得完整预算；无条件进入全量训练；子集结果冒充全验证；GPU 不可用时编造 GPU 时间，均失败。
  - GPU 不可用可使用 CPU、减小 batch/样本数，保持模型定义；预算内不能完成最低检查则诚实标为未完成，不通过延长运行绕过限制。

- **AC-10：完整评价按官方文档公式累计，并与独立参考核对。** 输出 `rmse_415mhz`、`rmse_5775mhz`、`mean_rmse`、SSE、有效像素数和覆盖范围。
  - Positive Tests：float64 逐频累计 SSE/像素数；固定预测数组在不同 batch 划分下及独立 NumPy 计算之间 RMSE 绝对差不超过 1e-8 dB；实际少量 val 样本对照；完整验证要求恰好 4660 项且身份无遗漏/重复。GPU 不同 batch 的模型输出浮点差异另行报告，不与纯指标归约测试混为一谈。
  - Negative Tests：平均逐图 RMSE、只评价一个频段、缺样本仍写 full、无有效像素时记 0、评价前裁剪原始 dB，均失败；子集结果不能写入正式完整验证的 `best.pt`。
  - 如找到真实官方评分函数，再增加直接一致性测试；若仍缺失，交付明确记录“文档公式＋独立参考核验”，不伪造官方实现调用。最终排名与本地均值分别命名。

- **AC-11：新 checkpoint 支持步边界续训和独立推理。** 短训练经常在 epoch 中途停止，不能仅沿用旧的 epoch 边界恢复。
  - Positive Tests：保存权重、优化器、调度器、AMP 状态（启用时）、epoch/global_step、已消费 batch 游标、随机状态、预算累计、配置、归一化、数据/代码身份及带 scope 的指标；CPU 确定性用例连续 N 步与拆分续训 N 步一致；独立加载无需访问训练标签。
  - Negative Tests：变更特征顺序、频率单位、归一化、训练总预算/调度后静默续训、恢复重复样本/更新、旧 checkpoint 被错当新模型加载、覆盖已有结果目录，均拒绝。
  - 先保证 num_workers=0 的精确恢复；多进程按已消费游标重建确定性批次，不能保存预取游标冒充消费位置；GPU 只承诺配置和状态恢复，记录数值非逐位一致的可能性。

- **AC-12：完整图预测与模板导出可独立执行。** 推理只依赖 DEM、Tx、频率、checkpoint 和归一化；输出原始 dB 完整图及身份清单。
  - Positive Tests：val 纯输入视图、无标签夹具均可预测；按 `sample_submission.csv` 原顺序读取 `ID`，从预测图 row-major 展平索引导出 `PL`；正确解析带下划线的 sample_id；有限值、行数、唯一性与模板完全一致。
  - Negative Tests：预测路径访问 PL/mask、输出图只有有效像素、ID 错位/重复/缺失、越界像素、将真值代入导出、缺失 test 输入时自动改成 val 却标 test，均拒绝。
  - 本地模板的 800000 行是公开 val 格式检查；真实 test 输入缺失时报告该事实，保留同一无标签接口，不宣称已完成隐藏 test 或上传提交。

- **AC-13：诊断图和运行成本有可核查定义。** 仅以固定公开 val 身份进行可视化，避免挑选样本制造改善印象。
  - Positive Tests：输出两频预测/GT/误差、有效 mask、两频预测差与 GT 差、固定剖面；误差和 GT 差仅在相应有效区/双频交集显示，无效区单独标色；两方法/两频采用明确共享色标。
  - Positive Tests：报告参数量、仅模型 state_dict 序列化大小、含优化器的 checkpoint 大小；batch=1、eval/inference_mode、预热后重复计时，GPU 同步，记录硬件、精度、重复数、median/p95。
  - Negative Tests：仅报 GPU kernel 时间却称端到端、将训练 checkpoint 大小当纯权重、将无效填充值边界当误差改善、把归一化值写 dB，均失败。
  - 分别报告纯网络和“内存中原始 DEM/Tx → 特征计算 → 搬运 → 预测图回 CPU”的端到端时间；磁盘读取与 CSV 写入另计。建议预热 5 次、测量 20 次，未完成足够样本时标明限制，不构造 500 ms 达标结论。

- **AC-14：交付运行说明、测试证据和旧功能回归。** 只报告实际执行内容，正式训练入口与未运行实验明确区分。
  - Positive Tests：README 提供环境依赖、A 审计、B/C 短训练、显式正式训练、恢复、完整验证、预测和导出命令；新增目录有说明；记录命令/退出码/结果/问题；旧 Tiny U-Net checkpoint 可重载且同样本结果保持一致。
  - Positive Tests：结果表包含 A/B/C 状态、指标范围、预算、参数量、耗时；未正式训练项标“待测”，A 缺依赖标具体原因；纯配置检查不生成训练目录、不占用训练 GPU。
  - Negative Tests：README 写死本机路径、报告未执行的训练或性能提升、A 阻塞被隐藏、自动 push/提交比赛、归档分支无法恢复旧 RLDiff 源码或当前分支损坏已有 U-Net 入口，均不通过验收。

## Path Boundaries

### Upper Bound (Maximum Acceptable Scope)

完成上述全部验收：A 兼容性审计与前置条件记录；B/C 及关闭学习型频率条件配置；
关键物理/数据/损失/FiLM 测试；预算内真实短训练；步边界恢复；完整评价能力；
无标签完整图预测及本地模板导出；可视化和 batch=1 计时；文档与回归证据。
A 的真实三阶段训练和隐藏测试运行需等依赖到位后另行执行。

### Lower Bound (Minimum Acceptable Scope)

B/C 必须真实运行通过数据读取、前向、反向、预算内短训练、子集验证、checkpoint 保存/重载和完整图推理。
物理单位、mask、双频等权、FiLM 与指标参考测试必须通过；具备完整验证和正式训练命令。
A 审计可明确以外部前置条件不足结束；这只豁免 A 的实际训练，不豁免 B/C 的功能检查。
GPU 性能可用 CPU 报告替代但必须标明设备；任何其他未完成项列入交付缺口。
不要求本轮跑完全量验证或完成 800000 行实际模型预测；模板映射全表可无训练地校验，真实预测用明确标记的小模板完成集成检查。

### Allowed Choices

- 可使用：现有 PyTorch、NumPy、tqdm、matplotlib；pytest 用于关键测试；现有加载、采样、指标、原子保存和代码身份模块。
- 主干初始配置固定为普通 U-Net 的 32/64/128/256/512 编码器和 256/128/64/32 解码器，采用 GroupNorm 以支持 batch=1；复用 `models/unet.py` 的卷积/跳连组件。
- 初版 FiLM 位置为 bottleneck、decoder_256、decoder_128，位置列表与条件维度可配置。位置命名与输出通道对应；不增设两频独立参数分支。
- 新模型和解析几何放在独立小模块；新增描述性实验配置，接入现有公共入口。测试保持少量聚合文件，训练日志、检查结果和临时数据继续在忽略目录保存。
- 允许修复加载和配置的必要兼容点；旧 profile 的验证规则保持原义，新 profile 单独声明特征和输出语义。
- 禁止：修改数据发布目录、原版 RadioLunaDiff 源码、已有权重；为完成 A 随意伪造 K² 标签或随机预训练权重；使用 val/test 拟合统计；自动开启长训练。
- 本轮不包含：新增传播求解器、真实 K² 构造、扩散训练、ASPP/attention 结构实验、多 GPU 分布式、超参数搜索、自动发布。

## Feasibility Hints and Suggestions

本节给出一种实现路径；验收标准和用户已确认设计优先。

### Conceptual Approach

1. **输入接口**：官方加载器以 `normalize=False` 作为对照。保留原始 DEM 米值和标签 dB；新增输入专用视图供 predict 使用，监督字段在上层组装。val/test 不增强。
2. **坐标约定**：发布数组直接按 `(row,col)` 索引。查找生成/加载代码关于轴向的证据；若物理世界轴未提供，明确采用栅格局部坐标 `x=col×resolution, y=row×resolution`，不称其为地理坐标。所有 Tx、几何与增强共享该约定，不添加未经证实的 flipud。
3. **几何公式**：`dx=x-x_tx, dy=y-y_tx, dz=H-H_tx+1-3`；`d=sqrt(dx²+dy²+dz²)`；`ln(d/1m)` 使用自然对数，FSPL 使用 log10；统一 `d_safe=max(d,1e-3 m)`，在配置/报告中记录阈值。
4. **归一化建议**：H 使用官方 train 范围 [0,496] m；Tx 原值；dx/dy/dz 用 train 全体样本像素上的流式 RMS 尺度，log_distance 用 train 均值/标准差，零尺度设为 1 并记录。共享几何仅扫描一个频段，每个 `(terrain,Tx)` 权重相同，不能仅遍历去重 DEM 来拟合 Tx 相关统计。统计先生成并冻结，缓存有 train 身份与算法版本；扫描是预处理，不属于 100 步训练预算，需单列耗时。
5. **频率输入**：第七通道广播 `ln(f_hz/1e9)`，C 的 MLP 也接收同一标量。该 GHz 比值是固定单位换算，无需拟合统计。关闭全部学习型频率条件时频率通道填零、FiLM 关闭；FSPL 仍使用真实频率。
6. **输出与消融**：默认 `P=FSPL+residual_db`，输出线性且不裁剪；关闭 FSPL 时同一头解释为直接 dB 预测。关闭几何组时只保留 H/Tx 与已配置频率条件，改变的特征签名明确保存。B/C 基准始终保留全部七通道。
7. **FiLM**：`embedding=MLP(log_frequency)`；每个指定 block 归一化后施加 `(1+gamma)*feature+beta`，之后执行激活/后续卷积。最后一层 gamma/beta 投影置零使初始恒等；初始化阶段条件 MLP 梯度可能为零，测试应检查后续更新而非误判失效。
8. **损失复用**：现有 `masked_band_loss` 的 `error` 是未缩放值，`loss` 除以 208²。新实验使用严格的原始 dB² 目标，并增加明确参数或适配入口；保留旧实验默认缩放。算误差前索引有效像素，避免 invalid NaN 污染梯度。
9. **预算与恢复**：使用可保存的已消费 batch 游标和按身份确定的增强；每次更新完成后递增计数。短训练 B/C 共同预算文件位于忽略的结果目录，重启读取累计值；不可用“从 checkpoint 新开目录”自动清零预算。epoch 调度在实际 epoch 完成时推进，途中恢复不重复推进。
10. **评分/提交**：双频 RMSE 是本地研发选模指标；当前模板是 val 格式板。CSV 的 `ID` 先去掉 `pl<band>_`，再从右拆出 pixel index，保留 sample_id 内下划线；使用 `divmod(index,256)` 或 C-order 展平对应像素。输出模板格式检查报告而非排名结论。

### Relevant References

| 代码/材料 | 可复用内容与需要注意的边界 |
| --- | --- |
| `data/storage.py`、`data/loader.py` | mmap、索引、mask 和身份；监督 Dataset 当前依赖 PL/mask，需隔离无标签输入路径 |
| `data/features.py`、`data/transforms.py` | 三维距离、FSPL、公开归一化、空间增强；现有 relative_height 未包含天线高差，不能直接当新 dz |
| `data/sampling.py` | 均衡双频 batch；目前只有 epoch 状态，需扩展已消费游标或新增兼容适配 |
| `models/unet.py`、`models/network.py`、`models/presets.py` | 普通卷积主干、模型工厂及特征注册；新模型需接受显式频率标量 |
| `training/config.py`、`training/engine.py` | 公共入口；现有 feature 规则强制 band/FSPL 输入，需按新 profile 区分，不全局放宽 |
| `training/losses.py`、`training/metrics.py` | mask 算术、双频累计与 full 选模门槛；保留旧行为并对新损失单独核验 |
| `training/checkpoint.py`、`training/provenance.py` | 原子写入和状态身份；新格式要记录归一化、特征契约和步边界，旧格式继续可读 |
| `RadioLunaDiff/README.md` 及三个 train 脚本 | A 原始流程；通过可配置 `--baseline-root` 定位，保持只读 |
| 数据目录 `metadata.json`、`lunar_dataset.py`、`manifest.json`、`sample_submission.csv` | 官方单位、数据读取、评分文字与实际模板契约；分别记录来源与哈希 |

### 建议文件落点

| 文件 | 计划职责 |
| --- | --- |
| `models/frequency_unet.py` | 新共享 U-Net、频率编码和 FiLM |
| `data/geometry.py` | 新六通道几何、归一化拟合/应用；复用已有 FSPL 函数 |
| `data/loader.py`、`models/presets.py` | 新输入适配、无标签视图、描述性实验注册 |
| `training/config.py`、`training/engine.py`、`training/checkpoint.py` | 配置、受限训练、恢复及旧格式兼容 |
| `training/evaluation.py`、`training/reporting.py` | 指标、诊断图和计时，必要时提取小模块 |
| `training/audit.py` | 只读审计入口，列出 A 三阶段依赖和比赛接口差异，不调用原版脚本中的训练 main |
| `train.py`、`evaluate.py`、新增 `predict.py` | 共用入口，训练实验由配置选择；predict 执行完整图和模板导出 |
| `configs/geometry_residual.json`、`frequency_film.json`、`geometry_fspl_only.json` | B、C 和解析频率对照；避免 A0/N0 等命名 |
| `tests/test_frequency_contracts.py`、`tests/test_frequency_workflow.py`、`tests/README.md` | 物理/损失/FiLM 与小型端到端检查；作为本草稿要求的最小可复现测试集 |
| `docs/audit.md`、`docs/frequency_model.md`、`docs/README.md` 及现有相关 README | 审计、新方案教程、A 依赖和结果索引；旧扩散教程在归档分支保留 |
| `reports/frequency_film/`、`runs/frequency_*`、`cache/` | 实施证据、权重和统计缓存，继续由 Git 忽略 |

表中新增文件是规划落点，尚未创建。若共享入口的兼容修改扩大，允许提取一个训练适配模块，
但保持 B/C 同一套循环和对用户一致的命令。修改 `.gitignore` 仅为精确支持必要源码/测试，不把数据、权重或开发归档加入跟踪。

## Dependencies and Sequence

### Milestones

1. **审计与契约冻结**：完成 AC-1，记录 A 缺口、官方接口、坐标、模板来源和资源；先写审计记录再修改运行代码。
2. **数据与物理基础**：完成 AC-2～5；先写非对称地形、mask 与单位测试，再接真实样本；生成并冻结 train 归一化。
3. **共享模型与可控消融**：完成 AC-6～8；固定 B/C 共同权重初始化、七通道和 FiLM 恒等测试；A 只读审计不阻断此阶段。
4. **训练/评价/恢复闭环**：完成 AC-7、9～11；先用夹具验证预算、采样游标和续训，再在预检后的设备运行 B/C 短训练，记录子集 scope。
5. **预测、诊断和交付**：完成 AC-12～14；执行无标签推理、模板映射与可视化/计时；给出正式训练/完整评价命令及待运行实验。

依赖关系：审计 → 数据/几何/统计 → 模型/配置 → 损失/训练/恢复 → 短训练权重 → 推理/诊断。
独立评分参考可在数据契约固定后开展。A 的辅助文件、预处理定义和依赖补齐属于外部前置条件，
只有满足后才进入另行安排的原版真实训练；不以此要求自动扩大本轮范围。

## Task Breakdown

`coding` 表示实施任务，`analyze` 表示审计/核验任务；标签沿用 Humanize 模板，本计划不自动启动代理或 RLCR。

| Task ID | Description | Target AC | Tag (`coding`/`analyze`) | Depends On |
| --- | --- | --- | --- | --- |
| task1 | 记录工程与数据审计、A 三阶段兼容性和评分/模板来源 | AC-1 | analyze | - |
| task2 | 先写数据/几何/FSPL 失败用例，明确坐标与有效 mask 契约 | AC-2, AC-3, AC-5 | coding | task1 |
| task3 | 实现数据适配、无标签输入及几何特征 | AC-2, AC-3, AC-5 | coding | task2 |
| task4 | 实现 train 归一化拟合、持久化、复用与泄漏测试 | AC-4 | coding | task3 |
| task5 | 实现共享 U-Net、FiLM 恒等初始化和频率敏感性检查 | AC-6 | coding | task3, task4 |
| task6 | 接入 B/C/解析频率对照与开关，核验配置差异 | AC-8 | coding | task5 |
| task7 | 实现原始 dB 双频 masked MSE 与独立指标参考测试 | AC-7, AC-10 | coding | task3 |
| task8 | 实现预算、步边界 checkpoint、恢复和旧格式兼容 | AC-9, AC-11 | coding | task6, task7 |
| task9 | 预算内执行 B/C 真实短训练、子集验证和续训检查 | AC-9, AC-10, AC-11 | analyze | task8 |
| task10 | 实现完整图推理、模板导出和输入专用集成检查 | AC-12 | coding | task3, task6, task8 |
| task11 | 实现并检查固定样本诊断图、双频差图、剖面和计时 | AC-13 | coding | task9, task10 |
| task12 | 核验关键测试、旧 checkpoint、声明与真实运行证据 | AC-1, AC-10, AC-11, AC-14 | analyze | task9, task10, task11 |
| task13 | 更新 README、命令、文件清单和待测结果表 | AC-14 | coding | task12 |

## Claude-Codex Deliberation

此标题沿用 Humanize 模板。当前计划由 Codex 根据本地审计和用户选择整理，并经独立 GPT-6-Astra 审阅进程核对；未执行 Claude 审核。

### Agreements

- 用户确认 A 保留原版三级结构，本轮允许明确记录未满足的复现前置条件。
- 用户确认 B/C 共享七通道，C 额外启用 FiLM，保持频率输入方式一致。
- 明确区分原始 dB、归一化输入、本地双频指标、公开模板格式检查与隐藏排名。

### Resolved Disagreements

- 草稿六通道与频率通道冲突：按用户选择统一 B/C 七通道。
- “保留可运行 A”与本地缺依赖冲突：本轮验收 A 的兼容性审计与阻塞记录，保留可补齐的原版流程；实际运行不得提前宣称完成。
- 官方评分类代码缺失：保留官方文档公式，以独立参考核验；找到真实实现后再补直接比较。
- 短训练中途停止与旧 epoch 恢复冲突：新模型 checkpoint 支持优化步边界，旧格式维持原行为。

### Convergence Status

- Final Status: `converged`
- 用户范围选择已解决；算法与验收设计通过本地结构检查、编写者自检和独立 GPT-6-Astra 计划审阅。2026-10-26 的文档迁移和归档兼容边界根据用户新指令更新，纳入后续 RLCR 核验。
- 2026-10-25 首次审阅因旧配置 `gpt-5.5:high` 被账户接口拒绝。用户配置更新后，Humanize 合并配置实际为 `gpt-6-astra:high`，重新审阅退出码 0，返回 `PLAN_REVIEW_PASS`，未发现阻断问题。
- 独立审阅核对了 dB masked MSE、FiLM 初始化、train 归一化、预算与恢复、无标签推理及模板映射，并检查实际 800000 行模板的身份、像素索引和唯一性。记录位于 `.humanize/skill/2026-10-25_14-58-58-4023632-f4092550/output.md`（相对于工程根目录，本地忽略文件）。
- 本地检查确认 14 条 AC 均有正/负测试、13 个任务依赖无环、引用链接有效、无本机绝对路径、输入草稿哈希保持不变。这里的通过仅表示计划审阅完成；实施状态以随后生成的 RLCR 轮次记录为准。

## Pending User Decisions

- DEC-1（A 定义）：已确认保留原版三阶段流程，先做兼容性审计，列明缺失前置条件。
- DEC-2（B/C 输入）：已确认均为七通道，C 额外启用 FiLM。
- DEC-3（分支整理）：用户已要求归档旧方案，在干净新分支继续 Humanize；旧 RLDiff 兼容性由归档分支承担，文档迁至 `docs/`。
- 本轮没有阻碍实施规划的待确认选择。A 的辅助预处理定义与正式训练预算属于后续依赖；不要求现在提供，也不自动启动对应工作。
- 短训练使用更保守的合计 100 步/600 秒解释；参数形状和正确性要求严格验收，性能目标实测报告，不要求本轮证明精度提升。

## Implementation Notes

### Code Style Requirements

- 运行代码和注释使用领域名称，避免 `AC-`、Milestone、Phase 等计划流程标记。
- 新 README 的说明和示例使用 `/path/to/lunarRM`、`/path/to/RadioLunaDiff` 等可替换路径，不写本机真实目录。
- 尽量复用模块，所有新增目录有 README；保留少量必要测试，日志、临时检查和权重保持忽略。
- 安装依赖先检查现有 lunar 环境，B/C 不引入 diffusers 等无关依赖；不使用未固定来源的外部模型权重。
- 本计划是新分支的设计依据；旧两阶段扩散及其 `rldiff/README.md` 在归档分支中保留。当前分支文档只描述实际存在的运行入口，并给出历史分支位置。

### 预期入口契约（待实施命令）

以下命令用于约定将要交付的接口，当前版本尚未支持这些新实验和参数；本次规划没有执行它们。

```bash
# 审计比赛接口和原版三阶段依赖，不进入优化
python -m training.audit --data-root /path/to/lunarRM \
  --baseline-root /path/to/RadioLunaDiff --output reports/frequency_film/audit.json

# 配置检查，不训练
python train.py --config configs/frequency_film.json --device cpu --dry-run

# B/C 短训练；各自上限 50 步/300 秒，共用累计预算记录
python train.py --config configs/geometry_residual.json --data-root /path/to/lunarRM \
  -gpu 0 --smoke --max-steps 50 --max-seconds 300 \
  --budget-file reports/frequency_film/smoke_budget.json --output-dir runs/frequency_geometry_smoke
python train.py --config configs/frequency_film.json --data-root /path/to/lunarRM \
  -gpu 0 --smoke --max-steps 50 --max-seconds 300 \
  --budget-file reports/frequency_film/smoke_budget.json --output-dir runs/frequency_film_smoke

# 正式训练，仅提供命令；预算由配置中的 epochs/batch/lr 等定义
python train.py --config configs/frequency_film.json --data-root /path/to/lunarRM \
  -gpu 0 --execute --output-dir runs/frequency_film_seed42

# 正式训练结束后，完整验证该任务的最佳权重
python evaluate.py --checkpoint runs/frequency_film_seed42/best.pt \
  --data-root /path/to/lunarRM --device cuda:0 --output reports/frequency_film/val_full.json

# 输入专用视图；本地以 val 验证无标签推理，test 输入到位后可切换 split
python predict.py --checkpoint runs/frequency_film_seed42/best.pt \
  --data-root /path/to/lunarRM --split val --device cuda:0 \
  --output-dir reports/frequency_film/predictions
```

新实验要求 `--smoke` 或显式 `--execute` 才进入优化；默认仅检查并提示，旧模型启动方式保持兼容。
短训练保存 `last.pt` 和带 subset 标记的诊断报告，不生成正式 `best.pt`。
预算停机处的续训、完整图导出及模板 CSV 的实际参数在实施后 README 中给出并用命令检查验证。

### 交付报告必须包含

新增/修改文件与模块作用、数据/输入/输出契约、实际执行命令及退出码、测试通过与失败记录、
正式训练/恢复/验证/预测命令、运行成本、A/B/C 状态表、尚未运行的实验及阻塞原因。
仅完成短训练时，结果表明确写“功能验证子集”，不得将其用于对原版或已有 6.3475 dB 全量验证成绩宣称优劣。
