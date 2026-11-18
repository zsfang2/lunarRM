# 实际结果与验证记录

2026-11-18 更新：200 epoch FiLM 的完整验证平均 RMSE 为 **5.133179 dB**，
最新误差分析与消融状态见 [path_ablations.md](path_ablations.md)。下文保留 2026-10-26 的开发验证记录。

截至2026-10-26，B/C已完成预算内功能验证、独立推理/导出和配对诊断。正式准确率仍待测。
完整重现命令见[根README](../README.md)，算法与单位见[教程](frequency_model.md)。
本页数值来自本地实际记录；`reports/`、`runs/`、`cache/`由Git忽略，克隆仓库不会附带权重或证据。
下面路径均相对仓库根目录。原始计划保持冻结，实施验收由原生RLCR审查管理。

## A/B/C状态与预算

| 方法 | 已执行 | 未执行及原因 |
|---|---|---|
| A：RadioLunaDiff三级 | 只读核对K²、PMNet、残差扩散入口及数据/评分适配 | 真实训练待外部前置条件；无参数量/速度/准确率实测 |
| B：geometry_residual | 真实2步后恢复1步；固定single/multi双频验证；完整图/CSV/诊断 | 正式训练、完整验证、隐藏测试均待测 |
| C：frequency_film | 与B相同，使用共同初始化、数据与执行配置 | 正式训练、完整验证、隐藏测试均待测 |

A缺少原布局`hm/filt_hm/tx/rm415/rm58/k2_bin_415/k2_bin_58`及可追溯的K²/高通预处理；
入口引用`results/train_k2net/best_k2_model.pth`、`pretrained_models/k2unet/best_k2_model.pth`、
`pretrained_models/pmnet/best_pm_model.pt`等权重与外部PMNet预训练配置。
已审计环境还缺`accelerate/cv2/diffusers/encoding/pandas/skimage/torchmetrics/torchsummary/torchvision`
等依赖；原数据数值、packed mask、split、增强和启动接口也需适配。具体入口差异见
[审计](audit.md)。没有安装这些依赖、伪造辅助标签或以随机权重冒充预训练。

真实B/C运行均使用H100 GPU0、FP32、seed42、batch2、workers0、CPU threads1。
固定train为`00000_00`/`00007_00`，固定val为`00016_00`/`00124_00`，均含两频。
JSON默认batch4，实际命令显式覆盖为2；总epochs配置20不代表已跑20个epoch。

| 方法 | 原累计分配 | 实际有效更新 | 账本累计训练秒 | 超额 |
|---|---|---:|---:|---:|
| B | 50步 / 300秒 | 2+1=3 | 1.793637710 | 0 |
| C | 50步 / 300秒 | 2+1=3 | 1.927505631 | 0 |
| 合计 | 100步 / 600秒 | 6 | 3.721143341 | 0 |

固定账本为`reports/frequency_film/smoke_budget.json`（ID `091ab8d7fcc544aca13b78cdf3fc78ac`）；
预算秒不是整个CLI耗时。两run均只保存`last.pt`，没有正式`best.pt`。不得删除账本及旁边的
`.identity`/`.lock`、更换目录或从旧权重新开smoke来重置累计额。
train归一化另扫描25720个几何样本，用时约52.059秒，属于零优化的预处理。
冻结统计ID为`db182ef7396642a7fee5295ffa81c48db5beb8d874d50a8c3b00d40b579afacf`。

## 指标范围

| 方法 | 415 MHz RMSE/dB | 5775 MHz RMSE/dB | 两频等权均值/dB | 范围 |
|---|---:|---:|---:|---|
| A | 待测 | 待测 | 待测 | 未训练 |
| B | 12.612845454 | 20.974604751 | 16.793725103 | 固定四项val，功能验证 |
| C | 12.612329004 | 20.973988263 | 16.793158634 | 相同四项val，功能验证 |

每频先汇总有效像素SSE/计数，再开方，最后对两频RMSE取平均。数值由保存预测和独立NumPy
参考复核；无效像素不参与。三步训练的微小差异不能证明FiLM改善正式精度。
历史Tiny完整4660项val记录为6.347514 dB，来自
`reports/tiny_unet_w32_bs128_100ep_seed42_val_20261020.json`；没有重新执行该全量评价，
其模型和范围不同，不与上表作性能排名。

最终核验另外执行当前C的公共`evaluate.py --max-per-band 1`入口，CPU每频首项
`00016_00`，共2/4660项，均值15.318706848 dB。该结果在
`reports/frequency_film/round9_task12/frequency_evaluation.json`，不能替换上表四项结果。
正式best只接受全部4660个唯一身份与正确发布源的覆盖，subset/synthetic不得选模。

## 预测、诊断与成本

两个现存训练权重各产生4张完整float32图及20行乱序小模板CSV；独立导出字节一致。
预测不访问PL/mask，重放checkpoint内统计；图保留全部像素、有符号raw dB和身份清单。
公开800000行模板已做全表格式/映射检查，但没有执行全模板模型预测。隐藏test输入缺失，
公开val模板不是排名证据。

固定两身份Tx行205/219，诊断包含双频GT/预测/误差、频差、mask交集和剖面。
对应图共用色标，GT/误差无效区单独显示。18个产物包括2份数值NPZ、4张PNG、2份纯state_dict、
8张计时输出图和2份CSV。先前默认TF32产生过最大0.00299072265625 dB差异，失败记录保留；
修正为明确FP32且关闭TF32后，GPU预测与训练捕获逐值一致。独立CPU重放与GPU最大差异
为7.62939453125e-06 dB，没有通过放宽阈值隐藏早期失败。

计时使用H100 GPU1、Xeon Platinum 8562Y+、CPU threads1，FP32、AMP/TF32关闭，
batch1、eval/inference_mode、GPU同步；四个固定样本各预热5次、重复20次。
每方法每边界80次测量，median/p95汇总这些测量。共享主机预检GPU利用率15%，不是独占性能基准。

| 方法 | 参数量 | 纯state_dict字节 | 训练checkpoint字节 | 纯网络median/p95 ms | 原始内存输入至CPU图median/p95 ms |
|---|---:|---:|---:|---:|---:|
| B | 7,850,753 | 31,420,206 | 94,769,248 | 7.320529 / 8.287746 | 15.294062 / 16.348158 |
| C | 7,911,009 | 31,664,208 | 95,504,144 | 7.514337 / 8.370724 | 15.339634 / 16.458965 |

纯网络起点为已在设备上的特征；第二边界每次重新计算几何、冻结归一化和FSPL，包含设备搬运
及输出回CPU。磁盘读取、模型加载、PNG/CSV另计，不混入这两列。训练checkpoint含优化器，
不能当作纯权重大小。独立审查完成CPU同样5/20设置重放，且与回归测试并行；该CPU耗时
不作独占基准。上述数据也不构成跨硬件、全工作流500ms保证。

## 历史兼容与最终核验

task12通过Humanize技能的`ask-codex.sh`独立分析路由执行；
技能安装位置随机器变化，本地调用记录为`.humanize/skill/2026-10-26_11-34-54-923438-889cd4fc/`。
结果为授权范围内PASS；这不是原生实施或Code Review阶段批准。
基线`a4af3b4`通过`git archive`提取到临时目录，与当前`c650867`分别启动独立进程；
均用CPU FP32、单线程、eval/inference、关闭AMP/TF32，并检查所有项目模块真实导入根。

| 检查 | 实际证据 | 结论边界 |
|---|---|---|
| 真实旧Tiny v1权重 | 固定两身份双频，32个捕获数组逐值相等，最大差0 | 输入/目标/mask/骨干/完整输出及评价分派兼容 |
| 旧physics v1 | 基线seed42生成临时合成权重，40个数组逐值相等，最大差0 | 11通道、FSPL+208×residual兼容；无历史训练physics权重，无精度结论 |
| 旧RLDiff归档 | 分支与`451f1c7`一致，10个源码/config/教程blob可读且有摘要 | 未导入或运行旧训练入口 |
| 最终证据整合 | 400项只读核验、3个CPU配置命令及C子集评价均成功 | 没有新增优化、GPU计时或全量模型评价 |
| 保护 | 94/94原材料检查、91个先前保护产物、302个既存run/report文件保持 | 最初未存内容摘要的大文件仍仅按stat核对 |

真实Tiny权重为`runs/tiny_unet_w32_bs128_100ep_seed42/best.pt`，SHA-256
`da0a3d36b51f5f65705c60bfdadc630034537d6cb9700fe2d824a4ebb99d3bea`。
旧Tiny使用3通道且无FSPL基线；旧physics保持11通道及208倍残差，新B/C为7通道且残差尺度1。
旧两阶段RLDiff在`archive/rldiff-before-frequency-film-20261026`，与外部三阶段A不同。

训练恢复与独立推理的要求不同：正常CPU连续3步与1+2步的模型、优化器、调度器、scaler、RNG、
已消费采样游标完全一致；中断评价/正式best发布能在不新增更新的情况下完成待处理事务。
不确定的checkpoint到账本事务会安全拒绝。源身份不匹配同样拒绝精确训练恢复：Round6保存
状态在Round9核验时已与六个运行源文件不同，因此当前代码不能继续其优化，但可独立加载其统计/权重推理。
不能删除账本或绕过身份校验。可移植的同版本新运行恢复命令见根README。

## 命令、退出码与证据索引

下列文件包含实际argv、退出码、配置和产物摘要；根README给出可替换路径的完整命令链。
证据基目录为`reports/frequency_film/`。

| 执行 | 退出/结果 | 本地证据 |
|---|---|---|
| 原版/数据audit | 0，8/8；早期7/8失败另存 | `round3_audit_verified.json`、`round9_task12/evidence_index.json` |
| 三profile CPU dry-run | 各0，无run目录/训练GPU | `round9_task12/workflow_commands.json`及`config_*.log` |
| B/C各2+1步 | 四次均0，累计预算不重置 | `round6_smoke/complete.json`；独立428项`round-6-review-evidence.json` |
| 当前C两项评价 | 0，subset | `round9_task12/workflow_commands.json`、`frequency_evaluation.json` |
| B/C预测及独立导出 | 均0，4图/20行每方法 | `round7_prediction_final/complete.json`；独立`round-7-review-evidence.json` |
| 配对诊断GPU/CPU | 各0，独立288项核验 | `round8_execution.json`、`round-8-review-execution.json`、`round-8-review-evidence.json` |
| 历史独立进程/最终整合 | 均0，400项检查 | `round9_task12/regression_commands.json`、`task12_execution.json`、`consolidation_checks.json` |
| 完整作者回归 | 0，133 passed，92.91s | `round8_final_tests.log` |
| 独立受限回归 | 1，131 passed / 2 failed，153.45s | `round-8-review-tests.log` |
| Round10审查修复后完整回归 | 0，140 passed，110.57s | `round10_final_tests.log` |
| Round11评价精度修复后完整回归 | 0，145 passed，113.08s | `round11_final_tests.log` |

完整测试命令为`LUNAR_TEST_DATA_ROOT="$LUNAR_DATA_ROOT" python -B -m pytest -q -s tests`。
两项受限失败为`test_workers_resume_consumed_not_prefetched`和`test_epoch_shared_with_spawn_worker`，
均在共享socket创建时PermissionError后超时；作者在允许该资源的环境通过全部133项。
最终分析复用该源码版本的完整日志，没有把复用说成新一次执行。Round9只补文档，运行源码保持
`c650867`；旧/新数据、损失、覆盖、模型、恢复、预测和诊断测试映射在`round9_task12/test_contracts.json`。

Round10原生Code Review随后发现并修复AMP普通溢出、旧GradScaler API兼容和监督评价身份检查。
本轮新增7个回归并在lunar宿主完成全部140项；真实CUDA FP16合成卷积产生20dB有限残差，
六次溢出跳步后两次有效更新，提交首次skip后的恢复与连续执行状态一致；跳步计消费/时间而不计
优化步，原无进展/预算停机守卫保持。缺少新版API通过模拟验证legacy回退，没有安装旧版PyTorch；
两个deprecation warning来自该模拟。替换临时PL/mask拒绝有监督评价，无标签预测仍禁止访问标签。
全部新增优化仅用临时合成fixture；91个真实训练/预测产物与94项原材料保护检查保持。

Round11将频率模型评价统一到预测/计时的FP32、autocast关闭及TF32关闭上下文，正常/异常
退出恢复调用方设置。新增5个回归：CPU覆盖成功/异常和旧模型行为；CUDA未训练共享模型
fixture的同batch2四张评价输出与实际保存图逐值一致，指标通过独立float64参考。完整回归
145 passed/113.08s，仍有2个legacy API预期warning；未新增真实优化或修改原有指标记录。

没有执行正式B/C长训练、A训练、隐藏测试、全量模型验证、全模板模型预测、push或比赛上传。
这些是原计划边界；没有将必须交付的功能延期到后续审查。原生实施审查、Code Review/fix及Finalize
状态以RLCR记录为准，不能由这份结果文档自行宣布通过。
