# 训练与验证

从仓库根目录通过配置选择B/C；默认检查，显式`--smoke`或`--execute`进入共同预算循环。
完整命令链见[根README](../README.md)。不指定新profile仍会采用旧physics默认训练行为。

- `engine.py`：U-Net 参数优化，每轮结束自动完整验证并保存权重。
- `frequency_engine.py` / `budget.py`：B/C共同受预算循环、消费边界、pending终止恢复和持久累计账本。
- `config.py`：合并默认值、模型选择、JSON 与命令行参数，后者优先。
- `losses.py` / `metrics.py`：有效 mask 内训练损失与双频 RMSE/MAE。
- `checkpoint.py`：保存/读取权重、优化器状态和随机状态，支持 epoch 边界续训。
- `frequency_checkpoint.py`：v2完整状态/契约检查、步边界恢复和嵌入统计独立推理。
- `evaluation.py` / `reporting.py`：共用验证与可选分组指标计算。
- `provenance.py`：随训练结果记录代码身份，便于复现。
- `validation_population.py` / `.json`：固定发布val身份与完整覆盖/正式选模门槛。
- `prediction.py`：完整raw-dB图/manifest及严格模板导出；`diagnostics.py` / `benchmark.py`：固定配对图与两种推理成本。
- `audit.py`：原版三入口及数据/模板只读审计。

旧profile默认 AdamW、学习率 3e-4、权重衰减 1e-4、余弦调度、MAE、20轮、batch16、seed42。
B/C改用严格原始dB MSE，JSON默认batch4，本次短训练batch2；其余共有超参数保持匹配。
20 轮为初始预算，收敛情况需结合训练与验证曲线判断。验证在原始 dB 空间进行，各频段先累计有效像素误差，
再计算 RMSE/MAE；两频 RMSE 等权平均用于选取 `best.pt`。

比较模型时保持训练预算和 seed 一致，每次使用独立输出目录。固定物理特征随数据自动处理。完整命令和参数见 [根目录 README](../README.md)。

交互终端使用 tqdm 显示每轮训练/验证的 batch 进度、速度与预计剩余时间。
训练显示本轮平均优化 loss 和学习率；每轮结束打印验证及最佳 RMSE。
完整 JSON 指标仍写入 `metrics.jsonl`，非交互输出只保留每轮摘要。

## 新频率模型的损失与评价

`losses.strict_band_mse`先索引有效像素再计算原始dB²误差，两个频段各自按全部有效像素
求均值，再各乘0.5。空样本允许存在，但任一整频段没有有效像素时返回`loss=None`、
`missing_bands`和`skip_reason`，训练循环跳过并累计无进展次数；不回退为单频或除以208²。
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
新模型使用`frequency_engine.py`共同执行循环；旧`engine.py`继续处理v1模型与epoch恢复。
频率模型评价与完整图预测使用相同FP32上下文：禁用autocast和matmul/cuDNN TF32，
避免评价/选模继承调用方精度而与导出行为不同。正常或异常退出均恢复调用方设置和模型模式；
旧模型评价的精度行为保持兼容。逐值对照只保证所测同设备、同batch条件。

## B/C受预算执行与步恢复

以下是可执行命令，正式训练只由用户显式启动。真实B/C已在H100上各执行2+1步，
记录见[模型说明](../docs/frequency_model.md)。下面首次运行命令适用于尚未分配账本的工程；
已有本地smoke账本不能清空重跑。只有原源码/配置/环境身份仍一致时才能使用优化恢复入口；
保存的Round6 checkpoint与当前源码摘要不同，当前版本会拒绝直接续训，但独立推理仍兼容。
下列恢复示例针对同版本新建状态。合成夹具承担故障注入与CPU逐位恢复测试。

```bash
# 默认check，不访问训练数据或GPU，不创建run；配置可以单独检查。
python train.py --config configs/frequency_film.json --device cpu

# 共用固定小集合：发布索引顺序中首个single和首个multi，各自双频。
# 预算各50步/300训练秒；先完成当前epochs或先达到预算都停止。
python train.py --config configs/geometry_residual.json --device cpu \
  --data-root /path/to/dataset --output-dir runs/geometry_residual_smoke \
  --batch-size 2 --num-workers 0 --threads 1 --seed 42 \
  --smoke --max-steps 50 --max-seconds 300 --pause-after-steps 2
python train.py --config configs/frequency_film.json --device cpu \
  --data-root /path/to/dataset --output-dir runs/frequency_film_smoke \
  --batch-size 2 --num-workers 0 --threads 1 --seed 42 \
  --smoke --max-steps 50 --max-seconds 300 --pause-after-steps 2

# 恢复既有分配，不能增加原max-steps/max-seconds/epochs或改变输出目录。
python train.py --resume runs/geometry_residual_smoke/last.pt --smoke --pause-after-steps 1
python train.py --resume runs/frequency_film_smoke/last.pt --smoke --pause-after-steps 1

# 正式全数据训练：只提供命令，不自动运行。固定总epochs和累计上限。
python train.py --config configs/frequency_film.json --device cuda:0 \
  --data-root /path/to/dataset --output-dir runs/frequency_film_formal \
  --execute --epochs 20 --max-seconds 86400
python train.py --resume runs/frequency_film_formal/last.pt --execute

# v2评价从checkpoint读取归一化；去掉max-per-band请求完整4660项评价。
python evaluate.py --checkpoint runs/frequency_film_smoke/last.pt --device cpu \
  --data-root /path/to/dataset --max-per-band 1 --output reports/frequency_film/subset_eval.json
```

`--max-steps`/`--max-seconds`可在首次运行时降低分配；smoke不能超过每模型50步/300秒。
`--pause-after-steps`只限制当前调用的有效更新，不减少或重置总分配。训练小集合身份写入
`run.json`；全部消费身份、D4代码、loss、skip原因和训练秒数保存在checkpoint的history。
正式模式默认max-steps为epochs×每epoch batch数，默认墙钟上限86400训练秒，可显式缩小。

smoke只使用仓库固定`reports/frequency_film/smoke_budget.json`；`--budget-file`若显式指定，
必须指向这个路径。B/C分别一份分配，合计不超过100次更新/600秒启动额度，不转借节余。
新输出目录、删账本或旧checkpoint不会重新获得额度。账本旁`.identity`保留分配身份，
`.lock`提供进程互斥；这些文件是恢复状态，不能删除来重跑。正式模式默认使用
`<output-dir>.budget.json`，也可显式指定输出目录外的独立账本。

每batch开始前检查累计额度，训练计时包含读取batch、前向/反向和更新（CUDA同步）。
当前在途batch允许完成，超时部分单列`budget.overrun_seconds`；达到上限后不启动新batch。
配置/数据/模型准备、验证和checkpoint保存开销单独写`result.json`的overhead，
不把它们称为网络训练时间。每个完整消费边界原子保存last.pt，再提交带文件SHA256的账本；
优化器更新或checkpoint/账本提交事务中断会留下running状态并拒绝自动续训，不回滚或退款。
已经提交的batch边界则保存pending评价/选模状态：验证中断可恢复补做，
评价结果与best决定先写last.pt再发布best.pt，重复发布使用相同权重和分数。
空epoch的no_progress决定立即持久化，恢复不创建空训练循环。
预算/epochs耗尽时仍补完pending工作；最终checkpoint先记finalized，再写可重复生成的result.json，
报告写入中断也能补齐，全程不重复优化。非优化工作恢复不增加已消费游标或预算步骤。
正常安全停机后可重启；耗尽预算、无进展或已完成epochs的重启不执行任何新更新。

v2包含权重、AdamW/余弦/AMP、CPU/Python/NumPy及实际CUDA训练时的CUDA RNG、
epoch/global_step、已消费batch游标、累计预算、配置/物理单位/嵌入归一化、输入和监督
独立身份、代码摘要及带scope指标。重启要求自己的last.pt、原始schedule/执行范围/特征/
单位/统计/数据/代码、PyTorch版本和线程数一致；可改变worker数，按已消费游标重建。
worker预取不推进保存游标。CPU单线程连续3步与1+2步恢复验证逐位一致；GPU只承诺状态恢复。
初始化仅seed局部CPU generator；配置检查不会重置加速器随机状态。

缺频batch不更新参数，连续skip达到`--max-skips`（默认10）或整epoch无更新即停止；
调度器只在有有效更新的完整epoch后推进。空epoch不会改变学习率。
CUDA AMP的有限loss若产生溢出梯度，由GradScaler跳过更新并降低scale，记录`amp_overflow`。
该batch计消费与训练秒，global_step/预算步数只计真正更新；history另存`optimizer_updated`，
checkpoint保存降低后的scale，已提交边界可恢复。AMP跳步同样受上述无进展/预算限制，
不会为了校准scale增加预算或重放batch。非AMP非有限梯度仍中断并标记不安全事务。
GradScaler沿用新版API优先、旧`torch.cuda.amp`回退，以兼容声明的PyTorch 2.1/2.2。
smoke验证固定single/multi子集且永远不写best.pt；正式模式在epoch末完整验证，
只有官方4660项覆盖证明通过`require_official=True`时才更新best.pt。
合成夹具的全遍历也不能选择正式best。

`frequency_checkpoint.load_inference`可在没有训练标签和外部统计文件时独立构造模型及
val/test输入视图。有监督评价额外比较checkpoint记录的监督身份，替换PL或mask会拒绝；
输入专用预测不访问这些文件。隐藏test未提供时不会改用val冒充test。

## 无标签完整图与模板导出

`predict.py`从v2权重的嵌入统计恢复输入适配器。只读取metadata、index和DEM，
不打开或检查PL/mask，不进行拟合或优化；默认CPU，也支持`--device cuda:0`。
使用FP32、关闭AMP和TF32，在eval/inference_mode下输出完整原始dB图，不裁剪或套mask。
输入使用显式`--split`；本地隐藏test输入尚未提供，缺失时明确报错。

```bash
# 现有smoke权重的固定single/multi val功能检查；去掉sample-ids则遍历所选split。
python predict.py --checkpoint runs/frequency_film_smoke/last.pt \
  --data-root /path/to/dataset --split val --device cuda:0 --batch-size 2 \
  --sample-ids 00016_00 00124_00 --output-dir reports/frequency_film/maps_c

# 独立导出已保存的图，不加载模型或数据。模板涉及的每个身份必须已预测。
python predict.py --manifest reports/frequency_film/maps_c/manifest.json \
  --template /path/to/small_template.csv --csv reports/frequency_film/export_c.csv

# 对公开800000行格式板提供同一接口（本次没有执行全模板模型预测）。
python predict.py --checkpoint runs/frequency_film_smoke/last.pt \
  --data-root /path/to/dataset --split val --device cuda:0 \
  --output-dir reports/frequency_film/all_val_maps --template /path/to/dataset/sample_submission.csv
```

每图为`maps/00000000.npy`等安全编号路径、float32 `(1,256,256)`，`manifest.json`保存
sample_id、band/精确Hz、单位/维度/C-order、图SHA256、checkpoint SHA256、归一化ID、
输入身份、代码及精度设置。只有全部图完成并再次验证输入/权重身份后才发布manifest；
异常中断的目录可能有部分图，但没有可供独立导出的完成清单。已有目录/文件拒绝覆盖，
所有输出必须位于data-root外；重试使用新的输出目录，保留原失败证据。

`--template`可随预测一起使用，默认CSV为输出目录中的`predictions.csv`，也可指定`--csv`。
导出校验全部图的身份、覆盖、SHA256、维度/类型/有限值和安全相对路径。
模板必须是`ID,PL`两列，按前缀`pl415_`/`pl58_`及最后一个下划线拆分，保留sample_id中的
下划线；像素索引为0至65535的规范十进制整数，按C-order查图，逐行保留原ID和顺序。
模板PL列只是占位，绝不当作预测值。重复/未知ID、缺图、非法像素或损坏图均失败，
CSV完成后独占发布。映射校验逐图读取，导出最多缓存四张映射图。

预测图无mask地包含全部65536个像素；这些完整图并不表示隐藏test成绩。
固定val的20行乱序小模板属于功能集成检查，既有800000行审计属于公开格式检查，
两者都不代表比赛提交或排名。正式模型应替换为自己完整训练得到的checkpoint。

## 固定配对诊断与推理计时

`training.diagnostics`读取B/C已完成的预测manifest及其中引用的checkpoint。
固定公开val身份为`00016_00`和`00124_00`，均含两频；在诊断路径中才附加GT/mask，
校验样本、输入、归一化和权重身份。先按上述预测命令生成两份map目录，例如：

```bash
python predict.py --checkpoint runs/geometry_residual_smoke/last.pt \
  --data-root /path/to/dataset --split val --device cuda:0 \
  --sample-ids 00016_00 00124_00 --output-dir reports/frequency_film/maps_b

# maps_c使用上节的C预测命令生成。小模板应只包含这两个身份和两频。
python -m training.diagnostics \
  --manifest-b reports/frequency_film/maps_b/manifest.json \
  --manifest-c reports/frequency_film/maps_c/manifest.json \
  --data-root /path/to/dataset --device cuda:0 --threads 1 \
  --warmups 5 --repeats 20 --template /path/to/small_template.csv \
  --output-dir reports/frequency_film/paired_diagnostics
```

每身份输出16面板图及固定Tx行剖面：双频GT/B/C预测、有效mask、绝对误差、
5775−415 MHz预测差、只在mask交集的GT差和交集mask。GT/误差无效区灰色，
剖面线在无效处断开并标灰背景；差值剖面也只用交集。预测差完整图有明确标题。
路径损耗、绝对误差、频差各自的色标由两个固定身份的全部可比较值统一确定，
跨方法/频段共享，保存于`report.json`；未对数组数值做显示范围裁剪。
`sample-*.npz`保存绘图数值、mask、身份、Tx行/列和所有剖面，PNG只负责展示。

计时始终batch1、eval/inference_mode、FP32、AMP和TF32关闭，CUDA在计时前后同步。
每个方法的四个身份/频段组合分别预热5次、计时20次，保存每次毫秒数及median/p95。
`network`只计已驻留device的features/baseline/frequency到网络device输出；
`raw_to_cpu`从内存中的原始DEM/Tx开始，每次重新计算几何、冻结归一化和FSPL，
再搬运到device、前向并将完整图搬回CPU。后者包含CPU特征开销及双向搬运，
不包含磁盘读取、模型加载、绘图、保存或CSV。报告分别列出这些I/O阶段的墙钟秒数，
读取可能命中操作系统缓存，不称为冷盘性能；CSV时间包含导出校验和I/O。
`--template`可省略，届时明确记录CSV未测。小于5/20的显式计数会标未满足建议样本数。

纯模型`B-state_dict.pt`/`C-state_dict.pt`实际序列化测字节数；原训练checkpoint大小另列，
不以含Adam状态的文件冒充纯权重大小。汇总延迟把四个固定组合等权合并为每边界80次测量。
已有目录拒绝覆盖，所有诊断输出必须在data-root外；诊断没有优化器调用。
