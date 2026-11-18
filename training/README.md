# 训练与验证

从仓库根目录通过配置选择频率模型，显式 `--execute` 训练。分版本运行脚本见 [experiments/](../experiments/README.md)。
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
- `path_benchmark.py`：新增路径特征的 CPU/GPU 数值核对、无缓存单图端到端耗时、CSV/PNG 报告；入口为 `experiments/benchmark_paths.sh`。
- `audit.py`：原版三入口及数据/模板只读审计。

旧profile默认 AdamW、学习率 3e-4、权重衰减 1e-4、余弦调度、MAE、20轮、batch16、seed42。
B/C改用严格原始dB MSE，JSON默认batch4，本次短训练batch2；其余共有超参数保持匹配。
20 轮为初始预算，收敛情况需结合训练与验证曲线判断。验证在原始 dB 空间进行，各频段先累计有效像素误差，
再计算 RMSE/MAE；两频 RMSE 等权平均用于选取 `best.pt`。

比较模型时保持训练预算和 seed 一致，每次使用独立输出目录。固定物理特征随数据自动处理。完整命令和参数见 [根目录 README](../README.md)。

交互终端使用 tqdm 显示每轮训练/验证的 batch 进度、速度与预计剩余时间。
新频率模型显示当前 batch 的 loss 和学习率，跳过更新时显示原因；续训从已消费 batch 的位置恢复进度。
旧模型显示本轮平均 loss，并在每轮结束打印验证及最佳 RMSE、写入 `metrics.jsonl`。
新频率模型每轮写入 `metrics.csv`，打印平均与逐频 RMSE；完整 batch 历史保存在 checkpoint 中，停止时的验证结果保存在 `result.json`。
非交互输出默认关闭动态进度条；`train_model.sh` 后台模式设置 `LUNAR_PROGRESS=1`，将进度写入日志。

## 新频率模型的损失与评价

`losses.strict_band_mse`先索引有效像素再计算原始dB²误差，两个频段各自按全部有效像素
求均值，再各乘0.5。空样本允许存在，但任一整频段没有有效像素时返回`loss=None`、
`missing_bands`和`skip_reason`，训练循环跳过并累计无进展次数；不回退为单频或除以208²。
有效预测/标签含NaN/Inf时报错，无效区域不影响loss和梯度。旧`masked_band_loss`保持旧profile语义。

`BandMetrics`以float64累计每频SSE/有效像素数，保留原字段并提供`rmse_415mhz`、
`rmse_5775mhz`、`mean_rmse`。最后一项为两个频段 RMSE 的等权均值。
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

正式训练默认在初始化、每个 epoch 结束和正常停止时保存 `last.pt`。
可添加 `--save-every-steps 500`，每消费 500 个 batch 额外保存一次；
0 表示只按轮次和停止边界保存。计数包含因空 mask 或 FP16 溢出而跳过更新的 batch。
`best.pt` 仅在完整验证集的 RMSE 改善时更新。

```bash
python train.py --config configs/frequency_film.json \
  --data-root /path/to/dataset -gpu 0 --execute \
  --epochs 50 --batch-size 16 --num-workers 4 --save-every-steps 500 \
  --output-dir runs/frequency_film_50ep_seed42

python train.py --resume runs/frequency_film_50ep_seed42/last.pt --execute
```

正式模式的步数、时间、消费游标在内存中更新，随 checkpoint 一起持久化，
减少每个 batch 的同步写盘、模型序列化和文件哈希。
异常退出后从最近保存点重做后续 batch；未保存部分的运行时间也无法由该 checkpoint 恢复。
如果 checkpoint 已原子替换成功、状态文件尚未更新，恢复时自动采用同一 run 的较新 checkpoint。
保留原 run 目录及旁边的 `.budget.json`、`.identity`、`.lock` 文件。

恢复读取模型、优化器、调度器、随机状态、采样位置和归一化统计，要求原代码、环境、
数据和训练配置一致；允许修改 `--num-workers`。
本次保存策略升级之前的权重仍可独立推理，继续旧实验的优化需要使用对应旧版训练代码。
新的训练实验使用新的输出目录。

正式训练默认累计时间上限为 86400 秒，首次启动可用 `--max-seconds` 设置；
总轮数、步数、保存间隔及时间设置从 checkpoint 继承。
时间统计覆盖 batch 读取、前后向和参数更新；验证和保存另计。
每个完整 epoch 验证全部 4660 项，子集或合成数据不参与正式 best 选模。
验证或选模中断后的恢复先完成待处理工作，再继续优化。

### 加载与精度

`--num-workers 4` 开启四个数据加载进程，训练中跨 epoch 复用，
每个 worker 预取两批。增强使用共享 epoch 和样本身份生成，
预取不会推进已消费游标。0 仍支持主进程加载。
GPU 路径启用锁页内存和非阻塞传输；验证同样启用预取及锁页内存。

默认 FP32；`--amp` 保持 FP16，`--amp-dtype bfloat16` 自动开启 BF16。
BF16 不使用 GradScaler；FP16 使用 GradScaler，并在溢出时跳过更新、降低 scale。
loss 采用原始 dB MSE，验证保持 FP32。精度设置保存在 checkpoint 中。
缺频 batch、持续无更新和时间到限仍会正常停止并保存。

### 开发用短训练

`--smoke` 用固定 single/multi 双频子集，继续每 batch 保存和严格累计计费，
B/C 共用原有固定账本，各最多 50 步 / 300 秒；不产生正式 `best.pt`。
`--pause-after-steps` 可在完成指定有效更新后保存并暂停。
历史短训练和原版依赖审计记录见 [实验结果](../docs/results.md)。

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

## 本轮增量消融与结果检查

所有路径特征版本和容量对照都通过 `frequency_engine.py` 执行。
`run.json` 保存最终配置、代码提交、工作区状态、源码/启动脚本摘要及模型参数量。
`curves.py` 维护每轮 `metrics.csv` 并绘制训练曲线；恢复待完成验证时按 batch 游标更新同一条记录。
`error_analysis.py` 生成完整验证、距离/突变邻域统计及抽样 LoS/菲涅耳区域指标，
同时保存逐图 CSV、固定样本 PNG/NPZ 和 README 索引。
`compare.py` 汇总多个结果，检查验证输入及标签身份，并列出训练控制项的差异。

```bash
python -m training.error_analysis --checkpoint runs/experiment/best.pt \
  --device cuda:0 --batch-size 16 --workers 4 \
  --examples experiments/diagnostic_samples.json --output-dir reports/experiment
python -m training.compare --reports reports/baseline reports/experiment \
  --output-dir reports/comparison
```

路径统计与完整像素指标分别标记，抽样位置在模型之间固定。标签突变边界仅用于诊断。
详见 [实验说明](../experiments/README.md)。
