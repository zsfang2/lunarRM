# 数据与原版兼容性审计

审计日期：2026-10-26。本轮完成 [计划](plan.md) 的实施前审计，由 Humanize 的分析任务执行，主代理整合证据并提交本轮结果。检查范围为数据契约、原版依赖和材料保护；模型实施按后续轮次推进。

后续实施更新：已提供`python -B -m training.audit`入口，并完成B/C训练/恢复/预测/导出/诊断及历史兼容核验；
当前结果见[results.md](results.md)，命令见[根README](../README.md)。下文保留实施前Round0审计快照和证据，
其中“尚未实现”仅描述当轮状态。A真实训练仍因前置不足而未执行。

以下用 `$PROJECT_ROOT`、`$DATA_ROOT`、`$BASELINE_ROOT`、`$PYTHON` 分别代表当前工程、发布数据、用户指定的 RadioLunaDiff 原仓库、lunar 环境解释器。路径可替换；`DATA:` / `BASELINE:` 后均为相应根目录下的相对源文件名。完整真实路径仅在忽略目录的 JSON 中。审计依据本地实际材料，无网络查询。

**结论与实施状态**

最终 61 项聚合核验全部通过：10 个数组头、全量索引关系、8 个分层样本的读取语义、完整 800000 行模板映射等。通过只表示这些已执行审计检查成立，不代表 AC-2～14、全数据数值扫描、模型评价或原版训练通过。

| 方法 | Round0时状态 | Round0实际训练 / RMSE |
| --- | --- | --- |
| A：K² → PMNet → 残差扩散 | 三入口静态兼容性审计完成；缺 K²/滤波地形、原数据布局、权重及依赖，未满足运行前置条件 | 未训练；实际 RMSE 未测 |
| B：共享几何残差 U-Net | 尚未实现 | 未训练；实际 RMSE 未测 |
| C：频率 FiLM | 尚未实现 | 未训练；实际 RMSE 未测 |

没有用替代 U-Net、单独 PMNet 或历史 Tiny 模型冒充 A。没有实现未来 `training.audit` CLI、模型、特征拟合、训练或评分器。

**身份与保护范围（已执行）**

当前工程 HEAD 为 `10a1e3850c814d0b77c316218d4f5e333778cda4`，分支 `feat/frequency-film`，开始时 Git 工作区干净。原版 HEAD 为 `b7014f26ae43f1379097a5c2c069725c12aed410`，分支 `main`（状态头 `main...origin/main`），跟踪文件无修改；未跟踪文件为 `competition/README.md`、`competition/__init__.py`、`competition/metrics.py`、`competition/requirements.txt`。它们仅列入材料保护快照，**不作为原版入口、官方评分实现或依赖依据**。三入口来源是原版已跟踪 README 与脚本；“原版”表示用户指定论文仓库，不推断赛事官方背书。

写入前的 `protected_before.json` 保存工程 605、数据 20、原仓库 66 个文件的身份，含 Git 元数据、计划、工作流材料、历史报告和 checkpoint。小源文件记录 SHA-256；大数组、ZIP、checkpoint 仅记录 size、mtime_ns、ctime_ns、inode、mode，不进行无必要全文件哈希。忽略访问时间，因为只读访问可能更新 atime。排除 `.venv`、`__pycache__`、`.pytest_cache`；工程仅额外排除本轮授权输出。没有加载 checkpoint 或执行原版入口。

部分可复核内容身份如下；完整列表见 JSON。

| 相对材料 | SHA-256 |
| --- | --- |
| `DATA:lunar_dataset.py` | `ca5a1f303e3f25a3feb36850466ba0e5a7f6d30373d83f270bfb4fbd7f097f02` |
| `DATA:metadata.json` | `9d99c44eec71bff9c7d2b550d8666e979c0cbc552276e2bb2e9a561368a42d96` |
| `DATA:manifest.json` | `dd9c81645582741abad00b48cc170d67949b04452e16b4ec3f19ad3ddad503d5` |
| `DATA:sample_submission.csv`（全表已读取，顺便计算） | `9127b5e6308a3b02750c28f7811e3536433c12723f91cf9c79a4e66ed3c36ad3` |
| `BASELINE:train_first_UNet.py` | `ac2a3fbb71cc96594e23846b41e4851e5d61884bbd43b48a8556906a23f08018` |
| `BASELINE:train_second_UNet.py` | `d880c6beed8516f6eb965e87aa493b6ef35b5eb210b164eeae1fe9421b021599` |
| `BASELINE:train_residual_diffusion.py` | `ad89e96f05efc8d2cab41214b5d08674fc40bb2b87ba3eee13bddb3abf9cddc9` |
| `BASELINE:dataset/refraction_loaders_mhz.py` | `0e92580c147a425e3e33dbd6d4bb421baf8253939d64e81f9d894bca970325b0` |

历史权重只读 stat：

| 工程相对路径 | bytes | mtime_ns |
| --- | ---: | ---: |
| `runs/tiny_unet_50ep_seed42/best.pt` | 2946128 | 1791973469110607833 |
| `runs/tiny_unet_50ep_seed42/last.pt` | 2946128 | 1791973469130608127 |
| `runs/tiny_unet_w32_bs128_100ep_seed42/best.pt` | 11008336 | 1792062562347404248 |
| `runs/tiny_unet_w32_bs128_100ep_seed42/last.pt` | 11008592 | 1792064250336766803 |

扫描范围内数据根目录和原仓库没有 `.pt/.pth/.ckpt` 文件；不代表全机不存在。没有复算历史报告内的 checkpoint hash。

**实际数据布局与全量索引核验（已执行）**

使用 `np.load(..., mmap_mode="r", allow_pickle=False)`，全部 mmap 的 `writeable=False`。

| 文件 | shape | dtype | bytes |
| --- | --- | --- | ---: |
| `train_hm.npy` | `(6120,256,256)` | float32 | 1604321408 |
| `train_pl415.npy`、`train_pl58.npy`（各） | `(25720,256,256)` | float16 | 3371171968 |
| `train_mask415.npy`、`train_mask58.npy`（各） | `(25720,8192)` | uint8 | 210698368 |
| `val_hm.npy` | `(680,256,256)` | float32 | 178258048 |
| `val_pl415.npy`、`val_pl58.npy`（各） | `(2330,256,256)` | float16 | 305397888 |
| `val_mask415.npy`、`val_mask58.npy`（各） | `(2330,8192)` | uint8 | 19087488 |

索引字段为 `sample_id, terrain_id, tx_index, group, tx_row, tx_col, pl415, pl58, hm_row`。PL/mask 使用索引行 `i`；DEM 使用该行的 `hm_row`。`pl415/pl58` 字段保留旧逐文件相对路径；首行这些文件在当前发布根目录不存在，实际 flat-arrays loader 不使用这些路径。

全量检查了 sample_id 唯一性、地形与 hm_row 双射和完整覆盖、Tx/hm_row 边界、分组一致性、每地形 tx_index 连续性及 sample_id 编码：train 25720 行、6120 地形，其中 single 5728 地形/行，multi 392 地形/19992 行；val 2330 行、680 地形，其中 single 647 地形/行，multi 33 地形/1683 行。multi 每地形 51 个 Tx，single 为 1。train/val 的地形 ID、样本 ID 交集均为空；这是身份级检查，没有对全量 DEM 内容做相似性或重复性扫描。

两频共用同一索引，PL/mask 均为相同行数、相同行号映射；官方 `band="both"` 顺序是先全部 415，再全部 58，长度分别 51440 / 4660。未重新划分。`val_terrains.txt` 共 686 行，去除 6 行注释后 680 个 ID 与 val 索引精确一致。注释记载 seed=2027、对排序 terrain_id 使用 `default_rng(2027).permutation`；这是发布来源说明，本轮没有重新生成划分。metadata 描述 terrain 级划分且 mixed across parents，不能称父地形严格隔离。

本地 flat/nested 两种位置都没有 test 的 index/hm。metadata 中 test 1200 地形、4950 项/频段是发布声明，本轮没有实际 test 数组可核验。

**坐标、单位与官方读取对照**

来源说明（静态读取 `DATA:metadata.json`、`DATA:lunar_dataset.py`）：256×256，1 m/pixel；DEM 是各 tile 最低点以上米值；Tx/Rx 分别地面以上 3/1 m。正路径损耗为 dB，频率 `415=415000000 Hz`、`58=5775000000 Hz`，不能把 58 换为 5800 MHz。生成说明中 RX 插值后已 `flipud`；发布 loader 不再固定翻转。采用发布 `(row,col)`，局部栅格轴可定义 `x=col×1m,y=row×1m`，没有证据将它们称为地理东/北轴。天线高差应为 `H_rx-H_tx+1-3`；当前 [data/features.py](../data/features.py) 的距离使用该式，而 `relative_height` 仅是地面高差（静态发现，未运行新几何测试）。

实际调用官方 `LunarRadioMapDataset(normalize=False, augment=False, band="both", return_mask=True, return_name=True)`，与独立 mmap 读取及现有 [data/loader.py](../data/loader.py) 的 `LunarDataset(target_mode="raw_db", augment=False, cache_dir=None)` 逐数组精确比较。比较的是 `raw_dem_m`、`target_db`、`training_target_db`、`valid_mask`、`tx_map` 和身份/索引；另行核对 `features[0]=clip(DEM/496,0,1)`，**未把归一化 features 当作原始米值**。没有训练、增强或缓存写入。

最终抽样是每个 split 的首个 single 和首个 multi 地形的 Tx 17，各取双频；固定规则未按误差挑样。每项 DEM/PL 有限，官方返回 float32 输入/标签/mask，工程 mask 为 bool；官方名字为 `sample_id_band`。表中 PL 范围是该样本原始全部像素范围，非全数据范围。

| split / group / sample_id | index_row / hm_row | band | 原始 dB min～max | 有效像素 | 有效且 PL=145 |
| --- | --- | --- | --- | ---: | ---: |
| train / single / `00000_00` | 0 / 0 | 415 | 30.921875～123.125 | 65368 | 0 |
| 同上 | 0 / 0 | 58 | 53.84375～169.375 | 64425 | 0 |
| train / multi / `00007_17` | 24 / 7 | 415 | 30.4375～161.5 | 65092 | 0 |
| 同上 | 24 / 7 | 58 | 53.34375～192 | 21063 | 28 |
| val / single / `00016_00` | 0 / 0 | 415 | 27.578125～133.5 | 65097 | 0 |
| 同上 | 0 / 0 | 58 | 50.46875～183.75 | 33282 | 18 |
| val / multi / `00124_17` | 31 / 14 | 415 | 30.234375～134.625 | 64940 | 0 |
| 同上 | 31 / 14 | 58 | 53.125～185 | 62223 | 37 |

mask 按 `np.unpackbits(..., bitorder="big").reshape(256,256)` 解包，与官方省略参数时的默认位序一致。将位序改成 little 的只读对照，在这 8 项产生 212～4582 个错位像素。有效且恰为 145 dB 的实测计数证明不能用 `PL!=145` 取代 mask。415 的无效像素也存在，其插值填充值不是固定哨兵。

官方默认 `normalize=True` 会把 H 按 `[0,496]`、PL 按 `[20,228]` 缩放并 clip；这些边界来自 train 的声明而非本轮拟合。反归一化不能恢复被裁剪的值。本轮 8 项均未出现超出 PL 边界的像素，不能据此声称全量无越界。metadata 频段范围 `[20,193]` / `[43,228]` 同样是来源声明。

**模板、评分来源与文档差异**

已逐行读完整 `DATA:sample_submission.csv`：列名严格 `ID,PL`，800000 行，ID 唯一、PL 占位数值有限；两频各 100 个 sample_id，每个 band/sample 恰 4000 像素，像素索引在 `[0,65535]`，全部落在对应发布有效 mask 上。解析从第一个下划线拆频段，再从右侧拆像素，保留 sample_id 内下划线；像素为 row-major，即 `divmod(pixel,256)`。未生成预测或提交文件，未用真值填充 CSV。

`manifest.json` 与 `subset_index.csv` 的 100 个身份和顺序完全一致，subset 全部字段与 val 索引一致，100 个地形互异；manifest 指定 30 public + 70 private、seed=2027、one_map_per_terrain、双频共 800000 行。本轮核对总数和身份，不复现随机抽取，也没有未发布的 public/private 逐样本归属文件。manifest 明示 `source=val (arrays)`、`gameable=true`：这是公开 val 格式板，不是隐藏测试排名。

静态评分依据为 `DATA:README.md` 的 Evaluation 段及 `metadata.json.evaluation`：每频有效像素内求 `RMSE_b=sqrt(sum(mask*(pred-PL)^2)/sum(mask))`，本地等权值为 `(RMSE_415+RMSE_58)/2`。README 另称最终排名跨队伍归一化后求和，不能把本地均值称为最终官方排名。manifest 的格式板写的是选定有效像素上的 PL 列 RMSE，也不能不加区分地当作完整图双频均值。

发布根目录唯一 Python 文件为 `lunar_dataset.py`，其中没有评分函数；审计范围未找到独立主办方评分脚本或 `solution.csv`。[training/metrics.py](../training/metrics.py) 的 `BandMetrics` 是工程实现，原版 `pmnet/eval/eval.py` 是论文模型评价工具，都不是已验证的赛事官方评分器。本轮未做预测、RMSE 计算或独立数值参考验证，后者属于后续任务。

发现发布 README 中仍混有旧布局与旧数量：目录式 `train/val`、`train/masks/` 和“28050 training samples”与当前 flat-arrays、train 25720 不符；28050 实际等于本地 train+val。metadata 的 stratified 描述与 README 关于后续 val 随机切分的文字也不完全同义。本轮以实际数组、索引、冻结 val ID 为准，不推导新的划分。README 泛称每个数组第 i 行对应索引，DEM 的 hm_row 去重例外必须保留。

**原版三入口（静态源码发现，未启动/导入原版训练脚本）**

| 入口及相对源码依据 | 输入、依赖与权重 | 审计状态 |
| --- | --- | --- |
| `BASELINE:train_first_UNet.py:45,82` | `K2_UNet(inputs=4,k2_bin=True)`；H/Tx/频率/filtered-H；两频 `k2_bin_415`、`k2_bin_58` 标签；BCEWithLogitsLoss；torch、numpy、accelerate、tqdm、Pillow，以及 loader 的 torchvision | 数据子目录和 K² 标签缺失；accelerate/torchvision 缺失；脚本第 86 行无条件加载 `results/train_k2net/best_k2_model.pth`，该文件不存在，不能声称可直接从零启动 |
| `BASELINE:train_second_UNet.py:55,275` | 4 通道输入拼接 sigmoid K² 成 5 通道 PMNet；torch、numpy、pandas、tensorboard、torchsummary、cv2、matplotlib、tqdm、Pillow、loader 的 torchvision、评价依赖 skimage；固定 K² 权重及配置中的 PMNet 预训练权重 | 两处权重均缺；多个包缺失；动态导入 `config.<name>`，仓库只有 `pmnet/config/` 而无根 `config/`；需明确启动路径/参数。顶层设置 CUDA 默认张量、训练多处 `.cuda()`，当前不可运行 |
| `BASELINE:train_residual_diffusion.py:29,45,230,390` | 冻结 K²/PMNet；7 通道 noisy residual + 4 输入 + PMNet + K²；diffusers 的 UNet2DModel/DDPMScheduler（v_prediction）、accelerate、torchvision、torchmetrics，及共用 torch/numpy/tqdm/Pillow | `pretrained_models/k2unet/best_k2_model.pth`、`pretrained_models/pmnet/best_pm_model.pt` 均缺；diffusers/accelerate/torchvision/torchmetrics 缺失；未运行扩散或加载权重 |

共用数据路径和 PMNet 配置中的外部权重路径逐一检查均不存在，完整字面值和 exists 结果在 JSON；文档不复制作者机器绝对路径。根 `requirements.txt` 仅列 torch、diffusers、torchvision、matplotlib、scikit-image、accelerate，未完整覆盖三入口实际导入。未找到已跟踪 `train_challenge` 入口。

预处理依据为 `BASELINE:dataset/refraction_loaders_mhz.py`：

- 两类 loader 都要求逐文件 `hm/filt_hm/tx/rm415/rm58`，K² 阶段另外要求 `k2_bin_415/k2_bin_58`；当前发布数据无这些目录。第一类按父图与 tile 编码 `hm_<parent>_<tile>.npy`，第二类 DEM 是 `hm_<parent>.npy` 而目标/Tx 带第二索引。不能只替换 root 就匹配比赛合并数组。
- H 与 filtered-H 先减自身最小值；全局尺度分别 `[0,496]`、`[0,140]`，RM 为 `[-200,10]`，K² 为 `[0,1]`；RM NaN 用 -200 填充。第一类第 258～263 行 affine 后 clip 到 `[0,1]`；第二类第 663～668 行只 affine、不 clip。原版原始 RM 未在本地提供，以上是源码常量，未实测原版数值范围。
- 数据发布 metadata 说明 `PL=30-stored_value`，不是简单取负，也不是 RSS；若原版 RM 确与该 stored_value 同源，候选 affine 为 `(230-PL)/210`。这一对应尚未由原始 RM 配对验证，不能当作已验证适配；现有工程的 `(PL-20)/208` 与其语义不同。
- 源码实际输入通道顺序为 H、Tx、binary-frequency、filtered-H（第 386～396 行），频率 415 为 0、58 为 1；可视化辅助函数按前三通道解释为 H/filtered-H/Tx，与 loader 顺序不一致，图片注释不能替代真实输入契约。
- 入口采用 500 原图、默认 split_maps=16、train/val=0.7/0.15，loader 使用 seed=42 重新划分原图；PMNet/扩散入口另设全局 seed=206。这些均不同于比赛已发布的 terrain 级 seed=2027 划分。第一阶段还把 `heavy_aug=True` 共用给验证集；PMNet/扩散验证设 False。不能直接用原版验证流程报告比赛冻结验证成绩。
- README 说明 filtered terrain 是高通滤波结果，但跟踪源码没有生成滤波图、二值 K² 标签的完整脚本/参数；缺少可追溯预处理，不能以临时滤波器、伪标签或随机预训练权重补齐。
- 扩散 wrapper 将归一化 RM 用 `2u-1` 变换，残差是变换后的 GT 减变换后的 PMNet，不是原始 dB 残差；采样组合结果 clamp 到 `[-1,1]` 再映射 `[0,1]`。原版训练/评价没有比赛 packed-mask 读取与同等 masked dB 指标适配。上述均为静态发现，不表示已运行并验证其结果。

当前工程另外有静态差异：[data/loader.py](../data/loader.py) 是监督读取器，test 路径不可作为已实现的无标签入口；[training/losses.py](../training/losses.py) 的 loss 除以 208 或 208²，且缺一频会平均剩余项；[data/transforms.py](../data/transforms.py) 使用公开固定尺度。以上仅记录后续适配注意项，本轮不修复或扩展。

**环境与资源快照（已执行）**

指定解释器：Python 3.11.17，NumPy 2.4.6，torch 2.5.1+cu124（CUDA build 12.4）；Linux x86_64。numpy/torch 实际导入成功。其余包仅通过 `find_spec` 和 distribution metadata 定位，不能称为完整 import/ABI 测试：matplotlib 3.11.2、tqdm 4.70.1、pytest 9.1.1、Pillow 12.3.0 可定位；torchvision、diffusers、accelerate、skimage、scipy、pandas、cv2、torchsummary、tensorboard、torchmetrics 均不可定位。scipy 是发布生成说明中的依赖，不是本轮合并数组读取的必要依赖。

审计子进程内 `torch.cuda.is_available()=False`、device_count=0，告警 `Can't initialize NVML`；`CUDA_VISIBLE_DEVICES` 未设置。其 `nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.used --format=csv` 退出码 9，报告无法与 NVIDIA 驱动通信。主代理另用直接工具调用执行 `nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv`，退出码 0：可见 8 张 H100 80GB HBM3，各 81559 MiB；当时 0～6 号占用约 2235～2239 MiB，7 号占用 78035 MiB。完整快照见 `reports/frequency_film/direct_gpu_snapshot.json`。Python 子进程探测失败的独立记录见 `parent_gpu_snapshot.json`。这些结果反映执行上下文的设备访问差异；尚未验证训练进程 CUDA 分配或进行 GPU 训练/计时，开始短训练前须重新检查。未安装软件。

已实际读取两个历史 Tiny 验证报告，允许仅作历史记录引用：

| 工程相对报告 | 记录的 full 项数 | 415 RMSE | 5775 RMSE | 等权均值 dB |
| --- | ---: | ---: | ---: | ---: |
| `reports/tiny_unet_50ep_seed42_val_20261015.json` | 4660 | 5.30179547 | 7.73610790 | 6.51895169 |
| `reports/tiny_unet_w32_bs128_100ep_seed42_val_20261020.json` | 4660 | 5.19777621 | 7.49725213 | 6.34751417 |

这些是读取到的旧报告，不是本轮复测，也不是 B/C 成绩或 FiLM 改善证据。历史 checkpoint 未加载，模型兼容性/预测回归尚未验证。

**实际命令、证据与限制**

核心测量共执行 4 次脚本命令：保护快照 before 一次、数据审计两次、保护快照 after 一次。除此之外执行了 `rg/cat/sed/head` 静态阅读、Git 只读查询、JSON 结果读取及文档检查；不把这些算成模型测试。替换变量后核心命令为：

```bash
export AUDIT_DATA_ROOT="$DATA_ROOT" AUDIT_BASELINE_ROOT="$BASELINE_ROOT"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -B reports/frequency_film/snapshot.py before
"$PYTHON" -B reports/frequency_film/audit_task1.py
"$PYTHON" -B reports/frequency_film/audit_task1.py
"$PYTHON" -B reports/frequency_film/snapshot.py after
```

这是一轮执行记录，不是重复运行整段的建议：before 拒绝覆盖已有快照；两次 audit 之间修正了审计脚本的注释解析，并把 multi 抽样从 Tx 0 改为 Tx 17。首次退出码 1（61 项中 60 项通过），原因仅为错误将 val terrain 文件的六行注释当 ID；没有发现数据划分错误。首次证据保留为 `audit_attempt1.json`。最终退出码 0，61/61 通过。两次运行共记录 122 项聚合检查、16 次样本/频段读取（两轮部分重叠）；最终覆盖为 8 项，不能称为 16 个独立样本。每次 audit 内另运行 2 个 subprocess：nvidia-smi（9）及原仓库 git ls-files（0）；GPU 不可见单独列限制，不伪装成 CUDA 检查通过。

输出均位于以下授权位置：

- `docs/audit.md`：本审计结论。
- `reports/frequency_film/snapshot.py`、`audit_task1.py`：一次性最小审计脚本，不是后续产品 CLI。
- `reports/frequency_film/protected_before.json`、`protected_after.json`：前后文件 stat/hash、Git 状态与差异。
- `reports/frequency_film/audit_attempt1.json`、`audit_evidence.json`：首次失败记录与最终数组、索引、抽样、模板、依赖/GPU、历史报告和原版静态 AST 证据。

没有全扫描 PL/DEM 数值或全解包全部 mask；模板检查只读其 200 个 band/sample mask，索引和模板则是全表扫描。未解压 ZIP、未执行原版 main、未构造模型、未前后向、未训练、未评价、未拟合统计、未检查隐藏 test。61 项是脚本中的聚合断言数，不能等同于 61 个独立测试用例。

必要后续：后续任务再实现/测试无标签读取、几何和频率模型、原始 dB 损失及独立指标参考；A 必须先明确 K²/高通滤波来源与参数、RM 配对转换、布局/划分/mask 适配，补齐依赖与真实权重并修正启动路径，才能另行安排运行；test 与独立官方评分实现仍待提供。当前 GPU 状态只需如实保留，训练阶段再检查，不在本轮处理。

审计子任务的末尾保护复核：after 快照与 before 比较，受保护文件变更为 0；原仓库 Git 状态完全相同，当时 HEAD/分支不变，计划/工作流/原数据/历史 checkpoint 均保持其记录身份。允许写入的审计文档和忽略证据目录不参与保护差异。该结论对大文件是 stat 层保证，不宣称逐字节全量哈希证明。随后主代理更新文档索引和轮次记录，并按 RLCR 流程本地提交；原始数据、原版仓库与历史权重持续保持只读。
