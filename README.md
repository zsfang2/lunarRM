# LunarRM

输入月面 DEM、发射机位置和频率，输出完整 `256×256` 路径损耗图，单位 dB。
当前实现共享几何残差 U-Net（B）及频率 FiLM（C），共用七通道、冻结 train 归一化、
FSPL 与有符号残差、双频等权原始 dB MSE。支持受预算短训练、步边界恢复、独立评价、
无标签完整图预测、模板 CSV 导出及配对诊断/计时。

| 方法 | 已完成范围 | 正式准确率 |
|---|---|---|
| A：外部 RadioLunaDiff 的 K² → PMNet → 残差扩散 | 三入口兼容性审计；缺输入/预处理、权重、依赖及接口适配 | 未训练、未测 |
| B：`geometry_residual` | 真实 2+1 步、固定四项 val 子集、恢复/预测/导出/诊断 | 未正式训练、未全量评价 |
| C：`frequency_film` | 与 B 相同功能范围，额外频率 MLP/FiLM | 未正式训练、未全量评价 |

固定子集两频平均 RMSE：B **16.793725 dB**、C **16.793159 dB**，仅为功能验证。
历史 Tiny 完整验证记录为 **6.347514 dB**，范围和模型不同，不能据此归因 FiLM 优劣。
实际预算、逐频指标、成本、历史数值回归和命令证据见[结果与验证](docs/results.md)。
算法及输入契约见[模型教程](docs/frequency_model.md)，原版阻塞见[审计快照](docs/audit.md)。

## 环境与检查

从仓库根目录执行。已有可用的 `lunar` 环境可直接使用；本次环境为 Python 3.11.17、
PyTorch 2.5.1+cu124、NumPy 2.4.6、matplotlib 3.11.2。新环境示例：

```bash
conda create -n lunar python=3.11 pip -y
conda activate lunar
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt pytest
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

export LUNAR_DATA_ROOT=/path/to/dataset
export LUNAR_BASELINE_ROOT=/path/to/RadioLunaDiff
LUNAR_TEST_DATA_ROOT="$LUNAR_DATA_ROOT" python -B -m pytest -q tests
```

CUDA 构建需与本机驱动兼容；也可使用 `--device cpu`。沙箱若无法连接 GPU 或创建
DataLoader 共享 socket，需在允许这些资源的环境验证；不能由此断言宿主没有 CUDA。
审查修复后的完整回归 **145 passed**，包含CUDA FP16溢出恢复及评价/导出精度一致性测试；
此前Round8受限独立审查为 **131 passed、2 worker socket 失败**。
未安装 A 的额外依赖。所有数据只读，输出必须在数据根目录外。

## 一条完整的 B/C 运行流程

下面是**新工作区、尚未分配 smoke 账本**的重现命令。当前本地已有各 3 步的运行和
固定账本，不能删除或重建以重跑。已有权重可直接用于后面的只读评价、预测和诊断。
本次没有执行下面的正式训练或全量模型验证命令。

先审计输入/原版依赖，生成一次 train-only 统计，检查三种配置：

```bash
python -B -m training.audit --data-root "$LUNAR_DATA_ROOT" \
  --baseline-root "$LUNAR_BASELINE_ROOT" --output reports/frequency_film/audit.json
python -B -m data.normalization --data-root "$LUNAR_DATA_ROOT" \
  --output cache/frequency_train_normalization_v1.json
python train.py --config configs/geometry_residual.json --device cpu --dry-run
python train.py --config configs/frequency_film.json --device cpu --dry-run
python train.py --config configs/geometry_fspl_only.json --device cpu --dry-run
```

已有统计/报告不覆盖；归一化只扫描 train 的 DEM/Tx，不读取 PL/mask、不优化。
新 profile 默认仅检查，不访问训练数据或训练 GPU，也不创建 run。
`geometry_fspl_only`保留可训练几何残差，同时关闭频率通道和 FiLM。

以下首次短训练显式覆盖 JSON 默认 batch4 为本次验证所用 batch2，固定 seed42。
每模型原累计上限50步/300训练秒，B/C合计100步/600秒；两次调用只做2+1步：

```bash
python train.py --config configs/geometry_residual.json --data-root "$LUNAR_DATA_ROOT" \
  --device cuda:0 --batch-size 2 --num-workers 0 --threads 1 --seed 42 \
  --smoke --max-steps 50 --max-seconds 300 --pause-after-steps 2 \
  --budget-file reports/frequency_film/smoke_budget.json --output-dir runs/geometry_residual_smoke
python train.py --config configs/frequency_film.json --data-root "$LUNAR_DATA_ROOT" \
  --device cuda:0 --batch-size 2 --num-workers 0 --threads 1 --seed 42 \
  --smoke --max-steps 50 --max-seconds 300 --pause-after-steps 2 \
  --budget-file reports/frequency_film/smoke_budget.json --output-dir runs/frequency_film_smoke
python train.py --resume runs/geometry_residual_smoke/last.pt --smoke --pause-after-steps 1
python train.py --resume runs/frequency_film_smoke/last.pt --smoke --pause-after-steps 1
```

smoke只验证固定single/multi子集，保存`last.pt`，不产生正式`best.pt`。账本、旁边的
`.identity`/`.lock`及绑定run必须保留。恢复不退款、不扩额、不重放已消费batch；
总epochs、数据/配置/源文件、PyTorch版本和线程数等必须匹配。上述恢复适用于同一实现下
刚产生的状态；保存的Round6权重与当前源码身份不同，**当前版本会拒绝其优化恢复**，
但支持独立推理。精确CPU恢复、pending评价/选模/报告恢复及模糊事务拒绝规则见
[训练与恢复](training/README.md#bc受预算执行与步恢复)。

独立子集评价与固定完整图预测：

```bash
python evaluate.py --checkpoint runs/frequency_film_smoke/last.pt \
  --data-root "$LUNAR_DATA_ROOT" --device cpu --batch-size 1 --num-workers 0 \
  --max-per-band 1 --output reports/frequency_film/checkpoint_subset.json
python predict.py --checkpoint runs/geometry_residual_smoke/last.pt \
  --data-root "$LUNAR_DATA_ROOT" --split val --device cuda:0 --batch-size 2 \
  --sample-ids 00016_00 00124_00 --output-dir reports/frequency_film/maps_b
python predict.py --checkpoint runs/frequency_film_smoke/last.pt \
  --data-root "$LUNAR_DATA_ROOT" --split val --device cuda:0 --batch-size 2 \
  --sample-ids 00016_00 00124_00 --output-dir reports/frequency_film/maps_c
```

`--max-per-band`取索引前N项，每频1项的入口检查与结果表的single/multi四项子集不同。
完整图预测只读输入，重放checkpoint内统计；不需要标签或外部统计文件。图为float32
`(1,256,256)` raw dB，附身份/Hz/单位/维度/权重/统计/输入/代码/图摘要清单，保留全部像素。

创建明确标记的20行小模板，然后独立导出并生成固定诊断：

```bash
python - <<'PY'
import csv
with open("reports/frequency_film/small_template.csv", "x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["ID", "PL"])
    for pixel in (65535, 257, 0, 512, 3):
        for band in ("58", "415"):
            for sample in ("00124_00", "00016_00"):
                writer.writerow([f"pl{band}_{sample}_{pixel}", 0])
PY
python predict.py --manifest reports/frequency_film/maps_b/manifest.json \
  --template reports/frequency_film/small_template.csv --csv reports/frequency_film/export_b.csv
python predict.py --manifest reports/frequency_film/maps_c/manifest.json \
  --template reports/frequency_film/small_template.csv --csv reports/frequency_film/export_c.csv
python -m training.diagnostics \
  --manifest-b reports/frequency_film/maps_b/manifest.json \
  --manifest-c reports/frequency_film/maps_c/manifest.json --data-root "$LUNAR_DATA_ROOT" \
  --device cuda:0 --threads 1 --warmups 5 --repeats 20 \
  --template reports/frequency_film/small_template.csv --output-dir reports/frequency_film/paired_diagnostics
```

导出保留ID与原顺序，sample_id内下划线完整保留，pixel按C-order查预测图；模板PL只是占位。
诊断只对固定公开val身份附加GT/mask；GT/error/剖面按有效区显示，GT频差用mask交集，
两方法/两频共享色标。分别记录纯网络与内存DEM/Tx到CPU图的计时，磁盘/CSV另计。
已有输出目录或文件拒绝覆盖，重复只读实验请用新路径。

## 正式训练与完整验证命令（本次未执行）

```bash
python train.py --config configs/frequency_film.json --data-root "$LUNAR_DATA_ROOT" \
  --device cuda:0 --execute --epochs 20 --max-seconds 86400 --output-dir runs/frequency_film_formal
python train.py --resume runs/frequency_film_formal/last.pt --execute
python evaluate.py --checkpoint runs/frequency_film_formal/best.pt \
  --data-root "$LUNAR_DATA_ROOT" --device cuda:0 --output reports/frequency_film/val_full.json

# 全val完整图及公开800000行格式板导出；也是未执行的可选命令。
python predict.py --checkpoint runs/frequency_film_formal/best.pt \
  --data-root "$LUNAR_DATA_ROOT" --split val --device cuda:0 \
  --output-dir reports/frequency_film/all_val_maps --template "$LUNAR_DATA_ROOT/sample_submission.csv"
```

正式B可替换为`configs/geometry_residual.json`和独立输出目录。新profile只有`--smoke`或
`--execute`进入优化。完整验证要求发布val全部4660个唯一身份；每频先累计有效像素SSE，
分别开方求RMSE再等权平均。仅完整官方覆盖可选正式best，subset/synthetic不可。
本地模板是公开val格式检查，隐藏test输入缺失；不能把val改名为test或声称比赛排名。

## 文件与模块

| 位置 | 已实现职责 |
|---|---|
| [train.py](train.py)、[run_train.sh](run_train.sh) | 配置检查、显式B/C预算执行、旧模型入口 |
| [evaluate.py](evaluate.py)、[predict.py](predict.py) | checkpoint评价、完整图/manifest、独立模板导出 |
| [data/](data/README.md) | `paths.py`路径；`storage.py`只读数组/身份；`loader.py`输入/监督视图与工厂 |
| [data/geometry.py](data/geometry.py)、[data/normalization.py](data/normalization.py) | 原始天线几何、train-only统计/冻结七通道适配 |
| [data/features.py](data/features.py)、[data/transforms.py](data/transforms.py) | 物理FSPL与旧特征、空间D4/旧归一化 |
| [data/sampling.py](data/sampling.py)、[data/cache.py](data/cache.py) | 双频均衡/已消费游标、旧物理特征缓存 |
| [models/](models/README.md) | `network.py`工厂/输出/共享forward；`unet.py`卷积块；`frequency_unet.py`共享FiLM；`presets.py`模型定义 |
| [training/config.py](training/config.py)、[configs/](configs/README.md) | 参数合并/契约；B/C、解析频率对照与旧profile JSON |
| [training/frequency_engine.py](training/frequency_engine.py)、[training/budget.py](training/budget.py) | B/C共同循环、持久累计预算与终止恢复 |
| [training/checkpoint.py](training/checkpoint.py)、[training/frequency_checkpoint.py](training/frequency_checkpoint.py) | v1/v2读取、严格恢复与嵌入统计独立加载 |
| [training/engine.py](training/engine.py) | 旧模型训练及epoch恢复 |
| [training/losses.py](training/losses.py)、[training/metrics.py](training/metrics.py) | 新严格等频dB MSE、旧损失、float64双频指标 |
| [training/evaluation.py](training/evaluation.py)、[training/validation_population.py](training/validation_population.py) | 评价分派、冻结`validation_population.json`与完整覆盖门槛 |
| [training/prediction.py](training/prediction.py) | 输入专用预测、完整图身份与严格CSV映射 |
| [training/reporting.py](training/reporting.py)、[training/diagnostics.py](training/diagnostics.py)、[training/benchmark.py](training/benchmark.py) | 旧分组/例图、固定配对图/剖面、两种计时/大小 |
| [training/audit.py](training/audit.py)、[training/provenance.py](training/provenance.py) | 原版/数据审计、代码身份 |
| [tests/](tests/README.md)、[docs/](docs/README.md) | 物理/模型/训练/预测/诊断回归，设计/审计/教程/结果 |

`runs/`、`reports/`、`cache/`保存本地权重、证据和统计，均由Git忽略；数据根独立存放。
旧`tiny_unet`和11通道`physics_unet`保留原输出尺度/v1格式/epoch恢复，旧profile不带执行
开关时仍可启动训练；使用新流程时请明确配置。历史兼容核验见[结果记录](docs/results.md)。
项目旧两阶段RLDiff保存在`archive/rldiff-before-frequency-film-20261026`（`451f1c7`），
可用`git show archive/rldiff-before-frequency-film-20261026:rldiff/README.md`读取；它与外部三阶段A分开记录。
