# Frequency workflow checks

Run from the repository root with an environment containing NumPy, PyTorch and pytest:

```bash
python -m pytest -q tests
LUNAR_TEST_DATA_ROOT=/path/to/dataset python -B -m pytest -q tests
```

`test_frequency_contracts.py` checks raw metre geometry against independent formulas,
including all D4 transforms and invalid configurations. `test_frequency_workflow.py`
checks input-only reads, supervised masks/identity, malformed indices and legacy parity.
The optional real-data cases compare eight train/val × single/multi × band items with
the published loader without normalizing labels. An explicitly supplied invalid data
root fails; only an unset root skips these two cases. Fixtures never write to that root.

Normalization tests compare streamed train moments with independent float64
pixel formulas, verify frozen replay and validation independence, reject invalid
artifacts/double application, and exercise normalized input-only views. FSPL
tests compare distance/Hz formulas, legacy calls and signed 1 dB output composition.
The tests also exercise persistent spawned workers; restricted environments
must permit local process-sharing sockets for that test to run.

Model tests cover common initialization, identity FiLM, mixed-frequency/batch-1
256² output, conditional sensitivity and projection-then-MLP gradients using
synthetic tensors. Factory tests run all three models on label-free fixtures,
exercise ablations and reject unsafe legacy training dispatch. Audit tests keep
required checks as failures when Dataset construction fails.

`test_frequency_prediction.py` exercises the public input-only prediction CLI after
removing all labels/masks and external normalization, with label stat/open forbidden.
Saved full maps and ordered CSV are checked independently with asymmetric row/column
values, signed values, underscore-containing sample IDs and shuffled templates.
Negative cases reject duplicate/missing identities, invalid pixels, damaged maps,
unsafe paths, overlapping outputs, invalid selections and unavailable test inputs.
Non-finite network output cannot publish a manifest; FP32/TF32 settings are restored
even on failure. Standalone export produces the same CSV without loading a model.

`test_frequency_diagnostics.py` uses asymmetric coordinates and partially/disjoint
masks to check GT, error and paired-difference masking, fixed Tx-row profiles and
identity/axis rejection. Its timed-event trace verifies that network timing excludes
preparation/transfers while every raw-input timing recomputes geometry/normalization
and includes transfers and the CPU result. Frozen prepared inputs match the Dataset;
actual serialized pure weights are distinguished from optimizer checkpoints. The
legacy renderer regression requires the shared adapter's explicit frequency input.

Strict-loss cases distinguish per-band pixel weighting from pooled/per-sample
averages, preserve gradients with invalid NaN/Inf values, skip missing bands and
retain the legacy loss scale. Metrics are checked against independent float64
NumPy on identical predictions partitioned into different batches. Frozen official
coverage tests reject missing/duplicate identities and synthetic/subset best
selection. D4 fixtures use asymmetric targets and check both target tensors.

`test_frequency_training.py` exercises the actual shared model on synthetic 256²
fixtures: exact CPU 3-step versus 1+2-step replay (weights, AdamW, scheduler, AMP,
RNG and consumed cursor), missing-band/no-progress and wall-clock stops, durable
shared B/C allocations, exhausted restarts, missing/stale/reset state rejection,
changed schedule/features/units/statistics, CLI default/check and smoke dispatch,
and v2 inference after removing labels and the external normalization file.
Spawn-worker prefetch tests compare the resumed sequence to the consumed prefix;
they require local IPC socket permission. These optimizations are fixture tests,
not evidence of real-data B/C smoke training. All real data remains read-only.

Fault-injection regressions interrupt empty-epoch/exhausted validation, evaluation
completion, before/after best publication and final reporting. Resumes finish
pending work before optimization, preserve the minimum best score and never spin
on an empty loader. Formal runs recover an atomic checkpoint written before its
ledger commit; smoke keeps strict per-batch accounting. Controlled coverage-valid scores in these tests are
synthetic bookkeeping inputs, not measurements on official validation data.

The Round8 source regression records 133 passing tests in an unrestricted environment;
the independent restricted run records 131 passes and the two worker socket failures.
Historical Tiny/physics base-versus-current numerical checks and the real B/C smoke,
prediction/export and diagnostic evidence are consolidated in [results](../docs/results.md).
The historical Tiny uses real protected weights; the physics compatibility checkpoint
is explicitly synthetic. Round9 documentation-only delivery reused the frozen full-suite log.

Review regressions simulate a missing unified GradScaler API, reject replaced PL/mask
files during supervised checkpoint evaluation, and forbid label access during prediction.
An optional real CUDA FP16 convolution produces a finite 20 dB residual with overflowing
scaled gradients: it checks six skipped batches followed by two actual updates, a committed
overflow interruption/resume, scaler state, optimizer counters, and skip/time/empty-epoch
termination. FP32 non-finite gradients stop without overwriting the last good checkpoint. CUDA tests skip when unavailable;
all optimization in these regressions uses temporary synthetic data and independent ledgers.
The Round10 host run executes the CUDA regression and both worker cases: 140 passed
in 110.57 seconds. Two deprecation warnings come from deliberately exercising the legacy
GradScaler fallback on the installed newer PyTorch; old versions were not installed.

Evaluation precision regressions check frequency FP32/TF32-off behavior inside an
outer autocast context, restoration on success and forward failure, and unchanged
legacy evaluation behavior. A CUDA case compares all four actual shared-model outputs
with persisted predict_maps arrays at the same batch size, then checks reported RMSE
against an independent float64 reference. It uses an untrained inference fixture.
The Round11 host run passes all 145 tests in 113.08 seconds, including both CUDA cases
and worker IPC tests; the two legacy GradScaler deprecation warnings remain expected.

Efficiency regressions check epoch/periodic checkpoint writes (including absence of
per-batch ledger writes), replay after losing unsaved updates, persistent-worker
ordering/augmentation across epochs, and CUDA BF16 training/resume without a scaler.

2026-11-16 efficiency update: the complete suite passed **152 tests in 122.10s**,
including CUDA BF16/FP16 and worker IPC cases. GPU tests used a separate H100;
two expected warnings exercise the legacy GradScaler fallback. This validates
correctness, not a measured real-data throughput improvement.


`test_path_ablations.py` 检查路径特征的独立物理参考、八种 D4 增强对齐、
频率缩放、缓存复用、训练输入统计和无标签推理；检查五个模型的通道/参数量，
增量版本的共有参数初始化及新增通道梯度，实际短训练和恢复，以及诊断边界对无效标签的处理。

2026-11-18 路径消融更新：完整回归 **165 passed、2 skipped**，用时 131.01 s。
两项跳过为未设置 `LUNAR_TEST_DATA_ROOT` 的官方加载器对照；GPU 与多进程测试通过。
两条 warning 来自已有 GradScaler 兼容回归。JUnit 记录位于本地 `reports/path_ablations_checks.xml`。
新版完整验证入口独立复现旧基线的平均 RMSE 5.133179 dB。

`test_path_benchmark.py` 检查 CPU/Torch 路径参考在单像素、单行列、边角 Tx、
不同采样间隔与网格尺度下的一致性，贴近遮挡边界的 LoS 符号和频率缩放，
无缓存输入与训练 Dataset 的通道一致性，以及每次端到端计时均重新执行路径计算。
CUDA 可见时同时运行 GPU 物理参考测试。
包含整数长度斜线路径的采样点数回归，及非零新增通道权重下的 NumPy/Torch
预测图对照；后者移除标签并禁止缓存访问，使用 checkpoint 内嵌统计完成预测。

2026-11-18 GPU 路径与计时更新：`python -m pytest -q tests` 完整回归
**181 passed、2 skipped**，135.56 s。CUDA 路径、预测输出、FP16/BF16 和多进程测试通过；
两项跳过仍为未启用的官方加载器对照，两条 warning 为既有 GradScaler 兼容回归。
JUnit 记录位于本地 `reports/path_latency_checks.xml`。
