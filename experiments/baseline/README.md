# baseline

当前的 7 通道 FiLM 模型，作为本轮参考。

输入 7 通道；width=32；输出 1 通道路径损耗图（dB）。训练器和评价器与其他版本共用。

修改公共超参数：[settings.sh](../settings.sh)。模型差异保存在 [config.json](config.json)。

```bash
bash experiments/baseline/train.sh
# 同一组实验应同步调整训练设置；以下是覆盖方式示例。
GPU_ID=0 BATCH_SIZE=32 LR=3e-4 bash experiments/baseline/train.sh
```

默认后台训练，结束后自动评价 `best.pt` 并生成 PNG 和 CSV。实际目录由启动信息打印，位于 `runs/ablations/baseline/`。

单独评价已有训练：

```bash
bash experiments/run.sh baseline evaluate runs/ablations/baseline/实际训练目录
```

完整步骤、路径缓存准备及公平比较约定见 [实验说明](../README.md)。
