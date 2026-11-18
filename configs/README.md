# 配置

本目录保留已有模型配置。本轮分版本消融配置位于 [experiments/](../experiments/README.md)，
公共训练参数在 `experiments/settings.sh`，各版本 `config.json` 只记录模型差异。

当前B/C配置为[geometry_residual](geometry_residual.json)与[frequency_film](frequency_film.json)，
以及[geometry_fspl_only](geometry_fspl_only.json)解析频率对照。默认batch4、epochs20、seed42、
workers4。JSON展开常用超参数，可直接选择配置启动训练：

```bash
python train.py --config configs/frequency_film.json \
  --data-root /path/to/dataset -gpu 0 --execute \
  --epochs 50 --batch-size 4 --output-dir runs/frequency_film_50ep_seed42
```

使用 `--config` 加载指定 JSON；省略该参数时使用内置默认设置。
命令行参数可覆盖 JSON 中的训练设置；模型名称必须与 JSON 的 `experiment` 一致。
其他对照通过 `--experiment` 选择，名称见 [模型说明](../models/README.md)。

首次训练前按[根README](../README.md)生成归一化统计；同一数据集的三个配置共用统计文件。
新频率模型训练命令包含`--execute`。完整安装、训练和恢复命令见根README，
冻结统计/消融见[频率模型](../docs/frequency_model.md)。

三个配置默认开启4个数据加载worker，主进程加载可设置`--num-workers 0`。
正式训练默认按epoch保存，`--save-every-steps 500`增加中途保存点。
`--amp-dtype bfloat16`启用BF16；`--amp`保持FP16；省略精度参数使用FP32。

旧[physics_unet](physics_unet.json)与[tiny_unet](tiny_unet.json)保留原默认执行语义；
其训练命令不加`--dry-run`会进入旧循环。请明确模型配置，避免混用旧208尺度与新1dB尺度。
