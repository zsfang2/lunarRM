# 配置

原有常用配置为[完整模型](physics_unet.json) 与 [基础 U-Net](tiny_unet.json)。
JSON 展开了常用超参数，可直接编辑后运行：

```bash
python train.py --config configs/physics_unet.json --data-root /path/to/lunarRM -gpu 0
```

使用 `--config` 加载指定 JSON；省略该参数时使用内置默认设置。
命令行参数可覆盖 JSON 中的训练设置；模型名称必须与 JSON 的 `experiment` 一致。
其他对照通过 `--experiment` 选择，名称见 [模型说明](../models/README.md)。

新实验配置：[geometry_residual](geometry_residual.json)、[frequency_film](frequency_film.json)、
[geometry_fspl_only](geometry_fspl_only.json)。这些profile目前默认仅打印配置和参数量；
受预算训练路径尚待接入，不能使用旧循环执行。冻结统计与开关说明见
[频率模型](../docs/frequency_model.md)。
