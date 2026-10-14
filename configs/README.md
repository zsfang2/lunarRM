# 配置

只保留两个常用配置：[完整模型](physics_unet.json) 与 [基础 U-Net](tiny_unet.json)。
JSON 展开了常用超参数，可直接编辑后运行：

```bash
python train.py --config configs/physics_unet.json --data-root /path/to/lunarRM -gpu 0
```

使用 `--config` 加载指定 JSON；省略该参数时使用内置默认设置。
命令行参数可覆盖 JSON 中的训练设置；模型名称必须与 JSON 的 `experiment` 一致。
其他对照通过 `--experiment` 选择，名称见 [模型说明](../models/README.md)。
