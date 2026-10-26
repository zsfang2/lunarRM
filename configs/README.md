# 配置

当前B/C配置为[geometry_residual](geometry_residual.json)与[frequency_film](frequency_film.json)，
以及[geometry_fspl_only](geometry_fspl_only.json)解析频率对照。默认batch4、epochs20、seed42、
workers0；已执行的B/C功能短训练显式覆盖batch2。JSON展开常用超参数，先检查配置：

```bash
python train.py --config configs/frequency_film.json --device cpu --dry-run
```

使用 `--config` 加载指定 JSON；省略该参数时使用内置默认设置。
命令行参数可覆盖 JSON 中的训练设置；模型名称必须与 JSON 的 `experiment` 一致。
其他对照通过 `--experiment` 选择，名称见 [模型说明](../models/README.md)。

新profile默认只打印配置和参数量，不创建run或访问训练GPU；`--smoke`显式进入固定子集
受预算循环，`--execute`进入正式执行。恢复要求原配置/源码/环境和累计分配一致。
完整首次运行与恢复命令见[根README](../README.md)，冻结统计/消融见[频率模型](../docs/frequency_model.md)。

旧[physics_unet](physics_unet.json)与[tiny_unet](tiny_unet.json)保留原默认执行语义；
其训练命令不加`--dry-run`会进入旧循环。请明确模型配置，避免混用旧208尺度与新1dB尺度。
