# 月面路径损耗数据集说明

本仓库使用 ICASSP 2027 首届月面路径损耗图预测挑战的数据。一个样本由一块月面数字高程模型（DEM）、一个发射机（Tx）位置和一个频率组成。标签是该频率下整块地形的正路径损耗（PL），数值越大，接收信号越弱。两频共享 DEM 和 Tx，可逐位置配对。本项目部署接口为 `(DEM, Tx, f) → 一张 256 × 256 PL 图`。[竞赛数据入口](https://www.kaggle.com/competitions/the-first-lunar-pathloss-radio-map-prediction-challenge) · [本地发布说明](/home/DataDisk/zsfang/lunarRM/README.md)

## DEM 从哪里来

地形由程序合成。生成器根据撞击坑的直径构造坑底、坑壁、坑缘及外围地貌，模拟陨坑叠加和地形随时间扩散，再加入小尺度粗糙度。作者用月球勘测轨道飞行器相机（LROC）的实测地形检验坡度分布和粗糙度等统计特征。LROC 在这里提供地貌统计参照。发布索引只标识模拟地块，无法据此对应到月面经纬度。[作者的地形生成技术报告](https://radiolunadiff.github.io/static/pdf/Lunar_Terrain_Generation_Review_Rebuttal%20%283%29.pdf) · [地形生成器](https://github.com/anderspearson206/LunarTerrainGenerator)

500 幅 1024 × 1024 m 的母地形各切成 16 块，得到 8,000 块 256 × 256 像素的 DEM，水平分辨率为 1 m/像素。高程以每块最低点为零，单位为米，存为 float32。发布的训练归一化范围为 0–496 m。比较不同块时，应使用块内高差、坡度等相对量。发布方打乱了地块编号，未提供母图对应关系。[发布说明的划分方法](/home/DataDisk/zsfang/lunarRM/README.md#split-methodology) · [元数据](/home/DataDisk/zsfang/lunarRM/metadata.json)

## Tx、Rx 和频率

| 项目 | 发布配置 |
|---|---|
| Tx 位置 | 每次仿真启用一个 Tx，天线沿竖直方向高出所在格点地面 3 m。索引给出 `tx_row, tx_col`，可在对应像素写 1 重建 one-hot 图。 |
| Tx 天线和功率 | 1×1 PlanarArray，各向同性方向图，垂直极化，发射功率 20 dBm。 |
| 两个频段 | 中心频率分别为 415 MHz 和 **5775 MHz**，带宽分别为 10 MHz 和 80 MHz。文件名中的 `58` 代表后者。 |
| Rx 表面 | 复制地形三角网格并沿世界 z 轴整体上移 1 m。接收面随地形起伏，斜坡处仍按竖直高度定义。每个接收三角面使用各向同性探针，无单独接收阵列。 |
| 面元到像素 | 求解器按命中的接收三角面累计增益，后处理以各面重心为采样位置，将结果插值到规则栅格。一个发布像素可以综合相邻面元的观测。 |

同一地块可以对应多个 Tx 位置，每个位置各有两次频率观测。分析中要区分「固定地形移动 Tx」与「固定地形和 Tx 改变频率」。[发布元数据中的 simulation 和 storage 字段](/home/DataDisk/zsfang/lunarRM/metadata.json)

## 射线追踪怎样生成标签

使用 **Sionna RT 1.1.0**，后端为 Mitsuba 3 和 Dr.Jit。每个 Tx 的名义采样预算为 **40 亿个发射方向**，允许最多 **100 次材料交互**。启用视距直达、镜面反射、朗伯漫反射和折射（穿过材料的透射路径）。该版本的 RadioMapSolver 不含绕射。因而坑缘背后的有效信号可以来自间接路径，不能仅凭出现阴影边缘就断定存在绕射。[发布配置](/home/DataDisk/zsfang/lunarRM/metadata.json) · [1.1.0 求解器源码](https://github.com/NVlabs/sionna-rt/blob/v1.1.0/src/sionna/rt/radio_map_solvers/radio_map_solver.py)

地形统一使用月壤材料 `nasa_lunar_regolith`。发布方标注材料参数参考 NASA/TM-2024-003513 §4.2.1。厚度 10 m，相对介电常数 3.411，体密度 1.8824 g/cm³，散射系数 0.632，交叉极化参数 0.1。损耗角正切在低／高频分别为 0.00452／0.00851，电导率分别为 0.0003562／0.009324 S/m。因此频率同时影响自由空间传播与材料响应。[发布元数据的 material 字段](/home/DataDisk/zsfang/lunarRM/metadata.json)

标签为无量纲总路径增益 G 对应的 **PL = −10 log₁₀(G)**，单位 dB，发布数组为 float16。按固定发射功率可换算接收功率 **RSS[dBm] = 20 − PL[dB]**。公开数组保存合成后的标量损耗。单条射线的交互历史、各类路径功率、复场相位以及生成时的原始三角面索引都不能从这个标量唯一还原。[数据单位和转换说明](/home/DataDisk/zsfang/lunarRM/metadata.json)

## 插值、缺测与有效掩码

1. 对接收面元重心使用 SciPy 的线性 `griddata` 投影到 256 × 256 栅格，生成流程再用 `flipud` 对齐发布行坐标。读取发布数组时，DEM、Tx 行列、PL 和掩码共用该坐标。
2. 有限采样会留下未解析位置。发布方变更求解器种子，对非空结果取平均。生成阶段最多 15 次，目标是每图剩余空格少于 1,000。精化从种子 30 起最多 60 次，目标是剩余空格不超过 500，改善过小时可提前结束。
3. 最终仍缺测时，415 MHz 用线性插值填补，5775 MHz 用 145.0 dB 常数填补。两个频率都提供由填补前结果得到的有效掩码，1 表示有效，0 表示填补。float16 量化也可能让有效标签恰好等于 145.0 dB，判断有效性应读取对应频率的掩码。

计算监督和评分时只用有效像素。计算空间梯度需要差分两端都有效，计算同位置的跨频差需要两个掩码的交集。[缺测流程](/home/DataDisk/zsfang/lunarRM/metadata.json) · [掩码说明](/home/DataDisk/zsfang/lunarRM/README.md#validity-masks)

## 划分、读取和评价

| 官方划分 | 地块数 | 51 个 Tx 位置的地块 | 单 Tx 地块 | Tx–DEM 对数（每频图数） |
|---|---:|---:|---:|---:|
| 训练 | 6,120 | 392 | 5,728 | 25,720 |
| 验证 | 680 | 33 | 647 | 2,330 |
| 测试 | 1,200 | 75 | 1,125 | 4,950 |
| 合计 | 8,000 | 500 | 7,500 | 33,000 |

划分按地块、按 Tx 数量分层，种子为 2027。同块所有 Tx 和两个频率一起分配。不同划分可能有同一母图切出的子块，因此验证结果衡量在留出地块上的泛化。训练和验证均提供标签，测试集保留真值和掩码。[官方划分说明](/home/DataDisk/zsfang/lunarRM/README.md#validation-split)

本地打包格式中，`{split}_index.csv` 的第 i 行对应两频 PL 和掩码的第 i 行，`hm_row` 指向去重存储的 DEM。掩码用 `np.unpackbits(mask[i]).reshape(256, 256)` 还原。逐频汇总有效像素的平方误差后开方得到 RMSE，本地比较使用两个 RMSE 的等权平均。比赛最终排名还涉及跨队归一化，并要求每张图推理低于 500 ms。[读取与评分说明](/home/DataDisk/zsfang/lunarRM/README.md) · [仓库数据读取实现](../data/storage.py)

在这些设定下，哪些位置最难、换频率后哪里会变，以及用发布 DEM 能复现多少直达功率，见[本地实验与数据特性判断](lunar_dataset_findings.md)。
