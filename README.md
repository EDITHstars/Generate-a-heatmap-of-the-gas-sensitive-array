# 气敏阵列热力图生成工具

本项目用于处理气敏传感器阵列数据并生成热力图可视化结果。

## 项目简介

该项目基于气敏传感器阵列在不同气体浓度下的响应数据，通过数据处理和可视化技术生成热力图，用于分析传感器对不同浓度气体的响应特性。

## 文件结构

```
.
├── array_heatmap.py                 # 处理传感器数据并生成单个热力图
├── create_combined_heatmap.py       # 生成组合热力图
├── acetone_sensor_array/           # 原始传感器数据
│   └── 单气体——NH3/                 # NH3气体测试数据
│       ├── s1.csv ~ s9.csv         # 9个传感器的测试数据
├── sensor_heatmaps/                # 生成的热力图结果
│   ├── 10ppb/, 30ppb/, ...         # 各浓度下的热力图
│   └── 多浓度组合热力图.png          # 所有浓度组合的热力图
└── README.md                       # 项目说明文档
```

## 功能说明

### 1. 数据处理与单热力图生成 (array_heatmap.py)

- 读取传感器原始数据 (CSV格式)
- 处理传感器响应数据，提取气敏峰
- 为每个传感器在不同浓度下生成独立的热力图
- 保存处理后的数据为 `.npy` 格式供后续使用

### 2. 组合热力图生成 (create_combined_heatmap.py)

- 将各浓度下的传感器数据组合成一个整体热力图
- 每个浓度对应一个3×3的子矩阵，按浓度顺序排列
- 生成9×9的整体热力图用于综合分析

## 使用方法

1. 确保已安装所需依赖:
   ```
   pip install numpy pandas matplotlib scipy
   ```

2. 运行数据处理脚本生成单个热力图:
   ```
   python array_heatmap.py
   ```

3. 运行组合热力图生成脚本:
   ```
   python create_combined_heatmap.py
   ```

## 数据说明

- 传感器数据文件格式为CSV，包含时间、浓度和电流值
- 项目中包含NH3气体在不同浓度(10ppb-1000ppb)下的传感器响应数据
- 9个传感器在每种浓度下均有独立的数据文件

## 生成结果

- 各浓度下单个传感器热力图 (sensor_heatmaps/{浓度}/sensor_s{编号}_heatmap.png)
- 各浓度下传感器阵列热力图 (sensor_heatmaps/{浓度}/array_heatmap.png)
- 多浓度组合热力图 (sensor_heatmaps/多浓度组合热力图.png)

## 注意事项

- 图表使用黑体字体显示中文标签
- 颜色映射采用自定义的蓝色渐变方案
- 数据处理中使用了Savitzky-Golay滤波器进行平滑处理

## 作者

EDITHstars