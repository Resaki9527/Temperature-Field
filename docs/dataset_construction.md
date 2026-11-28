# 统一数据集构建

## 确认依据与范围

用户已确认“气候数据与温度场数据目前是一一对应的，可以直接生成相应的正式数据集”。本模块据此按现有顺序逐条配对：气象第i条记录对应温度第i个时刻（i从1计数）。真实输入的第一对为气象编号1与温度t=0 h，最后一对为编号8762与t=8761 h。

这是一份明确确认的样本对应关系，不能仅因两份数据行数相等而自动推广到其他数据。必须显式传入 `--confirm-one-to-one`，未确认时程序拒绝生成文件。

本次不计算新的时间点，不修改气象编号，不改变温度时间，不插值、不外推、不转换单位、不归一化、不标准化、不划分训练集或训练网络。COMSOL函数在非采样时刻的插值和区间外外推设置仍未提供；元数据如实标记未提供。本次逐条配对不调用这些设置，也不声称已复现其连续时间行为。

## 路径与命令

输入：

- `data/processed/weihai/weather.csv`：8762行，time_index为1…8762。
- `data/processed/weihai_temperature/uniform_256.npz`、`uniform_512.npz`、`uniform_1024.npz`：各8762个时刻，time为0…8761 h。

温度结果目录由原v2改名为 `weihai_temperature`，文件内容及哈希不变。原v1仅有两份首次失败报告，已按用户要求清理；不改动原始仿真文件或有效温度数据。

```powershell
uv run --locked python -m src.align_data --weather-csv data/processed/weihai/weather.csv --temperature-dir data/processed/weihai_temperature --output-dir data/processed/weihai --confirm-one-to-one
```

路径默认值即为上例，也可简写为：

```powershell
uv run --locked python -m src.align_data --confirm-one-to-one
```

默认在写入前检查全部三个目标文件，有同名文件时拒绝写入并提示路径。仅显式添加 `--overwrite` 时允许覆盖本次dataset文件；源CSV、源NPZ、raw目录、同文件别名、符号链接及硬链接始终受保护。输出目录不存在时创建，已存在时无需为空，不删除目录中的其他文件。程序在写入前验证全部输入；磁盘写入异常仍可能留下部分本次输出，不提供跨三个文件的事务保证。

可通过 `--confirmation-source` 记录更具体的核实依据。此参数与确认开关应依据真实核实信息填写，不能代替COMSOL设置核查。

## 检查要求

- CSV列名和顺序固定，四列均不能缺失；气象编号从1连续递增，无重复、乱序、NaN或Inf。
- NPZ必须包含temperature、time、depth、单位、array_axes及metadata_json；所有原字段一并读取，禁止pickle对象。
- temperature为(time,depth)，轴声明必须一致；depth长度匹配文件标注的256/512/1024点。时间和深度严格递增，数值有限。
- 三个网格的时间数组和物理单位完全一致，每个网格的时刻数与气象行数相等；不截断、补齐或重排输入。
- 如果源NPZ已包含本模块将新增的字段，则拒绝再次覆盖或重复合并。

## 字段与单位

输出 `data/processed/weihai/dataset_256.npz`、`dataset_512.npz`、`dataset_1024.npz`，保留对应源温度NPZ的**全部字段、数组形状、dtype及原metadata_json文本**。新增内容如下：

| 字段 | 形状/类型 | 含义 |
|---|---|---|
| air_temperature | (8762,), float64 | 按已确认顺序配对的气温 |
| wind_speed | (8762,), float64 | 风速 |
| solar_radiation | (8762,), float64 | 太阳辐射 |
| weather_time_index | (8762,), int64 | 原始气象编号1…8762 |
| air_temperature_unit | 字符串标量 | 暂定degC |
| wind_speed_unit | 字符串标量 | 暂定m/s |
| solar_radiation_unit | 字符串标量 | 暂定W/m²（编码为W/m^2） |
| weather_units_confirmed | 布尔标量 | false：气象单位仍待数据来源及COMSOL设置确认 |
| alignment_metadata_json | JSON字符串标量 | 采样对应依据、来源路径与SHA-256、规则、单位及检查结果 |

温度继续使用原字段temperature，形状分别为(8762,256)、(8762,512)、(8762,1024)；time仍为0…8761 h，depth单位m，temperature单位degC。气象值转为float64存储用于后续数值计算，不进行物理单位转换；CSV保留的原始小数文本仍是源记录。不额外创建广播到所有深度的气象数组。

原metadata_json不被重写。alignment_metadata_json记录来源校验和、确认依据、实际首尾映射、未修改两边时间轴、没有插值/外推、气象单位待确认以及数据质量结果。

```python
import json
import numpy as np

with np.load("data/processed/weihai/dataset_512.npz", allow_pickle=False) as data:
    temperature_deg_c = data["temperature"]  # (time, depth)
    air_temperature = data["air_temperature"]  # (time,)，单位尚待确认
    time_h = data["time"]
    weather_time_index = data["weather_time_index"]
    alignment = json.loads(data["alignment_metadata_json"].item())
```

## 测试与版本控制

`tests/test_alignment.py` 仅使用合成数据，验证全部原字段逐项保留、逐行对应、未确认时拒绝生成、维度与时间不一致、缺失/NaN/Inf、列顺序、字段冲突、覆盖保护和原始输入保护。运行 `uv run --locked pytest`。

dataset属于数值数据，按现有.gitignore策略保留本地但不提交Git；源码、测试、配置和轻量分析报告可提交。没有新增依赖。
