# 统一数据集构建

## 连续导出与单年导出的区别

单年仍执行下文的固定范围检查。连续 20 年另有已确认的 175201 个逐时节点。两个入口共享按编号查气象的逻辑。原 1539 个节点对照一年网格，同深度横向等权平均，最大横向温差超过已有 0.1 K 筛查值即停止。分段线性插值至 0…3.74 m 均匀 512 点，分块写 NPY，NPZ 保存气象、原始标签、坐标及层位。新格式清单保存哈希、范围、单位、确认依据与往返误差，读取方式见[配置指南](configured_experiments.md)。

以下仅用于用户独立重建已确认的威海长序列版本，需较大内存和磁盘空间。读取先前清单核对原始文件哈希，不依赖旧模型。拒绝覆盖同名目标，成功后为新版本单独登记清单路径和 SHA-256。现有数据无需重算。

```powershell
uv run --locked python -m src.align_data --rebuild-manifest data/processed/weihai-20a/raw20a_20261219_152846_87cf689c/manifest.json --output-dir data/processed/weihai-20a/rebuild_01 --confirm-comsol-mapping
```

## 原一年数据流程

## 确认依据与范围

用户已通过COMSOL全局计算验证Tair(t)、Uwind(t)、Qsolar(t)：0 h和1 h均使用原气象编号1，从2 h开始仿真时间（h）与原气象编号直接对应。此前ordered_one_to_one假设已被替换，不能继续使用。

本次映射公式为：仿真0 h→编号1；整数小时t>=1→编号t。公式来源为用户提供的COMSOL全局计算验证，时间单位h、编号为原表整数索引。以实际time值查编号字典，不依赖温度行位置或简单平移数组。最终weather_time_index为 `[1,1,2,…,8761]`，编号8762未使用。必须显式传入 `--confirm-comsol-mapping`；旧参数 `--confirm-one-to-one` 已移除，避免继续使用错误假设。

0 h通过复制第一条记录复现已验证的初始常值外推。只确认这一时刻，不推断任意区间外时刻的行为。1…8761 h直接查同号记录，区间内部插值方式仍未经过设置或非整数时刻验证，标记为未确认并拒绝非整数时刻；不补值、不外推到其他缺失时间。不改变温度时间，不修改源CSV编号，不转换单位、不归一化、不标准化、不划分训练集或训练网络。

COMSOL验证值（显示舍入结果）：

| 时间(h) | 气温(K) | 风速(m/s) | 太阳辐射(W/m²) |
|---|---:|---:|---:|
| 0 | 278.19 | 0.80000 | 78.098 |
| 1 | 278.19 | 0.80000 | 78.098 |
| 2 | 279.44 | 0.80957 | 225.94 |
| 3 | 283.91 | 1.5772 | 346.51 |
| 4 | 284.00 | 2.3742 | 450.70 |

数据集气温仍保存degC。与该验证表比较时，按摄氏温度与开尔文温度的定义关系 `T_K = T_degC + 273.15` 进行只读比较，不改写存储值，并使用原表显示位数对应的舍入容差。

## 路径与命令

输入：

- `data/processed/weihai/weather.csv`：8762行，time_index为1…8762。
- `data/processed/weihai_temperature/uniform_256.npz`、`uniform_512.npz`、`uniform_1024.npz`：各8762个时刻，time为0…8761 h。

温度结果目录由原v2改名为 `weihai_temperature`，文件内容及哈希不变。原v1仅有两份首次失败报告，已按用户要求清理；不改动原始仿真文件或有效温度数据。

```powershell
uv run --locked python -m src.align_data --weather-csv data/processed/weihai/weather.csv --temperature-dir data/processed/weihai_temperature --output-dir data/processed/weihai --raw-weather-dir data/raw/weihai --confirm-comsol-mapping --overwrite
```

路径默认值即为上例，也可简写为：

```powershell
uv run --locked python -m src.align_data --confirm-comsol-mapping --overwrite
```

默认在写入前检查全部三个目标文件，有同名文件时拒绝写入并提示路径。仅显式添加 `--overwrite` 时允许覆盖本次dataset文件；源CSV、源NPZ、raw目录、同文件别名、符号链接及硬链接始终受保护。输出目录不存在时创建，已存在时无需为空，不删除目录中的其他文件。程序在写入前验证全部输入；磁盘写入异常仍可能留下部分本次输出，不提供跨三个文件的事务保证。

可通过 `--confirmation-source` 记录更具体的核实依据。`--raw-weather-dir` 默认为 `data/raw/weihai`，其中三个实际原始气象文件必须存在，以便只读记录SHA-256；原始温度TXT路径及已有校验和从源NPZ元数据读取并核对。确认开关不能代替COMSOL设置核查。

## 检查要求

- CSV列名和顺序固定，四列均不能缺失；气象编号从1连续递增，无重复、乱序、NaN或Inf。
- NPZ必须包含temperature、time、depth、单位、array_axes及metadata_json；所有原字段一并读取，禁止pickle对象。
- temperature为(time,depth)，轴声明必须一致；depth长度匹配文件标注的256/512/1024点。时间和深度严格递增，数值有限。
- 三个网格的时间数组和物理单位完全一致，仿真时间须从0开始连续为整数小时且无重复；原气象编号须唯一、所需编号全部存在。无需气象源行数与仿真时刻数相等，不使用多余源编号，不以补齐或其他外推替代缺失编号。
- 如果源NPZ已包含本模块将新增的字段，则拒绝再次覆盖或重复合并。

## 字段与单位

输出 `data/processed/weihai/dataset_256.npz`、`dataset_512.npz`、`dataset_1024.npz`，保留对应源温度NPZ的**全部字段、数组形状、dtype及原metadata_json文本**。新增内容如下：

| 字段 | 形状/类型 | 含义 |
|---|---|---|
| air_temperature | (8762,), float64 | 按COMSOL物理时间映射查编号得到的degC气温 |
| wind_speed | (8762,), float64 | 风速 |
| solar_radiation | (8762,), float64 | 太阳辐射 |
| weather_time_index | (8762,), int64 | 实际使用编号[1,1,2,…,8761]，预期首个编号重复 |
| air_temperature_unit | 字符串标量 | 已确认degC |
| wind_speed_unit | 字符串标量 | 已确认m/s |
| solar_radiation_unit | 字符串标量 | 已确认W/m²（编码为W/m^2） |
| weather_units_confirmed | 布尔标量 | true：用户经COMSOL全局计算确认 |
| alignment_metadata_json | JSON字符串标量 | 采样对应依据、来源路径与SHA-256、规则、单位及检查结果 |

温度继续使用原字段temperature，形状分别为(8762,256)、(8762,512)、(8762,1024)；time仍为0…8761 h，depth单位m，temperature单位degC。气象值转为float64存储用于后续数值计算，不进行物理单位转换；CSV保留的原始小数文本仍是源记录。不额外创建广播到所有深度的气象数组。

原metadata_json不被重写。alignment_metadata_json记录CSV、原始三份气象TXT、源温度NPZ及原始温度TXT的真实SHA-256，保存COMSOL验证表及确认依据、0 h外推方式、实际编号范围、未用编号8762、区间内部插值未确认、单位已确认及数据范围/质量结果。

```python
import json
import numpy as np

with np.load("data/processed/weihai/dataset_512.npz", allow_pickle=False) as data:
    temperature_deg_c = data["temperature"]  # (time, depth)
    air_temperature = data["air_temperature"]  # (time,)，degC
    time_h = data["time"]
    weather_time_index = data["weather_time_index"]
    alignment = json.loads(data["alignment_metadata_json"].item())
```

## 测试与版本控制

`tests/test_alignment.py` 仅使用合成数据，验证0 h与1 h相等、2 h及8761 h使用同号记录、不用8762号、按物理时间/编号而非位置查找、三网格一致、全部温度字段逐项保留、非整数/重复时间拒绝、缺失/NaN/Inf、覆盖保护及源文件哈希不变。运行 `uv run --locked pytest`。

dataset属于数值数据，按现有.gitignore策略保留本地但不提交Git；源码、测试、配置和轻量分析报告可提交。没有新增依赖。
