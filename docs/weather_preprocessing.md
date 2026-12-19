# 气象条件独立预处理

> 这里保留原基线的接口及适用范围。新增的连续 20 年数据、两阶段 PINO、分块递推与独立评价见[统一实验指南](configured_experiments.md)。

## 范围与输入约定

实现位于 `src/process_weather.py`，与温度模块 `src/process.py` 独立。只整理气温、风速和太阳辐射，不改动原始文件或已有温度结果，不训练模型，不进行两类数据的时间对齐。

默认输入目录 `data/raw/weihai/` 中的实际文件名：

| CSV变量 | 原始文件 | 暂定单位（待确认） |
|---|---|---|
| air_temperature | Air-Temperature.txt | ℃（degC） |
| wind_speed | Wind-Speed.txt | m/s |
| solar_radiation | Solar-Radiation.txt | W/m² |

气象单位均需向原始数据来源及COMSOL设置核实；程序不执行单位转换。time_index是原始时间编号，不推断单位、日期、时区或其与COMSOL时间的对应关系。温度场有8762个时刻（0…8761 h），本次气象保留8762条（编号1…8762），不通过删行、减1、补值等方式强行对齐。

后续用户通过COMSOL全局计算确认：0 h和1 h都用编号1，2…8761 h用同号记录，8762号不用于本次统一数据集。气温degC、风速m/s、太阳辐射W/m²也已确认。上述段落和已有气象报告保留预处理阶段的历史状态，本次不改CSV、原始文件或已有气象报告。独立模块 `src/align_data.py` 在构建阶段记录最新确认状态，仅复现0 h常值外推；区间内部插值仍未确认，详见 [统一数据集构建](dataset_construction.md)。

文件无表头、以Tab分隔；仅使用第一列时间编号与第二列气象数值。第三列及以后即使含文字也被忽略，前两列有效的记录仍然保留。自动严格尝试UTF-8（含BOM），失败后尝试GBK，不使用替换字符来掩盖编码错误。时间编号要求是非负整数文本；截取后的合并序列还必须连续为1…count。

## 使用方式

在项目根目录运行，环境和依赖仍由uv管理，无需新增包：

```powershell
uv run --locked python -m src.process_weather --input-dir data/raw/weihai --output data/processed/weihai/weather.csv --count 8762
```

CSV写入data/processed；报告默认写入results/metrics，与温度场中文结果摘要采用同样的命名及Markdown组织方式。报告文件名由“输入城市目录名_CSV文件名_preprocessing”组成，例如 `weihai_weather_preprocessing.md` 和同名JSON。可通过 `--report-dir results/metrics` 显式指定报告目录。

三个参数的默认值与上例一致，因此也可运行：

```powershell
uv run --locked python -m src.process_weather
```

使用已有输出目录时，不要求为空；不存在的目录自动创建。若CSV或同名报告已存在，默认在写入前拒绝并提示文件路径。如需显式覆盖：

```powershell
uv run --locked python -m src.process_weather --input-dir data/raw/weihai --output data/processed/weihai/weather.csv --count 8762 --overwrite
```

`--overwrite` 只允许覆盖本次目标CSV、JSON及Markdown，不删除其他文件；禁止写入raw或输入目录，禁止通过同文件路径、符号链接或硬链接覆盖原始数据。输出必须使用.csv扩展名。三个文件的写入不是事务，磁盘错误等异常可能留下部分输出；重跑仍遵循覆盖规则。

其他城市沿用上述三个文件名与格式，修改输入和输出路径即可：

```powershell
uv run --locked python -m src.process_weather --input-dir data/raw/another_city --output data/processed/another_city/weather.csv --count 8762
```

## 检查与精度策略

- 扫描全文件，报告总行数、非空行数、有效记录数、缺失/非法记录数、NaN、Inf、重复时间编号及含非空附加文字列的记录数。扫描全部内容用于计数，不会把20年数据全部写入CSV。
- 默认提取前8762条有效记录；空白行可忽略并计数。截取完成前若出现缺列、缺失、非数值、非法编号、NaN或Inf，则明确拒绝，不静默跳过这些行来拼凑一年数据。截取范围外的问题只进入全文件报告。
- 检查有效记录是否足够、截取编号是否重复，逐条比较三个序列的编号，并要求恰好为1…count。不得按行强行合并不一致序列，也不重排、补齐或重置时间编号。
- CSV直接保存原始数值字段文本，仅去除外围空白；保留末尾零、小数位数及科学计数法表达，不经历二进制浮点重格式化。时间编号文本同样保留。
- 统计使用Decimal，极值来自精确的原始十进制值，均值按至少50位有效数字的上下文计算。JSON中的min/max/mean保存为十进制字符串，以免JSON数值转为浮点时损失精度；报告表格中的展示位数不影响CSV。
- 不插值、不归一化、不标准化、不转换单位，不根据异常范围自动裁剪数据。

## 输出格式

`data/processed/weihai/weather.csv` 使用UTF-8，含表头，列顺序固定：

```text
time_index,air_temperature,wind_speed,solar_radiation
```

共8762条数据，合并形状为(8762,4)。每个原始文件截取形状为(8762,2)。

- `results/metrics/weihai_weather_preprocessing.md`：中文摘要，按质量与时间编号、变量统计、处理约定、数据产物组织，与温度场结果报告风格一致。
- `results/metrics/weihai_weather_preprocessing.json`：完整精度统计、来源路径、源文件SHA-256、编码、全文件计数、截取质量、时间一致性、暂定单位及待确认声明。命令行也打印完整报告。

原先CSV目录中的 `weather_report.json` 已迁移，不保留重复副本。后续运行直接生成上述两个报告；不会自动迁移或删除其他目录中的旧文件。

按现有Git策略，CSV作为预处理数值数据被忽略，但仍保留在本地；JSON诊断报告和本说明可提交。原始数据应另行备份。

## 威海实际运行结果

三个原始文件均为176280条有效记录，编码GBK，无空白行、缺失、NaN、Inf或重复时间编号；每个文件各有40条带非空附加文字列的记录，这些行的有效数值没有被丢弃。

截取后三个时间序列完全一致，均为1…8762。三个变量各为(8762,)，缺失、NaN、Inf均为0；合并数据形状(8762,4)。

| 变量 | 最小值 | 最大值 | 平均值（展示至小数点后8位） |
|---|---:|---:|---:|
| air_temperature | -13.66 | 34.53 | 11.90717987 |
| wind_speed | 0.031622777 | 11.1397307 | 3.02533320 |
| solar_radiation | 0 | 976.2311111 | 181.10737173 |

上述值均未进行单位转换，单位仍待确认。完整统计以 `results/metrics/weihai_weather_preprocessing.json` 为准。

## 测试

```powershell
uv run --locked pytest
```

`tests/test_weather.py` 使用小型合成数据，覆盖GBK/UTF-8、附加文字列、精度保留、全文件计数、空白行、缺失、NaN/Inf、重复/错位编号、数据不足、CSV列顺序、不同城市路径、目录复用、拒绝覆盖、显式覆盖、JSON/Markdown冲突、默认及自定义报告目录和原始数据保护。气象测试24项，连同现有测试共53项通过。
