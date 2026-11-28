# 威海气象条件预处理结果

数据文件：`D:\Temperature Field\data\processed\weihai\weather.csv`。原始文件只读，未修改已有温度场结果。

## 质量与时间编号

| 原始文件 | 全文件有效记录数 | 编码 | 截取形状 |
|---|---:|---|---|
| Air-Temperature.txt | 176280 | gbk | (8762, 2) |
| Wind-Speed.txt | 176280 | gbk | (8762, 2) |
| Solar-Radiation.txt | 176280 | gbk | (8762, 2) |

- 合并数据形状为(8762, 4)，不含CSV表头。
- 三个文件的截取时间编号完全一致，连续为1…8762，未减1或改变时间单位。
- 截取数据缺失值、重复时间编号、NaN和Inf均为0。
- 第三列起的附加文字信息被忽略，前两列有效的记录仍保留。

## 气象变量统计

单位均为暂定理解，须经原始数据来源及COMSOL设置确认，未进行单位转换。

| 变量 | 暂定单位 | 最小值 | 最大值 | 平均值（展示至小数点后8位） | 缺失值数 |
|---|---|---:|---:|---:|---:|
| air_temperature | degC | -13.66 | 34.53 | 11.90717987 | 0 |
| wind_speed | m/s | 0.031622777 | 11.1397307 | 3.02533320 | 0 |
| solar_radiation | W/m^2 | 0 | 976.2311111 | 181.10737173 | 0 |

## 处理约定

- CSV保留原始时间编号和气象数值文本精度，仅去除字段外围空白。
- 不插值、不归一化、不标准化、不转换单位，不与温度场合并。
- time_index为原始编号；其单位、日期和与COMSOL时间轴的关系仍需核实。

## 数据产物

- `D:\Temperature Field\data\processed\weihai\weather.csv`：列顺序为time_index、air_temperature、wind_speed、solar_radiation。
- `D:\Temperature Field\results\metrics\weihai_weather_preprocessing.json`：完整精度统计、源文件SHA-256、编码和质量检查信息。
- `D:\Temperature Field\results\metrics\weihai_weather_preprocessing.md`：本中文结果摘要。

程序与使用说明分别见`src/process_weather.py`和`docs/weather_preprocessing.md`。
