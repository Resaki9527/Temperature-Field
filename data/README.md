# 数据管理

- `raw/`：原始 COMSOL 温度场导出与原始气象数据，只读输入。
- `interim/`：可复现生成的中间文件。
- `processed/`：处理后用于分析或后续建模的数据集。

已检查 `raw/weihai/Temperature_Field-Export.txt`：1539个节点，X、Y单位m，8762个温度列（degC），时间0…8761，单位h由用户确认。当前读取器只支持已验证的空白分隔COMSOL二维温度TXT，详细格式、统计和输出说明见 [温度预处理文档](../docs/temperature_preprocessing.md)。

完整温度处理输出位于 `processed/weihai_temperature/`，包含原深度横向平均、三种均匀深度网格、横向诊断、报告及图件。原v2目录已改名，原v1仅含失败运行报告，已按用户要求清理；有效温度数据和图件未改动。

后续新增来源仍需记录：文件来源与校验和、COMSOL版本和导出设置、编码、分隔符、表头、变量定义及单位、网格或节点组织、坐标原点及方向、时间零点及步长、气象时间时区和对应关系、缺失值规则。

威海气象三文件（Air-Temperature.txt、Wind-Speed.txt、Solar-Radiation.txt）已独立处理：各176280条有效记录，GBK编码，仅提取前两列的前8762条有效记录，合并为 `processed/weihai/weather.csv`。中文结果摘要与完整JSON报告位于 `../results/metrics/weihai_weather_preprocessing.md` 及同名 `.json`，不再与CSV混放。原始时间编号1…8762和数值文本保持不变，附加文字列不导致记录丢弃。气温℃、风速m/s和太阳辐射W/m²均为暂定单位，待原始数据来源及COMSOL设置确认。详见 [气象预处理说明](../docs/weather_preprocessing.md)。

不要假定气象与温度场具有相同采样频率或空间网格。插值、重采样、单位转换与数据划分均须记录方法及参数。原始文件不得被处理程序覆盖。

用户已确认当前威海气象与温度场按原顺序一一对应并授权生成正式数据集。`processed/weihai/dataset_256.npz`、`dataset_512.npz`、`dataset_1024.npz` 在保留全部原温度字段的基础上，加入三个气象数组、气象编号和独立对齐元数据。温度时间0…8761 h和气象编号1…8762均原样保存，不插值、不外推、不转换单位。其他数据来源不得仅凭行数相等沿用此对应关系。详见 [统一数据集构建](../docs/dataset_construction.md)。
