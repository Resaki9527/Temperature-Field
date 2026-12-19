# 数据管理

## 数据版本

| 入口 | 存储与范围 |
|---|---|
| [一年](../experiments/datasets/weihai_1y.yaml) | dataset_512.npz，(8762, 512)，0…8761 h |
| [连续 20 年](../experiments/datasets/weihai_20y.yaml) | [manifest.json](processed/weihai-20a/raw20a_20261219_152846_87cf689c/manifest.json) 绑定 reference_deg_c.npy 与 coordinates_weather.npz，(175201, 512)，0…175200 h |

新清单从既有验证报告和两年元信息生成，保留原报告哈希、原文件哈希与现有数组哈希。只增加说明文件，不重复写温度数组。新训练不依赖旧递推目录。weihai-two-year 目录是历史训练的划分及统计量，保留供历史追溯。输入轴、单位、方法限制和时间边界见[统一指南](../docs/configured_experiments.md)。

## 原一年数据说明

- `raw/`：原始 COMSOL 温度场导出与原始气象数据，只读输入。
- `interim/`：可复现生成的中间文件。
- `processed/`：处理后用于分析或后续建模的数据集。

已检查 `raw/weihai/Temperature_Field-Export.txt`：1539个节点，X、Y单位m，8762个温度列（degC），时间0…8761，单位h由用户确认。当前读取器只支持已验证的空白分隔COMSOL二维温度TXT，详细格式、统计和输出说明见 [温度预处理文档](../docs/temperature_preprocessing.md)。

完整温度处理输出位于 `processed/weihai_temperature/`，包含原深度横向平均、三种均匀深度网格、横向诊断、报告及图件。原v2目录已改名，原v1仅含失败运行报告，已按用户要求清理；有效温度数据和图件未改动。

后续新增来源仍需记录：文件来源与校验和、COMSOL版本和导出设置、编码、分隔符、表头、变量定义及单位、网格或节点组织、坐标原点及方向、时间零点及步长、气象时间时区和对应关系、缺失值规则。

威海气象三文件（Air-Temperature.txt、Wind-Speed.txt、Solar-Radiation.txt）已独立处理：各176280条有效记录，GBK编码，仅提取前两列的前8762条有效记录，合并为 `processed/weihai/weather.csv`。中文结果摘要与完整JSON报告位于 `../results/metrics/weihai_weather_preprocessing.md` 及同名 `.json`，不再与CSV混放。原始时间编号1…8762和数值文本保持不变，附加文字列不导致记录丢弃。气象预处理报告保留其生成时的单位待确认状态；本次全局计算确认结果在下述统一数据集中记录，不改写历史报告。详见 [气象预处理说明](../docs/weather_preprocessing.md)。

不要假定气象与温度场具有相同采样频率或空间网格。插值、重采样、单位转换与数据划分均须记录方法及参数。原始文件不得被处理程序覆盖。

COMSOL全局计算已纠正先前的逐行对应假设：温度0 h和1 h均使用气象编号1，从2 h起使用同号编号，8762号不使用。`processed/weihai/dataset_256.npz`、`dataset_512.npz`、`dataset_1024.npz` 保留全部原温度字段，weather_time_index为[1,1,2,…,8761]。温度time仍为0…8761 h，CSV仍完整保留1…8762号；只在构建时查编号并复现0 h常值外推。气温degC、风速m/s、太阳辐射W/m²已确认；旧气象报告的待确认状态保持原样，当前状态记录在alignment_metadata_json。其他时刻插值/外推方式不擅自推断。详见 [统一数据集构建](../docs/dataset_construction.md)。
