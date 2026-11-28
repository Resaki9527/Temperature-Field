# 威海统一数据集构建结果

数据输出目录：`data/processed/weihai/`。构建程序为 `src/align_data.py`，本次未改变原始气象/温度文件、源CSV或有效温度NPZ内容。

## 时间对应关系

用户明确确认现有气象与温度场数据按原顺序一一对应，并授权生成正式数据集。程序据此逐条配对，第一条气象编号1对应温度t=0 h，最后一条编号8762对应t=8761 h。两个原始时间轴分别保留，没有对time_index减1，也没有修改温度time。

本次不进行插值、外推、单位转换、归一化、数据集划分或训练。COMSOL在非采样时刻的插值/外推设置未提供，程序不调用或推断这些行为。

## 质量与维度

| 文件 | 温度形状(time,depth) | 各气象变量形状 | 缺失/NaN/Inf |
|---|---|---|---|
| dataset_256.npz | (8762,256) | (8762,) | 均为0 |
| dataset_512.npz | (8762,512) | (8762,) | 均为0 |
| dataset_1024.npz | (8762,1024) | (8762,) | 均为0 |

- 三个网格的温度时间数组及单位完全一致，气象编号连续为1…8762，无重复。
- 每份源温度NPZ的16个字段全部保留；逐项核对数组值、dtype及原metadata_json文本相同。
- 新增9个字段：三个气象数组、三个暂定单位、weather_time_index、weather_units_confirmed及alignment_metadata_json。
- 三个新增气象数组与weather.csv中的对应数值逐条一致。
- 19个受保护的原始/预处理输入和预处理程序均通过SHA-256核对，未被更改。

## 单位与元数据

深度m、温度degC和温度时间h沿用源NPZ。气温degC、风速m/s、太阳辐射W/m²仍是待确认单位，新增weather_units_confirmed为false；未执行任何单位转换。

alignment_metadata_json独立记录来源路径和SHA-256、用户确认依据、首尾对应关系、无插值/外推规则、物理单位、质量检查及保留字段清单，原metadata_json不变。

## 目录整理与验证

原 `weihai_temperature_v2` 已改名为 `weihai_temperature`，其中12个文件的哈希均不变。原v1仅有两份首次失败报告，已按用户要求删除，有效温度数据和图件未删除。

全部74项测试通过，其中21项为合成数据上的统一数据集测试。完整命令与字段说明见 `docs/dataset_construction.md`，机器可读的本次检查摘要见同目录 `weihai_dataset_construction.json`。dataset数值文件按现有Git策略仅保留本地，不提交Git。
