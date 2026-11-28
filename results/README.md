# 计算结果

- `figures/`：图件，坐标轴与色标注明单位。
- `metrics/`：预处理检查报告和评价指标，注明定义、单位及数据划分。温度和气象均提供 `weihai_*_preprocessing.md` 中文结果摘要；气象完整精度统计与来源元数据另存同名JSON。
- `checkpoints/`：后续模型权重及其配置、数据版本说明。

输出需关联实验记录或数据来源；避免静默覆盖已有结果。当前已有温度场和气象数据预处理报告，尚无训练实验结果。

`metrics/weihai_dataset_construction.md` 及同名JSON记录按COMSOL全局计算修正后的物理时间映射和正式数据集检查结果；数值数据集本身位于 `data/processed/weihai/`。
