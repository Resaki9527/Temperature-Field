# 计算结果

- `figures/`：图件，坐标轴与色标注明单位。
- `metrics/`：预处理检查报告和评价指标，注明定义、单位及数据划分。温度和气象均提供 `weihai_*_preprocessing.md` 中文结果摘要；气象完整精度统计与来源元数据另存同名JSON。
- `checkpoints/`：后续模型权重及其配置、数据版本说明。

输出需关联实验记录或数据来源；避免静默覆盖已有结果。当前已有预处理、模型接口、短程训练及完整解析基准结果，尚无正式威海路面训练结果。

`metrics/weihai_dataset_construction.md` 及同名JSON记录按COMSOL全局计算修正后的物理时间映射和正式数据集检查结果；数值数据集本身位于 `data/processed/weihai/`。

`metrics/weihai_fno_normalization.json` 保存仅训练节点拟合的归一化参数；`metrics/weihai_fno_data_validation.json` 及同名Markdown保存第一阶段数据加载检查、样本对照和独立统计复核。它们是数据模块检查产物，不是网络训练结果，科研人工验收仍待完成。

`metrics/weihai_fno_model_validation.json` 及同名Markdown记录第二阶段官方一维FNO的结构、参数计数、CPU/GPU前反向和独立数值检查。真实训练Batch仅检查梯度，不更新参数、不保存权重，不构成正式训练结果。

`experiments/smoke_tests/` 是第三阶段固定训练子集及1～2 Epoch流程检查的独立实验目录，含实际配置、归一化参数、CSV/JSON、best/last.pt、TensorBoard和Loss/RMSE/LR曲线。`.pt`及TensorBoard二进制事件不提交，仍保留本地；轻量报告/曲线可提交。`metrics/weihai_fno_training_validation.md` 记录本阶段实测结果及人工验收边界，不代表正式模型精度或科研方法已经验收。

`benchmark/` 独立保存第四阶段解析热传导数据、数值验收、前置检查、完整基准训练及冻结测试评价。全部单位为1；解析数据NPZ及Checkpoint不提交，JSON/CSV/曲线可追溯。它与威海数据的归一化、轨迹及结果完全分开，不把解析基准表现等同于实际路面求解能力。

`metrics/heat_benchmark_validation.json/md`为第四阶段集中指标与历史收尾占位文件审计，原实验JSON和Checkpoint不改写。`fno/preflight/`及`fno/smoke_tests/`保存第五阶段准备检查，集中报告为`metrics/weihai_fno_stage5_validation.json/md`，全套测试记录为`metrics/weihai_fno_stage5_tests.xml`。

用户启动后，正式威海实验将新建在`fno/formal/train_时间_后缀/`，其`evaluation/`保存独立teacher forcing测试评价。所有损失为标准化空间量，温度为degC，误差为K温差。源码与锁文件快照记录运行时未提交的代码，不作为另一套需要维护的生产源码。
