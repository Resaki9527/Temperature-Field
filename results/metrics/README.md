# 指标与检查报告索引

这里保存具体数据实例的报告，不放训练权重或大数值数组。`weihai_*`明确标识威海数据，保留这些名称有助于关联源文件、归一化和Checkpoint；通用流程见`docs/`，不以改名冒充跨城市验证。

| 内容 | 报告 |
| --- | --- |
| 温度及气象预处理 | weihai_temperature_preprocessing.md、weihai_weather_preprocessing.json/md |
| 数据对齐与训练数据验收 | weihai_dataset_construction.json/md、weihai_fno_data_validation.json/md |
| 训练归一化参数（运行依赖，不可随意删除） | weihai_fno_normalization.json |
| 官方FNO及早期训练流程 | weihai_fno_model_validation.json/md、weihai_fno_training_validation.json/md |
| 解析热传导基准 | heat_benchmark_validation.json/md |
| 正式训练准备与数值回归证据 | weihai_fno_stage5_validation.json/md、weihai_fno_stage5_regression.json |
| 正式训练独立评价 | weihai_fno_formal_evaluation.json/md |
| 自主递推开发检查（仅4步流程验证，非正式长时评价） | [weihai_fno_rollout_preparation.md](weihai_fno_rollout_preparation.md)、weihai_fno_rollout_preparation.json |
| 自主递推正式结果分析（全年出现发散，待人工审核） | [weihai_fno_rollout_evaluation.md](weihai_fno_rollout_evaluation.md)、weihai_fno_rollout_evaluation.json |
| 阶段测试精简记录、路径迁移及完整性 | archive/organization_20261129/ |

现有正式实验：`results/experiments/formal/train_20261129_142000_d8241922/`；单步评价在其`evaluation/single_step_20261129_150600_5dd27475/`。旧报告中`results/fno/...`是历史位置，按归档manifest.json查找，不改变原报告的哈希记录。

原weihai_fno_stage5_tests.xml已从180项均通过的JUnit报告提取用例名、状态、耗时及原SHA-256后移除，不代表重新执行过测试。此次整理后的回归结果另存归档的verification.json，不改写之前各阶段的测试证据。

- [FNO 目录移动核对](fno_relocation_20261219.json)记录245个跟踪文件、权重哈希、原签名、快照换行差异及现行入口兼容限制，不是新的预测精度报告。
