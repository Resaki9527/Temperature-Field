# pino_rollout_loss 运行索引

数据为威海固定结构逐时温度与气象，512 个均匀深度节点。历史运行配置、权重、图表和源码快照保留原样。表中误差单位为 K，训练损失为相应无量纲目标。自动执行、独立复核和人工验收状态分别判断。

| 运行目录 | 目的与来源 | 实际范围和状态 | 关键结果与局限 |
|---|---|---|---|
| [formal/train_20261219_124704_e5cba374](formal/train_20261219_124704_e5cba374/summary.json) | 正式训练，PINO Epoch94 权重初始化、24 h 窗口微调 | early_stopped，实际 29 轮，最佳 9 轮 | 训练结束不代表自主递推精度通过 |
| [smoke_tests/smoke_20261219_123407_5f4d6636](smoke_tests/smoke_20261219_123407_5f4d6636/summary.json) | 短程或小样本流程检查，PINO Epoch94 权重初始化、24 h 窗口微调 | completed，实际 2 轮，最佳 1 轮 | 验证集选择最佳轮；短程不说明预测精度 |
| [rollout/long_term_rollout/input_audit_20261219_151850_c5dea91b](rollout/long_term_rollout/input_audit_20261219_151850_c5dea91b/failure.json) | 输入检查，原始 COMSOL 与气象 | strict UTF-8 解码失败 | 后续运行改用严格 GBK 解码，未修改原文件；保留失败记录 |
| [rollout/long_term_rollout/input_audit_20261219_151921_ac9d8bda](rollout/long_term_rollout/input_audit_20261219_151921_ac9d8bda/time_coordinate_failure.json) | 输入时间坐标与模型核对 | 175201列中有67680处非递增标签，暂时阻塞 | 原模型签名及权重核对通过，时间依据后经单独确认；保留当时失败记录 |
| [rollout/long_term_rollout/input_audit_20261219_152124_a9548420](rollout/long_term_rollout/input_audit_20261219_152124_a9548420/summary.json) | 输入检查，20年原始 COMSOL 与气象 | blocked_invalid_time_coordinates | 保留当时阻塞或失败证据 |
| [rollout/long_term_rollout/raw20a_20261219_152846_87cf689c](rollout/long_term_rollout/raw20a_20261219_152846_87cf689c/summary.json) | 自主递推，既有冻结模型 | 完成 175200 步 | 20年全场 RMSE 3.520645 K，深部暖偏差，精度未验收 |
| [rollout/rollout_20261219_143659_a0f26b5a](rollout/rollout_20261219_143659_a0f26b5a/REVIEW_REPORT.md) | 自主递推，既有冻结模型 | completed | 自主反馈预测；完整范围与失败步见报告 |

## 冻结单步评价

- [formal/train_20261219_124704_e5cba374/evaluation/single_step_20261219_143656_9cae55de](formal/train_20261219_124704_e5cba374/evaluation/single_step_20261219_143656_9cae55de/evaluation.json) 使用最佳第 9 轮，1315 个测试目标。全场 RMSE 0.036825389 K、MAE 0.02498387 K。每步使用真实当前场，不代表自主轨迹误差。
