# pino_absolute 运行索引

数据为威海固定结构逐时温度与气象，512 个均匀深度节点。历史运行配置、权重、图表和源码快照保留原样。表中误差单位为 K，训练损失为相应无量纲目标。自动执行、独立复核和人工验收状态分别判断。

| 运行目录 | 目的与来源 | 实际范围和状态 | 关键结果与局限 |
|---|---|---|---|
| [formal/train_20261217_185453_39ac1b76](formal/train_20261217_185453_39ac1b76/summary.json) | 正式训练，一年数据、绝对场 PINO，PDE权重1 | completed，实际 100 轮，最佳 94 轮 | 训练结束不代表自主递推精度通过 |
| [smoke_tests/smoke_20261217_183607_fc725852](smoke_tests/smoke_20261217_183607_fc725852/summary.json) | 短程或小样本流程检查，一年数据、绝对场 PINO，PDE权重1 | completed，实际 2 轮，最佳 1 轮 | 验证集选择最佳轮；短程不说明预测精度 |
| [rollout/rollout_20261217_191557_53be5ec7](rollout/rollout_20261217_191557_53be5ec7/REVIEW_REPORT.md) | 自主递推，既有冻结模型 | completed | 自主反馈预测；完整范围与失败步见报告 |
| [acceptance/review_20261217_191816_b5078175](acceptance/review_20261217_191816_b5078175) | 独立预测验收复查，既有冻结模型 | 已有复核产物，具体范围见详细记录 | 独立复核不等于人工验收 |

## 冻结单步评价

- [formal/train_20261217_185453_39ac1b76/evaluation/single_step_20261217_191541_8b2eeab4](formal/train_20261217_185453_39ac1b76/evaluation/single_step_20261217_191541_8b2eeab4/evaluation.json) 使用最佳第 94 轮，1315 个测试目标。全场 RMSE 0.038319656 K、MAE 0.026395487 K。每步使用真实当前场，不代表自主轨迹误差。
