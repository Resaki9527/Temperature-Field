# fno 运行索引

数据为威海固定结构逐时温度与气象，512 个均匀深度节点。历史运行配置、权重、图表和源码快照保留原样。表中误差单位为 K，训练损失为相应无量纲目标。自动执行、独立复核和人工验收状态分别判断。

| 运行目录 | 目的与来源 | 实际范围和状态 | 关键结果与局限 |
|---|---|---|---|
| [formal/train_20261129_142000_d8241922](formal/train_20261129_142000_d8241922/summary.json) | 正式训练，一年数据、残差 FNO | completed，实际 100 轮，最佳 92 轮 | 训练结束不代表自主递推精度通过 |
| [smoke_tests/overfit_20261128_173223_261459e9](smoke_tests/overfit_20261128_173223_261459e9/summary.json) | 短程或小样本流程检查，一年数据、残差 FNO | completed，实际 200 轮，最佳 200 轮 | 验证集选择最佳轮；短程不说明预测精度 |
| [smoke_tests/smoke_20261128_173418_b8aeb8e8](smoke_tests/smoke_20261128_173418_b8aeb8e8/summary.json) | 短程或小样本流程检查，一年数据、残差 FNO | completed，实际 1 轮，最佳 1 轮 | 验证集选择最佳轮；短程不说明预测精度 |
| [smoke_tests/smoke_20261128_173519_dc081e52](smoke_tests/smoke_20261128_173519_dc081e52/summary.json) | 短程或小样本流程检查，一年数据、残差 FNO | completed，实际 2 轮，最佳 1 轮 | 验证集选择最佳轮；短程不说明预测精度 |
| [smoke_tests/smoke_20261129_141502_22bcf568](smoke_tests/smoke_20261129_141502_22bcf568/summary.json) | 短程或小样本流程检查，一年数据、残差 FNO | completed，实际 1 轮，最佳 1 轮 | 验证集选择最佳轮；短程不说明预测精度 |
| [rollout/rollout_20261129_161650_096ff930](rollout/rollout_20261129_161650_096ff930/REVIEW_REPORT.md) | 自主递推，既有冻结模型 | completed | 自主反馈预测；完整范围与失败步见报告 |
| [rollout/rollout_20261129_162429_42950126](rollout/rollout_20261129_162429_42950126/REVIEW_REPORT.md) | 自主递推，既有冻结模型 | completed | 自主反馈预测；完整范围与失败步见报告 |
| [rollout/rollout_20261129_162841_e8a08df2](rollout/rollout_20261129_162841_e8a08df2/REVIEW_REPORT.md) | 自主递推，既有冻结模型 | completed_with_nonfinite_cases | 全年两组出现非有限值，不能视为成功完成全年 |

## 冻结单步评价

- [formal/train_20261129_142000_d8241922/evaluation/single_step_20261129_150600_5dd27475](formal/train_20261129_142000_d8241922/evaluation/single_step_20261129_150600_5dd27475/evaluation.json) 使用最佳第 92 轮，1315 个测试目标。全场 RMSE 0.015097174 K、MAE 0.0070908701 K。每步使用真实当前场，不代表自主轨迹误差。

## 位置与兼容性

formal、rollout、smoke_tests 来自用户移动。245 个已跟踪文件的 Git blob 一致，best/last 的 SHA-256 与原记录一致，分别为第 92/100 轮，严格加载权重通过。详见[核对记录](../../metrics/fno_relocation_20261219.json)。
当前共享加载入口仍因旧签名缺少 lambda_pde 字段等差异拒绝完整验签。这是既有源码版本兼容问题，不能凭权重加载通过认定现行预测入口可用。7 个 Python 快照文件在内存中统一为 LF 后与原签名一致，磁盘文件保留原样。
TensorBoard、短程检查、早期绘图版本及非有限值失败轨迹是历史记录。当前没有可确认的缓存或临时写入残留。
