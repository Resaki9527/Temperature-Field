# 实验方案与入口

## 新实验

统一命令为 `uv run --locked python -m src.experiment --config experiments/training/pino_two_year.yaml`。默认只检查。分阶段正式命令、续训和评价详见[实验指南](../docs/configured_experiments.md)。

| 文件 | 用途 |
|---|---|
| [datasets/weihai_1y.yaml](datasets/weihai_1y.yaml)、[datasets/weihai_20y.yaml](datasets/weihai_20y.yaml) | 数据格式由入口文件决定，校验数据版本及网格 |
| [structures/weihai.yaml](structures/weihai.yaml) | 结构兼容性约束，不授权改变物理假设 |
| [training/pino_one_year.yaml](training/pino_one_year.yaml) | 一年数据划分的两阶段新方案示例，不代表历史训练已按此运行 |
| [training/pino_two_year.yaml](training/pino_two_year.yaml) | 两年训练方案，前 17520 个目标拟合，后 8760 个目标验证 |
| [prediction/rollout_20y.yaml](prediction/rollout_20y.yaml) | 冻结模型连续预测，起点、步数、分块可配置 |

## 基准与推理兼容

| 目录 | 用途 |
|---|---|
| [benchmark](benchmark/) | 解析热传导基准和 YAML，运行方式见[基准说明](../docs/heat_benchmark.md) |
| [migration](migration/) | 推理环境迁移依据及路径映射，现有数据和冻结模型核验仍使用它 |

旧固定实验配置、两个根层 FNO 配置及 validation 中的阶段脚本已退役。当前训练、检查、评价和预测统一由 src.experiment 启动。原 train、preflight、rollout 源码保留供公共算法及冻结模型签名核对，旧默认配置命令不再提供。

独立验证继续由 tests 的解析、手算、时间对齐和完整流程用例维护，既有报告和快照保留在 results。两年训练后续从头启动，新运行支持从自身完整轮次的检查点恢复。
