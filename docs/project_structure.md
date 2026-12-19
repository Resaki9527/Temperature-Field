# 目录职责与清理规则

新实验由 src.experiment 解析 YAML 并复用 src.train.fit，src.experiment_data 将两种存储组织为相同 FieldData 和 DataBundle，src.continuous_prediction 调用 src.rollout 的自主核心，src.trajectory_analysis 负责误差和图表。配置按 datasets、structures、training、prediction 组织。新增数据或年限参考[配置指南](configured_experiments.md)。

旧两年运行不再续训。既有冻结模型依赖 src/train.py、dataset.py、evaluate.py、preflight.py 等文件的精确字节。保留原签名实现，旧固定配置和独立脚本已退役。原 train、preflight、rollout 的旧默认配置路径不再提供，新任务统一使用 src.experiment；公共算法及用于已有模型核验的源码字节保留。历史脚本可通过 Git 及结果快照追溯。

流程文档采用任务名命名，例如`fno_baseline.md`；具体数据、归一化参数和结果报告保留城市/数据实例标识。通用名称不代表已经验证其他城市、网格或结构。

## 源码、实验与测试

| 位置 | 职责 | 代表文件 |
| --- | --- | --- |
| `src/` | 可复用科研实现及其命令行接口 | process、align_data、dataset、normalization、fno_official、losses、train |
| `src/preflight.py` | 真实输入数据的只读训练前验收、来源及审核统计量校验 | 不训练，不重新拟合统计量 |
| `src/evaluate.py` | 正式训练结束后，冻结最佳模型的独立测试集评价、图表及推理计时 | 不训练、不调参，不等同于pytest |
| `src/rollout.py`及rollout_metrics/rollout_plots | 自主状态反馈、防真值泄露、事后指标与图表 | 复用已有冻结模型，不改训练代码 |
| `experiments/` | 配置、特定研究算例与实验级验证入口 | benchmark、migration 及[方案目录](../experiments/README.md) |
| `tests/` | 合成数据、数学手算及接口回归的自动化测试 | 临时目录输出，不依赖真实数据 |
| `docs/` | 公式、单位、数据约定、通用执行流程及局限 | 不存实验权重和数值结果 |

`preflight`检查真实数据实例，pytest检查实现是否符合独立参考用例；两者相互补充。`evaluate`使用训练后冻结模型衡量预测误差，不能用单元测试替代。三个入口都保留，避免把验证/测试集角色混淆。

`main.py`是uv初始化留下的问候演示，已检查用途并保留，不作为科研入口。`source_snapshot/`和运行目录中的分析脚本是历史可追溯证据，不是需要同步维护的另一套生产代码。

## 结果目录

```text
results/
  experiments/
    formal/              正式路面训练；每次新建train_时间_后缀
    smoke_tests/         固定子集、短程流程及恢复验证，保留证据和Checkpoint
    rollout/             冻结模型自主递推；每次独立目录，smoke与正式范围由配置明确记录
    preflight/           今后新生成的只读前置检查（运行时按需创建）
  benchmark/             解析热传导基准，数据/单位/归一化与路面分开
  metrics/               城市实例的预处理、验收及评价报告
    archive/
      preflight/         已完成阶段的前置验收报告归档
      organization_20261129/  本次迁移清单、旧文档及精简测试记录
```

原`results/fno/formal/`已迁到`results/experiments/fno/formal/`；原fno下的smoke合并到已有smoke_tests，前置报告转入metrics归档。没有删除权重、数值数据、日志、图片或有效检查结果。原空出的fno目录不再保留。

旧JSON、Checkpoint、源码快照及科研报告中的路径是生成时的来源记录，保持原字节及哈希，不将其改写成好像当时就在新目录。当前操作命令使用新路径；历史旧路径由迁移清单对应到新位置。目录移动不改变原数据单位、划分、数学模型或已有数值结果。

## 可以清理与应当保留的内容

- `.pytest_cache/`是pytest缓存目录，包含上次失败项、节点编号等，可再生，不是科研数据。它需要作为目录展开，不能当作普通文件打开。本项目已在pytest配置中关闭缓存插件，常规测试不再生成该目录。
- `__pycache__/`是Python字节码缓存，可删除；以后正常运行Python时可能重新生成，已由Git忽略。
- `.gitkeep`只是约定俗成的空文件，Git对它没有特殊功能。只有需要跟踪的空目录才可能需要；已有文件的目录无需保留。不可将占位文件的缺失当成科研输入损坏。
- JUnit XML是供CI/测试工具读取的机器报告，不是模型评价指标。原阶段XML的180个用例结果已精简保存到归档的stage5_test_summary.json，原XML已按用户要求移除；今后只有CI或明确需要时才显式导出。
- 原失败解析实验的history.json.tmp已确认与last.pt中的完整history一致，删除的是重复临时副本，不是失败证据或唯一日志。
- `weather.csv`、NPZ、best.pt/last.pt、归一化参数、有效CSV/JSON日志、分析图及失败原因记录均不是缓存。保留本地，禁止将目录整理变成丢弃科研数据。

本次迁移前后逐文件SHA-256校验，结果见迁移清单及同目录的verification.json。测试命令仍为`uv run --locked pytest`；不启动或监控长时间训练。
