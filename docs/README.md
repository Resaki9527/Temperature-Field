# 方法与流程文档

新实验优先阅读[配置、PINO 数学依据、连续轨迹和恢复](configured_experiments.md)。实际进度见[运行索引](../results/README.md)。下表中的 FNO 基线命令和具体样本数对应历史一年方案。

本目录按任务命名，说明通用算法、公式、单位、接口和适用范围。具体城市数据与实测指标留在results/metrics；历史报告描述生成时的事实，不据此判断当前开发进度。

| 文档 | 内容 |
| --- | --- |
| [目录维护](project_structure.md) | src/experiments/tests职责、产物分类、缓存及历史路径 |
| [温度预处理](temperature_preprocessing.md) | 实际TXT格式、坐标分组、降维检查、线性插值和NPZ |
| [气象预处理](weather_preprocessing.md) | 编码、有效记录、原编号保留和覆盖保护 |
| [统一数据集](dataset_construction.md) | 经确认的小时映射、源字段保留及哈希 |
| [训练数据加载](fno_data_loading.md) | 通道、顺序划分、训练节点归一化及Dataset |
| [官方FNO模型](fno_model.md) | 安装版本、实际内部结构、频率截断及外部残差 |
| [训练机制](fno_training.md) | Loss、物理误差、优化器、验证及Checkpoint |
| [训练与独立评价流程](fno_baseline.md) | 当前固定结构配置、验收/训练/恢复/评价命令及计时 |
| [解析热传导基准](heat_benchmark.md) | 无量纲解析解、整轨迹划分及递推独立核验 |
| [自主连续递推](fno_rollout.md) | 防未来真值泄露、多起点、全年演示、底部配对及实测效率 |

当前数值示例以威海实例为依据。方法文档改用通用标题，不隐去真实数据路径、单位待确认项或物理结构限制。现有Dataset的时间长度、划分、来源报告和材料结构仍有明确约束，不承诺仅换城市名即可运行。

预处理、前期验证、解析基准及正式单步评价报告见[实例结果索引](../results/metrics/README.md)。实际路面正式训练与评价已完成，边界及深部误差仍需审查，科研人工验收未完成。
