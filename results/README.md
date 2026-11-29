# 计算产物

| 位置 | 内容 |
| --- | --- |
| experiments/formal/ | 正式路面训练：配置/统计、best/last、CSV/JSON、TensorBoard、源码快照及评价 |
| experiments/smoke_tests/ | 固定子集、短程及恢复检查；保留成功/失败证据和已有权重 |
| experiments/rollout/ | 自主递推各次独立运行；suite=smoke仅短程检查，test/year/all才是正式请求实验 |
| benchmark/ | 独立无量纲解析热传导数据、训练和冻结评价 |
| metrics/ | 具体数据实例的预处理、验收、归一化与评价报告 |
| metrics/archive/ | 已完成前置验收、精简测试报告、路径迁移及旧文档 |

根目录experiments是代码/配置；本目录下experiments是运行结果。源代码快照和运行内分析脚本是历史证据，不是活跃生产源码。

正式路面实验已迁入`experiments/formal/train_20261129_142000_d8241922/`，已有单步评价在其evaluation子目录；模型best/last及预测NPZ均保留。原results/fno/smoke_tests已合并到experiments/smoke_tests；旧preflight报告移到metrics/archive/preflight。原results/fno空目录已移除。

当前结果见[指标索引](metrics/README.md)。JSON、Checkpoint和科学报告中的旧路径记录原生成位置，不回写历史数据或哈希；请使用本索引/通用文档的新命令，旧路径可按`metrics/archive/organization_20261129/manifest.json`查找。

未经核实不要删除CSV、NPZ、权重、归一化、有效日志或图片。数值数据、权重和TensorBoard二进制仍由.gitignore排除，保留本地；Git不能替代备份。测试缓存/可再生字节码及已核实重复.tmp可清理，JUnit XML按需生成，不是训练指标。
