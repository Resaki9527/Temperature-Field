# 路面温度场AI加速计算

基于COMSOL瞬态温度场和对应气温、风速、太阳辐射数据，研究固定路面结构的小时级快速预测。已有独立预处理、时间对齐、训练数据加载、官方一维FNO、解析热传导基准及实际路面单步训练评价；科研人工验收仍待完成。当前实际数据实例为威海，尚未验证跨城市、跨年份、变结构或长期自主递推能力。

## 目录

```text
data/                       数据及来源说明，raw只读
src/                        可复用预处理、数据、模型、训练与评价实现
experiments/                YAML配置、特定算例、实验级验证入口
  archive/                  一次性历史报告脚本（非日常入口）
tests/                      小型合成数据、手算及回归测试
docs/                       数学、单位与通用流程说明
results/
  experiments/
    formal/                 正式路面实验及冻结模型评价
    smoke_tests/            短程、固定子集和恢复验证证据
  benchmark/                独立无量纲解析基准
  metrics/                  实例报告、审核归一化和轻量指标
    archive/                旧检查报告、测试摘要及迁移记录
main.py                     保留的初始化问候演示
AGENTS.md                   科研规范、数据保护与计算资源约定
```

完整职责、可清理内容及历史路径规则见[目录维护说明](docs/project_structure.md)。不要把根目录experiments（实验方案与脚本）和results/experiments（计算产物）混为一处。

## 环境

Windows、VS Code、Git、uv、Python 3.11。在项目根目录PowerShell运行：

```powershell
uv sync --locked --python 3.11
uv run --locked pytest
```

VS Code选择`.venv\Scripts\python.exe`。使用uv管理所有依赖，不另用pip修改环境。新增依赖使用uv add，开发依赖使用uv add --dev，同步保留pyproject.toml和uv.lock；日常不升级锁定版本。

PyTorch绑定explicit的pytorch-cu128专用索引；通用包仍来自PyPI，避免将CUDA源作为全部依赖的首选源。运行依赖包括NumPy、pandas、SciPy、Matplotlib、h5py、PyTorch、NeuralOperator、PyYAML和TensorBoard；工具安装不代表数据格式或物理模型已验证。

pytest缓存插件已关闭，常规测试不再生成.pytest_cache；Python的__pycache__可再生且由Git忽略。无需常规导出JUnit XML，CI明确需要时再指定--junitxml。单元测试不使用真实原始数据或外网，可用GPU检查属于补充项。

## 工作流

1. 原始数据只读保存于data/raw，先核查实际格式和单位，再独立处理温度与气象。
2. 确认COMSOL物理时间映射后构建统一NPZ；不静默偏移、插值、转换单位或填补数据。
3. 按目标时间顺序划分，只由训练节点拟合归一化；真实数据先做preflight验收。
4. 使用标准化8通道输入预测下一小时标准化绝对温度，温度残差仅在模型内部相加一次。
5. 训练只用验证集选择best、调度及提前停止；冻结模型后才评价测试集，不据测试结果调参。

训练前只读核查：

```powershell
uv run --locked python -m src.preflight --config experiments/fno_baseline.yaml
```

正式训练与监控由用户独立终端启动，Codex不持续轮询：

```powershell
uv run --locked python -m src.train --config experiments/fno_baseline.yaml --mode train
uv run --locked tensorboard --logdir results/experiments/formal --port 6006
```

已有正式实例的冻结模型评价命令（再次执行会新建评价目录，无需为本次整理重跑）：

```powershell
uv run --locked python -m src.evaluate --run results/experiments/formal/train_20261129_142000_d8241922
```

恢复训练、Loss/物理误差区分、计时口径及边界局限见[训练与评价流程](docs/fno_baseline.md)。preflight不是单元测试，evaluate不是训练程序，二者用途不同且均保留。

## 方法文档与实例结果

通用方法见[文档索引](docs/README.md)，具体指标见[结果索引](results/metrics/README.md)。温度/气象TXT解析、覆盖保护、时间对齐、归一化、官方FNO结构和解析基准均有独立说明。

当前实例仍使用data/processed/weihai的数据及results/metrics/weihai_fno_normalization.json。SMA 4 cm、AC合计14 cm、总深度3.74 m；现有NPZ未分别编码AC 6/8 cm子层，不新增界面。时间0～8761 h，原气象编号[1,1,2,…,8761]，区间内部COMSOL插值仍待确认。摄氏温度存为degC，误差为K温差（数值等价℃温差）。

文件名中的weihai用于数据和报告的来源身份，不替换成“通用结果”。既有正式训练完成100轮，最佳第92轮；单步teacher forcing全场RMSE为0.01510 K、沥青RMSE为0.05543 K。底部及部分深度劣于持续性基线，不能据此宣称长期求解或科研验收通过。详见[正式评价报告](results/metrics/weihai_fno_formal_evaluation.md)。

## 自主连续递推

第六阶段自主连续递推入口为`src.rollout`，源码保持已有训练与评价模块不变。核心只接收初始场、气象、坐标及固定归一化，不接收未来真值；底部13℃硬约束仅作显式配对诊断。开发阶段仅合成测试和4步流程检查，长轨迹由用户独立运行。预定窗口、全年演示边界、计时与全部PowerShell命令见[自主递推说明](docs/fno_rollout.md)。

## 数据保护与追溯

原始TXT、处理后CSV/NPZ、模型权重、有效日志与科学图件保留本地。输出默认拒绝覆盖目标文件；只有显式--overwrite才覆盖指定输出，不清空目录、不触碰原始输入。Git不代替数据备份；虚拟环境、缓存、大数值数据和权重不提交，不自动commit/push。

目录整理保留历史报告、Checkpoint及源码快照原字节；旧路径对应关系和前后SHA-256见results/metrics/archive/organization_20261129。当前命令统一使用新位置，不将历史记录改写成新实验。
