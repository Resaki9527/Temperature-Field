"""本次整理的一次性文档更新记录；不修改历史实验文件或科研源码。"""
from pathlib import Path
import shutil

root = Path.cwd()
archive = root/'results/metrics/archive/organization_20261129/documents_before'
active = [Path('README.md'),Path('docs/README.md'),Path('experiments/README.md'),Path('results/README.md'),Path('docs/fno_baseline.md')]
for path in active:
    target = archive/path
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    shutil.copy2(root/path,target)

baseline = Path('docs/fno_baseline.md')
text = baseline.read_text(encoding='utf-8')
text = text.replace('# 第五阶段：威海固定结构单步FNO正式训练准备','# 固定结构温度场FNO训练与评价流程')
text = text.replace('本阶段准备正式训练入口和独立测试评价；Codex不启动100轮完整训练、不轮询训练日志。由用户独立启动，结束后再通知Codex分析。自动化检查、短程流程验证和人工科研验收分别记录。',
    '本说明按任务组织训练前验收、训练、恢复和独立评价流程。当前配置与数值示例来自威海固定结构数据；名称通用不意味着已有Dataset支持任意城市、时间长度或材料结构。更换数据实例必须重新核对来源、单位、时间映射、划分和训练统计量，不得只改文件名。\n\n'
    '现有实例已完成100轮训练及冻结最佳模型的单步评价，结果见results/metrics/weihai_fno_formal_evaluation.md。新实验仍由用户独立启动，Codex不启动或轮询长期训练；人工科研验收状态单独记录。')
text = text.replace('## 数据、数学映射与证据边界','## 当前数据实例、数学映射与证据边界')
text = text.replace('results/fno','results/experiments').replace('results\\fno','results\\experiments')
text = text.replace('完整训练、TensorBoard','完整训练、TensorBoard')
text += '\n\n## 目录整理后的使用约定\n\n'
text += ('通用源码保留在src，配置与专用算例放在experiments；具体职责和缓存说明见[目录维护说明](project_structure.md)。'
    'src/preflight.py是实际数据验收而非pytest测试；src/evaluate.py是训练后冻结模型评价，均保留。'
    '一次性历史报告脚本移至experiments/archive，不作为通用流程。\n\n'
    '旧results/fno目录已合并到results/experiments。历史JSON、Checkpoint和源码快照不改写，旧路径对应关系见'
    'results/metrics/archive/organization_20261129/manifest.json。前置验收旧报告已归档，smoke运行合并保留，'
    '目录整理没有删除模型权重。data/processed/.gitkeep在历史审计中曾被恢复；现因目录非空且保护机制已区分占位文件，'
    '经本次授权移除，不改变原审计的历史记录。\n')
baseline.write_text(text,encoding='utf-8')

Path('README.md').write_text('''# 路面温度场AI加速计算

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

VS Code选择`.venv\\Scripts\\python.exe`。使用uv管理所有依赖，不另用pip修改环境。新增依赖使用uv add，开发依赖使用uv add --dev，同步保留pyproject.toml和uv.lock；日常不升级锁定版本。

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

## 数据保护与追溯

原始TXT、处理后CSV/NPZ、模型权重、有效日志与科学图件保留本地。输出默认拒绝覆盖目标文件；只有显式--overwrite才覆盖指定输出，不清空目录、不触碰原始输入。Git不代替数据备份；虚拟环境、缓存、大数值数据和权重不提交，不自动commit/push。

目录整理保留历史报告、Checkpoint及源码快照原字节；旧路径对应关系和前后SHA-256见results/metrics/archive/organization_20261129。当前命令统一使用新位置，不将历史记录改写成新实验。
''',encoding='utf-8')

Path('docs/README.md').write_text('''# 方法与流程文档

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

当前数值示例以威海实例为依据。方法文档改用通用标题，不隐去真实数据路径、单位待确认项或物理结构限制。现有Dataset的时间长度、划分、来源报告和材料结构仍有明确约束，不承诺仅换城市名即可运行。

预处理、前期验证、解析基准及正式单步评价报告见[实例结果索引](../results/metrics/README.md)。实际路面正式训练与评价已完成，边界及深部误差仍需审查，科研人工验收未完成。
''',encoding='utf-8')

Path('experiments/README.md').write_text('''# 实验方案与入口

这里保存可复跑实验的配置、特定算例和实验级验证脚本；计算产物写入results，通用实现写入src，自动化测试写入tests。

| 文件 | 用途 |
| --- | --- |
| fno_baseline.yaml | 固定结构路面FNO配置，当前数据/审核参数以威海为例，输出根为results/experiments |
| heat_benchmark.yaml | 独立无量纲解析热传导基准配置 |
| heat_equation.py | 解析标签、轨迹划分及基准实验组织，复用src模型与训练循环 |
| verify_fno_official.py | 官方FNO结构、合成数值及可选真实训练Batch的接口验证 |
| archive/ | 两个一次性阶段报告汇总脚本的原始归档，不作为日常入口 |

真实路面训练/评价入口是src.train和src.evaluate，数据验收为src.preflight。文件位于src不代表不能带CLI；职责取决于它是否为可复用实现，不以“能运行”判断它必须放到experiments。

默认`uv run --locked python -m src.train`仍为2轮smoke；完整训练必须显式--mode train，并由用户独立终端启动。正式/短程结果分别在results/experiments/formal与smoke_tests，默认新建独立目录。当前实例已完成正式训练及单步评价，见results/metrics索引，不进行测试集调参。

完整PowerShell命令与数学范围见[训练与评价流程](../docs/fno_baseline.md)。解析算例的数学、数据及运行方法见[热传导基准](../docs/heat_benchmark.md)。原始初始化main.py保留，不属于实验入口。
''',encoding='utf-8')

Path('results/README.md').write_text('''# 计算产物

| 位置 | 内容 |
| --- | --- |
| experiments/formal/ | 正式路面训练：配置/统计、best/last、CSV/JSON、TensorBoard、源码快照及评价 |
| experiments/smoke_tests/ | 固定子集、短程及恢复检查；保留成功/失败证据和已有权重 |
| benchmark/ | 独立无量纲解析热传导数据、训练和冻结评价 |
| metrics/ | 具体数据实例的预处理、验收、归一化与评价报告 |
| metrics/archive/ | 已完成前置验收、精简测试报告、路径迁移及旧文档 |

根目录experiments是代码/配置；本目录下experiments是运行结果。源代码快照和运行内分析脚本是历史证据，不是活跃生产源码。

正式路面实验已迁入`experiments/formal/train_20261129_142000_d8241922/`，已有单步评价在其evaluation子目录；模型best/last及预测NPZ均保留。原results/fno/smoke_tests已合并到experiments/smoke_tests；旧preflight报告移到metrics/archive/preflight。原results/fno空目录已移除。

当前结果见[指标索引](metrics/README.md)。JSON、Checkpoint和科学报告中的旧路径记录原生成位置，不回写历史数据或哈希；请使用本索引/通用文档的新命令，旧路径可按`metrics/archive/organization_20261129/manifest.json`查找。

未经核实不要删除CSV、NPZ、权重、归一化、有效日志或图片。数值数据、权重和TensorBoard二进制仍由.gitignore排除，保留本地；Git不能替代备份。测试缓存/可再生字节码及已核实重复.tmp可清理，JUnit XML按需生成，不是训练指标。
''',encoding='utf-8')
print('Active documentation updated; originals archived.')
