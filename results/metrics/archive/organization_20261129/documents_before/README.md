# 路面温度场 AI 加速计算

基于 COMSOL 路面瞬态温度场及对应气温、风速和太阳辐射数据，开展数据处理与快速预测研究。后续计划比较 FNO、DeepONet、PINO 等神经算子，再扩展至氧扩散和化学老化耦合计算。

当前已实现 COMSOL 温度 TXT 读取、质量检查、横向统计、候选一维降维、均匀深度网格插值及官方一维FNO封装，尚未开展正式威海温度场训练。独立解析热传导基准与路面实验分开管理。真实文件验证及数据格式见 [温度预处理说明](docs/temperature_preprocessing.md)。

气象条件已独立预处理，支持UTF-8/GBK、忽略附加文字列并保留原始数值精度，详见 [气象预处理说明](docs/weather_preprocessing.md)。统一数据集按COMSOL全局计算验证的物理时间映射构建：0 h使用气象编号1，1～8761 h使用同号记录，编号8762不使用，详见 [统一数据集说明](docs/dataset_construction.md)。当前不进行模型训练。

## 项目结构

```text
data/                       数据及来源说明
  raw/                      原始 COMSOL 与气象文件，只读输入
  interim/                  中间处理数据
  processed/                处理后的数据集
src/                       预处理、对齐、normalization.py、dataset.py、fno_official.py
experiments/                实验配置与记录
results/                    figures、metrics、checkpoints
tests/                      合成数据测试和环境测试
docs/                       物理假设、单位及数据约定
main.py                     保留的初始化问候示例
AGENTS.md                   科研编码及原始数据保护规范
```

## 环境使用

环境：Windows、VS Code、Git、uv、Python 3.11。在项目根目录的 PowerShell 中运行：

```powershell
uv sync --locked --python 3.11
uv run --locked python --version
uv run --locked pytest
uv run --locked python main.py
```

`uv sync` 默认安装 dev 组，包含 pytest 和 ipykernel。使用 `uv run` 无需手动激活虚拟环境；VS Code 中选择 `.venv\Scripts\python.exe` 作为解释器，使用笔记本时也选择该环境。

运行依赖包括 NumPy、pandas、SciPy、Matplotlib、h5py、PyTorch、NeuralOperator、PyYAML和TensorBoard。h5py 是通用数据工具，其存在不代表原始 COMSOL 文件采用 HDF5 格式。

PyTorch在Windows/Linux上通过 `pyproject.toml` 中的 `pytorch-cu128` 专用索引安装，索引设置 `explicit = true`，仅供明确绑定的torch使用；packaging等通用依赖继续使用PyPI。使用 `uv sync --locked` 可按锁文件复现环境，不需要额外传入全局CUDA索引或放宽索引策略。CUDA源中的其他包版本不应限制通用依赖解析。

检查安装版本和GPU可用性：

```powershell
uv run --locked python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

环境检查不代表科研方法或模型已经通过验证；安装依赖不启动网络训练。

新增依赖统一使用 uv，并同步保留配置和锁文件：

```powershell
uv add <运行依赖包名>
uv add --dev <开发依赖包名>
```

上面的尖括号内容是占位符，请替换后运行。不要使用 pip 单独修改项目环境。`uv.lock` 用于复现已解析的版本，不需要为日常运行升级依赖。

## 数据与科研约定

原始数据放入 `data/raw/`，禁止程序覆盖；转换结果写入 interim 或 processed，来源和单位说明见 [data/README.md](data/README.md)。变量需注明单位，计算优先使用 SI 单位，温度转换、坐标方向和时间对齐均须显式记录，详见 [AGENTS.md](AGENTS.md)。

温度预处理示例（目录不存在时自动创建，也可使用已有非空目录）：

```powershell
uv run --locked python -m src.process data/raw/weihai/Temperature_Field-Export.txt --output data/processed/weihai_new_run --time-unit h --grid-sizes 256 512 1024
```

默认检查本次目标输出文件，同名文件已存在时拒绝写入并提示路径。只有显式添加 `--overwrite` 才允许覆盖本次目标文件，例如：

```powershell
uv run --locked python -m src.process data/raw/weihai/Temperature_Field-Export.txt --output data/processed/weihai_new_run --time-unit h --overwrite
```

无论是否覆盖，都保留目录中的其他文件；原始仿真数据始终只读，禁止向 raw 目录输出。

实际温度文件为 1539 个节点、8762 个时刻（0…8761 h，用户确认小时单位），不截断到初始描述的 8761 列。横向分布须先检查，不默认恒定。

气象预处理命令（默认每个文件截取前8762条有效记录）：

```powershell
uv run --locked python -m src.process_weather --input-dir data/raw/weihai --output data/processed/weihai/weather.csv --count 8762
```

CSV保存为 `data/processed/weihai/weather.csv`（8762行、4列，不含表头行）。报告默认写入 `results/metrics/weihai_weather_preprocessing.md`（与温度场相同风格的中文摘要）及同名JSON（完整精度统计和来源元数据），可用 `--report-dir` 指定其他报告目录。列顺序固定为 `time_index,air_temperature,wind_speed,solar_radiation`。时间编号保持1～8762，不减1；保留数值文本，不插值、归一化或转换单位。已有气象预处理报告保留生成时的“单位待确认”状态，不改写历史报告；本次COMSOL全局计算已确认气温degC、风速m/s、太阳辐射W/m²，统一数据集的对齐元数据标记为已确认。

数据及报告目录允许已有其他文件；默认拒绝覆盖CSV、JSON或Markdown，显式添加 `--overwrite` 才可覆盖本次三个目标。替换 `--input-dir` 与 `--output` 可处理其他城市相同格式的数据，无需新增依赖。两项预处理分别保留原时间轴，配对由align_data独立完成。

温度结果现存于 `data/processed/weihai_temperature/`。按已确认的COMSOL时间映射覆盖更新旧数据集：

```powershell
uv run --locked python -m src.align_data --weather-csv data/processed/weihai/weather.csv --temperature-dir data/processed/weihai_temperature --output-dir data/processed/weihai --raw-weather-dir data/raw/weihai --confirm-comsol-mapping --overwrite
```

生成 `dataset_256.npz`、`dataset_512.npz`、`dataset_1024.npz`。默认拒绝覆盖，重跑需显式添加 `--overwrite`。源温度NPZ全部字段和原metadata_json不变，气象数组形状为(time,)，weather_time_index为 `[1,1,2,…,8761]`。0 h复现已验证的初始常值外推；区间内部插值未确认，拒绝非整数时刻，不推断其他区间外行为。对齐元数据记录COMSOL验证表格、原始TXT及温度NPZ哈希。温度仍为degC，不归一化、不划分训练集。

环境测试仅使用无量纲合成数据，验证基础库、数值计算、内存 HDF5 读写和无界面绘图，不验证 COMSOL 模型或科研预测精度。

## 第一阶段：FNO训练数据加载

已增加相邻时刻的8通道Dataset及DataLoader，数据模块不计算模型增量。先验收修正后的 `dataset_512.npz`，再按预测目标时刻顺序划分6132/1314/1315组；统计量仅由训练实际使用的去重节点0～6132 h计算。温度和三个气象变量使用总体Z-score（ddof=0），深度除以3.74 m。输入为 `(8,512)`，目标为标准化后的下一时刻绝对温度 `(1,512)`。

```powershell
uv run --locked python -m src.dataset --data data/processed/weihai/dataset_512.npz --batch-size 16 --seed 42
uv run --locked pytest
```

默认保存 `results/metrics/weihai_fno_normalization.json` 和 `results/metrics/weihai_fno_data_validation.json`。已有目标文件需显式加 `--overwrite`，不改写任何NPZ或原始数据。三份Dataset共享只读源数组，按需生成float32样本；训练内部打乱，验证/测试保持时间顺序。

数学映射、通道顺序、Python接口、分界索引及适用限制见 [数据加载说明](docs/fno_data_loading.md)，实际统计量、独立复核和样本对照见 [本次验证报告](results/metrics/weihai_fno_data_validation.md)。自动检查通过不等于科研方法验收完成，当前人工科研验收待完成。

## 第二阶段：官方一维FNO

`src/fno_official.py` 基于当前neuraloperator 2.0.0封装 `OfficialFNO1d`。初始配置为n_modes=(32,)、8→1通道、hidden_channels=64、4层、GELU，关闭自动坐标嵌入，保留官方内部ChannelMLP及跳连，默认无padding。官方实数FFT分支实际保留17个非负频率系数。实数张量float32，谱权重complex64。

默认预测关系为 `prediction = x[:,0:1,:] + model.fno(x)`，结果与Dataset的target语义一致；`FNOConfig(residual=False)`启用直接预测模式。forward不做归一化、单位转换或时间处理。详见 [数学与源码说明](docs/fno_model.md)。

```powershell
uv run --locked pytest
uv run --locked python -m experiments.verify_fno_official --real-batch
```

验证入口默认仅合成数据，`--real-batch`额外取既有训练Batch做CPU/可用GPU前反向；真实数据不执行优化器更新，不使用验证/测试集选择模型。默认保存 `results/metrics/weihai_fno_model_validation.json`，目标已存在时需显式 `--overwrite`。不保存模型权重。结果见 [第二阶段验收报告](results/metrics/weihai_fno_model_validation.md)。256/512/1024节点形状兼容不代表跨网格精度；目前未正式训练，科研人工验收待完成。

## 第三阶段：损失及训练程序

`src/losses.py` 实现标准化全场MSE、源asphalt_mask选取的沥青MSE及综合损失 `L=Lg+lambda_asphalt*La`，默认权重1；物理误差由训练温度标准差恢复为K温差（数值等价℃温差），按完整Epoch元素累计。

`src/train.py` 提供AdamW、有限梯度检查/裁剪、验证综合损失驱动的ReduceLROnPlateau、Early Stopping、best/last Checkpoint、完整Epoch边界恢复及CSV/JSON/TensorBoard与曲线。模型内部已完成温度残差，训练代码不重复相加。基准配置见 `experiments/fno_baseline.yaml`，100 Epoch仅为未来暂定配置。

```powershell
uv run --locked pytest
uv run --locked python -m src.train --mode overfit --overfit-samples 8 --epochs 200
uv run --locked python -m src.train --mode smoke --epochs 1
# 将下面路径替换为实际smoke实验的last.pt，继续到第2 Epoch：
uv run --locked python -m src.train --mode smoke --epochs 2 --resume results/experiments/smoke_tests/实际目录/last.pt
```

每次在 `results/experiments/smoke_tests/` 下新建独立目录，保留已有实验；不迭代测试集。overfit的eval指标来自同一固定训练子集，不是泛化评价。默认CLI只跑2 Epoch smoke，正式训练必须显式选择train模式，本阶段未运行正式训练。

依赖通过uv新增TensorBoard及直接声明PyYAML，使用 `uv sync --locked` 复现。查看日志：`uv run --locked tensorboard --logdir results/experiments/smoke_tests`。数学、恢复和单位说明见 [训练说明](docs/fno_training.md)，实际短程结果见 [第三阶段验收报告](results/metrics/weihai_fno_training_validation.md)。

## 第四阶段：解析热传导基准

`experiments/heat_equation.py`直接用五阶正弦解析解生成100条无量纲热传导轨迹，按整轨迹70/15/15划分，温度和alpha的统计仅拟合训练轨迹。配置见 `experiments/heat_benchmark.yaml`；官方FNO显式使用3通道 `[u_hat,alpha_hat,z]`，复用残差、优化器、训练循环及Checkpoint，损失仅为全场MSE，无沥青掩码/PDE惩罚/边界硬约束。

```powershell
uv run --locked pytest
uv run --locked python -m experiments.heat_equation --stage prepare
```

prepare只生成并验收解析数据。后续overfit、smoke、train、evaluate必须显式分阶段运行；完整训练要求同数据/模型/代码的前置检查通过，测试评价只加载验证集选定并冻结的best模型。递推仅初始状态使用真值，后续不纠正边界或能量。所有结果写入独立 `results/benchmark/`。

数学推导、完整命令和评价口径见 [解析基准说明](docs/heat_benchmark.md)。解析基准通过不等同于真实路面FNO能力已经验证，威海源数据、归一化和划分保持不变。

Git 仅提交源码、文档、依赖与配置、必要的轻量诊断报告和分析图片。原始仿真/气象数据、预处理数值数据、模型权重、虚拟环境及缓存由 `.gitignore` 排除，仍保留在本地。`data/processed/` 中的 JSON 报告和图片继续纳入版本控制；所有数据应另行备份。

## 第五阶段：威海正式训练准备

正式入口复用现有8通道残差FNO、顺序时间划分、审核归一化和沥青加权损失。运行`uv run --locked python -m src.preflight`只读检查后，由用户独立运行`uv run --locked python -m src.train --mode train`；不会自动启动正式训练或持续轮询。新实验保存在`results/fno/formal/`，单步测试入口为`uv run --locked python -m src.evaluate --run 实际正式实验目录`，冻结验证集选定best后才评价，不调参。

完整可复制的PowerShell训练、TensorBoard、恢复及评价命令、指标定义和待确认物理设置见[威海基准训练说明](docs/weihai_baseline.md)。第四阶段集中结果与占位文件修复记录见[解析基准审计](results/metrics/heat_benchmark_validation.md)。核心科研模块仍待人工验收。

忽略规则不会自动清除已经提交的数据。若大文件已进入尚未推送的提交，需要先备份并经确认后修订该提交；仅新增一个“删除文件”的提交仍会保留早期大文件对象。不要删除 `.git` 或强制推送来绕过问题。推送前应检查整个待推送历史，而不只检查当前目录中的文件体积。
