# 路面温度场 AI 加速计算

基于 COMSOL 路面瞬态温度场及对应气温、风速和太阳辐射数据，开展数据处理与快速预测研究。后续计划比较 FNO、DeepONet、PINO 等神经算子，再扩展至氧扩散和化学老化耦合计算。

当前已实现 COMSOL 温度 TXT 读取、质量检查、横向统计、候选一维降维和均匀深度网格插值，尚未实现神经网络。真实文件验证及数据格式见 [温度预处理说明](docs/temperature_preprocessing.md)。

气象条件已独立预处理，支持UTF-8/GBK、忽略附加文字列并保留原始数值精度，详见 [气象预处理说明](docs/weather_preprocessing.md)。统一数据集按COMSOL全局计算验证的物理时间映射构建：0 h使用气象编号1，1～8761 h使用同号记录，编号8762不使用，详见 [统一数据集说明](docs/dataset_construction.md)。当前不进行模型训练。

## 项目结构

```text
data/                       数据及来源说明
  raw/                      原始 COMSOL 与气象文件，只读输入
  interim/                  中间处理数据
  processed/                处理后的数据集
src/                       process.py（温度）、process_weather.py（气象）、align_data.py（统一数据集）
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

运行依赖包括 NumPy、pandas、SciPy、Matplotlib 和 h5py。h5py 是通用数据工具，其存在不代表原始 COMSOL 文件采用 HDF5 格式。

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

Git 仅提交源码、文档、依赖与配置、必要的轻量诊断报告和分析图片。原始仿真/气象数据、预处理数值数据、模型权重、虚拟环境及缓存由 `.gitignore` 排除，仍保留在本地。`data/processed/` 中的 JSON 报告和图片继续纳入版本控制；所有数据应另行备份。

忽略规则不会自动清除已经提交的数据。若大文件已进入尚未推送的提交，需要先备份并经确认后修订该提交；仅新增一个“删除文件”的提交仍会保留早期大文件对象。不要删除 `.git` 或强制推送来绕过问题。推送前应检查整个待推送历史，而不只检查当前目录中的文件体积。
