# 第一阶段：温度场FNO训练数据加载

> 这里保留原基线的接口及适用范围。新增的连续 20 年数据、两阶段 PINO、分块递推与独立评价见[统一实验指南](configured_experiments.md)。

## 范围与依据

本阶段只实现数据验收、顺序划分、归一化和PyTorch数据加载，不实现网络或开展训练。数学映射和样本数依据本阶段用户要求；材料层及单位沿用已确认的数据约定，COMSOL时间映射依据原alignment_metadata_json中的全局计算结果。禁止自动修复不合格物理数据。

入口 `src/dataset.py`，归一化 `src/normalization.py`，不改变已有预处理程序或数据目录。正式验收默认核验全部来源文件哈希；合成测试可显式关闭来源文件核验，正式CLI没有关闭选项。

## 数学映射、维度和单位

记仿真时刻为t（h），深度z（m，从路表向下为正，0～3.74），温度场T（degC），气温a（degC）、风速u（m/s）、辐射q（W/m²）。空间点数N=512，时间步长1 h。输入包含已知的下一时刻气象条件，适用于给定气象驱动的单步预测；实际部署时需保证这些气象信息可获得。

归一化前的研究映射为：

\[
X_t(z)=[T(t,z),a(t),u(t),q(t),a(t+1),u(t+1),q(t+1),z],\quad Y_t(z)=T(t+1,z).
\]

气象标量沿深度广播。实际返回张量先逐变量归一化，最后组成X，通道顺序严格如上。X形状 `(8,N)`，Y形状 `(1,N)`，均为float32、无量纲；温度输入和目标共用一组训练统计量。目标是下一时刻绝对温度的Z-score，不能将其解释为温度增量。物理量反变换后恢复原单位。

## 验收与算法流程

1. 只读加载NPZ全部字段，拒绝缺字段、NaN、Inf、错误维度、单位或材料标记。
2. 检查时间为0～8761 h连续无重复、空间为0～3.74 m均匀512点、轴为(time,depth)。坐标绝对容差1e-8 m沿用原预处理约定，温度/气象源值比较不使用容差。
3. 检查已确认时间映射及单位：气象编号 `[1,1,2,…,8761]`，0 h和1 h三变量完全相同。气温保留degC。非整数时刻插值仍未确认；本模块不插值、不外推、不偏移时间。
4. 核对源温度NPZ全部字段的值和dtype；独立用CSV编号字典核对气象值；核对温度NPZ、CSV、原温度TXT及三个原气象文件共6项来源哈希。来源路径由既有对齐元数据提供，不静默改路径或跳过核验。
5. 根据目标索引连续划分，再仅由训练实际使用节点拟合统计量。
6. Dataset动态构造样本；DataLoader只对训练集内部打乱，不改变划分；生成报告及参数，不写回输入数据。

## 划分及索引关系

零基数组索引与本数据的整数仿真小时相同。样本索引s对应当前s、目标s+1；原气象编号另行返回，不能混淆。

| 集合 | 样本数 | 当前索引 | 目标索引/小时 | 全局样本索引 |
|---|---:|---|---|---|
| 训练 | 6132 | 0～6131 | 1～6132 | 0～6131 |
| 验证 | 1314 | 6132～7445 | 6133～7446 | 6132～7445 |
| 测试 | 1315 | 7446～8760 | 7447～8761 | 7446～8760 |

验证首样本使用训练末目标6132 h的真实状态；测试首样本使用验证末目标7446 h的真实状态，这是用户授权的连续分界处理。每个验证/测试样本均使用上一时刻真实温度，属于单步评价，不能据此声称长期自回归滚动预测准确。三组目标无重复，但相邻窗口存在物理相关性，不等同于独立城市、独立年份或独立工况的泛化测试。

## 归一化公式与参数来源

令训练目标节点集合K={1,…,6132}，实际使用时间节点S=K∪(K−1)={0,…,6132}，共6133个节点。中间时间节点在相邻样本中多次出现，拟合时只计一次；0 h和1 h虽气象值相同，但它们是不同物理节点，均计入。

对温度，将S中的所有深度点等权纳入，总数M=6133×512=3,140,096；三个气象量分别按6133个节点等权统计，不按广播深度重复计数：

\[
\mu=\frac{1}{M}\sum_{i=1}^M x_i,\quad
\sigma=\sqrt{\frac{1}{M}\sum_{i=1}^M(x_i-\mu)^2},\quad
\hat x=\frac{x-\mu}{\sigma},\quad x=\sigma\hat x+\mu.
\]

采用总体标准差ddof=0（本阶段算法约定）；均值与原变量同单位，标准差具有相应差值单位。深度采用 \(\hat z=z/(3.74\,m)\)，逆变换乘3.74 m。零标准差报错，不擅自添加epsilon或改变变量。

验证/测试专属节点6133～8761不参与拟合。验证首输入6132已是训练目标，纳入训练统计是此划分的预期行为。参数JSON记录全部拟合节点、计数、单位、来源NPZ哈希及ddof；加载已保存参数不会重新拟合，复用时检查节点集合与源数据哈希匹配。测试集不得参与未来模型选择或调参。

## 命令与Python接口

在项目根目录运行：

```powershell
uv run --locked python -m src.dataset --data data/processed/weihai/dataset_512.npz --batch-size 16 --seed 42
# 仅显式允许覆盖本次参数和报告时添加：--overwrite
uv run --locked pytest
```

可选 `--normalization-output`、`--report-output` 指定JSON路径。默认文件为 `results/metrics/weihai_fno_normalization.json`、`results/metrics/weihai_fno_data_validation.json`。目录自动创建、可已有其他文件；目标存在默认拒绝覆盖，禁止写raw目录，不清空输出目录。

```python
from src.dataset import prepare_data_loaders
from src.normalization import Normalizer

params = Normalizer.load("results/metrics/weihai_fno_normalization.json")
bundle = prepare_data_loaders(normalizer=params, batch_size=16, seed=42)
batch = next(iter(bundle.loaders["train"]))
x = batch["input"]               # (B,8,512), float32
y = batch["target"]              # (B,1,512), float32
target_index = batch["target_index"]
temperature_deg_c = params.inverse("temperature", y.numpy())
```

三个Dataset共享源数组，源数据仍为float64只读；每次取样产生独立float32张量，不保存大量重复张量。返回当前/目标数组索引、小时、原气象编号及集合名。默认CPU数据加载、num_workers=0适合Windows，不需要GPU；未来训练代码若启用多进程应放在main保护下。DataLoader保留最后不足16的批次。

## 独立验证与限制

`tests/test_training_data.py` 使用人工构造的T(t,j)=2t+2j及离散气象序列，手算均值、方差和8通道；通过改变仅验证/测试节点检验无统计泄露，通过改变末训练目标证明该节点确实参与。测试还覆盖归一化往返、参数保存/读取、覆盖保护、边界索引、随机顺序可重复、批次形状、错误数据拒绝及来源哈希保护。

真实报告另用math.fsum两遍计算总体方差，独立于NumPy统计实现，绝对容差1e-12用于float64求和舍入；float32通道比较容差1e-6仅用于张量舍入。验收报告记录源码SHA-256、Git提交/工作区状态、数据哈希、依赖版本、seed和参数，不将未提交代码仅靠Git提交号识别。

已核对的事实与证据见实际报告；暂定batch size=16、seed=42、ddof=0。区间内部气象插值、气象日历时区、跨年/跨城泛化、长期滚动稳定性仍不由本阶段确认。没有训练网络、归纳精度结论或完成科研方法人工验收；当前人工验收状态为pending。
