# 第四阶段：无量纲一维瞬态热传导解析基准

## 研究范围与控制方程

此基准用具有解析解的自治线性PDE独立检查数据、官方FNO、损失和训练链路，不代表真实分层路面求解能力已经验证。方程和采样区间来自本阶段用户要求：

\[
u_t=\alpha u_{zz},\quad 0\le z\le1,\quad 0\le t\le1,\quad
u(0,t)=u(1,t)=0,\quad
u(z,0)=\sum_{n=1}^{5}A_n\sin(n\pi z).
\]

所有变量包括u、z、t、alpha及误差/能量均**无量纲（单位1）**，不得标注为℃、m、h或m²/s。每条轨迹有自己的常数alpha，沿时间不变；没有外部气象或热源。

分离变量令u=Z(z)T(t)，齐次Dirichlet边界给出空间特征函数sin(nπz)、特征值(nπ)²，时间方程T′=−alpha(nπ)²T。因此有限模态解析解为：

\[
u(z,t)=\sum_{n=1}^{5}A_n\sin(n\pi z)\exp[-\alpha(n\pi)^2t].
\]

有限和可逐项求导，
\(u_t=\sum-\alpha(n\pi)^2 A_n\sin(n\pi z)e^{-\alpha(n\pi)^2t}\)，
\(u_{zz}=\sum-(n\pi)^2 A_n\sin(n\pi z)e^{-\alpha(n\pi)^2t}\)，故满足PDE。初值由t=0得到，端点由sin(0)=sin(nπ)=0得到。分离变量参考：[MIT热方程与正弦模态讲义](https://math.mit.edu/~dyatlov/18.03/rs/RS12s.pdf)；本实验直接使用用户指定有限5模态，不涉及无限级数收敛假设。

## 数据生成、轨迹划分和归一化

入口 `experiments/benchmark/heat_equation.py`，参数 `experiments/benchmark/heat_benchmark.yaml`。

- 默认512空间点，包含0和1；t=0…1，步长0.01，共101时刻。
- NumPy default_rng(42)，先独立采样100×5个A_n∈Uniform[−1,1]，再独立采样100个alpha∈Uniform[0.01,0.1]。
- 同一随机数流生成轨迹编号排列，前70/中15/末15分别为训练/验证/测试。完整轨迹只属于一个集合，禁止按时间节点随机拆分。
- `heat_data.npz`保存coefficients、alpha、time、z、temperature(R,T,N)、train_ids/val_ids/test_ids、单位、轴顺序及完整生成元数据。标签只由NumPy解析公式直接生成，不调用有限元或神经网络。
- 温度全局Z-score仅由70条训练轨迹的101×512个节点拟合，ddof=0；alpha单独由70个训练alpha拟合，ddof=0。z原样保留0～1。没有使用威海归一化参数，验证/测试轨迹不参与任何统计拟合。

每条轨迹生成100个相邻推进样本：训练7000、验证1500、测试1500。Dataset动态构造，不提前保存重复通道张量。划分以轨迹为单位消除了同一初值/alpha的时间窗口跨集合；这仍是有限5模态和指定参数区间内的基准，不等同于一般无限维初值或路面工况泛化。

## 神经算子映射与复用接口

对固定Δt=0.01，学习自治一步映射：

\[
X_t(z)=[\hat u_t(z),\hat\alpha,z]\in\mathbb R^{3\times N},\qquad
\hat u_{t+\Delta t}=X_{0:1}+\mathrm{FNO}_\theta(X_t).
\]

输入/输出为float32、(B,3,N)/(B,1,N)，输出是下一时刻标准化绝对u。当前/目标共用同一训练均值及标准差，反变换u=μ+σu_hat；增量的原尺度值为σdelta，不加μ。边界标准化值应为−μ/σ，本实验不在任何位置强制设置它。

复用 `src/fno_official.py::OfficialFNO1d`，配置显式in_channels=3，其余32个n_modes、64隐藏通道、4层、GELU、无自动坐标嵌入、无padding、默认温度残差与之前一致。默认不传配置仍是8通道路面模型，既有映射不变。官方实数FFT分支保留17个非负频率系数；Dirichlet正弦基与官方周期DFT基不同，不能因标签只有5个正弦模态就断言网络精确表示热半群或边界条件。

复用 `src/train.py::fit/run_epoch` 的AdamW、梯度有限检查与裁剪、验证、ReduceLROnPlateau、Early Stopping、最佳/末次Checkpoint、安全恢复、CSV/JSON/TensorBoard及绘图。新增可选metrics_factory及metric_unit='1'，默认路面行为仍保持K温差和原沥青损失。

基准损失为 `src/losses.py::GlobalMSELoss`：

\[
L=\frac{1}{BN}\sum_{b,i}(\hat u^{pred}_{b,i}-\hat u^{true}_{b,i})^2.
\]

**不创建、不传入、不计算沥青掩码**，没有La或空均值，也没有PDE/边界损失。`DimensionlessMetrics`按全Epoch元素累计，误差以σ恢复到无量纲原尺度，全部字段/图中都没有K或℃标签。

## 独立验证与门槛

生成后和训练前必须通过：

1. 初值：Python math.fsum标量逐模态求和与向量化NumPy标签比较，float64绝对容差1e-12。
2. 两端边界：检查实际浮点标签，绝对容差1e-13，不把端点先置零来通过检查。
3. PDE：独立Torch标量解析表达式，autograd分别求一阶t导数和二阶z导数，检查u_t−alpha u_zz，绝对容差1e-10；不复用标签生成器的NumPy导数。
4. 模态：用空间数值投影2∫u sin(nπz)dz，与A_n exp[−alpha(nπ)²t]对照，绝对容差1e-12；自动测试另手算单模态1/2、1/3衰减值。
5. 能量：正交性给出E(t)=1/4 ΣA_n²exp[−2alpha(nπ)²t]，与空间梯形积分0.5∫u²dz比较，绝对容差1e-12。该有限正弦网格对低阶模态的离散正交性使此精度可达。
6. 整轨迹无交叉；只改变验证/测试轨迹时训练归一化参数不变；相邻样本索引、三通道顺序、残差零输出恒等及无真值注入递推均有合成测试。

上述容差针对float64舍入，不是神经网络预测精度阈值，失败时停止，不自动放宽。

完整训练还要求同数据、归一化、网络和代码版本的两项前置结果：固定8组训练样本过拟合探针损失低于初始值，以及1～2 Epoch完整训练/验证流程完成。过拟合中的val日志明确是同一训练子集探针，不是泛化成绩；前置阶段不评价测试轨迹。

## 训练配置及模型选择

初始配置：batch16、最多100 Epoch、AdamW lr0.001、weight_decay0.0001、seed42、float32/CUDA；继承第三阶段梯度阈值1.0、调度factor0.5/patience5/min_lr1e-6和Early Stopping patience20。均属预先记录的基准配置，不开展搜索。

仅验证轨迹的全场标准化MSE决定最佳模型、调度与提前停止，严格下降才算改进。100是上限，若触发提前停止须如实记录实际Epoch，不伪称完成100轮。测试评价只允许完整训练成功后，加载冻结best.pt并记录其SHA-256；评价过程中不更新权重、边界或能量，不反馈结果调参。

通用接口调整会改变训练代码SHA-256。旧威海数据、参数及Checkpoint文件保留；旧实验的严格源码签名仍按原规则校验，不静默豁免或迁移。需要恢复旧版本训练时，应使用其对应代码版本或另行审核迁移；不能把代码指纹变化误认为原物理数据已被修改。

Windows文件索引/杀毒软件可能暂时占用日志。原子替换遇PermissionError最多重试10次，递增等待总计不超过2.25秒；不删除目标文件、不跳过写入，持续失败时明确停止，保留已完成Checkpoint和已有日志。

## 测试集评价约定

- 单步：每个测试真实当前状态输入，评价1500个相邻对；明确为teacher forcing。持续性基准为该真实当前状态不变。
- 递推：15条测试轨迹同时推进，仅t=0输入真实u0，后续100次输入模型预测；alpha和z保持各自给定值。函数只接收initial(R,N)，不接收未来真值，从接口阻止重新注入。持续性递推始终等于初值。
- 10/50/100步报告终点误差，并另报1…h累计误差，区分两种口径。RMSE/MAE/最大误差在无量纲原尺度计算。
- 两端边界误差直接对规定的0计算；不裁剪、不替换预测端点。
- 模态采用预测原尺度场的正弦投影，报告前5模态的系数误差和衰减曲线，同时保留全场误差，避免只看低阶投影而遗漏高频污染。
- alpha分组预先固定[.01,.04)、[.04,.07)、[.07,.1]，记录组内数量及逐轨迹结果；空组明确标记无结果，不产生NaN。
- 额外15条确定性诊断为n=1…5单模态、A=1、alpha=.01/.055/.1的组合，只用于冻结模型评价，不加入100条训练数据，也不参与调参。
- 能量在**反标准化的无量纲原尺度u**上积分。解析能量满足
  \(E'(t)=\alpha[uu_z]_0^1-\alpha\int u_z^2dz=-\alpha\int u_z^2dz\le0\)。记录预测与解析能量差、能量增加次数和最大增加；不强制单调。持续性基准能量恒定。

所有展示样本固定为test_ids中的第一条，不根据结果挑选好看的轨迹。

## 输出及命令

独立放在 `results/benchmark/`，每次新建带时间/随机后缀的目录。data目录保存完整解析NPZ、生成元数据、解析验收、归一化及原路面文件保护哈希。overfit/smoke/train各自保存实际配置、归一化、逐Epoch CSV/JSON/TensorBoard、best.pt/last.pt、Loss/RMSE/LR曲线、GPU峰值及耗时。test评价保存在完整训练目录的evaluation子目录，含预测NPZ、evaluation.json、逐轨迹CSV及六类图。

```powershell
uv run --locked pytest
uv run --locked python -m experiments.benchmark.heat_equation --stage prepare
# 下列data路径替换成prepare输出，前置目录替换成各自命令输出：
uv run --locked python -m experiments.benchmark.heat_equation --stage overfit --data results/benchmark/data_实际目录/heat_data.npz --epochs 200 --samples 8
uv run --locked python -m experiments.benchmark.heat_equation --stage smoke --data results/benchmark/data_实际目录/heat_data.npz --epochs 2
uv run --locked python -m experiments.benchmark.heat_equation --stage train --data results/benchmark/data_实际目录/heat_data.npz --gates results/benchmark/overfit_实际目录 results/benchmark/smoke_实际目录
uv run --locked python -m experiments.benchmark.heat_equation --stage evaluate --run results/benchmark/train_实际目录
```

CPU需显式--device cpu。训练恢复可指定--resume先前完整Epoch的last.pt，仍写新目录，严格匹配数据/统计/配置/代码签名，不允许半Epoch伪续跑。Checkpoint继承第三阶段权重安全加载和随机状态机制。

## 验收边界

解析PDE、模态及能量核对属于独立数值证据；网络测试指标属于指定随机轨迹及初值空间的实测证据。二者均不能替代人工科研验收，也不能直接证明分层、气象驱动、非齐次边界的实际路面FNO求解能力。若出现递推漂移、边界违反或能量上升，应原样报告，而不改变标签、边界或测试标准掩盖问题。
