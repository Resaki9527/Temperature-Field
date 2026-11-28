# 第二阶段：官方一维路面温度场FNO

## 开发范围与证据来源

本阶段依据用户给定的网络映射和初始配置，新增 `src/fno_official.py`，仅封装NeuralOperator官方FNO，不自行实现傅里叶卷积。已有数据处理、归一化、Dataset、DataLoader、划分和NPZ均不变，不开展正式训练或超参数优化。

实测安装版本：neuraloperator **2.0.0**（导入名为neuralop），PyTorch **2.11.0+cu128**、Python **3.11.18**。以下实现说明以当前虚拟环境中的源码为准，完整源码路径及SHA-256见 [验收机器报告](../results/metrics/weihai_fno_model_validation.json)。依赖升级后需重新审查API和默认结构，不能直接沿用本次结论。

理论来源：[Li等，Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895)。官方代码参考 [NeuralOperator 2.0.0版本](https://github.com/neuraloperator/neuraloperator/tree/2.0.0)；[FNO API文档](https://neuraloperator.github.io/dev/modules/generated/neuralop.models.FNO.html)用于导航，dev页面可能更新，不能代替本次安装源码。

## 输入、输出与物理含义

输入X为float32、无量纲标准化张量 `(B,8,N)`。B为批次，N为深度点数，沿用Dataset通道顺序：

| 通道 | 含义 | 标准化前单位 |
|---:|---|---|
| 0 | 当前温度场T(t,z) | degC |
| 1 | 当前气温a(t) | degC |
| 2 | 当前风速u(t) | m/s |
| 3 | 当前太阳辐射q(t) | W/m² |
| 4 | 下一时刻气温a(t+1) | degC |
| 5 | 下一时刻风速u(t+1) | m/s |
| 6 | 下一时刻太阳辐射q(t+1) | W/m² |
| 7 | 深度z/3.74 m | 无量纲 |

气象已沿深度广播；深度从路表向下为正。时间步长1 h，当前数据范围0～8761 h。六个气象通道使用各变量训练统计量，当前/目标温度共享同一温度均值μT和标准差σT。模型forward不再归一化，不转换单位，不改变时间映射。

默认外部残差模式（来源：本阶段用户定义）：

\[
\delta_\theta(X)=\mathrm{FNO}_\theta(X)\in\mathbb R^{B\times1\times N},\qquad
\widehat T_{t+1}=X_{:,0:1,:}+\delta_\theta(X).
\]

这里delta是无量纲的标准化温度增量，最终输出是下一时刻标准化绝对温度，与Dataset的target直接比较。恢复物理温度：

\[
T_{t+1}=\mu_T+\sigma_T\widehat T_{t+1}
          =T_t+\sigma_T\delta_\theta(X).
\]

物理温差为σT·delta（K温差，数值等价于摄氏温差），不能对delta单独调用绝对温度反归一化并加上μT。残差由本阶段指定，并非热传导方程的离散推导，也不自动保证能量守恒或边界条件。

关闭外部残差时，官方FNO输出语义改为直接预测标准化绝对温度，模型原样返回该输出，不再加第0通道：

```python
from src.fno_official import FNOConfig, OfficialFNO1d

model = OfficialFNO1d()                       # 默认外部温度残差
direct_model = OfficialFNO1d(FNOConfig(residual=False))
```

## 初始配置与官方默认结构

| 配置 | 本次取值 | 说明 |
|---|---|---|
| n_modes | (32,) | 一维；实数FFT分支转换为17个非负频率系数 |
| in_channels / out_channels | 8 / 1 | 与Dataset一致 |
| hidden_channels / n_layers | 64 / 4 | 四个独立参数的FNO块 |
| non_linearity | torch.nn.functional.gelu | ChannelMLP及块间激活 |
| positional_embedding | None | 用户要求；不追加第9个坐标通道 |
| lifting_channel_ratio | 2 | lifting的中间通道数128 |
| projection_channel_ratio | 2 | projection的中间通道数128 |
| use_channel_mlp | True | 保留官方内部逐点通道MLP |
| channel_mlp_expansion | 0.5 | 本配置隐藏通道32，实际为64→32→64 |
| channel_mlp_dropout | 0.0 | 无Dropout |
| fno_skip | linear | 64→64逐点线性内部跳连，无bias |
| channel_mlp_skip | soft-gating | 逐通道可学习乘数，初始化为1，无bias、无sigmoid |
| domain_padding | None | 不做域填充，也不裁剪深度 |
| norm / stabilizer | None / None | 无内部归一化或tanh稳定器 |
| preactivation | False | 使用forward_with_postactivation |
| resolution_scaling_factor | None | 不在模型内部改变N |
| complex_data | False | 空间输入实数，使用rfftn/irfftn |
| fno_block_precision | full | 实数float32、谱权重complex64，无AMP |
| factorization / separable | None / False | 稠密、全通道耦合频域权重 |
| implementation | factorized | 官方参数名；factorization=None时实际仍为DenseTensor |
| max_n_modes | None | 官方按当前n_modes确定，不设置渐进模态上限 |
| external residual | True | 封装新增，与内部跳连区别见下文 |

以上内部默认值经源码核对后显式传入，防止未来默认值变化静默改变网络。没有添加材料通道、物理边界处理或新的坐标；材料信息仍保留在输入NPZ中，本网络只使用已有8通道。

## 理论FNO公式与当前官方实现的区别

经典理论示意可写为：

\[
v_0=P(X),\quad
v_{\ell+1}=\sigma\left(W_\ell v_\ell+
\mathcal F^{-1}[R_\ell\,\mathcal F(v_\ell)]+b_\ell\right),\quad
\delta=Q(v_L).
\]

其中v为潜在通道场，P为lifting，Q为projection，W为逐点通道变换，R为保留频率的复数可学习通道权重，σ为非线性。全部网络量无量纲；这是解释频域全局作用的简化式，**不是本次官方库的完整逐步计算图**。本次官方块还包含独立的ChannelMLP和两类内部跳连，最后一块的块级非线性处理也不同。

### Lifting层

`FNO.lifting`是 `ChannelMLP`，每个深度位置使用相同参数：

`Conv1d(8,128,kernel_size=1) → GELU → Conv1d(128,64,kernel_size=1)`。

这不是一个单独的线性8→64投影。kernel_size=1不混合相邻深度，仅混合该位置的通道；结果v0为 `(B,64,N)`。输入已有深度通道，`positional_embedding=None`确保lifting仍接收8通道。

### Fourier变换、可学习权重、模态截断与逆变换

`SpectralConv.forward`对潜在场的**最后一个空间轴（深度节点轴）**调用 `torch.fft.rfftn(...,dim=[-1],norm='forward')`，不沿Batch、物理通道或时间轴做FFT。N=512时变换形状为 `(B,64,257)`，dtype complex64。一维实数分支不执行fftshift。

令j=0,…,N−1、k为离散频率编号。当前fft_norm='forward'对应：

\[
\widehat v_{b,c,k}=\frac1N\sum_{j=0}^{N-1}v_{b,c,j}
            \exp(-2\pi\mathrm i jk/N).
\]

官方 `SpectralConv.n_modes` setter将最后一维配置32转为 `32//2+1=17`。在本次N=256/512/1024下，均选取k=0,…,16，不是32个正频率系数。实数FFT的负频率由共轭关系隐含表示。每块权重R形状为 `(64,64,17)`，每个保留频率上进行通道耦合：

\[
\widehat w_{b,o,k}=\sum_{c=0}^{63}R_{c,o,k}\widehat v_{b,c,k}
\quad (k=0,\ldots,16).
\]

未保留频率在**该谱分支**输出频谱中置0。全通道复权重存储在tensorly-torch的 `DenseTensor` 中；并非实数卷积，也没有使用低秩分解。官方 `_contract_dense` 完成复数收缩，没有本项目手写FFT卷积。

之后 `irfftn(...,s=[N],dim=[-1],norm='forward')`恢复 `(B,64,N)` 实数场，并添加可学习谱分支bias `(64,1)`。逆变换显式指定N；单边复谱的逆变换包含实数共轭重建。对偶数N可将逆变换理解为DC项、成对余弦/正弦项以及Nyquist项的实数重建，不能直接将单边谱当完整复谱求和。

局部跳连和ChannelMLP仍可传递或产生高频，因此不能声称整个FNO的最终输出严格带限。小于配置的空间频率容量时，官方按可用频率截取权重；本次只验收256/512/1024点。

DFT作用于离散节点序列，不能把频率编号k直接当成带m⁻¹单位的物理波数。本数据包含两个端点，Δz=3.74/(N−1) m，DFT周期延拓的形式周期为NΔz；这不等同于在COMSOL中施加周期边界条件。本次无padding且没有硬编码边界约束，端部及材料界面精度需未来独立评估。

### 官方FNO块的实际顺序

对第ℓ块输入v（64通道），记K为上述谱分支（含谱bias），S为无bias逐点64→64线性跳连，G为逐通道soft-gating（对本块原输入v计算），M为64→32→64的逐点ChannelMLP。

对于前3块（ℓ=0,1,2），`forward_with_postactivation`实际为：

\[
s=S_\ell(v),\quad g=G_\ell(v),\quad
h=\mathrm{GELU}(K_\ell(v)+s),\quad
v_{\ell+1}=\mathrm{GELU}(M_\ell(h)+g).
\]

第4块（ℓ=3）没有这两处块级GELU：

\[
h=K_3(v)+S_3(v),\qquad v_4=M_3(h)+G_3(v).
\]

但每个M内部始终含 `Conv1d(64,32,1) → GELU → Conv1d(32,64,1)`，包括最后一块。G分支从块输入v出发，而不是从M的输入h出发；它是可学习的逐通道乘法，不等同于恒等连接或sigmoid门。这里无内部norm、tanh或Dropout。内部线性跳连即本配置中的局部通道变换；ChannelMLP额外提供非线性逐点混合。

### Projection层与外部残差

`FNO.projection`也是两层ChannelMLP：

`Conv1d(64,128,1) → GELU → Conv1d(128,1,1)`。

输出 `(B,1,N)`，末层不加激活，不限制温度增量符号。封装在其后执行外部温度残差：`x[:,0:1,:]+delta`。内部跳连连接64通道潜在特征，含可学习参数；外部连接绕过**整个FNO**，只连接输入第0通道温度，不含可学习参数、不添加其他气象通道。零FNO输出时封装严格返回当前标准化温度；随机初始化的真实FNO不保证delta为0。

## 实际阶段张量形状

下表按B=2、N=512给出；module阶段已经forward hook记录。FFT是函数调用，其内部维度根据当前源码核对，另用解析余弦验证频率行为。

| 阶段 | 实际形状 | dtype |
|---|---|---|
| 输入 | (2,8,512) | float32 |
| lifting第1层/GELU | (2,128,512) | float32 |
| lifting输出 | (2,64,512) | float32 |
| 每块rFFT | (2,64,257) | complex64 |
| 选取17频率及通道收缩 | (2,64,17) | complex64 |
| 回填零频谱 | (2,64,257) | complex64 |
| iFFT/谱bias输出 | (2,64,512) | float32 |
| 每块线性跳连、soft-gating | (2,64,512) | float32 |
| 每块ChannelMLP中间层/GELU | (2,32,512) | float32 |
| 每块ChannelMLP及块输出 | (2,64,512) | float32 |
| projection中间层/GELU | (2,128,512) | float32 |
| projection输出delta/直接预测 | (2,1,512) | float32 |
| 外部温度残差后的prediction | (2,1,512) | float32 |

真实训练Batch为 `(16,8,512) → (16,1,512)`。N=256/1024时，FFT长度分别为129/513，其余空间维相应改变，谱权重仍为64×64×17。形状兼容不等于跨网格预测精度已经验证。

## 参数量口径

| 部分 | PyTorch元素数 |
|---|---:|
| 4个谱分支（含bias） | 278784 |
| 4个线性内部跳连 | 16384 |
| 4个ChannelMLP | 16768 |
| 4个soft-gating | 256 |
| lifting | 9408 |
| projection | 8449 |
| 总计 | **330049** |

其中复数元素278528个，实数元素51521个；每个complex64含两个float32标量，按实标量口径为 **608577**。外部残差不增加参数。这里是实际存储/计数口径，不声称每个复数方向都可辨识，例如实数逆FFT对DC虚部的作用需区别理解。

## 官方源码位置与函数

当前安装根目录 `.venv/Lib/site-packages/`，不要修改这些库文件：

| 文件 | 对应类/函数 | 本次核对内容 |
|---|---|---|
| neuralop/models/fno.py | FNO.__init__、FNO.forward | 配置、embedding、lifting、padding、块循环、projection |
| neuralop/layers/fno_block.py | FNOBlocks.__init__、forward、forward_with_postactivation | MLP、跳连、非线性顺序 |
| neuralop/layers/spectral_convolution.py | SpectralConv.__init__、n_modes.setter、forward、_contract_dense | 17频率、复数权重、rFFT/iFFT、收缩和谱bias |
| neuralop/layers/channel_mlp.py | ChannelMLP.__init__、forward | kernel=1的逐点通道MLP |
| neuralop/layers/skip_connections.py | skip_connection、SoftGating、Flattened1dConv | 无bias线性跳连和可学习门乘数 |

对应官方版本文件：[FNO](https://github.com/neuraloperator/neuraloperator/blob/2.0.0/neuralop/models/fno.py)、[FNOBlocks](https://github.com/neuraloperator/neuraloperator/blob/2.0.0/neuralop/layers/fno_block.py)、[SpectralConv](https://github.com/neuraloperator/neuraloperator/blob/2.0.0/neuralop/layers/spectral_convolution.py)。实际文件哈希以本次机器报告为准。

## 运行与独立验证

```powershell
uv run --locked pytest
uv run --locked python -m experiments.verify_fno_official --real-batch
# 默认只做合成检查；需要重写本次JSON报告时显式添加 --overwrite。
```

真实Batch入口加载已有归一化参数，不重新拟合、不写NPZ，不改变Dataset和划分；仅迭代训练DataLoader。只在合成数据上执行一次SGD参数更新测试，真实Batch只前反向、不执行optimizer.step、不保存权重。参数更新说明接口可用，不是正式训练，也不作为科研正确性的唯一依据。

独立验证依据：

- 零/已知常数模拟FNO：温度[-2,-0.5,0,1,4]分别加0、0.25、−0.5，二进制精确常数使用严格相等；检查直接预测以及零增量时的输入温度梯度恒等。
- 官方单通道SpectralConv设单位复权重且无bias，输入解析余弦cos(2πkj/N)：k=0、5、16应保留，k=20应截断为0。参考来自解析Fourier模态，不复写FFT实现；float32离散采样及FFT舍入绝对容差1e-6。
- 固定seed下CPU和同一GPU分别比较初始化全部state_dict（包括官方配置字典），前向计算要求严格相等；不要求不同设备/不同库版本之间逐位一致。
- CPU及可用CUDA上检查256/512/1024形状、前反向、全部参数梯度有限性；无CUDA时GPU用例明确跳过，不伪报通过。
- 已有训练Batch的CPU/GPU前反向，检查输入文件、原归一化参数、全部来源文件哈希保持不变。

可复现检查配置：seed=42，deterministic algorithms=True、cudnn benchmark=False、cudnn deterministic=True、TF32=False、CUBLAS_WORKSPACE_CONFIG=:4096:8。初始化单元测试另用seed=123检查同种子一致性；常规模型封装不会自行设置全局随机种子或设备。验证入口在独立进程设置这些选项。

## 验证边界及人工验收

已验证的是残差算术、官方频率截断数值行为、张量接口、梯度/参数可更新性、同设备可复现性和真实训练Batch兼容性。初始网络配置及无padding为本阶段约定，未经过超参数比较或精度评价。

没有训练模型，没有验证跨网格精度、边界/界面预测误差、能量守恒、长期滚动稳定性、跨城/跨年泛化或任何科研预测结论。前后两时刻气象条件视为已知输入的适用前提沿用第一阶段。非整数小时气象插值和日历时区等未确认项不由本模块补设。

本阶段自动检查和独立数值验证通过后，**科研人工验收仍为pending**。结果和运行命令见 [验收报告](../results/metrics/weihai_fno_model_validation.md)。
