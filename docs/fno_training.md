# FNO损失、评价指标与训练机制

## 范围、接口与依据

损失和训练方案来自本阶段用户要求。保留第一阶段的归一化、通道、顺序划分和第二阶段FNO配置：输入 `(B,8,N)`，模型输出 `(B,1,N)` 为下一时刻**标准化绝对温度**，残差已经在 `OfficialFNO1d.forward` 内完成。`src/train.py` 直接比较模型输出与Dataset的target，不再次添加当前温度。

早期第三阶段通过手算/自动测试、固定小样本过拟合及最多两个完整Epoch的smoke检查验证训练机制；其历史结果见对应验收报告。现有正式训练及独立单步评价已经完成，当前操作与恢复命令见[fno_baseline.md](fno_baseline.md)。新完整训练仍由用户独立启动；科研人工验收仍待完成，不以Loss下降宣称科学验证完成。

## 数学定义与代码对应

令 \(\hat T_{b,1,i}\) 为标准化真值，\(\hat P_{b,1,i}\) 为模型标准化绝对温度输出，\(e_{b,i}=\hat P_{b,1,i}-\hat T_{b,1,i}\)。B为当前Batch样本数，N为深度点数，mᵢ为源NPZ中asphalt_mask的布尔选择，A=Σmᵢ>0。所有损失无量纲：

\[
L_g=\frac{1}{BN}\sum_{b=1}^B\sum_{i=1}^N e_{b,i}^2,\qquad
L_a=\frac{1}{BA}\sum_{b=1}^B\sum_{i:m_i=1}e_{b,i}^2,\qquad
L=L_g+\lambda_aL_a.
\]

`src/losses.py::TemperatureLoss.forward`分别计算两个mean，再返回total、global、asphalt。掩码由NPZ加载并注册为buffer，随criterion.to(device)迁移，不硬编码节点数或节点区间；空/非布尔/错误形状掩码及预测真值广播、非有限数均报错。

λa默认1.0，可由YAML修改，属于暂定基准权重。由于两项分别除以自己的节点数，λa=1表示两个**区域均方误差项**等权相加，不表示每个节点等权。沥青节点的单误差权重为1/(BN)+λa/(BA)，非沥青节点为1/(BN)，二者比值为1+λaN/A。本数据N=512、A=25时比值为21.48；全场项仍含沥青节点。本阶段不加PDE残差、梯度/热流损失或边界硬约束。

对单节点预测的解析梯度为：

\[
\frac{\partial L}{\partial\hat P_{b,1,i}}
=\frac{2e_{b,i}}{BN}+\lambda_a m_i\frac{2e_{b,i}}{BA}.
\]

独立手算例：[10,11,12,13,14]对[12,13,12,13,14]，前两个节点选中、λa=1，得到Lg=1.6、La=4、L=5.6，梯度[2.8,2.8,0,0,0]。此例只验证代数实现，输入数字按无量纲测试数值解释，不用它推断物理归一化参数。

## 实际物理单位误差及Epoch累计

训练温度使用 \(\hat T=(T-\mu_T)/\sigma_T\)。物理预测误差：

\[
\epsilon_{b,i}=(\mu_T+\sigma_T\hat P_{b,i})-(\mu_T+\sigma_T\hat T_{b,i})
=\sigma_T e_{b,i}.
\]

温度均值抵消，不需要对每个输出再次加均值；温差单位K，与℃温差数值一致。标准化Loss绝不能直接标记为℃或K。

对整个Epoch的某个区域，累计SSE=Σϵ²、SAE=Σ|ϵ|、真实元素数M：RMSE=√(SSE/M)，MAE=SAE/M。`EpochMetrics`使用float64在设备上累加，最终转为CPU数值，**不平均Batch RMSE、不对Batch均值等权平均**。最后不足16个样本的Batch按其真实元素数计入；全场和沥青MSE也按全部元素重算。

输出全场RMSE/MAE、沥青RMSE/MAE、路表RMSE/MAE、底部MAE及最大绝对误差。字段后缀 `_k` 明确表示K温差。路表/底部索引通过源depth的argmin/argmax确定，掩码来自源数组。

独立物理例：以上误差乘假定测试标准差2 K后为[4,4,0,0,0] K，全场RMSE=√(32/5) K、MAE=8/5 K；沥青RMSE/MAE均4 K，路表均4 K，底部MAE=0，最大4 K。另用2+1个样本的残缺Batch检查元素加权。

训练Epoch指标由每次更新前的在线预测累计，不是对最终固定模型重新遍历训练集的结果；验证指标由Epoch末固定模型计算。这一区别需在解释训练/验证曲线时保留。

## Epoch、Batch、Iteration

- 一个训练Epoch遍历所选训练样本一次；正常训练6132样本、Batch size16，共384次Iteration，末Batch为4样本。
- 一个Iteration取一个Batch，执行前向、损失、反向、梯度检查/裁剪和一次AdamW更新。
- 验证1314样本共83个Batch，末Batch为2样本；验证不反向、不更新参数。测试1315组始终不迭代、不参与调度/停止/模型选择。
- overfit模式固定训练集前4～16个样本、单一完整Batch，每个Epoch恰好一次更新，因而其Epoch也代表固定子集Iteration。其“val”日志是同一训练子集的eval探针，明确标为training_subset_probe_not_generalization，不是独立验证集成绩。

## AdamW、梯度裁剪与调度

优化器采用[PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)，初始学习率0.001、解耦weight_decay=0.0001；其余官方默认参数betas=(0.9,0.999)、eps=1e-8、amsgrad=False。AdamW以梯度的一、二阶滑动矩估计自适应更新，并将权重衰减与梯度矩估计分开。它不是物理方程求解器，也不额外引入物理约束。

梯度必须存在且有限，再调用 `clip_grad_norm_(...,max_norm=1,error_if_nonfinite=True)`。L2全局范数超阈值时等比缩放全部梯度，近似系数min(1,C/||g||₂)，实际PyTorch分母带1e-6防零项；记录裁剪前最大范数。优化后检查参数有限，不静默跳过异常Batch。使用float32实数和complex64谱权重，不启用AMP。

学习率使用[ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html)，在验证后传入验证综合损失，factor=0.5、patience=5、min_lr=1e-6。本程序显式threshold=0、threshold_mode=abs，使“改进”与最佳模型/提前停止统一为严格下降。调度器语义为超过patience个未改进Epoch时降学习率，不把它误写成恰好第5次即下降。

最佳模型与Early Stopping仅依据验证综合损失，严格小于历史最佳才算改进；相等计为未改进。连续20个未改进Epoch停止。训练集损失、测试集指标、路表误差均不作为默认选择依据。

## 训练与验证流程

1. safe_load YAML并检查固定模型/数据约定，加载已有训练归一化参数；调用现有prepare_data_loaders，核对源数据、单位和时间映射，不重新拟合参数。
2. 设置随机种子、确定性选项、设备，初始化原OfficialFNO1d；CUDA不可用则明确报错，需要用户显式选CPU，不静默回退或改变Batch size。
3. 训练阶段model.train，按Batch前向、计算L、反向、梯度有限性/裁剪、AdamW.step，并累计指标。
4. 验证阶段model.eval和torch.no_grad，不进行梯度或参数更新，累计全Epoch验证指标。
5. 更新最佳值、调度器、Early Stopping；保存完整边界Checkpoint、CSV/JSON/TensorBoard，最后绘图与总结。无测试集评价。

基准配置见 `experiments/fno_baseline.yaml`，100 Epoch仅为未来暂定配置；本次只运行smoke和overfit。程序不会自行搜索参数。

## 实验输出及恢复

每次新建 `results/experiments/smoke_tests/<mode>_<timestamp>_<uuid>/`；未来显式train模式写formal子目录。既有实验不复用、不清空。输出包括run_config.json、normalization.json、history.csv/json、best.pt、last.pt、summary.json、loss.png、rmse.png、learning_rate.png、tensorboard目录，overfit另有initial_metrics.json。

run_config记录实际配置、模型配置、模式、训练子集索引、数据/代码/归一化签名、来源哈希、Git提交和未提交状态、依赖版本。summary记录GPU型号、PyTorch峰值allocated/reserved显存、Epoch训练耗时和会话墙钟耗时；峰值显存不包含所有CUDA驱动/其他进程占用，不应与nvidia-smi总占用混同。

Checkpoint保存模型张量、AdamW状态、调度器、已完成Epoch、最佳验证值/轮次、连续未改进数、完整历史、累计耗时、Python/NumPy/Torch CPU/CUDA及训练采样器随机状态。last.pt额外嵌入最佳完整快照，确保从较差的末轮恢复到新目录时best.pt仍对应历史最佳。原子替换只更新本次目录中的指定文件。

官方2.0.0的state_dict会附带含函数对象且不能直接回载的_metadata字典。本程序只保存模型Tensor，并将其配置单独记录在严格签名中，读取用 `torch.load(...,weights_only=True)`，随后strict=True回载张量，不忽略模型参数。无需使用不安全pickle函数加载。

恢复前比较模型/训练条件、归一化完整参数、NPZ哈希、通道与划分、固定子集索引、代码哈希、依赖版本及设备信息；不匹配即拒绝。仅允许改变最终Epoch上限和输出根目录；学习率等训练设置不得静默更改。恢复采用**新独立目录**，保留父实验及历史，TensorBoard重放历史Epoch。

仅支持完整Epoch边界恢复。Ctrl+C发生在半个Epoch时，last.pt保持最近已完成边界；从该边界恢复并重放未完成Epoch，不声称逐Batch实时续跑。首次Epoch未完成也有Epoch0快照。GPU掉电/进程强退至少保留已完成的last.pt；CSV/TensorBoard可由Checkpoint历史重建。SIGINT安全性和连续/分段恢复由合成测试验证。

## 命令

```powershell
uv sync --locked
uv run --locked pytest

# 固定8组训练样本，最多200次更新；非独立验证成绩
uv run --locked python -m src.train --config experiments/fno_baseline.yaml --mode overfit --overfit-samples 8 --epochs 200

# 只运行1 Epoch完整训练/验证流程
uv run --locked python -m src.train --config experiments/fno_baseline.yaml --mode smoke --epochs 1

# 从上一条生成的last.pt恢复到第2 Epoch（路径替换为实际实验目录）
uv run --locked python -m src.train --config experiments/fno_baseline.yaml --mode smoke --epochs 2 --resume results/experiments/smoke_tests/实际目录/last.pt

# 查看指定实验的事件日志
uv run --locked tensorboard --logdir results/experiments/smoke_tests
```

默认CLI模式就是smoke、2 Epoch。CPU需显式 `--device cpu`。模型/数据维度约定固定，λa、优化参数等可在配置文件显式修改并记录。不要将overfit探针、2 Epoch检查或单年连续时间划分的结果推广为泛化能力。

## 验证状态与局限

自动测试包括手算损失/解析梯度、零误差/零λ、布尔/空/错形掩码、CPU/CUDA数值一致、物理指标手算、最后不完整Batch、验证不更新、最佳模型/调度、完整恢复及中断重放。真实短程结果、曲线、显存和耗时见本阶段验收报告。

尚未确认的是正式收敛性、泛化精度、跨年/跨城和跨网格表现、边界/材料界面精度、物理守恒和长期递推稳定性；未加入PINO或多步训练。第一阶段非整数小时插值、日历时区等未确认项不由训练程序假定。Loss下降仅说明指定优化问题在这些样本上可优化，核心科研模块仍需人工验收。
