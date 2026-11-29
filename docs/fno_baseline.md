# 固定结构温度场FNO训练与评价流程

本说明按任务组织训练前验收、训练、恢复和独立评价流程。当前配置与数值示例来自威海固定结构数据；名称通用不意味着已有Dataset支持任意城市、时间长度或材料结构。更换数据实例必须重新核对来源、单位、时间映射、划分和训练统计量，不得只改文件名。

现有实例已完成100轮训练及冻结最佳模型的单步评价，结果见results/metrics/weihai_fno_formal_evaluation.md。新实验仍由用户独立启动，Codex不启动或轮询长期训练；人工科研验收状态单独记录。

## 当前数据实例、数学映射与证据边界

沿用`data/processed/weihai/dataset_512.npz`，T为(8762,512)，时间0～8761 h、步长1 h，深度0～3.74 m。`src/preflight.py`核对所有来源SHA-256、温度字段与源NPZ、气象CSV编号查表、连续时间、有限性、单位、材料层及第一阶段审核统计量。没有重新预处理数据或拟合归一化参数。

气象编号严格为[1,1,2,…,8761]，第8762条气象记录不使用。0 h复现第一条记录外推；气温仍保存degC。区间内部插值方式在元数据中明确为未确认，本次只取已确认的整数小时节点，不擅自推断COMSOL内部设置。连续小时温度标签不替代对求解器设置的核查；“COMSOL瞬态热传导结果”来源于用户研究背景，本次没有读取原求解器配置。

数据已有结构为SMA 4 cm、AC合计14 cm、基层36 cm、底基层20 cm、土基300 cm。用户的4+6+8 cm结构与已有沥青总厚度一致，但NPZ未单独编码6 cm和8 cm子层，也未记录其各自材料参数；本次不拆分AC、不新增0.10 m界面。SMA/AC评价完全使用原layer_id，损失使用原asphalt_mask。

输入`X_t=[T_hat(t),a_hat(t),u_hat(t),q_hat(t),a_hat(t+1),u_hat(t+1),q_hat(t+1),z/3.74]`，形状(B,8,512)；气象标量沿空间广播。输出标签为下一时刻标准化绝对温度(B,1,512)。

`OfficialFNO1d`内部返回`T_hat_pred(t+1)=X[:,0:1,:]+FNO(X)`，训练和评价直接使用model(X)，不再次相加。重新初始化8通道模型，不读取解析基准3通道权重。标准化/反变换沿用训练节点0～6132 h拟合的`results/metrics/weihai_fno_normalization.json`，不得使用验证/测试专属节点重新拟合。

按目标时刻划分：训练1～6132 h（6132组）、验证6133～7446 h（1314组）、测试7447～8761 h（1315组）。分界样本允许使用前一时刻真实温度；训练内部shuffle，验证/测试顺序固定。`check_reviewed_data`在训练和评价时核对已存第一阶段报告；任何差异停止，禁止静默更新统计量。

## 配置、损失与日志

配置为`experiments/fno_baseline.yaml`：32 n_modes、hidden64、4层、8→1通道、GELU、自动位置嵌入关闭、domain_padding=None、外部残差开启、float32/CUDA。官方实数FFT每层实际保留17个非负频率系数；配置值32不等于32个非负系数。参数元素330049个，按复数的两个实自由度计为608577个实标量；两种口径分开记录。

默认batch16、100轮上限、AdamW lr0.001、weight_decay0.0001、seed42；ReduceLROnPlateau factor0.5/patience5/min_lr1e-6；Early Stopping patience20；梯度裁剪范数1。未开展参数搜索，100轮不是保证执行轮数。

标准化损失`L_global=Σe²/(BN)`、`L_asphalt=Σe_asphalt²/(B*N_asphalt)`，`L_total=L_global+1.0*L_asphalt`。模型选择、调度和提前停止只使用验证L_total。误差恢复`e_K=σ_T*(T_hat_pred−T_hat_ref)`，均值抵消；K温差与℃温差数值相同。整Epoch通过误差总和及真实元素数计算，不平均Batch RMSE。

history.csv/JSON/TensorBoard保存训练/验证三项Loss、全场/沥青/路表RMSE及MAE、底部MAE、最大误差、梯度范数、各阶段耗时、Epoch耗时和每轮GPU峰值分配/缓存显存。`bottom_mae_k`保留旧字段，等同于`bottom_reference_mae_k`（相对COMSOL）；`bottom_prescribed_mae_k`单独相对用户指定13℃。当前源数据底部全时刻均为13℃，两类指标理论相同，但字段不混淆，未硬修正预测。

输出根为`results/experiments/`，正式运行自动新建`formal/train_时间_随机后缀/`，短程验证在`smoke_tests/`。不复用或覆盖目录。保存best/last、完整配置和归一化、代码/数据哈希、Git版本、未提交状态及可恢复源码快照、依赖/GPU信息、Loss线性/对数、全场与沥青RMSE、学习率图。

每轮train/val耗时包含相应数据取样/传输/前向及指标累积；train额外包含反向更新。Epoch耗时包含调度等阶段，检查点写盘在Epoch计时字段之后，训练总耗时包含它。GPU字节数是PyTorch分配/预留统计，不是整卡全部占用。CUDA计时在阶段末同步，避免只计入异步提交耗时。

## Checkpoint与代码版本

Checkpoint保存模型、AdamW、调度器、Epoch、最佳验证值、Early Stopping状态、Python/NumPy/Torch/CUDA与采样器随机状态、历史及最佳快照。Ctrl+C后保留最后完整Epoch边界，不将半轮状态保存为完整轮。恢复写新目录并继承历史，目标epochs为总上限，不是追加轮数。

严格签名包含模型、通道、划分、归一化、来源数据、训练配置、核心训练/评价代码及环境。代码/环境变化后拒绝静默加载；可在对应源码快照/代码版本和环境中恢复。本次接口增加日志与评价，使旧第三/四阶段源码签名不再等于新版本；保留旧Checkpoint，不伪造签名或宣称已经迁移。新增合成CPU和可用CUDA恢复测试继续检查数值结果精确一致。

## 独立测试评价口径

`src/evaluate.py`仅允许已完成或Early Stopped、未中断、源文件保护检查完成的正式运行。冻结验证L_total选出的best，核对历史最小值、Epoch、签名及哈希后进行1315对teacher forcing。每对均用真实T(t)，非自主递推，测试结果不反馈调参。

持续性基线为该对真实当前温度场。两者分别报告全场、源沥青掩码、SMA、AC、路表、底部相对COMSOL/13℃的误差；输出逐深度RMSE/MAE/系统偏差、逐时刻误差、最差样本时间/深度/真值/预测/前后气象条件。

在评价前固定典型时刻规则：COMSOL路表最高温、最低温、真实相邻时刻最大升幅/降幅，并列取最早；不根据模型表现选样。极端高低温组按测试路表真值95%/5%分位阈值选取，含并列样本，分别记录数量。这只用于最终报告，不拟合模型参数。散点图固定间隔抽样最多50000点；总体指标使用全部样本。

图表同时输出全深度及0～0.18 m沥青局部剖面、时空热图；真值与预测共用色标，误差热图单独以0为中心。温度时序展示路表及最接近预先指定0.02/0.10 m的真实网格点，标题记录实际深度，不额外插值。

## 推理效率

只用训练集前16个样本进行batch1/16计时，不用测试误差选择参数。默认预热10次、重复50次，前后CUDA同步；输出平均/中位/P95耗时及吞吐率。

- 纯模型：缓存设备输入，仅model(X)前向。
- 端到端：动态Dataset构造及标准化、CPU stack、设备传输、前向、结果回传及反标准化；不含磁盘NPZ读取、模型初始化、结果写盘。

不报告COMSOL加速倍数。有限计时结果受硬件、软件版本及系统负载影响，必须附带配置，不能把该单步teacher forcing吞吐率称为整年自主求解效率。

## PowerShell命令（项目根目录）

先做只读核查：

```powershell
uv run --locked python -m src.preflight --config experiments/fno_baseline.yaml
```

正式训练（由用户独立启动）：

```powershell
uv run --locked python -m src.train --config experiments/fno_baseline.yaml --mode train
```

另开终端监控TensorBoard：

```powershell
uv run --locked tensorboard --logdir results/experiments/formal --port 6006
```

中断后，选择按自动命名排序的最近正式运行恢复；也可手动设置`$run`为需要恢复的确切目录。若没有Checkpoint，命令明确报错，不启动新的“伪恢复”：

```powershell
$run = Get-ChildItem -LiteralPath .\results\experiments\formal -Directory -Filter 'train_*' | Sort-Object Name | Select-Object -Last 1
if ($null -eq $run -or -not (Test-Path -LiteralPath (Join-Path $run.FullName 'last.pt'))) { throw '没有可恢复的正式训练Checkpoint' }
uv run --locked python -m src.train --config experiments/fno_baseline.yaml --mode train --resume (Join-Path $run.FullName 'last.pt')
```

训练完成后的独立单步评价：

```powershell
$run = Get-ChildItem -LiteralPath .\results\experiments\formal -Directory -Filter 'train_*' | Sort-Object Name | Select-Object -Last 1
if ($null -eq $run) { throw '没有正式训练目录' }
uv run --locked python -m src.evaluate --run $run.FullName
```

上述选择规则不会判断哪个实验更好；评价程序会再次验证运行已完成、最佳模型确由验证集选择。若同时存在多个实验，建议显式指定本次目标目录。输出自动新建在该运行的evaluation下，不覆盖以前评价。

## 第四阶段遗留问题

集中报告见`results/metrics/heat_benchmark_validation.json`及同名md。第五阶段准备时曾经用户授权恢复原哈希一致的空.gitkeep，当时28个原路径均匹配；本次目录整理又明确移除了不再需要的占位文件，科研数据哈希仍保持不变。原`benchmark_result.json`仍保持缺失，历史JSON标志不修改，没有重训基准或改动权重。

后续`audit_protected`区分科研文件和历史空.gitkeep：所有科研文件/既有报告缺失或哈希变化仍报错；只有明确原哈希为空、名称为.gitkeep的Git占位差异单独报告。新的基准清单不纳入空占位文件，但非空同名文件依然受保护。该工程规则变更由本次用户明确要求，不是降低数据数值测试标准。

尚待人工确认：COMSOL区间内部气象插值；原求解器设置的直接证据；6/8 cm子层的材料定义与既有合并AC字段的对应。当前训练只拟合已有固定数据，不据此声称已核验这些物理设置。


## 目录整理后的使用约定

通用源码保留在src，配置与专用算例放在experiments；具体职责和缓存说明见[目录维护说明](project_structure.md)。src/preflight.py是实际数据验收而非pytest测试；src/evaluate.py是训练后冻结模型评价，均保留。一次性历史报告脚本移至experiments/archive，不作为通用流程。

旧results/fno目录已合并到results/experiments。历史JSON、Checkpoint和源码快照不改写，旧路径对应关系见results/metrics/archive/organization_20261129/manifest.json。前置验收旧报告已归档，smoke运行合并保留，目录整理没有删除模型权重。data/processed/.gitkeep在历史审计中曾被恢复；现因目录非空且保护机制已区分占位文件，经本次授权移除，不改变原审计的历史记录。
