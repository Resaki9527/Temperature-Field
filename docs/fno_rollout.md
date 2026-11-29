# 自主连续递推：数学接口与执行约定

来源为第六阶段用户任务。沿用第五阶段官方8通道残差FNO、1 h步长及固定训练统计量，不训练、不改权重、不重新拟合归一化。

## 实现前的数学约定

令气象W_i=[气温(degC),风速(m/s),辐射(W/m²)]，温度T_i(z)单位degC，深度z单位m。固定Z-score记为星号，则

`T*_(i+1) = model([T*_i, W*_i, W*_(i+1), z/3.74])`，初始`T*_s = normalize(T_COMSOL(s))`。

输入(B,8,N)，输出(B,1,N)，本实例N=512。model已含温度残差，不额外相加。递推始终持有float32标准化状态，仅评价/输出时反变换。核心函数只接收模型、初始状态、气象、坐标及固定参数，不接收未来参考温度。使用eval及inference_mode；不反向、不更新参数。

A组原始FNO不修正输出。B组每一步**模型输出之后**只将最底节点设置为`(13-mu_T)/sigma_T`，修正后状态参与下一步；初始场两组完全相同，不预先修改。保存修正前底温和修正量；不增加其他边界、裁剪、平滑或PDE约束。

## 预先固定实验

E6-1～4的H=24/72/168/720，各5个起点，`floor(linspace(7446,8761-H,5))`，包含最早/最晚合法起点；重叠窗口不是独立抽样。E6-5起点7446，H=1315；E6-6起点0，H=8761。E6-7为同轨迹raw/bottom_bc的预定配对诊断，默认同时覆盖所有上述窗口，不替代原始FNO。

初始不计入误差。终点指标只计算请求的最后时刻，全轨迹指标按所有预测元素的总误差计算；不会平均逐时刻RMSE。P95/P99为绝对温差的线性分位数。窗口汇总同时给出逐轨迹指标的描述均值/标准差/最差值和按元素合并的RMSE，二者不混淆。

全年包含训练和验证区间，仅为相同导出初值下的全年计算演示，不称为独立泛化。已核实导出0 h场范围12.9447602085～13℃、底部13℃，并非严格均匀；求解器初值设置及其与导出场差异原因未确认，优先使用真实导出场。

## 指标与诊断边界

区域完全使用源asphalt_mask及layer_id；报告全场、沥青、SMA、AC、路表、底部RMSE/MAE/Bias/最大绝对误差/P95/P99。逐深度和逐时刻输出，计算累计误差与完整24 h滚动误差。底温另与规定13℃比较。

24 h诊断块从各轨迹的首个预测时刻开始，只统计完整块，不冒充自然日（未确认时区）。报告峰谷、振幅及最早峰值所在小时；分辨率为1 h。约2/10 cm使用最近真实节点，“沥青底部”使用源asphalt_mask内最深节点（当前约0.175656 m），不误用界面下方0.182975 m的基层节点。梯度为实际网格上有限差分K/m，不等同于材料热流验证；空间极值数量、参考温度范围以外的预测和大幅变化仅作诊断，不擅设工程合格阈值。实际路面受气候驱动，禁止套用无源解析算例的能量单调衰减标准。

持续性轨迹始终等于该轨迹初始场。Teacher Forcing仅重用第五阶段已保存的7447～8761 h预测，全年图中仅在该覆盖段显示，不伪造其余时刻；标签明确区分所有方法。

## 计时及失败处理

预热不计入轨迹。CUDA逐步前向使用Event计时，并在整体计时边界同步；另记录含输入构造、有限性检查、状态保存的递推循环时间，以及含读取、设备传输、反归一化/评价和写盘/绘图的整次执行墙钟时间。单轨迹时序不可并行，本CLI使用batch1；未测量的多轨迹并行吞吐率明确标为未测量。

若模型产生NaN/Inf，保存最后有限前缀和失败步，不裁剪或重置；只汇报实际完成前缀，请求终点未到达则终点指标为空并说明。不能将部分轨迹称为完整运行。

## 代码与命令

实现分为`src/rollout.py`（防泄露核心、完整性、独立运行）、`src/rollout_metrics.py`（事后指标）、`src/rollout_plots.py`（图表）。配置为`experiments/fno_rollout.yaml`。输出新建于results/experiments/rollout，不覆盖第五阶段。

CLI已经核实。开发期只运行合成测试及4步真实数据流程检查，不运行1315/8761步正式实验。完整评价由用户独立终端启动，结束后再通知分析，不轮询长时间进度。自动检查不等于人工科研验收。

以下命令均在项目根目录PowerShell执行，默认`--stage all`同时完成预测、指标和图表。

独立测试区间E6-1～5（原始FNO，21条预定窗口）：

```powershell
uv run --locked python -m src.rollout --config experiments/fno_rollout.yaml --suite test --bc raw
```

全年原始FNO（E6-6，0 h真实导出初值，8761次连续推进）：

```powershell
uv run --locked python -m src.rollout --config experiments/fno_rollout.yaml --suite year --bc raw
```

统一完成E6-1～7，包括全部测试窗口、全年及底部硬约束配对（推荐独立终端运行这一条，不必重复上面两条）：

```powershell
uv run --locked python -m src.rollout --config experiments/fno_rollout.yaml --suite all --bc compare
```

如果需要先保存预测、之后另行分析：

```powershell
uv run --locked python -m src.rollout --config experiments/fno_rollout.yaml --suite all --bc compare --stage run
$run = Get-ChildItem -LiteralPath .\results\experiments\rollout -Directory -Filter 'rollout_*' | Sort-Object Name | Select-Object -Last 1
if ($null -eq $run) { throw '没有递推输出目录' }
uv run --locked python -m src.rollout --stage analyze --run $run.FullName
```

analyze不调用网络，只读取已存预测后评价未来参考。若已分析则拒绝覆盖，不静默重写同名指标或图表。多个任务同时运行时，应手动指定本次确切目录，避免选错最新目录。

## 单工况完整计算效率

主实验逐轨迹记录前向和递推循环实测耗时，整次调用记录`complete_invocation_wall_seconds`。多窗口调用共享输入读取/模型装载等成本，不能把它当成每条轨迹分别独立装载的成本。

若需对24/168/720/1315/8761 h分别测量从新进程读入到图表写出的单工况时间，使用显式timing套件（每个命令新建独立目录）：

```powershell
foreach ($h in 24,168,720,1315,8761) {
    uv run --locked python -m src.rollout --config experiments/fno_rollout.yaml --suite timing --horizon $h --bc raw
    if ($LASTEXITCODE -ne 0) { throw "计时实验失败，H=$h" }
}
```

这是额外的正式计算，不由Codex启动。前四种从7446 h开始，全年从0 h开始；`fresh_single_condition_end_to_end=true`表示实际独立调用，无单步乘法估算。整次墙钟计时从进入CLI main（依赖已导入）开始，包括模型/数据校验、预热、状态传输、反归一化、指标、压缩输出及图表，不含uv/解释器启动及模块导入；纯前向和递推计时不含预热。未测量的多轨迹并行吞吐率明确标为not measured。

## 输出与数据追溯

每次新建`results/experiments/rollout/rollout_时间_后缀/`，含rollout_config.yaml、normalization.json、prediction_index.json、progress.jsonl、execution.json、标准化预测分片、源码快照及以下事后文件：

- rollout_evaluation.json：来源审计、所有轨迹/区域、前缀、配对底部诊断及失败案例。
- trajectory_metrics.csv：终点与全轨迹分别列出，区域含SMA/AC及源土基标记。
- horizon_metrics.csv：起点间的描述均值、总体标准差、最差值及元素合并RMSE；窗口不是独立样本。
- depth_metrics.csv、time_metrics.csv：逐深度和逐步误差、累计/24 h滚动误差、底温与土基偏差。
- diurnal_metrics.csv：固定24 h块的振幅、峰时、相对路表峰时滞后；该诊断不等于唯一热传导相位。
- rollout_predictions.npz：标准NPZ流式写出，以case_id为键前缀；各轨迹时间、深度、原始初温、参考、原始/硬约束预测及误差、气象编号/数值、源层号/沥青掩码、修正前底温与修正量。单步预测只保存原有测试时段覆盖，不给全年其余时刻补值。各方法可能因失败而前缀长度不同，见trajectory_metadata_json。
- timing_report.json、figures/、REVIEW_REPORT.md：实测耗时、图件与待人工审核草稿。

初始标准化状态为float32，输出展示的第0行直接保存实际物理初值，并未反馈任何修正或计入预测误差。B组的标准化底温也是float32，解码值可能有舍入量级的13℃偏差；不通过额外输出裁剪掩盖它。所有有效预测数组只保存有限前缀，失败步的NaN/Inf数量另存JSON。

参考气象为已有已知forcing，尚不包含气象预报误差研究。所有数据来源和第五阶段训练/评价文件在运行前后校验SHA-256；旧训练summary的test_set_evaluated=false是训练结束时状态，后续单步评价另存，不回写历史。
