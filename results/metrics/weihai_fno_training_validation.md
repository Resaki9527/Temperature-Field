# 第三阶段：FNO损失及训练流程验收报告

实现及自动检查完成；**核心科研模块仍待人工验收**。没有进行100 Epoch正式威海训练、超参数搜索或测试集评价。以下温度误差仅为指定单步输入及短程检查结果，不代表长期递推或跨工况泛化精度。

## 修改文件与环境

新增：

- `src/losses.py`：标准化全场/沥青/综合损失，物理温差Epoch累计指标。
- `src/train.py`：训练、验证、AdamW、调度、提前停止、梯度检查/裁剪、Checkpoint及恢复、日志及绘图。
- `experiments/fno_baseline.yaml`：用户指定的暂定基准配置。
- `tests/test_losses_training.py`：独立手算、累计及训练控制测试。
- `docs/fno_training.md`：数学公式、单位、权重含义、训练与恢复说明。
- 本报告及同名JSON；`results/experiments/smoke_tests/`下三个独立实验。

更新README、docs/README、experiments/README、results/README。通过uv添加TensorBoard直接依赖、声明PyYAML直接依赖并同步pyproject.toml/uv.lock；`.gitignore`仅追加TensorBoard二进制事件忽略规则，权重既有规则继续生效，本地文件保留。

实际环境：Python3.11.18、PyTorch2.11.0+cu128、NeuralOperator2.0.0、NumPy2.4.6、TensorBoard2.21.0、PyYAML6.0.4，GPU **NVIDIA GeForce RTX 2060**，CUDA构建12.8。

原normalization.py、dataset.py、fno_official.py、相关既有测试和数据哈希均与前阶段报告一致。原始TXT、weather.csv、温度NPZ及既有归一化参数没有修改；没有改变划分、通道或网络配置。

## 损失与独立数值检查

采用Lg=mean(e²)、La=mean(e[:,:,asphalt_mask]²)、L=Lg+λaLa，e为标准化预测与真值之差，默认λa=1。asphalt_mask从源NPZ取得、注册为buffer随设备迁移，实际512点网格选中25点，不硬编码索引。模型已在内部加温度残差，训练端没有再加当前温度。

独立5节点算例：真实[10,11,12,13,14]，预测[12,13,12,13,14]，前两个节点为沥青。

| 检查项 | 手算预期 | 程序结果 |
|---|---:|---:|
| 全场MSE | 1.6 | 1.6 |
| 沥青MSE | 4.0 | 4.0 |
| 综合损失 | 5.6 | 5.6 |
| 梯度 | [2.8,2.8,0,0,0] | 与手算在float64舍入容差内一致 |

另检查零误差、零λ、非连续布尔选择、空/非布尔/错形掩码、非有限数及错形预测拒绝。CPU/CUDA float32损失一致性阈值为绝对/相对1e-6，仅用于舍入差异，不是科研预测精度标准。

物理指标使用训练温度标准差σT=7.950940361594326 K恢复温差：ϵ=σT·e。温度均值抵消，标准化Loss没有℃单位。人工σ=2的测试得到ϵ=[4,4,0,0,0] K，全场RMSE=√(32/5)、MAE=1.6 K，沥青/路表RMSE及MAE=4 K，底部MAE=0，最大误差4 K，与实现一致。

按全Epoch的平方误差和、绝对误差和及真实元素数累计，最后不完整Batch验证通过。两个完整Epoch均计入6132训练样本及1314验证样本，分别为3,139,584/672,768个全场元素，153,300/32,850个沥青元素。归一化统计量仍来自原去重训练节点，计数不因Epoch样本数而重算。

## 固定8组训练样本过拟合诊断

目录：[overfit_20261128_173223_261459e9](../experiments/smoke_tests/overfit_20261128_173223_261459e9/)。固定原训练目标1～8 h，实际单Batch含8组；配置文件基准batch_size仍为16，本诊断使用固定子集单Batch。原归一化统计不重新拟合，FNO模型及λa均保持不变。

执行200次参数更新，每次更新后eval同一训练子集。CSV中的val_*在此模式是**同一训练子集探针**，不是独立验证成绩；run_config中明确标记training_subset_probe_not_generalization。

| 固定子集更新次数 | eval综合损失（无量纲） | eval全场RMSE（K温差） |
|---:|---:|---:|
| 0（初始） | 0.05500460487801931 | 0.7254185339512484 |
| 1 | 0.03904722254597008 | 0.48041248578087137 |
| 10 | 0.021317521350379703 | 0.6489150381295952 |
| 50 | 0.007726891050208148 | 0.31390395508344815 |
| 100 | 0.0011480794016593765 | 0.14582162661848252 |
| 200 | 0.0001137508504166546 | 0.04185209925772285 |

初始到末次综合损失约下降 **483.55倍**。结果没有精确降到0，且下降并非逐步单调；仅支持指定固定子集可优化，不替代科学验证。调度器因早期平台在第11次更新采用0.0005学习率，未修改基准配置或进行调参搜索。

曲线：[综合损失](../experiments/smoke_tests/overfit_20261128_173223_261459e9/loss.png)、[RMSE](../experiments/smoke_tests/overfit_20261128_173223_261459e9/rmse.png)、[学习率](../experiments/smoke_tests/overfit_20261128_173223_261459e9/learning_rate.png)。完整初始指标见initial_metrics.json，逐次变化见history.csv/json。

## 两个完整Epoch及真实恢复

第1 Epoch目录：[smoke_20261128_173418_b8aeb8e8](../experiments/smoke_tests/smoke_20261128_173418_b8aeb8e8/)。第2 Epoch从该目录的last.pt恢复，写入新目录：[smoke_20261128_173519_dc081e52](../experiments/smoke_tests/smoke_20261128_173519_dc081e52/)。父目录及文件均保留，没有再跑额外完整Epoch。

| 指标 | Epoch1 | Epoch2（恢复后） |
|---|---:|---:|
| 训练综合损失 | 0.004162030230360892 | 0.0004155106109343012 |
| 验证全场MSE（标准化） | 0.00005669623332435216 | 0.0000522997284044444 |
| 验证沥青MSE（标准化） | 0.0002458529102145491 | 0.0006005875286521309 |
| 验证综合损失 | 0.00030254914353890124 | 0.0006528872570565754 |
| 验证全场RMSE（K） | 0.05986811709656025 | 0.05750004872310686 |
| 验证全场MAE（K） | 0.03836052983073813 | 0.030577599625346785 |
| 验证沥青RMSE（K） | 0.12466833882878312 | 0.1948527999411731 |
| 验证沥青MAE（K） | 0.0890903558412804 | 0.11236668601600562 |
| 验证路表RMSE（K） | 0.23332925403870364 | 0.3584999403219611 |
| 验证路表MAE（K） | 0.17470756322056055 | 0.24133741504982106 |
| 验证底部MAE（K） | 0.19883399494248766 | 0.1054246403366506 |
| 验证最大绝对误差（K） | 1.2035133761666696 | 1.243329648748468 |
| 训练/验证Epoch耗时（秒，不含其后存盘） | 27.808350999839604 | 28.232409700052813 |
| 本轮学习率 | 0.001 | 0.001 |

第2 Epoch全场RMSE略降，但沥青误差升高，因此综合损失变差。**best.pt保留Epoch1，last.pt为Epoch2**，没有根据更好看的全场RMSE改变选择规则。真实两轮未触发Early Stopping或降学习率；它们的触发机制另经受控合成测试验证。两轮最大裁剪前梯度范数约0.4027和0.0924，均低于阈值1，真实短程未触发缩放。

曲线：[综合损失](../experiments/smoke_tests/smoke_20261128_173519_dc081e52/loss.png)、[RMSE](../experiments/smoke_tests/smoke_20261128_173519_dc081e52/rmse.png)、[学习率](../experiments/smoke_tests/smoke_20261128_173519_dc081e52/learning_rate.png)。训练曲线按更新前在线预测累计，验证为本轮训练后固定模型，不能直接解释二者差值为泛化差距。

这些是使用上一时刻真实温度的单步指标。相邻时刻强相关、同城单年连续划分等局限保持不变，不将小数值解释为长期滚动或独立年份精度。

## 显存与耗时

| 运行 | 峰值allocated | 峰值reserved | 会话墙钟时间 |
|---|---:|---:|---:|
| 固定8组200次更新 | 111.15 MiB | 128 MiB | 61.93 s |
| 完整Epoch1 | 139.72 MiB | 174 MiB | 28.72 s |
| 恢复并运行Epoch2 | 139.72 MiB | 174 MiB | 29.07 s |

显存为PyTorch allocator在训练会话内的峰值，不等于整卡/驱动总占用。会话墙钟包括Epoch及本次日志/最终绘图，不包含此前加载数据、环境导入；两完整Epoch的累计Checkpoint训练计时约56.04秒，两个会话墙钟合计约57.80秒。固定子集Checkpoint频繁存盘带来开销，其Epoch前反向耗时与墙钟计时应区分，不据此声称加速比。

## Checkpoint、日志及独立验收证据

全部 **155项测试通过，无跳过项**：保留原136项，新增19项损失/训练检查。包括手算梯度、CPU/CUDA损失一致、不完整Batch、验证不更新、最佳模型保护、调度、提前停止、Checkpoint不匹配拒绝及中断重放。

连续训练与分段恢复的CPU合成训练参数严格相等；另用官方FNO、CUDA及含非空复数谱参数AdamW状态的合成样本验证恢复后与连续更新的参数严格相等。不宣称不同硬件/软件版本间逐位相同。

三个真实检查实验均审计：

- best/last安全weights_only读取成功，last Epoch、CSV/JSON行数与Checkpoint历史一致；最优值确实为各自历史综合损失最小值。
- 恢复实验的last为2、best为1，最佳模型张量与last中嵌入的最佳快照严格一致。
- TensorBoard含33项标量；恢复实验包含Epoch1和2，两轮历史均已重放，没有覆盖父实验。
- 每个Checkpoint含40组非空优化器参数状态，以及调度器、早停、随机状态和签名。
- 验证RMSE与σT√MSE的恒等式最大数值差约1.39e-17 K；这是数值一致性检查，不是独立物理方法验证。
- 数据源、源文件、已保存归一化、既有模块及实际运行源码的SHA-256均核对一致；本次未改变原始或预处理数值数据。

机器证据见 [weihai_fno_training_validation.json](weihai_fno_training_validation.json)，每个独立实验的run_config.json保存完整配置/来源/代码/依赖信息，summary.json保存设备和耗时。本次未自动提交或推送Git。

## 可复跑命令

```powershell
uv sync --locked
uv run --locked pytest
uv run --locked python -m src.train --mode overfit --overfit-samples 8 --epochs 200
uv run --locked python -m src.train --mode smoke --epochs 1
uv run --locked python -m src.train --mode smoke --epochs 2 --resume results/experiments/smoke_tests/smoke_20261128_173418_b8aeb8e8/last.pt
uv run --locked tensorboard --logdir results/experiments/smoke_tests
```

每次新建实验目录；重跑Epoch1后需用新路径恢复，代码/依赖/数据/训练配置签名不匹配时明确拒绝。当前上面已有路径在本地保留可读。本次受限环境使用额外uv缓存参数：

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
$env:MPLCONFIGDIR="$env:TEMP/temperature-field-mpl-cache"
uv --cache-dir "$env:TEMP/temperature-field-uv-cache" run --locked --offline pytest -p no:cacheprovider
uv --cache-dir "$env:TEMP/temperature-field-uv-cache" run --locked --offline python -m src.train --mode smoke --epochs 1
```

完整公式和恢复限制见 [训练说明](../../docs/fno_training.md)。

## 尚未解决的问题

1. 科研人工验收尚未完成，自动测试和Loss下降不足以证明温度场神经算子科学正确性。
2. 两Epoch只检验流程，尚不能判断收敛或稳健泛化；沥青误差第2轮升高如实记录，本阶段未据此调参。
3. 固定子集没有拟合到数学意义的零误差，也不是独立验证集；长期滚动、跨年/跨城、边界/界面和守恒精度均未评价。
4. 恢复粒度为完整Epoch，未完成部分需重放；不支持原位置逐Batch续跑。代码和环境签名严格限制有意的迁移/修改，迁移方案需另行审查。
5. 测试集完全未评价，仍禁止其参与模型选择；非整数气象插值和日历时区等前阶段待确认项没有补设。
