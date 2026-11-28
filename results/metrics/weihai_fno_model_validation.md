# 威海第二阶段：官方一维FNO验收报告

实现状态：官方模型封装完成，自动检查及独立数值检查通过；**科研人工验收待完成**。未正式训练，未进行超参数优化，未用测试集做模型选择，没有保存模型权重。

## 修改文件

新增：

- `src/fno_official.py`：FNOConfig及OfficialFNO1d，官方FNO与外部温度残差。
- `tests/test_fno_official.py`：26项合成/解析验证，CUDA可用时执行GPU检查。
- `experiments/verify_fno_official.py`：独立进程可复跑验证入口，包括可选真实训练Batch。
- `docs/fno_model.md`：数学、源码、结构及适用限制。
- `results/metrics/weihai_fno_model_validation.json` 及本文：机器证据与中文摘要。

更新README、docs/README、experiments/README、results/README中的状态及导航。没有修改既有预处理程序、normalization.py、dataset.py、NPZ、原始数据、归一化参数或数据划分；没有新增依赖或更改本次开始时已有的pyproject.toml/uv.lock修改。

## 实际环境与配置

Python 3.11.18、NeuralOperator **2.0.0**、PyTorch **2.11.0+cu128**、NumPy 2.4.6、CUDA构建版本12.8；GPU为 **NVIDIA GeForce RTX 2060**，CPU/GPU检查均实际执行。

初始模型：n_modes=(32,)、in_channels=8、out_channels=1、hidden_channels=64、n_layers=4、GELU、positional_embedding=None、float32实数/complex64谱权重、默认开启外部残差。保留官方lifting/projection中间通道128、内部MLP 64→32→64、线性内部跳连和soft-gating；padding=None、norm=None、dropout=0、preactivation=False，不在模型中改变空间分辨率。

官方实数FFT将32转换为17个非负频率系数（k=0…16），每块谱权重 `(64,64,17)`。这是源码核对及解析输入共同支持的事实，不将理论简化FNO层当作完整官方计算图。详细说明见 [fno_model.md](../../docs/fno_model.md)。

参数量：PyTorch numel **330049**，含278528个complex64元素及51521个float32元素；复数实/虚部分开计为 **608577个实标量**。外部残差不增加参数。

## 数学与实际形状

默认 `delta=FNO(x)`，`prediction=x[:,0:1,:]+delta`。x和prediction均为标准化无量纲张量，prediction是下一时刻标准化绝对温度；forward不做二次归一化。物理温度增量为σT·delta，不能对delta添加μT。直接预测模式关闭外部相加，原样返回FNO输出。

| 阶段 | B=2、N=512实际形状 |
|---|---|
| 输入 | (2,8,512) |
| lifting | (2,8,512) → (2,128,512) → (2,64,512) |
| 每块FFT/保留谱 | (2,64,257) / (2,64,17) |
| 每块谱分支、线性跳连、soft-gating | (2,64,512) |
| 每块通道MLP | (2,64,512) → (2,32,512) → (2,64,512) |
| projection | (2,64,512) → (2,128,512) → (2,1,512) |
| 外部温度残差输出 | (2,1,512) |

module阶段使用forward hook记录；FFT作为函数调用，其维度来自本次安装源码，数值行为另经解析余弦核对。真实训练Batch为 `(16,8,512) → (16,1,512)`。

## CPU/GPU及独立数值验证结果

| 检查 | CPU | RTX 2060 |
|---|---|---|
| 合成N=256/512/1024前向及形状 | 全部通过 | 全部通过 |
| 合成前反向及所有参数梯度有限 | 全部通过 | 全部通过 |
| 同种子初始化及重复计算严格一致 | 通过 | 通过 |
| 真实训练Batch前反向及有限性 | 通过 | 通过 |
| 真实数据上的参数更新 | 未执行 | 未执行 |

合成CPU数据使用一次SGD更新（lr=0.001），40个参数张量均发生更新，更新后有限；不将这次接口检查称为正式训练，不保存更新权重。真实训练Batch检查前后参数严格一致，全部40个参数张量都有有限梯度。

残差独立手算：当前温度[-2,−0.5,0,1,4]，其他通道填99；FNO模拟输出0、0.25、−0.5，结果均与手算**严格相等，最大误差0**。零输出时严格等于当前温度，零FNO下当前温度通道梯度为1，其他通道为0；关闭外部残差时严格返回模拟FNO输出。

频率独立解析参考：官方单通道SpectralConv单位复权重、无bias，输入cos(2πkj/256)。本项目没有自行实现频谱卷积。

| 频率k | 解析预期 | 最大绝对误差 |
|---:|---|---:|
| 0 | 保留原信号 | 0 |
| 5 | 保留原信号 | 1.7881393432617188e-7 |
| 16 | 保留原信号 | 5.960464477539063e-8 |
| 20 | 截断为0 | 3.4038770024835685e-8 |

误差均小于预设float32采样/FFT舍入绝对容差1e-6；该阈值不是预测温度误差或科研精度验收标准。

可复现入口seed=42；同设备严格比较全部state_dict张量及官方配置字典。启用deterministic algorithms、关闭cudnn benchmark和TF32、启用cudnn deterministic，CUBLAS_WORKSPACE_CONFIG=:4096:8。单元测试另以seed=123核对初始化；不声称不同硬件或版本逐位一致。

## 真实Batch来源与保护

仅取训练DataLoader的首个随机Batch，目标索引/小时为：

```text
341, 654, 3059, 2706, 1745, 908, 2447, 2871,
1291, 1403, 1843, 3442, 3244, 1978, 3920, 5924
```

全部在训练目标1～6132内，没有迭代验证/测试DataLoader。沿用已有归一化JSON，未重新拟合或更新参数。

`dataset_512.npz` 前后SHA-256均为：

```text
089934fb1ea42e4e48281fcf0c8ba0961ecd1aa2bab402963041808265867c9c
```

既有归一化参数文件前后SHA-256均为：

```text
104d91f72b8add9a83f32627a73fb7e717f7ca46bb8644a1aa30b65a7dbcbffe
```

源温度NPZ、CSV、原温度TXT及三个原气象文件共6项来源哈希在验收前后均一致。官方源码文件及本次三个Python文件的SHA-256、Git提交和未提交状态记录在 [JSON报告](weihai_fno_model_validation.json) 中。

## 全部测试与运行方式

全部 **136项测试通过，无跳过项**：保留原110项，再新增26项FNO测试。CPU/GPU、残差手算、频率解析参考及真实Batch检查共同提供本阶段证据；程序运行或测试通过不单独证明物理方法正确。

```powershell
uv run --locked pytest
uv run --locked python -m experiments.verify_fno_official --real-batch
```

本次已生成JSON，重跑需在第二条命令末尾显式添加 `--overwrite`。不加 `--real-batch` 时只运行合成数据检查；无GPU时机器报告明确记录未执行GPU检查，单元测试GPU用例明确跳过。

本次受限环境的实际命令为：

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
uv --cache-dir "$env:TEMP/temperature-field-uv-cache" run --locked --offline pytest -p no:cacheprovider
uv --cache-dir "$env:TEMP/temperature-field-uv-cache" run --locked --offline python -m experiments.verify_fno_official --real-batch
```

## 尚未解决及验收边界

- 科研人工验收仍为pending；本阶段没有阻止接口运行的问题。
- 未训练、未评价温度预测精度；256/512/1024仅确认形状、算子运行和梯度兼容，不代表跨网格泛化。
- 无padding、无硬边界约束；边界/材料界面精度、能量守恒和长期滚动稳定性留待未来独立研究，未擅自修改物理模型。
- 初始宽度、模态数、层数和残差方案由用户指定，未比较或优化超参数。
- 前后两时刻气象已知这一适用前提、气象非整数小时插值及日历时区的未确认项沿用第一阶段，不在本阶段补设。
