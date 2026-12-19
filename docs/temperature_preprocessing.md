# 温度场预处理

> 这里保留原基线的接口及适用范围。新增的连续 20 年数据、两阶段 PINO、分块递推与独立评价见[统一实验指南](configured_experiments.md)。

## 已检查的工作区与真实输入

项目保留 data、src、experiments、results、tests 和 docs 结构；源码直接放在 `src/` 下，预处理实现位于 `src/process.py`。本次使用已有依赖，不增加训练框架。

真实温度文件为 `data/raw/weihai/Temperature_Field-Export.txt`，约337 MB。已检查的表头是 COMSOL 6.3 的二维空白分隔 TXT：`%` 开头为说明行，`X Y` 后重复 `T (degC) @ t=...`；坐标单位明确为 m。读取器严格解析这种格式，遇到未知列、单位或格式会拒绝，不尝试猜测。

外部 `Ageing Model.mphtxt` 是含1539个顶点的二维网格导出，不是温度表。本程序不读取或修改该网格文件。气温、风速和太阳辐射文件仍保持原样，本次未执行气象时间对齐。

温度实际表头为 t=0…8761，共8762个时刻，比初始描述多一个；用户已确认单位为 h，保留全部列。读取器本身默认时间单位 unknown，必须通过 `--time-unit h` 显式指定才能标注小时。当前不自动建立日历日期或时区。

## 运行与保护规则

```powershell
uv sync --locked --python 3.11
uv run --locked pytest
uv run --locked python -m src.process data/raw/weihai/Temperature_Field-Export.txt --output data/processed/weihai_new_run --time-unit h --grid-sizes 256 512 1024
```

输出目录不存在时自动创建；已经存在时允许复用，无需为空。默认在写入前检查本次常规目标文件，同名文件存在时明确提示路径和 `--overwrite`，不写入新结果。只有显式添加 `--overwrite` 才允许覆盖本次目标 NPZ、JSON 和 PNG：

```powershell
uv run --locked python -m src.process data/raw/weihai/Temperature_Field-Export.txt --output data/processed/weihai_new_run --time-unit h --grid-sizes 256 512 1024 --overwrite
```

程序从不清空输出目录，也不删除其他文件。未在本次生成的网格文件、用户笔记、子目录和历史失败报告均保留，最终报告的 output_files 只列本次成功生成的文件。若分组失败需要写入 structure_failure.json，该文件也遵循相同的覆盖开关；成功运行不会删除旧失败报告。

覆盖开关不允许修改原始输入或向 raw 目录输出；目标是原始输入的同一文件、符号链接或具有硬链接的覆盖目标时均拒绝。质量或分组失败时保留已写的报告供排查；处理过程不是事务，失败时可能留下部分本次结果。程序记录源文件 SHA-256。若 uv 默认缓存路径权限受限，可附加 `uv --cache-dir "$env:TEMP/temperature-field-uv-cache" ...`。

可选参数：`--coordinate-tolerance-m 1e-8`、`--screening-threshold-k 0.1`、`--expected-depths 171`、`--expected-lateral 9`、`--encoding utf-8-sig`。

坐标容差默认10 nm，用于吸收文本导出的浮点尾差，远小于本数据约0.004 m的最小深度间距和约0.00017 m的最小横向间距；针对其他网格需重新检查尺度。按Y值分组时每组跨度不超过容差，拒绝歧义的链式聚类，组内按实际X升序排序。

实际网格确有171个深度，每层9个横向点，但内部X位置随深度变化，不是所有深度共用完全相同X坐标的笛卡尔积网格。程序保留每个深度的真实X坐标和源节点索引，不按原始排列直接 reshape。

## 统计与降维判定

温度为 degC；温差数值与摄氏温差一致，统一标记 K。

- 每时刻、每深度：计算九点算术平均、最大温度、横向温度95%分位数，以及横向温差 `max(T)-min(T)`。
- 对横向温差：保存每深度在时间上的均值、最大值和95%分位数，并对全部时间/深度单元汇总同样指标。
- 分别统计全部深度和沥青层 `0 <= z <= 0.18 m`，沥青层统计包含其底界面。
- 保存左右端点相对横向平均的有符号偏差，以及绝对偏差的均值、最大值和95%分位数。
- 汇总为节点/时间样本等权统计，不按厚度、时间间隔或空间积分加权；横向节点并非完全等距，算术平均不等于横向积分平均。

程序先写质量与横向报告，再输出候选横向平均数据。默认0.1 K仅为可配置的暂定筛查阈值；即使通过，也不能据此证明一维物理模型正确；未通过时报告明确标记降维尚未验证，不静默宣称横向一致。

## 深度、结构层和界面

用户提供的几何定义为 `z = 0.18 - Y`（m），深度向下为正，范围0…3.74 m。层厚依次0.04、0.14、0.36、0.20、3.00 m。界面深度为0、0.04、0.18、0.54、0.74、3.74 m。

layer_id从0到4分别为SMA、AC、基层、底基层和土基。内部界面节点归入较深层，同时独立保存interface_id和is_interface；interface_id从0到5对应上述六个界面，非界面为-1。只有落在坐标容差内的节点才标记为界面，均匀网格不保证命中内部界面。沥青层统计单独使用包含0.18 m界面的mask，不依赖layer_id。

## 插值和误差含义

沿深度使用分段线性插值：在相邻原节点之间按距离线性加权温度，不进行边界外推。支持任意至少3个点的均匀网格，默认生成256、512、1024点。每个网格包含原表面和底部，分别检查温度边界偏差。

报告两类诊断：原网格→均匀网格→原网格的往返偏差，以及用相邻节点预测被留出的内部原节点的偏差。报告均值、最大值、95%分位数及往返RMSE，单位K。往返偏差包含重采样损失；留一法反映原采样对曲率的分辨程度。二者都不是相对于真实连续物理场的误差证明。跨材料界面仍采用温度分段线性插值，不推断热通量或导数连续性。

## 输出及加载

每次运行的文件放在一个独立processed子目录，以便报告与数据对应：

| 文件 | 内容 |
|---|---|
| quality_report.json | 原始形状、NaN/Inf、重复坐标、温度极值及位置 |
| lateral_report_before_reduction.json | 降维前的分组验证、全部/沥青层/逐深度统计 |
| original_depth_mean.npz | 原171个深度的横向算术平均候选数据 |
| uniform_256/512/1024.npz | 三种均匀网格的温度数据 |
| lateral_diagnostics.npz | 完整时间×深度横向诊断和原节点索引、X坐标 |
| report.json | 最终汇总、插值误差、源文件校验和 |
| nodes.png | 空间节点分布，横纵轴独立缩放 |
| temperature_series.png | 典型深度的完整全年时间序列 |
| lateral_spread.png | 横向温差时深图和逐深度统计 |
| interpolation_comparison.png | 典型时刻剖面与逐深度往返最大误差 |

统一温度NPZ字段：depth(m)、time(h，或显式传入的单位)、temperature(degC)、对应单位、array_axes、layer_id、layer_name、interface_id、is_interface、asphalt_mask、界面定义、metadata_json。所有temperature数组均为 `(time, depth)`，depth由浅到深、time递增。metadata_json记录来源、哈希、分组容差、降维方式、筛查状态、时间单位来源和插值设置，不使用pickle对象。

```python
import json
import numpy as np

with np.load("data/processed/weihai_temperature/uniform_512.npz", allow_pickle=False) as data:
    depth_m = data["depth"]
    time_h = data["time"]
    temperature_deg_c = data["temperature"]
    metadata = json.loads(data["metadata_json"].item())
```

测试全部使用合成数据，涵盖表头错误、额外时刻、乱序节点、浮点尾差、缺失节点、重复坐标、NaN/Inf、横向差异、层界面、线性场插值精度、非线性场诊断，以及自动建目录、非空目录复用、默认拒绝同名文件、显式覆盖、保留其他文件和原始数据保护。
