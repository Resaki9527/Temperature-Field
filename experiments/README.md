# 实验方案与入口

这里保存可复跑实验的配置、特定算例和实验级验证脚本；计算产物写入results，通用实现写入src，自动化测试写入tests。

| 文件 | 用途 |
| --- | --- |
| fno_baseline.yaml | 固定结构路面FNO配置，当前数据/审核参数以威海为例，输出根为results/experiments |
| fno_rollout.yaml | 已有冻结模型的自主递推设置，默认CLI为4步smoke，正式all/test/year由用户启动 |
| heat_benchmark.yaml | 独立无量纲解析热传导基准配置 |
| heat_equation.py | 解析标签、轨迹划分及基准实验组织，复用src模型与训练循环 |
| verify_fno_official.py | 官方FNO结构、合成数值及可选真实训练Batch的接口验证 |
| archive/ | 两个一次性阶段报告汇总脚本的原始归档，不作为日常入口 |

真实路面训练/评价入口是src.train和src.evaluate，数据验收为src.preflight。文件位于src不代表不能带CLI；职责取决于它是否为可复用实现，不以“能运行”判断它必须放到experiments。

默认`uv run --locked python -m src.train`仍为2轮smoke；完整训练必须显式--mode train，并由用户独立终端启动。正式/短程结果分别在results/experiments/formal与smoke_tests，默认新建独立目录。当前实例已完成正式训练及单步评价，见results/metrics索引，不进行测试集调参。

完整PowerShell命令与数学范围见[训练与评价流程](../docs/fno_baseline.md)。解析算例的数学、数据及运行方法见[热传导基准](../docs/heat_benchmark.md)。原始初始化main.py保留，不属于实验入口。
