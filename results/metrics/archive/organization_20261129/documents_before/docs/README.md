# 科研说明

后续根据实际 COMSOL 模型和导出样例补充控制方程、边界条件、材料参数、坐标和时间约定。所有公式需标注来源、假设、符号与单位；目前不预设模型维度或数据格式。

已验证的温度导出格式、预处理方法和使用命令见 [温度场预处理](temperature_preprocessing.md)，本次真实数据统计见 [威海温度场预处理结果](../results/metrics/weihai_temperature_preprocessing.md)。

气象文件的格式、编码、单位待确认项、独立预处理命令及威海运行结果见 [气象条件预处理](weather_preprocessing.md)。

COMSOL全局计算验证的物理时间映射、0 h初始常值外推、字段保留和构建命令见 [统一数据集构建](dataset_construction.md)。

本次正式数据集的维度、字段保留与来源校验结果见 [威海数据集构建结果](../results/metrics/weihai_dataset_construction.md)。

第一阶段训练样本的数学映射、顺序划分、训练节点归一化和Dataset接口见 [FNO数据加载说明](fno_data_loading.md)，实际验收及独立验证见 [数据加载报告](../results/metrics/weihai_fno_data_validation.md)。当前不训练网络，科研人工验收待完成。

第二阶段官方一维FNO的完整数学说明、安装版本、源码位置和实际张量形状见 [FNO模型说明](fno_model.md)，CPU/GPU、解析频率检查和真实训练Batch兼容性见 [模型验收报告](../results/metrics/weihai_fno_model_validation.md)。没有正式训练或超参数优化。

第三阶段损失公式、物理单位指标、Epoch训练/验证及Checkpoint机制见 [训练说明](fno_training.md)；仅固定小样本和1～2 Epoch的结果见 [训练流程验收报告](../results/metrics/weihai_fno_training_validation.md)。未评价测试集，未开展正式训练。

第四阶段独立的无量纲一维热方程、解析标签、整轨迹划分、三通道FNO和冻结测试评价见 [解析热传导基准](heat_benchmark.md)。结果独立存于results/benchmark，不修改路面数学映射和源数据。

第四阶段集中指标与收尾占位文件审计见[解析基准报告](../results/metrics/heat_benchmark_validation.md)。第五阶段正式训练准备、独立teacher forcing评价、计时口径、源码快照及可复制命令见[威海基准说明](weihai_baseline.md)。由用户独立启动完整训练，完成后再分析；目前未运行正式威海训练或评价其测试集。
