# 第六阶段自主递推审核报告

实验范围：all。人工科研验收待完成。
本次未训练/调参/修改权重；自主核心不接收未来参考温度，只有起始场使用真值。
原始FNO为主结果，Bottom BC为预定诊断；Teacher Forcing每步使用真实状态，与自主递推有本质区别。
初始状态不计误差；终点与全轨迹分别统计；窗口可能重叠，不是独立随机样本。

## 初始条件与来源

导出0 h场：{'minimum_deg_c': 12.944760208546874, 'maximum_deg_c': 13.0, 'std_deg_c': 0.0026280654943150548, 'surface_deg_c': 12.944760208546874, 'bottom_deg_c': 13.0, 'strictly_uniform': False, 'matches_uniform_13_deg_c': False, 'comsol_solver_initial_setting': 'unconfirmed; export preferred, no replacement or inferred solver setting'}。不替换为均匀13℃；求解器设置与导出差异原因尚未确认。
训练summary的test_set_evaluated=false是训练结束时历史状态；后续单步评价另存，已核对来源与Epoch92，不回写历史标记。

## 全场与沥青误差（K温差）

| 实验 | H(h) | 方法 | 区域 | 全轨迹RMSE均值 | 标准差 | 最差 | 终点RMSE均值 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| E6-1 | 24 | Persistence | global | 1.246393 | 0.1303243 | 1.413325 | 0.4055191 |
| E6-1 | 24 | Persistence | asphalt | 5.15744 | 0.7047359 | 6.018009 | 1.242199 |
| E6-1 | 24 | FNO Teacher Forcing | global | 0.01497927 | 0.002403092 | 0.01706649 | 0.009858979 |
| E6-1 | 24 | FNO Teacher Forcing | asphalt | 0.0527655 | 0.01461064 | 0.0665514 | 0.02749999 |
| E6-1 | 24 | FNO Autoregressive | global | 0.06383761 | 0.0144584 | 0.07738587 | 0.08106908 |
| E6-1 | 24 | FNO Autoregressive | asphalt | 0.1609047 | 0.05249483 | 0.2152244 | 0.1656893 |
| E6-1 | 24 | FNO Autoregressive + Bottom BC | global | 0.06373906 | 0.01446035 | 0.07737563 | 0.08101877 |
| E6-1 | 24 | FNO Autoregressive + Bottom BC | asphalt | 0.1609282 | 0.0524688 | 0.2150659 | 0.1656513 |
| E6-2 | 72 | Persistence | global | 1.307555 | 0.1051378 | 1.483832 | 0.7401641 |
| E6-2 | 72 | Persistence | asphalt | 5.37307 | 0.4347756 | 6.07083 | 2.389392 |
| E6-2 | 72 | FNO Teacher Forcing | global | 0.01417669 | 0.001982089 | 0.01724189 | 0.01426503 |
| E6-2 | 72 | FNO Teacher Forcing | asphalt | 0.04950543 | 0.0137707 | 0.06527885 | 0.04820182 |
| E6-2 | 72 | FNO Autoregressive | global | 0.1063493 | 0.02067971 | 0.1290298 | 0.1579142 |
| E6-2 | 72 | FNO Autoregressive | asphalt | 0.2091151 | 0.05715518 | 0.2938527 | 0.2140185 |
| E6-2 | 72 | FNO Autoregressive + Bottom BC | global | 0.1061303 | 0.02052846 | 0.1282752 | 0.1576793 |
| E6-2 | 72 | FNO Autoregressive + Bottom BC | asphalt | 0.2089357 | 0.05726585 | 0.2939058 | 0.2138115 |
| E6-3 | 168 | Persistence | global | 1.482565 | 0.1674644 | 1.746671 | 1.384153 |
| E6-3 | 168 | Persistence | asphalt | 5.674638 | 0.6810751 | 6.622202 | 4.049664 |
| E6-3 | 168 | FNO Teacher Forcing | global | 0.01434565 | 0.001755769 | 0.0162252 | 0.01492583 |
| E6-3 | 168 | FNO Teacher Forcing | asphalt | 0.05086194 | 0.01081319 | 0.06113258 | 0.05675514 |
| E6-3 | 168 | FNO Autoregressive | global | 0.2120578 | 0.05329026 | 0.2745483 | 0.3440722 |
| E6-3 | 168 | FNO Autoregressive | asphalt | 0.2346515 | 0.03718749 | 0.2717538 | 0.2932203 |
| E6-3 | 168 | FNO Autoregressive + Bottom BC | global | 0.2114597 | 0.05302642 | 0.2743459 | 0.3432688 |
| E6-3 | 168 | FNO Autoregressive + Bottom BC | asphalt | 0.2339359 | 0.03655412 | 0.2712803 | 0.2920917 |
| E6-4 | 720 | Persistence | global | 3.184062 | 0.6002908 | 4.171398 | 5.101948 |
| E6-4 | 720 | Persistence | asphalt | 7.799475 | 3.433413 | 14.45695 | 9.520906 |
| E6-4 | 720 | FNO Teacher Forcing | global | 0.0148984 | 0.00048636 | 0.01536885 | 0.009863665 |
| E6-4 | 720 | FNO Teacher Forcing | asphalt | 0.0549413 | 0.002354324 | 0.05826191 | 0.02329978 |
| E6-4 | 720 | FNO Autoregressive | global | 0.5984177 | 0.1514835 | 0.831961 | 1.073077 |
| E6-4 | 720 | FNO Autoregressive | asphalt | 0.3305778 | 0.08665607 | 0.4678602 | 0.4299454 |
| E6-4 | 720 | FNO Autoregressive + Bottom BC | global | 0.5905882 | 0.14709 | 0.824202 | 1.049203 |
| E6-4 | 720 | FNO Autoregressive + Bottom BC | asphalt | 0.3238225 | 0.0798108 | 0.453418 | 0.4058804 |
| E6-5 | 1315 | Persistence | global | 4.663737 | 0 | 4.663737 | 9.163049 |
| E6-5 | 1315 | Persistence | asphalt | 9.620832 | 0 | 9.620832 | 20.1918 |
| E6-5 | 1315 | FNO Teacher Forcing | global | 0.01509717 | 0 | 0.01509717 | 0.01162779 |
| E6-5 | 1315 | FNO Teacher Forcing | asphalt | 0.05542791 | 0 | 0.05542791 | 0.03327316 |
| E6-5 | 1315 | FNO Autoregressive | global | 0.9244813 | 0 | 0.9244813 | 1.468935 |
| E6-5 | 1315 | FNO Autoregressive | asphalt | 0.2697489 | 0 | 0.2697489 | 0.327016 |
| E6-5 | 1315 | FNO Autoregressive + Bottom BC | global | 0.9066123 | 0 | 0.9066123 | 1.465356 |
| E6-5 | 1315 | FNO Autoregressive + Bottom BC | asphalt | 0.2719488 | 0 | 0.2719488 | 0.3472407 |
| E6-6 | 8761 | Persistence | global | 10.63935 | 0 | 10.63935 | 4.748546 |
| E6-6 | 8761 | Persistence | asphalt | 19.24918 | 0 | 19.24918 | 1.367788 |
| E6-6 | 8761 | FNO Autoregressive | global | 1.72899e+35 | 0 | 1.72899e+35 | 未到达 |
| E6-6 | 8761 | FNO Autoregressive | asphalt | 2.293177e+35 | 0 | 2.293177e+35 | 未到达 |
| E6-6 | 8761 | FNO Autoregressive + Bottom BC | global | 1.75019e+35 | 0 | 1.75019e+35 | 未到达 |
| E6-6 | 8761 | FNO Autoregressive + Bottom BC | asphalt | 2.278658e+35 | 0 | 2.278658e+35 | 未到达 |

逐轨迹、SMA/AC、路表/底部、P95/P99、最差时空位置及全年各前缀见JSON和CSV。均值是轨迹描述均值，另存pooled_rmse_k才是按元素合并RMSE。

## 计时及完整性

预测会话253.318 s，事后指标/图表/输出126.728 s；实际逐轨迹前向、递推及读入到分片写盘时间见timing_report.json，不能以单步耗时乘步数代替实测。
数值非有限案例：[{'case_id': 'E6_6_s0', 'method': 'raw', 'failure': {'step': 5026, 'reason': 'nonfinite model output; no clipping or truth reset', 'nan_count': 512, 'inf_count': 0}}, {'case_id': 'E6_6_s0', 'method': 'bottom_bc', 'failure': {'step': 5039, 'reason': 'nonfinite model output; no clipping or truth reset', 'nan_count': 512, 'inf_count': 0}}]。非有限输出不裁剪、不重置；如发生，只保留有限前缀，不将其作为完整终点。
源数据和第五阶段所有文件前后哈希一致；未测量多轨迹并行吞吐，不宣称COMSOL加速倍数。

## 诊断与适用范围

图中温度/梯度/误差均为原始输出，不平滑。diurnal_metrics.csv给出固定24 h块的峰谷、振幅、峰时误差及相对路表的峰时滞后（1 h分辨率，不是确认时区的自然日或唯一物理相位）。
参考范围外温度、空间极值与离散梯度只是诊断，没有给定工程容许标准，不能自动判定全部非物理或验收通过。受气候驱动，不采用无源热方程能量单调衰减标准。
全年轨迹包含训练/验证区间，只是给定导出初值的全年演示，不证明跨初值或独立全年泛化。硬约束结果不替代原始模型，也不以同一测试集重新选择正式模型。
正式长轨迹完成后需结合累计/24 h误差、峰谷相位、梯度/深部漂移及8553 h诊断图进行人工分析；不预设一定稳定，不据本报告自动提出测试集调参。

本文件为自动生成的独立审核材料，需用户完成结果分析后提交ChatGPT人工审核。
