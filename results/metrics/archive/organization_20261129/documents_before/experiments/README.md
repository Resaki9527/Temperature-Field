# 实验记录

每个实验记录研究问题、配置、数据来源及划分、随机种子、代码版本、依赖版本、评价指标及单位，以及对应的 results 输出路径。解析热传导基准已完成训练和冻结评价；威海实际路面尚未开展正式训练。

`verify_fno_official.py` 是第二阶段可复跑的模型接口验证入口，不是训练脚本。运行 `uv run --locked python -m experiments.verify_fno_official --real-batch`：合成数据独立验证及一次优化器更新检查，另取真实训练Batch仅做前反向；不优化真实数据，不保存权重，不迭代验证/测试DataLoader。结果默认写入 `results/metrics/weihai_fno_model_validation.json`，已有文件需显式添加 `--overwrite`。详细方法见 `docs/fno_model.md`。

`fno_baseline.yaml` 是第三阶段暂定训练配置，100 Epoch不自动执行。`uv run --locked python -m src.train` 默认仅2 Epoch smoke，显式 `--mode overfit --overfit-samples 8 --epochs 200` 检查固定子集可优化性，`--mode smoke --epochs 1` 检查完整流程；输出独立存入 `results/experiments/smoke_tests/`。恢复在新目录重放完整Checkpoint历史，父实验保留。损失、指标单位及命令见 `docs/fno_training.md`，没有使用测试集调参或开展超参数搜索。

`heat_equation.py` / `heat_benchmark.yaml` 为第四阶段独立解析热传导基准，全部变量无量纲，默认100条轨迹按70/15/15分组。先prepare、overfit、smoke，通过后train，完成模型选择后evaluate。基准允许完整训练，路面仍不开展正式训练；输出仅位于results/benchmark。三通道模型复用官方FNO和通用训练引擎，不手写傅里叶卷积，不强制修正预测边界。

第五阶段沿用`fno_baseline.yaml`，新版输出根为`results/fno/`，正式运行由用户显式`--mode train`启动，默认仍为短程smoke。`src/preflight.py`只读检查，`src/evaluate.py`只接受已完成正式运行的冻结最佳权重。完整PowerShell命令见`docs/weihai_baseline.md`。`audit_heat_benchmark.py`与`verify_weihai_stage5.py`只汇总已有检查产物，不训练；默认拒绝覆盖集中报告。
