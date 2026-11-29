"""汇总第五阶段已有只读核查、全套测试及1轮流程检查，不启动正式训练。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from src.dataset import file_sha256


def main() -> None:
    """使用显式记录路径生成集中JSON/中文报告；拒绝覆盖已有报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',type=Path,required=True)
    parser.add_argument('--smoke',type=Path,required=True)
    parser.add_argument('--tests',type=Path,default=Path('results/metrics/weihai_fno_stage5_tests.xml'))
    parser.add_argument('--output',type=Path,default=Path('results/metrics/weihai_fno_stage5_validation.json'))
    args = parser.parse_args()
    for path in (args.output,args.output.with_suffix('.md')):
        if path.exists():
            raise FileExistsError(f'目标报告已存在，不覆盖：{path}')
    preflight = json.loads(args.preflight.read_text(encoding='utf-8'))
    summary = json.loads((args.smoke/'summary.json').read_text(encoding='utf-8'))
    run = json.loads((args.smoke/'run_config.json').read_text(encoding='utf-8'))
    history = json.loads((args.smoke/'history.json').read_text(encoding='utf-8'))
    snapshot = json.loads((args.smoke/'source_snapshot_manifest.json').read_text(encoding='utf-8'))
    suites = list(ET.parse(args.tests).getroot().iter('testsuite'))
    tests = {key:sum(int(s.get(key,'0')) for s in suites) for key in ('tests','failures','errors','skipped')}
    if tests['failures'] or tests['errors'] or not tests['tests']:
        raise ValueError('全套自动化测试尚未通过')
    if (run['mode']!='smoke' or summary['completed_epochs']!=1 or summary['interrupted']
        or not summary['input_hashes_unchanged'] or summary['test_set_evaluated']):
        raise ValueError('只接受完成1轮且未评价测试集的流程验证')
    if any(file_sha256(args.smoke/'source_snapshot'/p)!=h for p,h in snapshot['files'].items()):
        raise ValueError('流程验证源码快照哈希不匹配')
    if any(file_sha256(p)!=h for p,h in run['signature']['code_sha256'].items()):
        raise ValueError('流程验证后核心代码变化，须先重新审核')
    if (file_sha256(run['config']['data_path'])!=preflight['reviewed']['dataset_sha256'] or
        file_sha256(run['config']['normalization_path'])!=preflight['reviewed']['normalization_sha256']):
        raise ValueError('数据或审核归一化参数发生变化')
    result = {'stage':5,'created_utc':datetime.now(timezone.utc).isoformat(),
        'implementation_status':'formal training preparation implemented; automated checks completed',
        'manual_scientific_acceptance':'pending','formal_training_started':False,'test_set_evaluated':False,
        'stage4_report':'results/metrics/heat_benchmark_validation.json',
        'preflight_source':str(args.preflight),'preflight':preflight,
        'tests':{**tests,'command':'uv run --locked pytest --junitxml=results/metrics/weihai_fno_stage5_tests.xml',
            'xml_sha256':file_sha256(args.tests)},
        'smoke_directory':str(args.smoke),'smoke_summary':summary,'smoke_history':history,
        'configuration':run['config'],'signature':run['signature'],'snapshot':snapshot,
        'documentation':'docs/weihai_baseline.md',
        'scope':'one-step teacher forcing only; no formal training, no test evaluation, no hyperparameter search',
        'limitations':preflight['physical_evidence']['unconfirmed']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    row = history[-1]
    text = f'''# 第五阶段正式训练准备与检查报告

生成日期：2026-11-29。实现与自动检查完成；核心科研人工验收仍待完成。没有启动100轮正式训练，没有评价威海测试集。

## 第四阶段遗留处理

已新增集中报告`heat_benchmark_validation.json/md`。仅恢复原哈希一致的空.gitkeep，原28个保护路径均匹配；原始数据和best/last未变。原完成标记依然缺失，不伪造历史通过状态。科研文件缺失/哈希变化仍严格报错，历史空Git占位文件差异单独记录。Git工作区证据不能证明占位文件由谁、何时、为何删除。原定评价与实际独立分析的核心数学一致，分alpha/纯模态的额外汇总字段范围有差别，已如实说明。

## 数据与模型

- 数据形状(8762,512)，0～8761 h，深度0～3.74 m；已核查源文件、逐字段保留、原CSV查表及有限性。
- 数据SHA-256：`{preflight['reviewed']['dataset_sha256']}`。
- 归一化文件SHA-256：`{preflight['reviewed']['normalization_sha256']}`；训练统计量与第一阶段审核报告完全一致，未重新拟合。
- 气象编号[1,1,2,…,8761]，0/1 h相同，2 h用原编号2；第8762条记录不使用。
- 训练/验证/测试6132/1314/1315组，目标时刻1～6132/6133～7446/7447～8761 h；通道与分界保持不变。
- 8通道输入与1通道下一时刻标准化绝对温度，残差只由模型内部相加一次。未使用解析基准权重。
- 官方n_modes配置32，每层实数FFT保留17个非负系数；参数元素330049（608577个实标量自由度）。模型、掩码、损失权重、网络结构与既有方案一致。
- 13℃底部参考来自用户，本次源数据底温范围[13,13]℃；相对COMSOL/规定13℃的误差分别记字段，不修正输出。

## 自动化与短程验证

- 全套测试：{tests['tests']}项，失败{tests['failures']}、错误{tests['errors']}、跳过{tests['skipped']}。
- 保留既有数据预处理、对齐、归一化、FNO、手算损失、CPU及可用CUDA恢复检查。新增合成评价端到端验证、SMA/AC及源掩码选取、底温双参考、末批次、确定性典型选样、原数据保护分类、签名错配停止及独立计时手算。
- 新增耗时/显存属于非确定性观测量，不要求恢复前后逐位相等；所有损失、误差、学习率及模型/优化器状态的原严格比较保留，没有放宽科研容差。
- 发现的GBK命令帮助字符兼容问题已修正。测试读取中文JSON明确UTF-8；测试输出限定临时目录。
- 真实数据1轮CUDA流程验证：`{args.smoke}`；训练综合Loss={row['train_loss_total']:.10g}，验证综合Loss={row['val_loss_total']:.10g}，验证全场RMSE={row['val_global_rmse_k']:.10g} K温差。
- 总耗时{summary['session_wall_seconds']:.2f}秒；峰值分配{summary['gpu_peak_allocated_bytes']/2**20:.2f} MiB；GPU为{summary['gpu_name']}。
- 源码、锁文件、配置快照及best/last、CSV/JSON/TensorBoard和曲线均保存；本次流程验证不是正式模型结果，未进行威海测试评价。

## 修改范围与执行

新增`src/preflight.py`、`src/evaluate.py`、`tests/test_formal_evaluation.py`、第四/五阶段报告汇总脚本及`docs/weihai_baseline.md`。修改train/losses仅补充日志、源码快照、严格共享签名及底温评价字段；fno_official、dataset、normalization和源NPZ不变。配置输出根改为results/fno，物理及优化超参数保持要求。更新已有恢复测试以区分非确定性性能观测，科学数值相等要求未改变。

完整训练、TensorBoard、中断恢复及最佳模型独立测试命令见`docs/weihai_baseline.md`。正式训练由用户独立终端启动，Codex不轮询；训练结束再由用户通知分析。新代码签名与旧第三/四阶段Checkpoint不同，不静默恢复旧版本权重。

## 待确认与局限

COMSOL区间内部气象插值未确认；瞬态求解设置来自用户说明，未检查原求解器配置。NPZ只记录SMA4 cm+AC合计14 cm，无法独立验证6/8 cm子层材料属性；不新增界面、不改变源掩码。当前仅准备拟合原固定结构数据，不把上述待确认项标为已验证。正式训练与测试评价结果尚无，不能宣称路面预测精度或科学验收通过。
'''
    with args.output.with_suffix('.md').open('x',encoding='utf-8') as stream:
        stream.write(text)
    print(args.output)


if __name__ == '__main__':
    main()
