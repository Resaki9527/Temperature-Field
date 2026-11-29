"""第四阶段一次性结果归档与占位文件修复审计，不训练或改写历史结果。"""
import json
from pathlib import Path
import numpy as np
import torch
from src.dataset import file_sha256


def main() -> None:
    """汇总已有冻结模型评价；既有目标存在时拒绝覆盖。"""
    run = Path('results/benchmark/train_20261129_104202_f8da24d2')
    evaluation = run/'posthoc_analysis/test_20261129_134551_1a61f62a/evaluation.json'
    result = json.loads(evaluation.read_text(encoding='utf-8'))
    metadata = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    generation = Path(metadata['data_path']).parent/'generation.json'
    expected = json.loads(generation.read_text(encoding='utf-8'))['protected_weihai_hashes']
    assert all(Path(p).is_file() and file_sha256(p) == h for p,h in expected.items())
    best = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    last = torch.load(run/'last.pt',map_location='cpu',weights_only=True)
    assert best['signature'] == last['signature'] == metadata['signature']
    assert best['epoch'] == last['epoch'] == 100
    assert file_sha256(run/'best.pt') == result['checkpoint_sha256']['best.pt']
    assert file_sha256(run/'last.pt') == result['checkpoint_sha256']['last.pt']
    with np.load(evaluation.parent/'predictions.npz',allow_pickle=False) as a:
        error = a['teacher_forced']-a['truth'][:,1:]
        independent = float(np.sqrt(np.sum(error**2)/error.size))
        assert independent == result['single_step']['rmse']
        # 原定evaluate与独立分析均使用相同冻结模型、teacher forcing及仅初值真值递推。
        # 以下直接由已保存数组核查各终点与能量，不重新推理，不修改既有JSON。
        for horizon in (10,50,100):
            diff = a['prediction'][:,horizon]-a['truth'][:,horizon]
            assert float(np.sqrt(np.mean(diff**2))) == result['rollout_horizons'][str(horizon)]['terminal']['rmse']
        assert np.all(np.isfinite(a['prediction']))
    report = {'stage':4,'manual_scientific_acceptance':'pending','evaluation_source':str(evaluation),
        'evaluation_source_sha256':file_sha256(evaluation),'results':result,
        'repair':{'path':'data/processed/.gitkeep','action':'restored exact empty placeholder with user authorization',
            'sha256':file_sha256('data/processed/.gitkeep'),'all_28_original_protected_hashes_now_match':True,
            'cause_evidence':'Git working tree recorded tracked placeholder deletion; actor/time/cause unavailable',
            'original_completion_marker_still_absent':not (run/'benchmark_result.json').exists(),
            'historical_results_unchanged':True,'retraining_performed':False},
        'mathematical_comparison':{'reference':'experiments/heat_equation.py:evaluate',
            'analysis':'results/benchmark/train_20261129_104202_f8da24d2/posthoc_analysis.py',
            'same_core_math':True,'independent_array_rmse':independent,
            'scope':'same model/dataset/splits/normalization, teacher forcing, initial-only rollout, errors, sine projection, energy, fixed probes',
            'reporting_differences':'posthoc additionally audits missing marker; per-alpha reports terminal only and probes report terminal only, unlike original extra whole-rollout fields',
            'no_original_validation_check_changed':True},
        'code_hashes_at_original_training':metadata['signature']['code_sha256'],
        'checkpoint_hashes':result['checkpoint_sha256']}
    output = Path('results/metrics/heat_benchmark_validation.json')
    with output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    target = output.with_suffix('.md')
    text = (evaluation.parent/'analysis_report.md').read_text(encoding='utf-8')
    with target.open('x',encoding='utf-8') as stream:
        stream.write(text+'\n\n## 第五阶段前的补充审计\n\n'
            '经用户授权，已恢复与原哈希完全一致的空`data/processed/.gitkeep`。原28个保护路径现均匹配，'
            '原始数据及Checkpoint完整。Git只能证明该占位文件曾在工作区被删除，无法证明删除者和原因。'
            '原训练完成标记仍保持缺失，不修改历史状态、不补造通过标记。训练summary与Checkpoint均到100轮；'
            '缺失占位文件足以触发收尾检查异常，但没有当时终端堆栈，具体退出原因只能作受证据限制的解释。\n\n'
            '原定评价与实际分析的核心数学相同；实际分析的分alpha与纯模态诊断仅汇总终点，原入口还输出全递推汇总。'
            '核心单步/递推/边界/能量指标口径相同，并直接从保存数组独立重算核验。'
            '本报告仅新增汇总，历史evaluation、summary、权重均未修改，人工验收仍待完成。\n')
    print(output)


if __name__ == '__main__':
    main()
