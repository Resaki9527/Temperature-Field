"""冻结模型的独立训练后分析；不补造benchmark_result，不改变原保护检查。

从项目根目录以uv运行此文件。只新建分析目录，不更新权重、不训练、不调参。
所有误差均在反标准化后的无量纲原尺度计算。
"""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from experiments.heat_equation import (
    HeatConfig, HeatDataset, HeatNormalizer, OfficialFNO1d, FNOConfig,
    analytic_temperature, configure_randomness, create_run_directory, errors,
    file_sha256, load_data, plot_evaluation, rollout, training_signature, verify_analytic,
)


def main() -> None:
    """核验数据/签名/Checkpoint后，按预定方案评价15条测试轨迹。"""
    started = perf_counter()
    run = Path(__file__).resolve().parent
    metadata = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'completed' and not summary['interrupted']
    raw_config = metadata['config'].copy()
    for key in ('n_modes', 'split_counts', 'coefficient_range', 'alpha_range'):
        raw_config[key] = tuple(raw_config[key])
    config = HeatConfig(**raw_config)
    config.validate()
    data_path = Path(metadata['data_path'])
    generation = json.loads((data_path.parent/'generation.json').read_text(encoding='utf-8'))
    baseline = generation['protected_weihai_hashes']
    before = {p: file_sha256(p) if Path(p).is_file() else None for p in baseline}
    differences = {p: {'expected': h, 'actual': before[p]} for p, h in baseline.items() if before[p] != h}
    # 本次已核实的异常单独报告；不把它改写成全量保护检查通过。
    assert set(differences) == {'data\\processed\\.gitkeep'}
    assert differences['data\\processed\\.gitkeep']['actual'] is None
    data = load_data(data_path)
    analytic_checks = verify_analytic(data)
    norm = HeatNormalizer.fit(data)
    configure_randomness(config.seed)
    model = OfficialFNO1d(FNOConfig(in_channels=3, n_modes=config.n_modes,
        hidden_channels=config.hidden_channels, n_layers=config.n_layers))
    signature = training_signature(config, data_path, norm, model, 'train', 8)
    assert signature == metadata['signature']
    hashes = {name: file_sha256(run/name) for name in ('best.pt', 'last.pt')}
    best = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
    last = torch.load(run/'last.pt', map_location='cpu', weights_only=True)
    history = json.loads((run/'history.json').read_text(encoding='utf-8'))
    selected = min(history, key=lambda row: row['val_loss_total'])
    assert best['signature'] == last['signature'] == signature
    assert best['epoch'] == summary['best_epoch'] == selected['epoch']
    assert last['epoch'] == summary['completed_epochs'] == len(history) == 100
    assert best['history'] == history[:best['epoch']] and last['history'] == history
    assert selected['val_loss_total'] == summary['best_validation_loss']
    assert all(torch.isfinite(v).all() for v in best['model'].values())
    for key in ('optimizer', 'scheduler', 'rng', 'selection'):
        assert key in best and key in last
    device = torch.device(config.device)
    model.load_state_dict(best['model'], strict=True)
    model.to(device).eval()
    ids = data['test_ids']
    truth, alpha, z, time = data['temperature'][ids], data['alpha'][ids], data['z'], data['time']
    teacher = np.empty_like(truth[:, 1:])
    offset = 0
    with torch.no_grad():
        for batch in DataLoader(HeatDataset(data, norm, 'test'), batch_size=config.batch_size, shuffle=False):
            predicted = norm.inverse(model(batch['input'].to(device))[:, 0].cpu().numpy().astype(np.float64))
            teacher.reshape(-1, len(z))[offset:offset+len(predicted)] = predicted
            offset += len(predicted)
    assert offset == 1500
    prediction = rollout(model, truth[:, 0], alpha, z, norm, 100, device)
    persistence = np.repeat(truth[:, :1], 101, axis=1)
    for array in (teacher, prediction, truth):
        assert np.isfinite(array).all()
    sine = np.sin(z[:, None]*np.arange(1, 6)[None, :]*np.pi)
    modes_pred = 2*np.trapezoid(prediction[:, :, :, None]*sine[None, None], z, axis=2)
    modes_true = data['coefficients'][ids, None, :]*np.exp(-alpha[:, None, None]*time[None, :, None]*(np.arange(1, 6)*np.pi)**2)
    energy_true = .25*np.sum(modes_true**2, axis=-1)
    energy_pred = .5*np.trapezoid(prediction**2, z, axis=-1)
    energy_base = .5*np.trapezoid(persistence**2, z, axis=-1)
    horizons = {str(h): {'terminal': errors(prediction[:, h], truth[:, h]),
        'cumulative_steps_1_to_h': errors(prediction[:, 1:h+1], truth[:, 1:h+1]),
        'persistence_terminal': errors(persistence[:, h], truth[:, h])} for h in (10, 50, 100)}
    probe_alpha = np.tile([.01, .055, .1], 5)
    probe_truth = analytic_temperature(np.repeat(np.eye(5), 3, axis=0), probe_alpha, time, z)
    probe_pred = rollout(model, probe_truth[:, 0], probe_alpha, z, norm, 100, device)
    assert np.isfinite(probe_pred).all()
    per_alpha = []
    for low, high in ((.01, .04), (.04, .07), (.07, .100000000001)):
        mask = (alpha >= low) & (alpha < high)
        per_alpha.append({'range': [low, min(high, .1)], 'count': int(mask.sum()),
            'terminal_100': errors(prediction[mask, 100], truth[mask, 100]) if mask.any() else None})
    result = {'units': '1', 'selected_epoch': best['epoch'], 'checkpoint_sha256': hashes,
        'training_summary': summary, 'checkpoint_and_selection_audit': 'passed',
        'analytic_checks': analytic_checks, 'original_completion_marker_present': (run/'benchmark_result.json').exists(),
        'original_protected_check_passed': False, 'protected_baseline_differences': differences,
        'present_protected_files_match_baseline': True, 'test_trajectory_ids': ids.tolist(),
        'single_step': errors(teacher, truth[:, 1:]),
        'single_step_persistence': errors(truth[:, :-1], truth[:, 1:]), 'rollout_horizons': horizons,
        'boundaries': {'left_mae': float(np.abs(prediction[:, 1:, 0]).mean()),
            'right_mae': float(np.abs(prediction[:, 1:, -1]).mean()),
            'maximum_absolute': float(np.abs(prediction[:, 1:, [0, -1]]).max())},
        'energy': {'prediction_vs_analytic': errors(energy_pred[:, 1:], energy_true[:, 1:]),
            'persistence_vs_analytic': errors(energy_base[:, 1:], energy_true[:, 1:]),
            'increasing_transition_count': int((np.diff(energy_pred, axis=1)>1e-12).sum()),
            'largest_increase': float(np.diff(energy_pred, axis=1).max())},
        'modal_projection': {str(n+1): errors(modes_pred[:, 1:, n], modes_true[:, 1:, n]) for n in range(5)},
        'conditional_alpha': per_alpha,
        'pure_mode_diagnostic_probes': [{'mode': i//3+1, 'alpha': float(probe_alpha[i]),
            'terminal_100': errors(probe_pred[i, 100], probe_truth[i, 100])} for i in range(15)],
        'autoreg_truth_usage': 'initial state only; no boundary or energy correction',
        'test_used_for_tuning': False, 'manual_scientific_acceptance': 'pending'}
    directory = create_run_directory(run/'posthoc_analysis', 'test')
    np.savez_compressed(directory/'predictions.npz', time=time, z=z, test_ids=ids, truth=truth,
        prediction=prediction, teacher_forced=teacher, persistence=persistence,
        modal_truth=modes_true, modal_prediction=modes_pred, energy_truth=energy_true, energy_prediction=energy_pred)
    plot_evaluation(directory, time, z, truth, prediction, persistence, modes_true, modes_pred)
    with (directory/'trajectory_errors.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['trajectory_id', 'alpha', 'rmse_step10', 'rmse_step50', 'rmse_step100'])
        for i, trajectory in enumerate(ids):
            writer.writerow([int(trajectory), float(alpha[i]), *[errors(prediction[i, h], truth[i, h])['rmse'] for h in (10, 50, 100)]])
    assert all((file_sha256(p) if Path(p).is_file() else None) == h for p, h in before.items())
    assert all(file_sha256(run/name) == h for name, h in hashes.items())
    result['files_unchanged_during_analysis'] = True
    result['analysis_seconds'] = perf_counter()-started
    (directory/'evaluation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'output': str(directory), 'single_step': result['single_step'], 'horizons': horizons,
        'boundaries': result['boundaries'], 'energy': result['energy']}, indent=2))


if __name__ == '__main__':
    main()
