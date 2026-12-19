"""第六阶段事后独立复核；不加载模型，不重跑预测，不改写原实验。

输入温度degC、时间h、深度m；误差为K温差。全轨迹统计排除初始行。
本脚本用NumPy直接核算保存的数组，不调用生产评价函数。
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
ROOT = Path.cwd()


def sha(path: Path) -> str:
    """只读流式SHA-256。"""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def stats(delta: np.ndarray) -> dict:
    """直接按全部误差元素计算；不平均各时刻RMSE。"""
    d = np.asarray(delta, dtype=np.float64).ravel()
    a = np.abs(d)
    return dict(rmse_k=float(np.sqrt(np.dot(d,d)/d.size)), mae_k=float(a.sum()/d.size),
        bias_k=float(d.sum()/d.size), max_absolute_error_k=float(a.max()), elements=d.size,
        p95_absolute_k=float(np.percentile(a,95)), p99_absolute_k=float(np.percentile(a,99)))


def write_new(path: Path, value: dict) -> None:
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def main() -> None:
    started = time.perf_counter()
    if (OUT/'independent_review.json').exists():
        raise FileExistsError('拒绝覆盖已有独立复核报告')
    originals = {str(p.relative_to(ROOT)):sha(p) for p in RUN.rglob('*') if p.is_file() and OUT not in p.parents}
    c = yaml.safe_load((RUN/'rollout_config.yaml').read_text(encoding='utf-8'))
    e = json.loads((RUN/'rollout_evaluation.json').read_text(encoding='utf-8'))
    timing = json.loads((RUN/'timing_report.json').read_text(encoding='utf-8'))
    index = json.loads((RUN/'prediction_index.json').read_text(encoding='utf-8'))
    for name, h in {**c['source_hashes'], **c['rollout_code_hashes']}.items():
        assert sha(Path(name)) == h, name
    for item in index:
        assert sha(RUN/item['path']) == item['sha256']
    source = Path(c['settings']['trained_run'])/'run_config.json'
    meta = json.loads(source.read_text(encoding='utf-8'))
    with np.load(meta['config']['data_path'],allow_pickle=False) as z:
        source_arrays = {k:z[k] for k in ('temperature','time','depth','asphalt_mask','layer_id','weather_time_index',
            'air_temperature','wind_speed','solar_radiation')}
    regions = {'global':np.ones(512,dtype=bool),'asphalt':source_arrays['asphalt_mask'],
        'SMA':source_arrays['layer_id']==0,'AC':source_arrays['layer_id']==1,
        'surface':np.arange(512)==0,'bottom':np.arange(512)==511,'soil':source_arrays['layer_id']==4}
    depth = source_arrays['depth']
    checks = 0
    completed = []
    detail = {}
    annual_curves = {}
    with np.load(RUN/'rollout_predictions.npz',allow_pickle=False) as saved:
        numeric = 0
        for key in saved.files:
            a = saved[key]
            if a.dtype.kind in 'biufc':
                assert np.isfinite(a).all(), key
                numeric += 1
        for case in c['cases']:
            case_id,s,h = case['case_id'],case['start_h'],case['steps']
            ref = saved[f'{case_id}_reference_deg_c']
            assert np.array_equal(ref,source_arrays['temperature'][s:s+h+1])
            assert np.array_equal(saved[f'{case_id}_time_h'],source_arrays['time'][s:s+h+1])
            for variable in ('weather_time_index','air_temperature','wind_speed','solar_radiation'):
                assert np.array_equal(saved[f'{case_id}_{variable}'],source_arrays[variable][s:s+h+1])
            assert np.array_equal(saved[f'{case_id}_initial_temperature_deg_c'],ref[0])
        for item in e['trajectories']:
            case_id,method = item['case_id'],item['method']
            pred = saved[f'{case_id}_{method}_prediction_deg_c']
            ref = saved[f'{case_id}_reference_deg_c'][:len(pred)]
            d = pred[1:]-ref[1:]
            assert np.array_equal(pred[0],ref[0])
            assert np.array_equal(saved[f'{case_id}_{method}_error_k'],pred-ref)
            for region, mask in regions.items():
                actual = stats(d[:,mask])
                expected = item['metrics']['regions'][region]['whole_trajectory']
                for k,v in actual.items():
                    # 独立dot/percentile与生产mean/quantile的浮点运算顺序可不同。
                    assert np.isclose(v,expected[k],rtol=1e-12,atol=1e-12), (case_id,method,region,k)
                    checks += 1
            if method in ('raw','bottom_bc'):
                completed.append({'case_id':case_id,'method':method,'completed_steps':len(pred)-1,
                    'requested_steps':item['requested_steps'],'failure':item['failure']})
            if item['experiment'] in ('E6-5','E6-6') and method in ('raw','bottom_bc','teacher_forcing'):
                rms = np.sqrt(np.mean(d*d,axis=1))
                item_detail = {'regions':{k:stats(d[:,m]) for k,m in regions.items()},
                    'soil_fraction_of_total_squared_error':float(np.square(d[:,regions['soil']]).sum()/np.square(d).sum()),
                    'temperature_range_deg_c':[float(pred[1:].min()),float(pred[1:].max())],
                    'first24_global_rmse_k':stats(d[:24])['rmse_k'],'last24_global_rmse_k':stats(d[-24:])['rmse_k'],
                    'known_8553':item.get('known_8553_diagnostic'),
                    'spatial_extrema':item['metrics']['spatial_extrema_count'],
                    'asphalt_gradient':item['metrics']['asphalt_gradient'],
                    'maximum_error':item['metrics']['maximum_error_location']}
                if item['experiment']=='E6-6':
                    # 以下仅是记录首次越过诊断刻度的时刻，不是工程验收阈值。
                    item_detail['first_time_per_time_global_rmse_exceeds_diagnostic_k'] = {
                        str(v):int(np.flatnonzero(rms>v)[0])+1 if (rms>v).any() else None for v in (1,5,10,100,1000)}
                    item_detail['selected_prefixes'] = {str(k):{'global':stats(d[:k]),'asphalt':stats(d[:k,regions['asphalt']])}
                        for k in (24,72,168,720,1315,2000,3000,4000,4500,5000) if k<=len(d)}
                    annual_curves[method] = rms
                else:
                    phase = []
                    for j in (0,3,14,24):
                        amplitudes, peaks, ref_amplitudes = [],[],[]
                        for i in range(1,len(pred)-23,24):
                            p,r = pred[i:i+24,j],ref[i:i+24,j]
                            amplitudes.append(float(np.ptp(p)-np.ptp(r)))
                            peaks.append(int(np.argmax(p)-np.argmax(r)))
                            ref_amplitudes.append(float(np.ptp(r)))
                        phase.append({'depth_m':float(depth[j]),'complete_24h_blocks':len(peaks),
                            'amplitude_bias_k':float(np.mean(amplitudes)), 'amplitude_mae_k':float(np.mean(np.abs(amplitudes))),
                            'reference_mean_amplitude_k':float(np.mean(ref_amplitudes)),
                            'peak_time_mae_h':float(np.mean(np.abs(peaks))), 'peak_within_1h_fraction':float(np.mean(np.abs(peaks)<=1))})
                    item_detail['daily_features'] = phase
                    rows = []
                    for start in range(0,len(d),168):
                        row = {'first_target_h':7447+start,'last_target_h':min(8761,7446+start+168)}
                        row.update({k:stats(d[start:start+168,m])['rmse_k'] for k,m in regions.items()})
                        rows.append(row)
                    item_detail['chronological_blocks_up_to_168h'] = rows
                detail[f"{item['experiment']}_{method}"] = item_detail
    # 图表仅对保存的逐时刻结果作图，不平滑、不改动预测。
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    for method in ('raw','bottom_bc'):
        rows = sorted((r for r in e['horizon_summary'] if r['method']==method and r['region']=='global' and r['experiment']!='E6-6'),key=lambda r:r['horizon_h'])
        for ax,region in zip(axes,('global','asphalt')):
            rs = [next(x for x in e['horizon_summary'] if x['experiment']==r['experiment'] and x['method']==method and x['region']==region) for r in rows]
            ax.errorbar([r['horizon_h'] for r in rs],[r['whole_rmse_mean_k'] for r in rs],
                yerr=[r['whole_rmse_std_k'] for r in rs],marker='o',label=method)
            ax.set(xlabel='Requested horizon (h)',ylabel=f'{region} whole-trajectory RMSE (K)',title='Declared starts: mean / population SD')
            ax.legend()
    fig.tight_layout(); fig.savefig(OUT/'horizon_review.png',dpi=150); plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(12,4))
    for method, rms in annual_curves.items():
        for ax in axes:
            ax.semilogy(np.arange(1,len(rms)+1),rms,label=f'{method}: finite prefix only')
        axes[0].set(xlabel='Simulation time (h)',ylabel='Per-time global RMSE (K)',title='Annual attempt: onset of divergence')
        axes[0].set_xlim(0,4800); axes[0].set_ylim(.01,1e3)
        axes[1].set(xlabel='Simulation time (h)',ylabel='Per-time global RMSE (K)',title='All saved finite states; requested 8761 h NOT reached')
    for ax in axes: ax.legend(fontsize=7); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT/'annual_failure_review.png',dpi=150); plt.close(fig)
    for name,h in originals.items(): assert sha(Path(name))==h, name
    for name,h in {**c['source_hashes'],**c['rollout_code_hashes']}.items(): assert sha(Path(name))==h, name
    result = {'source_run':str(RUN.relative_to(ROOT)),'scientific_acceptance':'pending human review',
        'no_training_or_model_forward_performed':True,'protected_sources_current_hashes_match':True,
        'protected_source_file_count':len(c['source_hashes']),'original_run_files_unchanged_during_review':True,
        'original_run_hashes':originals,'rollout_code_matches_run_snapshot':True,
        'numeric_npz_arrays_finite':numeric,'independent_scalar_metric_checks':checks,
        'completed_predictions':completed,'details':detail,'timing':timing,
        'fixed_horizon_summary':e['horizon_summary'],'preflight':e['preflight'],
        'interpretation_notes':['Annual finite-prefix metrics are not full-year metrics',
            'Raw vs BC finite prefixes of different lengths cannot be directly ranked',
            'Crossing times are diagnostics, not acceptance thresholds',
            'Peak-time estimates use 24 h blocks and 1 h resolution, not unique phase estimates',
            'Year includes train/validation; different starts and forcing confound causal claims',
            'Physical causes of instability are not established by these observations'],
        'script_sha256':sha(Path(__file__)),'review_seconds':time.perf_counter()-started}
    write_new(OUT/'independent_review.json', result)
    print(json.dumps({'scalar_checks':checks,'finite_numeric_arrays':numeric,'protected_sources':len(c['source_hashes']),
        'unchanged_run_files':len(originals),'output':str(OUT),'review_seconds':result['review_seconds']},ensure_ascii=True))
    for k,v in detail.items():
        print(k,json.dumps({x:y for x,y in v.items() if x not in ('regions','chronological_blocks_up_to_168h','selected_prefixes')},ensure_ascii=True))
        if 'selected_prefixes' in v:
            print('PREFIXES',k,{h:round(x['global']['rmse_k'],5) for h,x in v['selected_prefixes'].items()})


if __name__=='__main__':
    main()
