"""按用户2026-11-30授权覆盖全年发散图，只改变显示坐标/色标。

温度及带符号量使用symlog保留负值/零；近零线性阈值分别为1 degC
和0.01 K温差，只是显示参数，不是数据变换或物理容许标准。
读取已保存NPZ/CSV，不调用模型，不修改预测、统计、旧报告和源码快照。
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import SymmetricalLogLocator, NullLocator
import numpy as np
import yaml

from src import rollout_plots

RUN = Path(__file__).resolve().parent.parent
CASE = 'E6_6_s0'
NAMES = {'temperature_full.png','bottom_and_deep_drift.png','bottom_correction.png',
    'depth_rmse_scatter_full.png','depth_rmse_scatter_asphalt.png',
    'heatmap_full_raw.png','heatmap_full_bottom_bc.png',
    'heatmap_asphalt_raw.png','heatmap_asphalt_bottom_bc.png'}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def symlog_axis(ax: plt.Axes,threshold: float) -> None:
    ax.set_yscale('symlog',linthresh=threshold,base=10)
    ax.set_ylabel(ax.get_ylabel()+' [symlog]')
    ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10,linthresh=threshold))
    ax.yaxis.get_major_locator().set_params(numticks=11)
    # 巨大动态范围下±阈值刻度会挤在0旁，保留0及远离线性区的主刻度。
    low,high = ax.get_ylim()
    ax.set_yticks([v for v in ax.get_yticks() if low<=v<=high and (v==0 or abs(v)>threshold*100)])
    ax.yaxis.set_minor_locator(NullLocator())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite',action='store_true',help='显式允许仅覆盖指定PNG')
    args = parser.parse_args()
    if not args.overwrite:
        parser.error('本任务覆盖已有图片，必须显式提供--overwrite')
    root = Path.cwd().resolve()
    assert RUN.is_relative_to(root/'results')
    destination = RUN/'figures'/CASE
    targets = [destination/n for n in sorted(NAMES)]+[RUN/'figures'/'E6-6_error_curves.png']
    assert all(p.is_file() and p.resolve().is_relative_to(RUN) for p in targets)
    report_path = RUN/'review_20261129'/'log_axes_update_20261130.json'
    previous = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else None
    originals = {str(p.relative_to(RUN)):sha(p) for p in RUN.rglob('*') if p.is_file() and p not in targets and p!=report_path}
    before = {str(p.relative_to(RUN)):sha(p) for p in targets}
    c = yaml.safe_load((RUN/'rollout_config.yaml').read_text(encoding='utf-8'))
    sources = {**c['source_hashes'],**c['rollout_code_hashes']}
    for name,h in sources.items(): assert sha(Path(name))==h, name
    written = []

    def save_selected(fig: plt.Figure,path: Path) -> None:
        name = path.name
        if name not in NAMES:
            plt.close(fig)
            return
        if name.startswith('heatmap_'):
            # 同一张图参考与预测保留原来共同vmin/vmax，并使用同一symlog阈值。
            panels = [ax for ax in fig.axes if ax.images]
            for i,ax in enumerate(panels):
                threshold = .01 if i==2 else 1.
                im = ax.images[0]
                low,high = im.get_clim()
                im.set_norm(SymLogNorm(linthresh=threshold,base=10,vmin=low,vmax=high))
                bar = im.colorbar
                bar.locator = SymmetricalLogLocator(base=10,linthresh=threshold)
                bar.locator.set_params(numticks=9)
                bar.update_ticks()
                bar.set_ticks([v for v in bar.get_ticks() if low<=v<=high and (v==0 or abs(v)>threshold*100)])
                bar.ax.yaxis.set_minor_locator(NullLocator())
                ax.set_title(ax.get_title()+'\n(symlog color scale)',fontsize=10)
        elif name.startswith('depth_rmse_scatter_'):
            symlog_axis(fig.axes[0],.01)  # 持续性基线底部RMSE为0，不丢弃零。
            symlog_axis(fig.axes[1],1.)   # 预测温度含负值，参考横轴仍是原degC。
        else:
            for i,ax in enumerate(fig.axes):
                threshold = 1. if name=='temperature_full.png' or i==0 else .01
                symlog_axis(ax,threshold)
        fig.tight_layout()
        target = destination/name
        fig.savefig(target,dpi=140)
        plt.close(fig)
        written.append(target)

    case = next(x for x in c['cases'] if x['case_id']==CASE)
    with np.load(RUN/'rollout_predictions.npz',allow_pickle=False) as z:
        time_h,depth = z[f'{CASE}_time_h'],z['depth_m']
        reference = z[f'{CASE}_reference_deg_c']
        predictions = {m:z[f'{CASE}_{m}_prediction_deg_c'] for m in ('persistence','raw','bottom_bc')}
        weather = {k:z[f'{CASE}_{k}'] for k in ('air_temperature','wind_speed','solar_radiation')}
        traces = {m:(z[f'{CASE}_{m}_raw_bottom_deg_c'],z[f'{CASE}_{m}_bottom_correction_k']) for m in ('raw','bottom_bc')}
        # 仅临时创建plot_case需要的空目录；所有非目标图直接关闭，不写盘。
        with tempfile.TemporaryDirectory(prefix='temperature-field-log-figures-') as temporary:
            scratch = Path(temporary).resolve()
            assert scratch.parent==Path(tempfile.gettempdir()).resolve()
            original_save = rollout_plots.save
            rollout_plots.save = save_selected
            try:
                rollout_plots.plot_case(scratch,case,time_h,depth,reference,predictions,
                    z['teacher_forcing_available_time_h'],z['teacher_forcing_available_prediction_deg_c'],
                    weather,bottom_traces=traces,soil_mask=z['layer_id']==4,asphalt_mask=z['asphalt_mask'])
            finally:
                rollout_plots.save = original_save

    # 同一全年实验的四幅RMSE汇总面板在父目录，同步切换对数纵轴。
    with (RUN/'time_metrics.csv').open(encoding='utf-8',newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['case_id']==CASE and r['method'] in ('raw','bottom_bc')]
    fig,axes = plt.subplots(2,2,figsize=(12,7))
    keys = ('global_rmse_k','asphalt_rmse_k','cumulative_global_rmse_k','rolling24_global_rmse_k')
    titles = ('Full-field per-time RMSE','Asphalt per-time RMSE','Cumulative pooled RMSE','Trailing complete 24 h RMSE')
    for ax,key,title in zip(axes.ravel(),keys,titles,strict=True):
        for method in ('raw','bottom_bc'):
            valid = [r for r in rows if r['method']==method and r[key]!='']
            values = np.array([float(r[key]) for r in valid])
            assert np.all(values>0)  # 普通log用于严格为正的RMSE，不修改原值。
            ax.plot([int(r['step']) for r in valid],values,label=rollout_plots.LABELS[method],
                color=rollout_plots.COLORS[method],linestyle='-' if method=='raw' else '--')
        ax.set_yscale('log')
        ax.set(xlabel='Autonomous step (h)',ylabel='RMSE (K difference; log scale)',title=title)
        ax.legend(fontsize=7)
        ax.grid(alpha=.25)
    fig.suptitle('E6-6: finite prefixes only; 8761 h not reached',fontsize=11)
    fig.tight_layout()
    target = RUN/'figures'/'E6-6_error_curves.png'
    fig.savefig(target,dpi=140); plt.close(fig); written.append(target)

    assert set(written)==set(targets)
    for name,h in originals.items(): assert sha(RUN/name)==h, name
    for name,h in sources.items(): assert sha(Path(name))==h, name
    result = {'date':'2026-11-30','authorization':'user explicitly requested logarithmic displays and direct PNG overwrite',
        'only_display_changed':True,'model_forward_or_training_performed':False,
        'non_target_run_files_unchanged':len(originals),'protected_sources_match':True,
        'thresholds_display_only':{'signed_temperature_deg_c':1.,'signed_error_and_zero_rmse_k':.01},
        'heatmap_reference_prediction_same_norm_and_limits':True,
        'before_sha256':before,'after_sha256':{str(p.relative_to(RUN)):sha(p) for p in targets},
        'command':'uv run --locked python results/experiments/rollout/rollout_20261129_162841_e8a08df2/review_20261129/replot_log_axes.py --overwrite',
        'historical_integrity_note':'Old review hashes retain the original PNG hashes; this record explains the explicitly authorized replacements.',
        'previous_display_update':previous,'tick_layout':'Avoid overlapping near-zero tick labels; no data points removed'}
    with report_path.open('w' if previous else 'x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({'overwritten_png_count':len(written),'non_target_files_unchanged':len(originals),
        'record':str(report_path)},ensure_ascii=True))


if __name__=='__main__':
    main()
