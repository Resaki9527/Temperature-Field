"""冻结raw轨迹的补充动态诊断；只作描述，不臆造工程发散阈值。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from src.dataset import file_sha256
from src.train import write_json


def main() -> None:
    """输入独立验收目录，新增动态JSON和全年细节图；已有目标则拒绝覆盖。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',type=Path,required=True)
    args=parser.parse_args(); root=args.review
    if (root/'dynamics.json').exists(): raise FileExistsError('动态诊断已存在')
    comparison=json.loads((root/'comparison.json').read_text(encoding='utf-8'))
    with np.load('data/processed/weihai/dataset_512.npz',allow_pickle=False) as f:
        truth=f['temperature']; asphalt=f['asphalt_mask']
    diagnostics={}; stored={}
    configs={}
    for label,key in [('PINO','new_run'),('FNO','old_run')]:
        run=Path(comparison[key]); config=yaml.safe_load((run/'rollout_config.yaml').read_text(encoding='utf-8'))
        configs[label]=config
        record=next(r for r in json.loads((run/'prediction_index.json').read_text(encoding='utf-8')) if r['steps']==8761 and r['method']=='raw')
        norm=config['normalization']['statistics']['temperature']
        path=run/record['path']
        if file_sha256(path)!=record['sha256']: raise ValueError('年度分片哈希不符')
        with np.load(path,allow_pickle=False) as f: p=f['temperature_normalized'].astype(np.float64)*norm['std']+norm['mean']
        n=len(p)-1; e=p[1:]-truth[1:n+1]
        rmse=np.sqrt(np.mean(e*e,axis=1)); rise=np.diff(rmse)
        i=int(np.argmax(rise))+1
        diagnostics[label]={'completed_steps':n,'largest_one_hour_rmse_increase_k':float(rise[i-1]),
            'increase_target_time_h':i+1,'rmse_before_k':float(rmse[i-1]),'rmse_after_k':float(rmse[i]),
            'peak_step_rmse_k':float(rmse.max()),'peak_step_rmse_time_h':int(np.argmax(rmse))+1,
            'temperature_range_deg_c':[float(p[1:].min()),float(p[1:].max())]}
        stored[label]=(p,rmse,e)
    if configs['PINO']['normalization']!=configs['FNO']['normalization']: raise ValueError('归一化不一致')
    if any(c['preflight']['dataset_sha256']!=file_sha256('data/processed/weihai/dataset_512.npz') for c in configs.values()):
        raise ValueError('数据集SHA不一致')
    n=min(len(v[0]) for v in stored.values())-1
    common={label:{'steps':n,'rmse_k':float(np.sqrt(np.mean(v[2][:n]**2))),
                   'mae_k':float(np.abs(v[2][:n]).mean())} for label,v in stored.items()}
    fig,axes=plt.subplots(3,1,figsize=(12,9))
    p,rmse,e=stored['PINO']; time=np.arange(1,len(p))
    axes[0].plot(time,rmse,label='PINO global'); axes[0].plot(time,np.sqrt(np.mean(e[:,asphalt]**2,axis=1)),label='PINO asphalt')
    axes[0].set(ylabel='RMSE (K)',title='PINO annual raw rollout: finite errors remain')
    axes[1].plot(time,e[:,-1],label='PINO bottom bias'); axes[1].set(ylabel='Bottom error (K)')
    axes[2].plot(time,np.max(np.abs(e),axis=1),label='PINO max absolute error'); axes[2].set(ylabel='Max error (K)',xlabel='Simulation time (h)')
    for ax in axes: ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(root/'figures/pino_annual_detail.png',dpi=160); plt.close(fig)
    write_json(root/'dynamics.json',{'descriptive_dynamics':diagnostics,'common_finite_prefix':common,
        'dataset_and_normalization_identical':True,'engineering_divergence_threshold':'not supplied',
        'script_sha256':file_sha256(__file__)})
    print(json.dumps(diagnostics)); print(json.dumps(common))


if __name__=='__main__': main()
