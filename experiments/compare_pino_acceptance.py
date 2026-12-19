"""第七阶段冻结预测独立验收；只读新旧raw轨迹，以NumPy独立重算误差。

误差为预测减COMSOL，单位K温差；数组轴(time,depth)，初值不计入误差。
不调用生产评价函数，不改变权重、归一化、预测或历史报告。
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.dataset import file_sha256
from src.train import create_run_directory, write_json


def stats(error: np.ndarray) -> dict[str,float]:
    """输入任意形状温差K；返回全元素RMSE、MAE及最大绝对误差K。"""
    return {'rmse_k':float(np.sqrt(np.mean(error**2))),
            'mae_k':float(np.mean(np.abs(error))), 'max_absolute_error_k':float(np.max(np.abs(error)))}


def main() -> None:
    """输入第六/七阶段已完成运行，输出独立验收目录及可重跑证据。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new',type=Path,required=True)
    parser.add_argument('--old',type=Path,default=Path('results/experiments/rollout/rollout_20261129_162841_e8a08df2'))
    args=parser.parse_args()
    out=create_run_directory(Path('results/experiments/pino_absolute/acceptance'),'review')
    (out/'figures').mkdir()
    configs={name:yaml.safe_load((run/'rollout_config.yaml').read_text(encoding='utf-8')) for name,run in [('PINO',args.new),('FNO',args.old)]}
    with np.load('data/processed/weihai/dataset_512.npz',allow_pickle=False) as f:
        a={k:f[k] for k in ['temperature','depth','asphalt_mask','weather_time_index','time']}
    z=a['depth']; asphalt=a['asphalt_mask']
    protected={}
    for p in [Path('data/processed/weihai/dataset_512.npz'),*args.old.rglob('*')]:
        if p.is_file(): protected[str(p)]=file_sha256(p)
    for root in [Path(configs['PINO']['settings']['trained_run']),Path('results/experiments/formal/train_20261129_142000_d8241922')]:
        for p in root.rglob('*.pt'): protected[str(p)]=file_sha256(p)
    rows=[]; steps=[]; profiles=[]; curves={}; max_verification_error=0.
    failures=[]
    for label,run in [('FNO',args.old),('PINO',args.new)]:
        execution=json.loads((run/'execution.json').read_text(encoding='utf-8'))
        if execution['status'] not in ('completed','completed_with_nonfinite_cases'):
            raise ValueError('运行未完成')
        index=json.loads((run/'prediction_index.json').read_text(encoding='utf-8'))
        evaluation=json.loads((run/'rollout_evaluation.json').read_text(encoding='utf-8'))
        production={i['case_id']:i for i in evaluation['trajectories'] if i['method']=='raw'}
        norm=configs[label]['normalization']['statistics']['temperature']
        for record in index:
            if record['method']!='raw': continue
            path=run/record['path']
            if file_sha256(path)!=record['sha256']: raise ValueError('轨迹哈希不符')
            protected[str(path)]=record['sha256']
            s,h=record['start_h'],record['steps']
            with np.load(path,allow_pickle=False) as f:
                prediction=f['temperature_normalized'].astype(np.float64)*norm['std']+norm['mean']
                initial=f['initial_temperature_deg_c']
                n=len(prediction)-1
                if not np.array_equal(initial,a['temperature'][s]): raise ValueError('初值不一致')
                if not np.array_equal(f['time_h'],a['time'][s:s+n+1]): raise ValueError('时间不一致')
                if not np.array_equal(f['weather_time_index'],a['weather_time_index'][s:s+n+1]): raise ValueError('气象编号不一致')
                if not np.array_equal(f['depth_m'],z): raise ValueError('深度不一致')
            if not np.isfinite(prediction).all(): raise ValueError('有限前缀含NaN/Inf')
            reference=a['temperature'][s:s+n+1]
            e=prediction[1:]-reference[1:]
            row={'model':label,'case_id':record['case_id'],'start_h':s,'horizon_h':h,'completed_steps':n}
            for name,mask in [('global',np.ones(len(z),dtype=bool)),('asphalt',asphalt),('bottom',z==z[-1])]:
                measured=stats(e[:,mask])
                for key,val in measured.items(): row[f'{name}_{key}']=val
                prod=production[record['case_id']]['metrics']['regions'][name]['whole_trajectory']
                for key in ('rmse_k','mae_k','max_absolute_error_k'):
                    err=abs(measured[key]-prod[key]); max_verification_error=max(max_verification_error,err)
                    # 独立双精度归约顺序容差；既有物理评价标准未改变。
                    if not np.isclose(measured[key],prod[key],rtol=1e-10,atol=1e-12): raise ValueError('独立误差与生产报告不一致')
            row['bottom_min_deg_c']=float(prediction[1:,-1].min())
            row['bottom_max_deg_c']=float(prediction[1:,-1].max())
            row['terminal_global_rmse_k']=stats(e[-1])['rmse_k'] if n==h else None
            row['terminal_bottom_bias_k']=float(e[-1,-1])
            row['first_nonfinite_time_h']=s+record['failure']['step'] if record['failure'] else None
            row['max_step_global_rmse_k']=float(np.sqrt(np.mean(e**2,axis=1)).max())
            row['first_obvious_divergence_time_h']=None  # 工程误差阈值未提供，不能任意设定。
            rows.append(row)
            if record['failure']: failures.append({'model':label,'case_id':record['case_id'],'time_h':row['first_nonfinite_time_h'],**record['failure']})
            rmse=np.sqrt(np.mean(e**2,axis=1)); mae=np.mean(np.abs(e),axis=1)
            for i in range(n):
                steps.append({'model':label,'case_id':record['case_id'],'step':i+1,'time_h':s+i+1,
                    'rmse_k':float(rmse[i]),'mae_k':float(mae[i]),'asphalt_rmse_k':float(np.sqrt(np.mean(e[i,asphalt]**2))),
                    'max_error_k':float(np.abs(e[i]).max()),'bottom_bias_k':float(e[i,-1])})
            if s==7446 or h==8761:
                curves[(label,h)]=(prediction,reference,rmse)
                for j,depth in enumerate(z):
                    profiles.append({'model':label,'horizon_h':h,'depth_m':float(depth),**stats(e[:,j])})
    # 配对窗口必须完全相同；全年FNO只有失败前缀，禁止冒充完整8761步结果。
    old_plan={(r['case_id'],r['start_h'],r['horizon_h']) for r in rows if r['model']=='FNO'}
    new_plan={(r['case_id'],r['start_h'],r['horizon_h']) for r in rows if r['model']=='PINO'}
    if old_plan!=new_plan or len(new_plan)!=22: raise ValueError('新旧22条轨迹方案不一致')
    summary=[]
    for h in (24,72,168,720,1315,8761):
        for label in ('FNO','PINO'):
            selected=[r for r in rows if r['model']==label and r['horizon_h']==h]
            summary.append({'model':label,'horizon_h':h,'windows':len(selected),
                'complete_windows':sum(r['completed_steps']==h for r in selected),
                **{key:float(np.mean([r[key] for r in selected])) for key in
                   ('global_rmse_k','global_mae_k','asphalt_rmse_k','asphalt_mae_k','bottom_mae_k')},
                'scope':'full trajectories' if all(r['completed_steps']==h for r in selected) else 'finite prefix only; not full requested horizon'})
    for filename,data in [('trajectory_comparison.csv',rows),('horizon_comparison.csv',summary),('step_comparison.csv',steps),('depth_errors.csv',profiles)]:
        with (out/filename).open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)

    fig,axes=plt.subplots(2,3,figsize=(16,8))
    for ax,h in zip(axes.flat,(24,72,168,720,1315,8761),strict=True):
        for label in ('FNO','PINO'):
            _,_,values=curves[(label,h)]
            ax.plot(np.arange(1,len(values)+1),values,label=label)
        ax.set(title=f'H={h} h; earliest matched start',xlabel='Recursive step (h)',ylabel='Global RMSE (K)',yscale='log'); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out/'figures/rmse_by_horizon.png',dpi=160); plt.close(fig)
    for h in (1315,8761):
        p,reference,_=curves[('PINO',h)]; old,_,_=curves[('FNO',h)]
        origin=7446 if h==1315 else 0
        fig,axes=plt.subplots(4,1,figsize=(12,10))
        for ax,desired in zip(axes,(0.,.1,.18,3.74),strict=True):
            j=int(np.argmin(np.abs(z-desired)))
            for label,values in [('COMSOL',reference),('PINO',p),('FNO',old)]:
                ax.plot(origin+np.arange(len(values)),values[:,j],label=label,linewidth=.85)
            ax.set(title=f'Actual depth {z[j]:.6f} m',xlabel='Simulation time (h)',ylabel='Temperature (degC)')
            # 年轨迹旧模型失败前的巨大值另图展示，主图仍能辨认新模型/参考细节。
            if h==8761: ax.set_ylim(float(reference[:,j].min())-5,float(reference[:,j].max())+5)
            ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out/f'figures/temperature_depths_H{h}.png',dpi=160); plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,8))
        for ax,(label,values),mask in zip(axes.flat,[('PINO',p),('FNO',old)]*2,
                                        [np.ones(len(z),dtype=bool)]*2+[asphalt]*2,strict=True):
            e=values[1:,mask]-reference[1:len(values),mask]
            limit=max(float(np.quantile(np.abs(e),.99)),1e-12)
            im=ax.pcolormesh(origin+np.arange(1,len(values)),z[mask],e.T,cmap='coolwarm',vmin=-limit,vmax=limit,shading='auto')
            ax.invert_yaxis(); ax.set(title=f'{label} error; own symmetric p99 color scale',xlabel='Simulation time (h)',ylabel='Depth (m)')
            fig.colorbar(im,ax=ax,label='Error (K)')
        fig.tight_layout(); fig.savefig(out/f'figures/error_heatmap_H{h}.png',dpi=160); plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(15,5))
        for ax,step in zip(axes,[24,min(168,h),h],strict=True):
            ax.plot(reference[step],z,label='COMSOL',color='black')
            ax.plot(p[step],z,label='PINO')
            if step<len(old): ax.plot(old[step],z,label='FNO')
            ax.invert_yaxis(); ax.set(title=f'Step {step}',xlabel='Temperature (degC)',ylabel='Depth (m)'); ax.legend()
        fig.tight_layout(); fig.savefig(out/f'figures/profiles_H{h}.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for col,h in enumerate((1315,8761)):
        for label in ('FNO','PINO'):
            p,r,_=curves[(label,h)]; e=p[1:]-r[1:len(p)]
            axes[0,col].plot(np.arange(1,len(p)),np.abs(e[:,-1]),label=label)
            axes[1,col].plot(np.arange(1,len(p)),np.sqrt(np.mean(e[:,asphalt]**2,axis=1)),label=label)
        for ax in axes[:,col]: ax.set(xlabel='Step (h)',yscale='log'); ax.legend(); ax.grid(alpha=.2)
        axes[0,col].set(title=f'H={h}: bottom drift',ylabel='Absolute bottom error (K)')
        axes[1,col].set(title=f'H={h}: asphalt',ylabel='Asphalt RMSE (K)')
    fig.tight_layout(); fig.savefig(out/'figures/bottom_and_asphalt.png',dpi=160); plt.close(fig)
    if any(file_sha256(p)!=v for p,v in protected.items()): raise ValueError('保护文件哈希改变')
    write_json(out/'comparison.json',{'old_run':str(args.old),'new_run':str(args.new),'horizons':summary,'trajectories':rows,
        'nonfinite_cases':failures,'independent_production_max_absolute_difference':max_verification_error,
        'matched_plans_initials_time_depth_weather_indices':'passed','protected_files_unchanged':True,
        'protected_sha256':protected,'script_sha256':file_sha256(__file__),
        'divergence_threshold':'not provided; no invented engineering pass/fail threshold',
        'manual_prediction_acceptance':'pending'})
    print(out)
    print(json.dumps(summary,ensure_ascii=True))


if __name__=='__main__': main()
