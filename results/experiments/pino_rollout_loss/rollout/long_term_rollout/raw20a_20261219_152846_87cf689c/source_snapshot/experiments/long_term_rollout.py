"""第九阶段只读原始文件，按用户确认的逐小时时间设置执行连续raw递推。

2026-12-19用户确认range(0,1,175200) h、新气象沿用原单位/编号规则、
相同结构材料边界且不逐年重置，每8760 h统计一年。原时间标签单独保留。
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import re
import time
import zipfile
import subprocess

import numpy as np
import torch
from scipy.interpolate import interp1d

from experiments.audit_long_term_inputs import weather
from src.process import TIME_PATTERN, group_nodes, layer_labels
from src.dataset import file_sha256, prepare_data_loaders, WEATHER_NAMES
from src.normalization import Normalizer
from src.fno_official import FNOConfig, OfficialFNO1d
from src.train import TrainConfig, road_signature, configure_randomness, create_run_directory, write_json
from src.rollout import rollout_normalized

ROOT=Path('results/experiments/pino_rollout_loss/rollout/long_term_rollout')
PARENT=Path('results/experiments/pino_rollout_loss/formal/train_20261219_124704_e5cba374')
SOURCE=Path('data/raw/weihai-20a')


def prepare() -> Path:
    """完整扫描原始数值，按旧网格分组等权横向平均，线性插值至512节点。"""
    started=time.perf_counter()
    out=create_run_directory(ROOT,'raw20a')
    print('RUN_DIRECTORY='+str(out),flush=True)
    sources={p.name:{'path':str(p),'sha256':file_sha256(p),'bytes':p.stat().st_size} for p in SOURCE.iterdir() if p.is_file()}
    oldcoords=[]
    with Path('data/raw/weihai/Temperature_Field-Export.txt').open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip() and not line.startswith('%'):oldcoords.append([float(x) for x in line.split(maxsplit=2)[:2]])
    coords=np.array(oldcoords); depth,indices=group_nodes(coords)
    group={int(node):i for i,ids in enumerate(indices) for node in ids}
    total=175201  # 用户独立确认的原COMSOL输出设置，不从舍入标签反推。
    sums=np.zeros((len(depth),total)); lower=np.full_like(sums,np.inf); upper=np.full_like(sums,-np.inf)
    tags=None; count=0; headers=[]
    with (SOURCE/'Temperature_Field-Export.txt').open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.startswith('%'):
                if re.match(r'%\s*X\s+Y\s+',line):
                    matches=list(TIME_PATTERN.finditer(line))
                    tags=np.array([float(m.group(2)) for m in matches])
                    if len(tags)!=total or {m.group(1) for m in matches}!={'degC'}:raise ValueError('列数或单位不符')
                else:headers.append(line.strip())
                continue
            if not line.strip():continue
            row=np.fromstring(line,sep=' ')
            if len(row)!=total+2 or not np.isfinite(row).all():raise ValueError('行维度或非有限温度')
            if count>=len(coords) or not np.array_equal(row[:2],coords[count]):raise ValueError('新旧空间网格不一致')
            i=group[count]; values=row[2:]
            sums[i]+=values; np.minimum(lower[i],values,out=lower[i]); np.maximum(upper[i],values,out=upper[i])
            count+=1
    if count!=1539 or tags is None:raise ValueError('实际节点/表头不符')
    spread=upper-lower
    lateral={'max_k':float(spread.max()),'asphalt_max_k':float(spread[depth<=.18+1e-8].max()),
             'fraction_above_0_1k':float(np.mean(spread>.1))}
    # 沿用已有0.1 K横向筛查阈值，失败不自动将二维场压为一维。
    if lateral['max_k']>.1:raise ValueError(('横向均匀性未通过',lateral))
    del lower,upper,spread
    mean=sums/indices.shape[1]; del sums
    if not np.allclose(depth[[0,-1]],[0,3.74],rtol=0,atol=1e-8):raise ValueError('深度范围不符')
    grid=np.linspace(0,3.74,512)
    processed=Path('data/processed/weihai-20a')/out.name
    processed.mkdir(parents=True,exist_ok=False)
    reference=np.lib.format.open_memmap(processed/'reference_deg_c.npy',mode='w+',dtype='float64',shape=(total,512))
    max_roundtrip=0.; squared=0.; elements=0
    for start in range(0,total,2048):
        block=mean[:,start:start+2048].T
        values=interp1d(depth,block,axis=1,bounds_error=True)(grid)
        reference[start:start+len(block)]=values
        error=interp1d(grid,values,axis=1,bounds_error=True)(depth)-block
        max_roundtrip=max(max_roundtrip,float(np.abs(error).max())); squared+=float((error**2).sum()); elements+=error.size
    reference.flush(); del mean
    met={}; fields={}; mapping=np.maximum(1,np.arange(total))
    for filename,key in zip(('Air-Temperature.txt','Wind-Speed.txt','Solar-Radiation.txt'),WEATHER_NAMES,strict=True):
        raw,record=weather(SOURCE/filename)
        fields[key]=raw[mapping-1,1]
        record.update(unit={'air_temperature':'degC','wind_speed':'m/s','solar_radiation':'W/m^2'}[key],unused_indices=[175201,len(raw)])
        met[key]=record
    np.savez(processed/'coordinates_weather.npz',depth_m=grid,time_h=np.arange(total),
             original_export_time_tags=tags,weather_time_index=mapping,**fields,**layer_labels(grid))
    validation={'source_files':sources,'headers':headers,'effective_time_h':[0,total-1],'steps':total-1,
       'time_basis':'user_confirmed_COMSOL_range(0,1,175200)_hours; original rounded tags retained',
       'user_confirmations_date':'2026-12-19','mapping':'0->1; t>=1 ->same index; no temporal interpolation',
       'year_definition':'8760 h consecutive blocks','physics_compatibility':'user confirmed identical materials/structure/boundaries, bottom13degC, continuous solve without resets',
       'spatial_grid_equal_to_training_source':True,'lateral':lateral,'interpolation':'piecewise linear; no extrapolation',
       'roundtrip_max_k':max_roundtrip,'roundtrip_rmse_k':(squared/elements)**.5,'nonfinite_count':0,
       'initial_range_deg_c':[float(reference[0].min()),float(reference[0].max())],
       'bottom_range_deg_c':[float(reference[:,-1].min()),float(reference[:,-1].max())],
       'weather':met,'processed_directory':str(processed),'preprocessing_seconds':time.perf_counter()-started,
       'normalization_refit':False,'raw_modified':False}
    with np.load('data/processed/weihai/dataset_512.npz') as train:
        validation['weather_training_comparison']={k:{'train_range':[float(train[k][:6133].min()),float(train[k][:6133].max())],
            'new_range':[float(v.min()),float(v.max())],'outside_train_fraction':float(((v<train[k][:6133].min())|(v>train[k][:6133].max())).mean())} for k,v in fields.items()}
    write_json(out/'data_validation.json',validation)
    write_json(out/'run_config.json',{'stage':9,'checkpoint':str(PARENT/'best.pt'),'normalization':str(PARENT/'normalization.json'),
        'mode':'raw','bottom_correction':False,'year_h':8760,'steps':total-1,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'git_branch':subprocess.check_output(['git','branch','--show-current'],text=True).strip(),'script_sha256':file_sha256(__file__)})
    return out


def predict(out: Path) -> None:
    """分块保存标准化预测，块间只传模型自身状态，不注入参考场。"""
    validation=json.loads((out/'data_validation.json').read_text())
    processed=Path(validation['processed_directory'])
    reference=np.load(processed/'reference_deg_c.npy',mmap_mode='r')
    with np.load(processed/'coordinates_weather.npz') as f:arrays={k:f[k] for k in f.files}
    meta=json.loads((PARENT/'run_config.json').read_text())
    cfg=TrainConfig(**{**meta['config'],'n_modes':tuple(meta['config']['n_modes'])})
    configure_randomness(cfg.seed)
    norm=Normalizer.load(PARENT/'normalization.json')
    bundle=prepare_data_loaders(cfg.data_path,normalizer=norm,migration_config='experiments/migration_20261217.json')
    model=OfficialFNO1d(FNOConfig(residual=False))
    signature=road_signature(cfg,bundle,model)
    saved=torch.load(PARENT/'best.pt',weights_only=True,map_location='cpu')
    if signature!=saved['signature'] or saved['epoch']!=9:raise ValueError('第八阶段签名或最佳轮不符')
    before=file_sha256(PARENT/'best.pt'); start=time.perf_counter()
    model.load_state_dict(saved['model'],strict=True); model.to('cuda').eval(); torch.cuda.synchronize()
    load_seconds=time.perf_counter()-start
    def tensor(v):return torch.tensor(v,dtype=torch.float32,device='cuda')
    forcing=np.stack([norm.normalize(k,arrays[k]) for k in WEATHER_NAMES],axis=-1).astype(np.float32)
    z=tensor(norm.normalize_depth(arrays['depth_m']))
    state=tensor(norm.normalize('temperature',reference[0]))[None,None]
    smoke=rollout_normalized(model,state,tensor(forcing[:25])[None],z,warmup_steps=10)
    if smoke.failure or smoke.temperature_normalized.shape!=(1,25,512):raise ValueError('短程smoke失败')
    write_json(out/'smoke.json',{'steps':24,'finite':True,'timing':smoke.timing,'checkpoint_sha256':before,'signature':'exact_match','normalization_refit':False})
    path=out/'prediction_normalized.npy'
    if path.exists():raise FileExistsError(path)
    prediction=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=reference.shape)
    prediction[0]=state[0,0].cpu().numpy()
    total=len(reference)-1; done=0; failure=None; forward_seconds=0.; peak=0; reserved=0
    start=time.perf_counter()
    while done<total:
        stop=min(done+720,total)
        result=rollout_normalized(model,state,tensor(forcing[done:stop+1])[None],z,warmup_steps=1)
        n=result.timing['completed_steps']
        prediction[done+1:done+n+1]=result.temperature_normalized[0,1:]
        if done==0 and not np.array_equal(result.temperature_normalized[0,:25],smoke.temperature_normalized[0]):raise ValueError('smoke与正式前缀不一致')
        forward_seconds+=result.timing['model_forward_seconds']; peak=max(peak,result.timing['gpu_peak_allocated_bytes']);reserved=max(reserved,result.timing['gpu_peak_reserved_bytes'])
        done+=n
        if result.failure:
            failed_step=done+1
            x=torch.cat((tensor(prediction[done])[None,None],tensor(forcing[done:done+2].reshape(1,6,1)).expand(1,6,512),z[None,None]),1)
            with torch.inference_mode():bad=model(x).cpu().numpy()[0,0]
            np.savez(out/'nonfinite_failure.npz',output_normalized=bad,previous_normalized=prediction[done],depth_m=arrays['depth_m'],weather_current=forcing[done],weather_next=forcing[done+1])
            failure={'time_h':failed_step,'depth_m':arrays['depth_m'][~np.isfinite(bad)].tolist(),**result.failure};break
        state=tensor(prediction[done])[None,None]
        if done%8760<720 or done==total:print(f'completed_steps={done}/{total}',flush=True)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start;prediction.flush()
    if file_sha256(PARENT/'best.pt')!=before:raise ValueError('权重变化')
    write_json(out/'execution.json',{'completed_steps':done,'requested_steps':total,'failure':failure,'successful':done==total,'checkpoint_sha256':before,'normalization_sha256':file_sha256(PARENT/'normalization.json'),'normalization':norm.to_dict(),
        'timing':{'gpu':torch.cuda.get_device_name(),'model_state_load_h2d_seconds':load_seconds,'rollout_wall_seconds':elapsed,'model_forward_seconds':forward_seconds,'mean_step_forward_seconds':forward_seconds/max(done,1),'peak_allocated_bytes':peak,'peak_reserved_bytes':reserved,'chunk_steps':720,'chunk_initialization':'previous prediction only','warmup_per_chunk':1,'COMSOL_solver_time':None}})


def main() -> None:
    """分阶段入口支持重跑独立分析，禁止覆盖原预测。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('prepare','predict','analyze'),required=True)
    parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='predict':predict(args.run)
    else:
        from experiments.long_term_analysis import analyze
        analyze(args.run)


if __name__=='__main__':main()
