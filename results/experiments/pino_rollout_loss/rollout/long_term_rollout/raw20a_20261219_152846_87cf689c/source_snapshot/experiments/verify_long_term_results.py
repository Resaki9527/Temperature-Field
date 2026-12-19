"""第九阶段独立分块重算全场/面层与分年指标，不调用生产评价函数。"""
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from src.dataset import file_sha256
from src.fno_official import FNOConfig, OfficialFNO1d
from src.train import write_json


def main() -> None:
    """核验完整归档、来源哈希、初值与归一化，并保存独立误差证据。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    out=parser.parse_args().run
    validation=json.loads((out/'data_validation.json').read_text())
    execution=json.loads((out/'execution.json').read_text())
    production=json.loads((out/'rollout_evaluation.json').read_text())
    reference=np.load(Path(validation['processed_directory'])/'reference_deg_c.npy',mmap_mode='r')
    with np.load(Path(validation['processed_directory'])/'coordinates_weather.npz') as f:mask=f['asphalt_mask']
    norm=execution['normalization']['statistics']['temperature']
    with np.load(out/'rollout_predictions.npz') as f:
        prediction=f['prediction_normalized'];time_h=f['time_h']
    n=execution['completed_steps']
    if prediction.shape!=(n+1,512) or not np.array_equal(time_h,np.arange(n+1)):raise ValueError('归档形状或时间不符')
    initial=((reference[0]-norm['mean'])/norm['std']).astype(np.float32)
    if not np.array_equal(prediction[0],initial):raise ValueError('实际初值不符')
    sums=np.zeros((20,2,4))
    for year in range(20):
        for start in range(year*8760+1,min((year+1)*8760,n)+1,2048):
            stop=min(start+2048,(year+1)*8760+1,n+1)
            e=prediction[start:stop].astype(float)*norm['std']+norm['mean']-reference[start:stop]
            if not np.isfinite(e).all():raise ValueError('非有限归档预测')
            for j,v in enumerate((e,e[:,mask])):
                sums[year,j]+=[np.sum(v*v),np.sum(np.abs(v)),np.sum(v),v.size]
    result={};max_delta=0.
    for j,region in enumerate(('global','asphalt')):
        s=sums[:,j].sum(axis=0)
        independent={'rmse_k':float(np.sqrt(s[0]/s[3])),'mae_k':float(s[1]/s[3]),'bias_k':float(s[2]/s[3])}
        for k,value in independent.items():
            delta=abs(value-production['global_metrics'][region][k]);max_delta=max(max_delta,delta)
            if not np.isclose(value,production['global_metrics'][region][k],rtol=1e-10,atol=1e-12):raise ValueError('独立误差不一致')
        result[region]=independent
    for record in validation['source_files'].values():
        if file_sha256(record['path'])!=record['sha256']:raise ValueError('原始文件变化')
    parent=Path('results/experiments/pino_rollout_loss/formal/train_20261219_124704_e5cba374')
    start=time.perf_counter()
    model=OfficialFNO1d(FNOConfig(residual=False))
    payload=torch.load(parent/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(payload['model'],strict=True);model.to('cuda').eval();torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    if file_sha256(parent/'best.pt')!=execution['checkpoint_sha256'] or file_sha256(parent/'normalization.json')!=execution['normalization_sha256']:raise ValueError('权重或归一化变化')
    write_json(out/'independent_verification.json',{'global_and_asphalt':result,'max_difference_k':max_delta,
        'tolerance':'float64 reduction rtol1e-10 atol1e-12; not physical error tolerance',
        'initial_and_time_archive':'passed','raw_sources_checkpoint_normalization_unchanged':True,
        'standalone_model_construct_load_h2d_seconds':elapsed,
        'annual_sums_sse_abs_signed_count':sums.tolist(),'script_sha256':file_sha256(__file__)})
    snapshot=out/'source_snapshot'
    for path in ('experiments/long_term_rollout.py','experiments/long_term_analysis.py','experiments/verify_long_term_results.py','tests/test_long_term.py','src/rollout.py','src/process.py'):
        target=snapshot/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    write_json(out/'source_snapshot_manifest.json',{'files':{str(p.relative_to(snapshot)):file_sha256(p) for p in snapshot.rglob('*') if p.is_file()}})
    print(result,'max_difference',max_delta)


if __name__=='__main__':main()
