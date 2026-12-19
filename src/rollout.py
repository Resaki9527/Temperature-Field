"""冻结路面FNO自主递推：核心不接收未来真值，评价与图表事后执行。

来源：第六阶段用户要求；数学与单位见docs/fno_rollout.md。
状态float32标准化，X=(B,8,N)，model(X)已是下一时刻标准化绝对温度。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
import zipfile

import numpy as np
import torch
import yaml

from src.dataset import WEATHER_NAMES, file_sha256, prepare_data_loaders
from src.fno_official import FNOConfig, OfficialFNO1d
from src.normalization import Normalizer
from src.migration import load_migration_policy, verify_signature
from src.preflight import check_reviewed_data
from src.train import TrainConfig, configure_randomness, create_run_directory, road_signature, write_json


@dataclass(frozen=True)
class RolloutConfig:
    """预先指定实验来源及窗口；不通过预测误差选择起点或改变模型。"""
    trained_run: str = 'results/experiments/formal/train_20261129_142000_d8241922'
    single_step_evaluation: str = 'results/experiments/formal/train_20261129_142000_d8241922/evaluation/single_step_20261129_150600_5dd27475'
    output_root: str = 'results/experiments/rollout'
    test_start_h: int = 7446
    test_end_h: int = 8761
    test_horizons_h: tuple[int,...] = (24,72,168,720,1315)
    starts_per_horizon: int = 5
    year_start_h: int = 0
    year_end_h: int = 8761
    bottom_boundary_deg_c: float = 13.
    warmup_steps: int = 10
    smoke_steps: int = 4
    migration_config: str | None = None

    def validate(self) -> None:
        """固定已批准研究区间/结构，只允许显式选择正式子实验或短程检查。"""
        if (self.test_start_h,self.test_end_h,self.year_start_h,self.year_end_h)!=(7446,8761,0,8761):
            raise ValueError('本阶段固定0..8761及7446..8761小时区间')
        if self.test_horizons_h!=(24,72,168,720,1315) or self.starts_per_horizon!=5:
            raise ValueError('本阶段固定五种长度和均匀五起点规则')
        if self.bottom_boundary_deg_c!=13. or not isinstance(self.warmup_steps,int) or self.warmup_steps<1:
            raise ValueError('只允许预定13 degC底温且必须预热')
        if not isinstance(self.smoke_steps,int) or not 1<=self.smoke_steps<=8:
            raise ValueError('smoke只能1..8步，不冒充正式长轨迹')

    @classmethod
    def load(cls,path: Path) -> RolloutConfig:
        """严格读取配置，不忽略未知字段。"""
        values = yaml.safe_load(path.read_text(encoding='utf-8'))
        if not isinstance(values,dict):
            raise ValueError('配置必须为映射')
        if 'test_horizons_h' in values:
            values['test_horizons_h'] = tuple(values['test_horizons_h'])
        result = cls(**values)
        result.validate()
        return result


def plan_cases(config: RolloutConfig,suite: str,timing_horizon: int | None = None) -> list[dict]:
    """只依据已知时间范围生成均匀整数起点；在任何模型推理前调用并保存。"""
    config.validate()
    cases = []
    if suite=='timing':
        if timing_horizon not in (24,168,720,1315,8761):
            raise ValueError('timing需指定24/168/720/1315/8761小时')
        start = 0 if timing_horizon==8761 else config.test_start_h
        return [{'case_id':f'TIMING_H{timing_horizon}_s{start}','experiment':'TIMING',
            'start_h':start,'steps':timing_horizon,'role':'single-condition full-invocation timing; not extra model selection'}]
    if suite=='smoke':
        return [{'case_id':'SMOKE_s7446','experiment':'SMOKE','start_h':7446,'steps':config.smoke_steps,
            'role':'flow_check_only'}]
    if suite in ('test','all'):
        for number,h in enumerate(config.test_horizons_h,1):
            starts = [config.test_start_h] if h==1315 else np.linspace(
                config.test_start_h,config.test_end_h-h,config.starts_per_horizon).astype(int).tolist()
            for start in starts:
                cases.append({'case_id':f'E6_{number}_s{start}','experiment':f'E6-{number}',
                    'start_h':int(start),'steps':h,'role':'independent_test_window; overlapping starts not independent samples'})
    if suite in ('year','all'):
        cases.append({'case_id':'E6_6_s0','experiment':'E6-6','start_h':0,'steps':8761,
            'role':'annual_demonstration_includes_training_and_validation; not independent annual generalization'})
    if not cases:
        raise ValueError('未知suite')
    return cases


@dataclass
class Forecast:
    """仅保存有限标准化前缀；无真值、无自动恢复/裁剪，失败步单独记录。"""
    temperature_normalized: np.ndarray
    raw_bottom_normalized: np.ndarray
    correction_normalized: np.ndarray
    timing: dict
    failure: dict | None


def rollout_normalized(model: torch.nn.Module,initial: torch.Tensor,weather: torch.Tensor,
                       scaled_depth: torch.Tensor,*,bottom_normalized: float | None = None,
                       bottom_index: int | None = None,warmup_steps: int = 10) -> Forecast:
    """纯自主核心，不接收未来参考温度。

    initial:(B,1,N)；weather:(B,H+1,3)按当前/下一时刻排列；scaled_depth:(N,)；
    全部为同设备float32无量纲量。model输出为绝对温度，只赋值，不再次相加。
    B组仅预测后覆盖指定底节点，初始与A组相同；记录覆盖前值及修正量。
    """
    if (initial.ndim!=3 or initial.shape[0]<1 or initial.shape[1]!=1 or initial.shape[2]<2
        or weather.ndim!=3 or weather.shape[0]!=initial.shape[0] or weather.shape[1]<2 or weather.shape[2]!=3
        or scaled_depth.shape!=(initial.shape[2],)):
        raise ValueError('递推需要initial(B,1,N)、weather(B,H+1,3)、depth(N,)')
    if any(a.dtype!=torch.float32 or a.device!=initial.device or not bool(torch.isfinite(a).all())
           for a in (initial,weather,scaled_depth)):
        raise ValueError('递推输入必须为同设备有限float32标准化张量')
    if bottom_normalized is not None and (not np.isfinite(bottom_normalized) or bottom_index is None
        or not 0<=bottom_index<initial.shape[2]):
        raise ValueError('硬约束需有限标准化底温及合法指定节点')
    if warmup_steps<1:
        raise ValueError('必须预热')
    device = initial.device
    b,_,n = initial.shape
    steps = weather.shape[1]-1
    def sync() -> None:
        if device.type=='cuda':
            torch.cuda.synchronize(device)
    model.eval()
    states = torch.empty((b,steps+1,n),device=device,dtype=torch.float32)
    raw_bottom = torch.empty((b,steps),device=device,dtype=torch.float32)
    corrections = torch.zeros((b,steps),device=device,dtype=torch.float32)
    j = n-1 if bottom_index is None else bottom_index
    x = torch.empty((b,8,n),device=device,dtype=torch.float32)
    def fill(state: torch.Tensor,index: int) -> None:
        x[:,0:1,:].copy_(state)
        x[:,1:4,:].copy_(weather[:,index,:,None].expand(-1,-1,n))
        x[:,4:7,:].copy_(weather[:,index+1,:,None].expand(-1,-1,n))
        x[:,7,:].copy_(scaled_depth)
    events = []
    cpu_forward_seconds = 0.
    failure = None
    completed = 0
    with torch.inference_mode():
        fill(initial,0)
        for _ in range(warmup_steps):
            model(x)
        sync()
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        state = initial.clone()
        states[:,0].copy_(initial[:,0])
        for step in range(steps):
            fill(state,step)
            if device.type=='cuda':
                begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record()
                output = model(x)
                end.record()
                events.append((begin,end))
            else:
                before = time.perf_counter()
                output = model(x)
                cpu_forward_seconds += time.perf_counter()-before
            if output.shape!=(b,1,n) or output.dtype!=torch.float32 or output.device!=device:
                raise ValueError('模型输出接口改变，要求(B,1,N) float32')
            if not bool(torch.isfinite(output).all()):
                failure = {'step':step+1,'reason':'nonfinite model output; no clipping or truth reset',
                    'nan_count':int(torch.isnan(output).sum()),'inf_count':int(torch.isinf(output).sum())}
                break
            raw_bottom[:,step].copy_(output[:,0,j])
            if bottom_normalized is not None:
                output = output.clone()
                corrections[:,step] = bottom_normalized-output[:,0,j]
                output[:,0,j] = bottom_normalized
            state = output
            states[:,step+1].copy_(state[:,0])
            completed = step+1
        sync()
        loop_seconds = time.perf_counter()-started
        forward_seconds = sum(a.elapsed_time(b) for a,b in events)/1000 if events else cpu_forward_seconds
        copied = time.perf_counter()
        values = states[:,:completed+1].cpu().numpy().copy()
        raw = raw_bottom[:,:completed].cpu().numpy().copy()
        correction = corrections[:,:completed].cpu().numpy().copy()
        sync()
    timing = {'requested_steps':steps,'completed_steps':completed,'attempted_model_forwards':completed+(failure is not None),
        'batch_trajectories':b,'warmup_steps':warmup_steps,'model_forward_seconds':forward_seconds,
        'autoregressive_loop_seconds':loop_seconds,'final_device_to_host_seconds':time.perf_counter()-copied,
        'mean_completed_step_seconds':loop_seconds/completed if completed else None,
        'completed_state_updates_per_second':completed*b/loop_seconds if completed else 0.,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
        'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0,
        'pure_timing_method':'CUDA Event per forward, sync at loop end' if device.type=='cuda' else 'perf_counter per forward',
        'multi_trajectory_parallel_throughput':'not measured by CLI; one trajectory at a time'}
    return Forecast(values,raw,correction,timing,failure)


def forecast(model: torch.nn.Module,initial_deg_c: np.ndarray,weather_physical: dict[str,np.ndarray],
             depth_m: np.ndarray,normalizer: Normalizer,device: torch.device,*,bottom_bc: bool = False,
             bottom_deg_c: float = 13.,warmup_steps: int = 10) -> Forecast:
    """无未来真值的物理输入接口；只在入口归一化一次，不反复解码反馈。

    initial:(N,) degC；weather各为(H+1,)且含初始气象；depth:(N,) m；返回标准化前缀。
    """
    if (initial_deg_c.ndim!=1 or depth_m.shape!=initial_deg_c.shape or not np.all(np.diff(depth_m)>0)
        or set(weather_physical)!=set(WEATHER_NAMES)):
        raise ValueError('物理递推输入坐标/气象不完整')
    forcing = np.stack([normalizer.normalize(k,weather_physical[k]) for k in WEATHER_NAMES],axis=-1)
    initial = torch.as_tensor(normalizer.normalize('temperature',initial_deg_c).copy(),dtype=torch.float32,device=device)[None,None]
    weather = torch.as_tensor(forcing,dtype=torch.float32,device=device)[None]
    depth = torch.as_tensor(normalizer.normalize_depth(depth_m),dtype=torch.float32,device=device)
    bottom = float(normalizer.normalize('temperature',bottom_deg_c)) if bottom_bc else None
    return rollout_normalized(model,initial,weather,depth,bottom_normalized=bottom,
        bottom_index=int(np.argmax(depth_m)),warmup_steps=warmup_steps)


def hash_files(paths: list[Path]) -> dict[str,str]:
    """只读追溯文件SHA；占位文件不当作科研数据，源文件缺失仍报错。"""
    return {str(p):file_sha256(p) for p in paths}


def check_hashes(expected: dict[str,str]) -> None:
    """任何源科研文件变化即停止；不修复、不改变预期哈希。"""
    if any(not Path(p).is_file() or file_sha256(p)!=h for p,h in expected.items()):
        raise ValueError('输入或第五阶段结果在本次运行期间变化')


def load_context(config: RolloutConfig) -> dict[str,Any]:
    """复用第五阶段签名/来源验收，核查模型选择及训练/评价历史状态，不改写记录。"""
    run = Path(config.trained_run)
    if not run.resolve().is_relative_to(Path('results').resolve()):
        raise ValueError('训练来源必须在项目results内')
    metadata = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    evaluation_path = Path(config.single_step_evaluation)/'evaluation.json'
    evaluation = json.loads(evaluation_path.read_text(encoding='utf-8'))
    if (metadata['mode']!='train' or summary['interrupted'] or not summary.get('input_hashes_unchanged')
        or summary['status'] not in ('completed','early_stopped')):
        raise ValueError('训练未完成模型选择及来源核查')
    values = metadata['config'].copy()
    values['n_modes'] = tuple(values['n_modes'])
    train_config = TrainConfig(**values)
    train_config.validate()
    configure_randomness(train_config.seed)
    norm = Normalizer.load(run/'normalization.json')
    policy = load_migration_policy(config.migration_config)
    bundle = prepare_data_loaders(train_config.data_path,normalizer=norm,batch_size=train_config.batch_size,
                                  seed=train_config.seed,migration_config=policy)
    check_reviewed_data(bundle,train_config.normalization_path)
    stage7 = not train_config.residual_prediction
    root = 'pino_rollout_loss' if train_config.initial_checkpoint else 'pino_absolute'
    if stage7 and not Path(config.output_root).resolve().is_relative_to((Path('results/experiments')/root).resolve()):
        raise ValueError('递推输出必须在对应阶段目录内')
    model = OfficialFNO1d(FNOConfig(residual=False)) if stage7 else OfficialFNO1d()
    signature = road_signature(train_config,bundle,model)
    signature_verification = verify_signature(metadata['signature'],signature,policy=policy,checkpoint=run/'best.pt')
    best = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    history = json.loads((run/'history.json').read_text(encoding='utf-8'))
    metric = 'val_rollout_global_rmse_k' if train_config.initial_checkpoint else 'val_loss_total'
    selected = min(history,key=lambda row:row[metric])
    expected_epoch = summary['best_epoch'] if stage7 else 92
    if (best['signature']!=metadata['signature'] or best['epoch']!=expected_epoch or selected['epoch']!=expected_epoch or summary['best_epoch']!=expected_epoch
        or summary['best_validation_loss']!=selected[metric] or evaluation['selected_epoch']!=expected_epoch
        or evaluation['best_sha256']!=file_sha256(run/'best.pt') or evaluation['last_sha256']!=file_sha256(run/'last.pt')
        or evaluation['dataset_sha256']!=bundle.data.sha256 or not evaluation['input_hashes_unchanged']):
        raise ValueError('最佳模型、独立评价或数据来源不符')
    source_files = [Path(record['path']) for record in bundle.data.acceptance['source_hashes'].values()]
    source_files += [Path(train_config.data_path),Path(train_config.normalization_path)]
    source_files += [p for p in run.rglob('*') if p.is_file()]
    source_files += [Path(p) for p in signature['code_sha256']]
    source_files += [Path('pyproject.toml'),Path('uv.lock')]
    if policy is not None:
        source_files += [policy.path, *[policy.root/Path(p.replace('\\','/')) for p in policy.values['support_code_sha256']]]
    hashes = hash_files(source_files)
    a = bundle.data.arrays
    t0 = a['temperature'][0]
    audit = {'best_epoch':expected_epoch,'dataset_sha256':bundle.data.sha256,'checkpoint_sha256':file_sha256(run/'best.pt'),
        'signature_verification':signature_verification,
        'normalization_sha256':file_sha256(run/'normalization.json'),
        'training_summary_test_set_evaluated':summary['test_set_evaluated'],
        'independent_single_step_evaluation_verified':True,
        'status_relationship':'summary flag is historical training-end state; later evaluation is separately recorded, no rewrite',
        'placeholder_issue':'redundant .gitkeep intentionally removed by organization; scientific provenance checks pass',
        'initial_condition':{'minimum_deg_c':float(t0.min()),'maximum_deg_c':float(t0.max()),'std_deg_c':float(t0.std()),
            'surface_deg_c':float(t0[0]),'bottom_deg_c':float(t0[-1]),'strictly_uniform':bool(np.ptp(t0)==0),
            'matches_uniform_13_deg_c':bool(np.array_equal(t0,np.full_like(t0,13.))),
            'comsol_solver_initial_setting':'unconfirmed; export preferred, no replacement or inferred solver setting'},
        'interpolation':json.loads(a['alignment_metadata_json'].item())['interpolation'],
        'manual_scientific_acceptance':'pending'}
    model.load_state_dict(best['model'],strict=True)
    device = torch.device(train_config.device)
    model.to(device).eval()
    return {'bundle':bundle,'model':model,'normalizer':norm,'device':device,'audit':audit,
        'protected_hashes':hashes,'evaluation':evaluation,'metadata':metadata,
        'model_state':{k:v.detach().cpu().clone() for k,v in model.state_dict().items() if isinstance(v,torch.Tensor)}}


def execute(config: RolloutConfig,suite: str,bc: str,timing_horizon: int | None = None) -> Path:
    """建立独立运行，逐轨迹保存有限标准化预测及计时，不进行正式训练。"""
    started = time.perf_counter()
    context = load_context(config)
    if not context['metadata']['config'].get('residual_prediction',True) and bc != 'raw':
        raise ValueError('绝对温度模型仅运行原始绝对温度递推，不附加底部硬修正')
    loaded_seconds = time.perf_counter()-started
    cases = plan_cases(config,suite,timing_horizon)
    methods = ['raw','bottom_bc'] if bc=='compare' else ['raw'] if bc=='raw' else ['bottom_bc']
    directory = create_run_directory(Path(config.output_root),'rollout')
    (directory/'trajectories').mkdir()
    commit = subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
    status = subprocess.run(['git','status','--porcelain'],capture_output=True,text=True)
    configuration = {'settings':asdict(config),'suite':suite,'methods':methods,'cases':cases,
        'starts_rule':'floor(linspace(7446,8761-H,5)); H1315 starts once; fixed before prediction',
        'device':str(context['device']),
        'versions':context['audit'].get('signature_verification',{}).get('runtime_signature',context['metadata']['signature'])['versions'],
        'runtime_gpu_name':context['audit'].get('signature_verification',{}).get('runtime_signature',context['metadata']['signature']).get('gpu_name'),
        'git_commit':commit.stdout.strip(),'git_status':status.stdout,'created_utc':datetime.now(timezone.utc).isoformat(),
        'preflight':context['audit'],'source_hashes':context['protected_hashes'],
        'rollout_code_hashes':hash_files([Path('src/rollout.py'),Path('src/rollout_metrics.py'),Path('src/rollout_plots.py')]),
        'normalization':context['normalizer'].to_dict(),'batch_trajectories':1}
    with (directory/'rollout_config.yaml').open('x',encoding='utf-8') as stream:
        yaml.safe_dump(configuration,stream,allow_unicode=True,sort_keys=False)
    snapshot = directory/'source_snapshot'
    for source in configuration['rollout_code_hashes']:
        target = snapshot/source
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    context['normalizer'].save(directory/'normalization.json')
    a = context['bundle'].data.arrays
    records = []
    try:
        for case in cases:
            s,h = case['start_h'],case['steps']
            # 只复制这一条初值；forecast接口从结构上拿不到temperature未来切片。
            initial = a['temperature'][s].copy()
            weather = {k:a[k][s:s+h+1].copy() for k in WEATHER_NAMES}
            for method in methods:
                clock = time.perf_counter()
                predicted = forecast(context['model'],initial,weather,a['depth'],context['normalizer'],context['device'],
                    bottom_bc=method=='bottom_bc',bottom_deg_c=config.bottom_boundary_deg_c,warmup_steps=config.warmup_steps)
                path = directory/'trajectories'/f"{case['case_id']}_{method}.npz"
                np.savez_compressed(path,temperature_normalized=predicted.temperature_normalized[0],
                    raw_bottom_normalized=predicted.raw_bottom_normalized[0],
                    correction_normalized=predicted.correction_normalized[0],
                    initial_temperature_deg_c=initial,depth_m=a['depth'],
                    time_h=np.arange(s,s+predicted.temperature_normalized.shape[1]),
                    weather_time_index=a['weather_time_index'][s:s+predicted.temperature_normalized.shape[1]],
                    normalized_unit=np.array('1'))
                timing = {**predicted.timing,'forecast_preparation_through_prediction_save_seconds':time.perf_counter()-clock,
                    'timing_scope':'single trajectory incl normalization/H2D/warmup/loop/D2H/compressed shard save; excludes shared input load'}
                record = {**case,'method':method,'path':str(path.relative_to(directory)),'sha256':file_sha256(path),
                    'timing':timing,'failure':predicted.failure}
                records.append(record)
                with (directory/'progress.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                write_json(directory/'prediction_index.json',records)
                print(json.dumps({'case':case['case_id'],'method':method,'completed_steps':predicted.timing['completed_steps'],
                    'requested_steps':h,'failure':predicted.failure},ensure_ascii=True),flush=True)
        check_hashes(context['protected_hashes'])
        check_hashes(configuration['rollout_code_hashes'])
        if any(not torch.equal(v,context['model'].state_dict()[k].detach().cpu()) for k,v in context['model_state'].items()):
            raise ValueError('推理期间模型状态改变，停止科学报告')
        state = 'completed_with_nonfinite_cases' if any(r['failure'] for r in records) else 'completed'
        write_json(directory/'execution.json',{'status':state,'protected_files_unchanged':True,
            'shared_input_load_and_verification_seconds':loaded_seconds,'prediction_session_seconds':time.perf_counter()-started,
            'records':len(records),'model_state_unchanged':True,'manual_scientific_acceptance':'pending'})
    except BaseException as error:
        write_json(directory/'execution_failure.json',{'error_type':type(error).__name__,'message':str(error),
            'completed_records':len(records),'scientific_acceptance':'not completed'})
        raise
    return directory


def csv_rows(path: Path,rows: list[dict]) -> None:
    """写新CSV；统一字段并保留None为空，不以NaN填充缺失指标。"""
    import csv
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def put_array(archive: zipfile.ZipFile,key: str,array: np.ndarray) -> None:
    """流式写标准NPZ成员，避免把全年所有对照复制到一个巨大内存字典。"""
    array = np.asarray(array)
    if array.dtype.kind=='O' or (array.dtype.kind in 'fc' and not np.isfinite(array).all()):
        raise ValueError('输出禁止对象数组或NaN/Inf')
    with archive.open(key+'.npy','w',force_zip64=True) as stream:
        np.lib.format.write_array(stream,array,allow_pickle=False)


def analyze(directory: Path) -> Path:
    """只读预测后再载入未来参考，生成指标/图表；不调用模型或更新参数。"""
    from src.rollout_metrics import aggregate, assess, diurnal_blocks, persistence, regions
    from src.rollout_plots import plot_case, plot_summary
    started = time.perf_counter()
    if not directory.resolve().is_relative_to(Path('results').resolve()):
        raise ValueError('分析目录必须在项目results下')
    targets = ['rollout_evaluation.json','rollout_predictions.npz','trajectory_metrics.csv','horizon_metrics.csv',
        'depth_metrics.csv','time_metrics.csv','diurnal_metrics.csv','timing_report.json','REVIEW_REPORT.md','figures']
    if any((directory/name).exists() for name in targets):
        raise FileExistsError('分析目标已存在，拒绝覆盖；保留已有输出')
    c = yaml.safe_load((directory/'rollout_config.yaml').read_text(encoding='utf-8'))
    check_hashes(c['source_hashes'])
    check_hashes(c['rollout_code_hashes'])
    records = json.loads((directory/'prediction_index.json').read_text(encoding='utf-8'))
    execution = json.loads((directory/'execution.json').read_text(encoding='utf-8'))
    if execution['status'] not in ('completed','completed_with_nonfinite_cases'):
        raise ValueError('预测运行尚未结束')
    norm = Normalizer.load(directory/'normalization.json')
    if norm.to_dict()!=c['normalization']:
        raise ValueError('固定归一化参数改变')
    source_meta = json.loads((Path(c['settings']['trained_run'])/'run_config.json').read_text(encoding='utf-8'))
    with np.load(source_meta['config']['data_path'],allow_pickle=False) as source:
        a = {key:source[key] for key in ('temperature','time','depth','asphalt_mask','layer_id','weather_time_index',*WEATHER_NAMES)}
    single = Path(c['settings']['single_step_evaluation'])
    with np.load(single/'predictions.npz',allow_pickle=False) as saved:
        tf_time,tf_pred = saved['target_time_h'],saved['prediction_deg_c']
    masks = regions(a['asphalt_mask'],a['layer_id'])
    (directory/'figures').mkdir()
    by_case = {case['case_id']:[r for r in records if r['case_id']==case['case_id']] for case in c['cases']}
    trajectories,depth_rows,time_rows,diurnal,timings,flat,paired = [],[],[],[],[],[],[]
    configuration_metadata = []
    with zipfile.ZipFile(directory/'rollout_predictions.npz','x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        put_array(archive,'depth_m',a['depth'])
        put_array(archive,'asphalt_mask',a['asphalt_mask'])
        put_array(archive,'layer_id',a['layer_id'])
        put_array(archive,'temperature_unit',np.array('degC'))
        put_array(archive,'time_unit',np.array('h'))
        put_array(archive,'depth_unit',np.array('m'))
        put_array(archive,'error_unit',np.array('K difference'))
        for case in c['cases']:
            case_clock = time.perf_counter()
            case_id,s,h = case['case_id'],case['start_h'],case['steps']
            reference = a['temperature'][s:s+h+1]
            times = a['time'][s:s+h+1]
            put_array(archive,f'{case_id}_time_h',times)
            put_array(archive,f'{case_id}_initial_temperature_deg_c',reference[0])
            put_array(archive,f'{case_id}_reference_deg_c',reference)
            put_array(archive,f'{case_id}_weather_time_index',a['weather_time_index'][s:s+h+1])
            for variable in WEATHER_NAMES:
                put_array(archive,f'{case_id}_{variable}',a[variable][s:s+h+1])
            methods = {'persistence':(persistence(reference[0],h),h,None)}
            bottom_traces = {}
            # 已有Teacher Forcing只在保存的完整覆盖区间内作为同窗口基线，全年不补造预测。
            positions = np.searchsorted(tf_time,times[1:])
            if len(positions) and positions.max()<len(tf_time) and np.array_equal(tf_time[positions],times[1:]):
                methods['teacher_forcing'] = (np.concatenate([reference[:1],tf_pred[positions]],axis=0),h,None)
            for record in by_case[case_id]:
                path = directory/record['path']
                if file_sha256(path)!=record['sha256']:
                    raise ValueError('预测分片哈希改变')
                with np.load(path,allow_pickle=False) as saved:
                    normalized = saved['temperature_normalized']
                    pred = norm.inverse('temperature',normalized.astype(np.float64))
                    completed = len(pred)-1
                    # 初始输出保存的是float32标准化再反变换，会有舍入；单独保存实际物理初值。
                    initial = saved['initial_temperature_deg_c']
                    if not np.array_equal(initial,reference[0]) or not np.array_equal(saved['time_h'],times[:completed+1]):
                        raise ValueError('初始场或时间索引不符')
                    pred[0] = initial  # 仅输出初始展示为原始值，未反馈预测、未计入误差。
                    raw_bottom = norm.inverse('temperature',saved['raw_bottom_normalized'].astype(np.float64))
                    correction = saved['correction_normalized'].astype(np.float64)*norm.statistics['temperature'].std
                method = record['method']
                methods[method] = (pred,completed,record['failure'])
                bottom_traces[method] = (raw_bottom,correction)
                put_array(archive,f'{case_id}_{method}_raw_bottom_deg_c',raw_bottom)
                put_array(archive,f'{case_id}_{method}_bottom_correction_k',correction)
                timings.append({'case_id':case_id,'experiment':case['experiment'],'method':method,
                    'start_h':s,**record['timing']})
            for method,(pred,completed,failure) in methods.items():
                metrics,dr,tr = assess(pred,reference[:completed+1],times[:completed+1],a['depth'],masks,h,c['settings']['bottom_boundary_deg_c'])
                item = {'case_id':case_id,'experiment':case['experiment'],'start_h':s,'requested_steps':h,
                    'method':method,'failure':failure,'metrics':metrics,
                    'first_nonfinite_time_h':s+failure['step'] if failure else None}
                if method in bottom_traces:
                    bottom_raw,correction = bottom_traces[method]
                    item['bottom_correction_diagnostic'] = {'steps':len(correction),
                        'raw_bottom_min_deg_c':float(bottom_raw.min()) if len(bottom_raw) else None,
                        'raw_bottom_max_deg_c':float(bottom_raw.max()) if len(bottom_raw) else None,
                        'mean_absolute_applied_k':float(np.abs(correction).mean()) if len(correction) else None,
                        'maximum_absolute_applied_k':float(np.abs(correction).max()) if len(correction) else None,
                        'standardized_boundary':float(norm.normalize('temperature',13.)),
                        'note':'float32 standardized boundary may decode within rounding of 13 degC'}
                if s<8553<=s+completed:
                    i = 8553-s
                    j = int(np.argmin(np.abs(a['depth']-.0073189823874755386)))
                    item['known_8553_diagnostic'] = {'time_h':8553,'depth_m':float(a['depth'][j]),
                        'reference_deg_c':float(reference[i,j]),'prediction_deg_c':float(pred[i,j]),
                        'error_k':float(pred[i,j]-reference[i,j]),
                        'weather_previous_and_current':{k:[float(a[k][8552]),float(a[k][8553])] for k in WEATHER_NAMES},
                        'weather_units':{'air_temperature':'degC','wind_speed':'m/s','solar_radiation':'W/m^2'}}
                if case['experiment']=='E6-6':
                    item['prefix_metrics'] = {str(k):assess(pred[:k+1],reference[:k+1],times[:k+1],a['depth'],masks,k)[0]
                        for k in (24,72,168,720,8761) if k<=completed}
                trajectories.append(item)
                common = {'case_id':case_id,'experiment':case['experiment'],'start_h':s,'requested_steps':h,'method':method}
                depth_rows.extend({**common,**row} for row in dr)
                time_rows.extend({**common,**row} for row in tr)
                diurnal.extend({**common,**row} for row in diurnal_blocks(times[:completed+1],pred,a['depth'],a['asphalt_mask']))
                for region,value in metrics['regions'].items():
                    for kind in ('whole_trajectory','terminal'):
                        if value.get(kind) is not None:
                            flat.append({**common,'region':region,'statistic':kind,'completed_steps':completed,**value[kind]})
                put_array(archive,f'{case_id}_{method}_prediction_deg_c',pred)
                put_array(archive,f'{case_id}_{method}_error_k',pred-reference[:completed+1])
            if 'raw' in methods and 'bottom_bc' in methods:
                common_steps = min(methods['raw'][1],methods['bottom_bc'][1])
                comparison = {'case_id':case_id,'requested_steps':h,'common_finite_steps':common_steps,
                    'scope':'same finite prefix; does not replace raw primary baseline','regions':{}}
                if common_steps:
                    for region,mask in masks.items():
                        if mask.any():
                            r = reference[1:common_steps+1,mask]
                            raw_error = methods['raw'][0][1:common_steps+1,mask]-r
                            bc_error = methods['bottom_bc'][0][1:common_steps+1,mask]-r
                            raw_rmse,bc_rmse = float(np.sqrt(np.mean(raw_error**2))),float(np.sqrt(np.mean(bc_error**2)))
                            comparison['regions'][region] = {'raw_rmse_k':raw_rmse,'bottom_bc_rmse_k':bc_rmse,
                                'bc_minus_raw_rmse_k':bc_rmse-raw_rmse}
                paired.append(comparison)
            reference_diurnal = diurnal_blocks(times,reference,a['depth'],a['asphalt_mask'])
            diurnal.extend({'case_id':case_id,'experiment':case['experiment'],'start_h':s,'requested_steps':h,
                'method':'comsol',**row} for row in reference_diurnal)
            # 图例规则在推理前固定：每种H最早起点，完整测试及全年各一条。
            first_start = min(k['start_h'] for k in c['cases'] if k['experiment']==case['experiment'])
            if s==first_start:
                plot_case(directory/'figures',case,times,a['depth'],reference,{k:v[0] for k,v in methods.items()},tf_time,tf_pred,
                    {k:a[k][s:s+h+1] for k in WEATHER_NAMES},bottom_traces=bottom_traces,soil_mask=masks['soil'],asphalt_mask=a['asphalt_mask'])
            configuration_metadata.append({**case,'methods':{k:{'completed_steps':v[1],'failure':v[2]} for k,v in methods.items()}})
            for timing in timings:
                if timing['case_id']==case_id:
                    timing['shared_case_postprocess_and_figures_seconds'] = time.perf_counter()-case_clock
            print(json.dumps({'analyzed_case':case_id,'methods':list(methods)},ensure_ascii=True),flush=True)
        put_array(archive,'trajectory_metadata_json',np.array(json.dumps(configuration_metadata,ensure_ascii=False)))
        put_array(archive,'teacher_forcing_available_time_h',tf_time)
        put_array(archive,'teacher_forcing_available_prediction_deg_c',tf_pred)
    horizon_rows = aggregate(trajectories)
    ref_blocks = {(r['case_id'],r['block_start_h'],r['requested_depth_m']):r for r in diurnal if r['method']=='comsol'}
    surfaces = {(r['case_id'],r['method'],r['block_start_h']):r for r in diurnal if r['requested_depth_m']==0.}
    for row in diurnal:
        ref = ref_blocks[(row['case_id'],row['block_start_h'],row['requested_depth_m'])]
        row['amplitude_error_k'] = row['amplitude_k']-ref['amplitude_k']
        row['peak_time_error_h'] = row['peak_time_h']-ref['peak_time_h']
        row['peak_lag_from_own_surface_h'] = row['peak_time_h']-surfaces[(row['case_id'],row['method'],row['block_start_h'])]['peak_time_h']
    csv_rows(directory/'trajectory_metrics.csv',flat)
    csv_rows(directory/'horizon_metrics.csv',horizon_rows)
    csv_rows(directory/'depth_metrics.csv',depth_rows)
    csv_rows(directory/'time_metrics.csv',time_rows)
    csv_rows(directory/'diurnal_metrics.csv',diurnal)
    plot_summary(directory/'figures',horizon_rows,time_rows)
    check_hashes(c['source_hashes'])
    elapsed = time.perf_counter()-started
    timing_report = {'trajectories':timings,'shared_input_load_and_verification_seconds':execution['shared_input_load_and_verification_seconds'],
        'prediction_session_seconds':execution['prediction_session_seconds'],'analysis_and_output_seconds':elapsed,
        'combined_prediction_and_analysis_seconds':execution['prediction_session_seconds']+elapsed,
        'note':'combined whole-invocation scope; shared input/figures/output not arbitrarily attributed to each trajectory',
        'single_condition_batch_size':1,'parallel_trajectory_throughput':'not measured',
        'versions':c['versions'],'device':c['device'],
        'gpu_name':c.get('runtime_gpu_name',source_meta['signature']['gpu_name']),
        'historical_training_gpu_name':source_meta['signature']['gpu_name']}
    report = {'stage':8 if source_meta['config'].get('initial_checkpoint') else (7 if source_meta['config'].get('residual_prediction') is False else 6),'suite':c['suite'],'preflight':c['preflight'],'normalization':c['normalization'],
        'trajectory_plan':c['cases'],'trajectories':trajectories,'horizon_summary':horizon_rows,
        'paired_bottom_bc_comparisons':paired,
        'teacher_forcing_reference':json.loads((single/'evaluation.json').read_text(encoding='utf-8')),
        'protected_files_unchanged':True,'initial_not_in_prediction_errors':True,
        'future_truth_used_only_for_posthoc_metrics':True,'manual_scientific_acceptance':'pending',
        'nonfinite_cases':[{'case_id':r['case_id'],'method':r['method'],'failure':r['failure']} for r in records if r['failure']],
        'timing_report':'timing_report.json','physical_acceptance_threshold':'not supplied; diagnostic results only'}
    write_json(directory/'timing_report.json',timing_report)
    write_json(directory/'rollout_evaluation.json',report)
    from src.rollout_plots import review_text
    (directory/'REVIEW_REPORT.md').write_text(review_text(report,timing_report),encoding='utf-8')
    return directory


def main() -> None:
    """独立终端入口；不自动启动完整实验，默认仅smoke。"""
    invocation_start = time.perf_counter()
    parser = argparse.ArgumentParser(description='冻结FNO自主递推及事后评价，不训练；默认4步流程检查。')
    parser.add_argument('--config',type=Path,default=Path('experiments/fno_rollout.yaml'))
    parser.add_argument('--suite',choices=('smoke','test','year','all','timing'),default='smoke')
    parser.add_argument('--horizon',type=int,choices=(24,168,720,1315,8761),help='仅suite timing使用，单轨迹完整读入到输出计时')
    parser.add_argument('--bc',choices=('raw','bottom','compare'),default='compare')
    parser.add_argument('--stage',choices=('run','analyze','all'),default='all')
    parser.add_argument('--run',type=Path)
    parser.add_argument('--migration-config',type=Path,help='显式推理硬件迁移与来源路径配置')
    parser.add_argument('--output-root',type=Path,help='新建递推输出根目录，不覆盖历史实验')
    args = parser.parse_args()
    try:
        if args.stage=='analyze':
            if args.run is None:
                raise ValueError('analyze需要--run实际递推目录')
            directory = analyze(args.run)
        else:
            if args.run is not None:
                raise ValueError('--run仅用于只分析已有预测，不覆盖运行')
            if (args.suite=='timing') != (args.horizon is not None):
                raise ValueError('--horizon必须且只能与--suite timing一起使用')
            from dataclasses import replace
            config = RolloutConfig.load(args.config)
            if args.migration_config is not None:
                config = replace(config,migration_config=str(args.migration_config))
            if args.output_root is not None:
                config = replace(config,output_root=str(args.output_root))
            directory = execute(config,args.suite,args.bc,args.horizon)
            if args.stage=='all':
                analyze(directory)
        if (directory/'timing_report.json').exists():
            timing = json.loads((directory/'timing_report.json').read_text(encoding='utf-8'))
            timing['complete_invocation_wall_seconds'] = time.perf_counter()-invocation_start
            timing['complete_invocation_scope'] = 'this CLI invocation through files/figures/review output; analyze-only excludes previous prediction run'
            timing['fresh_single_condition_end_to_end'] = args.suite=='timing' and args.stage=='all' and args.bc!='compare'
            write_json(directory/'timing_report.json',timing)
        print(f'ROLLOUT_DIRECTORY={directory}',flush=True)
    except (OSError,ValueError,TypeError,RuntimeError,KeyError) as error:
        parser.error(str(error))


if __name__=='__main__':
    main()
