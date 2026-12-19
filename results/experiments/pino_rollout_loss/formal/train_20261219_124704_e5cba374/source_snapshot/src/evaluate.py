"""冻结威海最佳FNO的独立测试集单步评价及推理计时，不训练、不调参。

Teacher forcing：每个样本均读取真实T(t)，预测T(t+1)，不会将预测反馈到下一个输入。
指标e=T_pred−T_COMSOL，RMSE=sqrt(sum(e²)/元素数)，MAE=sum(|e|)/元素数。
温度绝对值保存degC；误差为K温差（数值等价℃温差）。来源：第五阶段用户要求。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import file_sha256, prepare_data_loaders
from src.fno_official import FNOConfig, OfficialFNO1d
from src.normalization import Normalizer
from src.migration import MigrationPolicy, load_migration_policy, verify_signature
from src.train import TrainConfig, configure_randomness, create_run_directory, road_signature, write_json


def error_statistics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float | int]:
    """同形非空有限数组；全元素聚合，输入degC，误差输出K温差。"""
    p,r = np.asarray(prediction,dtype=np.float64),np.asarray(reference,dtype=np.float64)
    if p.shape != r.shape or p.size == 0 or not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError('评价数组须为同形、非空且有限，不允许广播或填补')
    difference = p-r
    return {'rmse_k':float(np.sqrt(np.mean(difference**2))),
        'mae_k':float(np.mean(np.abs(difference))),'bias_k':float(np.mean(difference)),
        'max_absolute_error_k':float(np.max(np.abs(difference))),'elements':int(p.size)}


def select_cases(reference_deg_c: np.ndarray, current_deg_c: np.ndarray) -> dict[str, int]:
    """预先固定规则：真值路表最高/最低，真值路表一小时升/降幅最大；并列取最早。"""
    if reference_deg_c.ndim != 2 or reference_deg_c.shape != current_deg_c.shape:
        raise ValueError('典型时刻选择要求同形(time,depth)')
    surface = reference_deg_c[:,0]
    change = surface-current_deg_c[:,0]
    return {'hottest_surface':int(np.argmax(surface)),'coldest_surface':int(np.argmin(surface)),
        'largest_surface_rise':int(np.argmax(change)),'largest_surface_drop':int(np.argmin(change))}


def summarize(prediction: np.ndarray, reference: np.ndarray, current: np.ndarray,
              depth_m: np.ndarray, asphalt_mask: np.ndarray, layer_id: np.ndarray,
              bottom_deg_c: float) -> dict[str, Any]:
    """沿用源布尔掩码和层号；深度/时间统计直接计算，不引入新的材料界面。"""
    error_statistics(prediction,reference)
    if reference.ndim != 2:
        raise ValueError('评价要求(time,depth)数组')
    n = reference.shape[1]
    if (current.shape != reference.shape or depth_m.shape != (n,)
        or asphalt_mask.shape != (n,) or asphalt_mask.dtype != np.bool_ or not asphalt_mask.any()
        or layer_id.shape != (n,) or not np.all(np.diff(depth_m)>0)):
        raise ValueError('评价维度、坐标或源掩码不合法')
    result = {'global':error_statistics(prediction,reference)}
    for name, mask in {'asphalt':asphalt_mask,'SMA':layer_id==0,'AC':layer_id==1}.items():
        result[name] = error_statistics(prediction[:,mask],reference[:,mask]) if mask.any() else {'unavailable':'no grid nodes'}
    result['surface'] = error_statistics(prediction[:,0],reference[:,0])
    result['bottom_vs_comsol'] = error_statistics(prediction[:,-1],reference[:,-1])
    result['bottom_vs_prescribed'] = error_statistics(prediction[:,-1],np.full(len(prediction),bottom_deg_c))
    # 极端子集只按COMSOL路表真值5%/95%分位阈值决定，阈值不用于训练。
    low,high = np.quantile(reference[:,0],[.05,.95])
    result['extremes'] = {'rule':'reference surface <=5th percentile / >=95th percentile; ties included',
        'thresholds_deg_c':[float(low),float(high)]}
    for name, mask in (('cold',reference[:,0]<=low),('hot',reference[:,0]>=high)):
        result['extremes'][name] = {'samples':int(mask.sum()),'global':error_statistics(prediction[mask],reference[mask]),
            'surface':error_statistics(prediction[mask,0],reference[mask,0])}
    return result


def timing_summary(seconds: list[float], batch_size: int) -> dict[str, float | int]:
    """重复测量统计；吞吐率为Batch样本数除以每次平均耗时，不含预热。"""
    a = np.asarray(seconds,dtype=float)
    if a.size == 0 or not np.isfinite(a).all() or np.any(a<=0):
        raise ValueError('计时必须为非空正有限数')
    return {'repeats':len(seconds),'mean_ms':float(a.mean()*1000),
        'median_ms':float(np.median(a)*1000),'p95_ms':float(np.quantile(a,.95)*1000),
        'samples_per_second':float(batch_size/a.mean())}


def benchmark_inference(model: torch.nn.Module, dataset: Any, normalizer: Normalizer,
                        device: torch.device, repeats: int = 50, warmup: int = 10) -> dict:
    """仅用训练集首16个样本计时；预热、CUDA同步，区分纯模型和端到端。

    端到端含动态Dataset构造/归一化、stack、H2D、前向、D2H及NumPy反归一化。
    不含磁盘NPZ加载、模型初始化和结果写盘；纯模型在缓存设备输入上计时。
    """
    if repeats < 1 or warmup < 1 or len(dataset)<16:
        raise ValueError('重复数/预热数须为正且训练集至少有16个样本')
    def sync() -> None:
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    result = {'device':str(device),'warmup':warmup,'timing_dataset':'first 16 training samples',
        'method':'perf_counter with pre/post CUDA synchronize; no disk load or file output'}
    model.eval()
    with torch.no_grad():
        for size in (1,16):
            cached = torch.stack([dataset[i]['input'] for i in range(size)]).to(device)
            def pure() -> None:
                model(cached)
            def end_to_end() -> None:
                x = torch.stack([dataset[i]['input'] for i in range(size)]).to(device)
                y = model(x).cpu().numpy().astype(np.float64)
                normalizer.inverse('temperature',y)
            values = {}
            for name,call in (('model_forward',pure),('end_to_end',end_to_end)):
                for _ in range(warmup):
                    call()
                seconds = []
                for _ in range(repeats):
                    sync()
                    start = time.perf_counter()
                    call()
                    sync()
                    seconds.append(time.perf_counter()-start)
                values[name] = timing_summary(seconds,size)
            result[f'batch_{size}'] = values
    return result


def plot_results(directory: Path, time_h: np.ndarray, depth_m: np.ndarray, reference: np.ndarray,
                 prediction: np.ndarray, baseline: np.ndarray, current: np.ndarray) -> None:
    """固定真值规则选样；全深度/沥青放大均输出，真值与预测共用色标。"""
    difference = prediction-reference
    for zoom,mask in (('full',np.ones(len(depth_m),dtype=bool)),('asphalt',depth_m<=.18+1e-8)):
        fig,axes = plt.subplots(1,3,figsize=(14,4))
        low = min(reference[:,mask].min(),prediction[:,mask].min())
        high = max(reference[:,mask].max(),prediction[:,mask].max())
        scale = max(float(np.abs(difference[:,mask]).max()),1e-12)
        for ax,a,title in zip(axes,(reference,prediction,difference),('COMSOL','FNO teacher forcing','FNO - COMSOL'),strict=True):
            is_error = title.startswith('FNO -')
            im = ax.pcolormesh(time_h,depth_m[mask],a[:,mask].T,shading='auto',cmap='coolwarm',
                vmin=-scale if is_error else low,vmax=scale if is_error else high)
            ax.set(xlabel='Target time (h)',ylabel='Depth (m)',title=title)
            ax.invert_yaxis()
            fig.colorbar(im,ax=ax,label='Error (K difference)' if is_error else 'Temperature (degC)')
        fig.tight_layout()
        fig.savefig(directory/f'heatmaps_{zoom}.png',dpi=160)
        plt.close(fig)
        cases = select_cases(reference,current)
        fig,axes = plt.subplots(1,4,figsize=(14,4))
        for ax,(name,index) in zip(axes,cases.items(),strict=True):
            for values,label in ((reference,'COMSOL'),(prediction,'FNO'),(baseline,'Persistence')):
                ax.plot(values[index,mask],depth_m[mask],label=label)
            ax.set(xlabel='Temperature (degC)',ylabel='Depth (m)',title=f'{name}\nt={time_h[index]:g} h')
            ax.invert_yaxis()
            ax.grid(alpha=.3)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(directory/f'profiles_{zoom}.png',dpi=160)
        plt.close(fig)
    fig,axes = plt.subplots(3,1,figsize=(10,8))
    for ax,desired_depth in zip(axes,(0.,.02,.10),strict=True):
        node = int(np.argmin(np.abs(depth_m-desired_depth)))
        for values,label in ((reference,'COMSOL'),(prediction,'FNO'),(baseline,'Persistence')):
            ax.plot(time_h,values[:,node],label=label)
        ax.set(xlabel='Target time (h)',ylabel='Temperature (degC)',title=f'Actual grid depth={depth_m[node]:.5f} m')
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory/'temperature_timeseries.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for values,label in ((prediction,'FNO'),(baseline,'Persistence')):
        err = values-reference
        axes[0].plot(depth_m,np.sqrt(np.mean(err**2,axis=0)),label=label)
    axes[0].set(xlabel='Depth (m)',ylabel='RMSE (K difference)')
    axes[0].legend()
    stride = max(1,int(np.ceil(reference.size/50000)))
    axes[1].scatter(reference.ravel()[::stride],prediction.ravel()[::stride],s=2,alpha=.3)
    limits = [min(reference.min(),prediction.min()),max(reference.max(),prediction.max())]
    axes[1].plot(limits,limits,'k--')
    axes[1].set(xlabel='COMSOL (degC)',ylabel='FNO (degC)',title='Fixed-stride sampling, up to 50000 points')
    fig.tight_layout()
    fig.savefig(directory/'depth_rmse_scatter.png',dpi=160)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(10,4))
    for values,label in ((prediction,'FNO'),(baseline,'Persistence')):
        ax.plot(time_h,np.sqrt(np.mean((values-reference)**2,axis=1)),label=label)
    ax.set(xlabel='Target time (h)',ylabel='Per-target full-field RMSE (K difference)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory/'per_time_rmse.png',dpi=160)
    plt.close(fig)


def evaluate(run: Path, repeats: int = 50, warmup: int = 10, *,
             migration_config: str | Path | MigrationPolicy | None = None,
             output_root: Path | None = None) -> Path:
    """仅接受已完成正式训练；严格签名匹配，创建独立输出，不覆盖训练结果。"""
    if not run.resolve().is_relative_to(Path('results').resolve()):
        raise ValueError('评价输入必须为本项目results下实验目录')
    metadata = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    if (metadata['mode'] != 'train' or summary['interrupted'] or
        summary['status'] not in ('completed','early_stopped') or not summary.get('input_hashes_unchanged')):
        raise ValueError('只允许已完成模型选择及输入完整性检查的正式训练，不评价smoke或中断运行')
    values = metadata['config'].copy()
    values['n_modes'] = tuple(values['n_modes'])
    config = TrainConfig(**values)
    config.validate()
    configure_randomness(config.seed)
    norm = Normalizer.load(run/'normalization.json')
    policy = load_migration_policy(migration_config)
    bundle = prepare_data_loaders(config.data_path,normalizer=norm,batch_size=config.batch_size,
                                  seed=config.seed,migration_config=policy)
    from src.preflight import check_reviewed_data
    check_reviewed_data(bundle,config.normalization_path)
    model = OfficialFNO1d() if config.residual_prediction else OfficialFNO1d(FNOConfig(residual=False))
    expected = road_signature(config,bundle,model)
    try:
        signature_verification = verify_signature(metadata['signature'],expected,policy=policy,checkpoint=run/'best.pt')
    except ValueError as error:
        raise ValueError(f'评价代码/数据/归一化/模型/环境签名不匹配：{error}') from error
    best_hash,last_hash = file_sha256(run/'best.pt'),file_sha256(run/'last.pt')
    checkpoint = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    history = json.loads((run/'history.json').read_text(encoding='utf-8'))
    metric = 'val_rollout_global_rmse_k' if config.initial_checkpoint else 'val_loss_total'
    selected = min(history,key=lambda row:row[metric])
    if (checkpoint['signature'] != metadata['signature'] or checkpoint['epoch'] != selected['epoch'] or
        checkpoint['epoch'] != summary['best_epoch'] or selected[metric] != summary['best_validation_loss']):
        raise ValueError('最佳Checkpoint或验证集模型选择依据不一致')
    model.load_state_dict(checkpoint['model'],strict=True)
    device = torch.device(config.device)
    model.to(device).eval()
    arrays = bundle.data.arrays
    indices = bundle.datasets['test'].target_indices
    prediction = np.empty((len(indices),len(arrays['depth'])),dtype=np.float64)
    offset = 0
    with torch.no_grad():
        for batch in bundle.loaders['test']:
            count = len(batch['target_index'])
            if not np.array_equal(batch['target_index'].numpy(),indices[offset:offset+count]):
                raise ValueError('测试Loader顺序不符')
            output = model(batch['input'].to(device))[:,0].cpu().numpy().astype(np.float64)
            prediction[offset:offset+count] = norm.inverse('temperature',output)
            offset += count
    if offset != 1315:
        raise ValueError('测试集数量不符')
    reference,current = arrays['temperature'][indices],arrays['temperature'][indices-1]
    depth,mask,layers = arrays['depth'],arrays['asphalt_mask'],arrays['layer_id']
    result = {'units':{'temperature':'degC','error':'K difference','depth':'m','time':'h'},
        'method':'one-step teacher forcing; COMSOL true current state for every sample',
        'test_samples':len(indices),'target_time_h':[float(indices[0]),float(indices[-1])],
        'selected_epoch':checkpoint['epoch'],'best_sha256':best_hash,'last_sha256':last_hash,
        'dataset_sha256':bundle.data.sha256,'normalization':norm.to_dict(),
        'fno':summarize(prediction,reference,current,depth,mask,layers,config.bottom_boundary_deg_c),
        'persistence':summarize(current,reference,current,depth,mask,layers,config.bottom_boundary_deg_c),
        'typical_case_rule':'COMSOL surface max/min and hourly rise/drop max; first tie; independent of prediction',
        'typical_cases':{k:{'test_position':v,'target_time_h':float(indices[v])} for k,v in select_cases(reference,current).items()},
        'test_used_for_tuning':False,'manual_scientific_acceptance':'pending'}
    result['signature_verification'] = signature_verification
    result['source_verification'] = bundle.data.acceptance
    difference = prediction-reference
    i,j = np.unravel_index(np.argmax(np.abs(difference)),difference.shape)
    result['worst_absolute_error'] = {'target_time_h':float(indices[i]),'current_time_h':float(indices[i]-1),
        'depth_m':float(depth[j]),'node':int(j),'layer':str(arrays['layer_name'][j]),
        'reference_deg_c':float(reference[i,j]),'prediction_deg_c':float(prediction[i,j]),
        'signed_error_k':float(difference[i,j]),
        'weather':{name:{'current':float(arrays[name][indices[i]-1]),'next':float(arrays[name][indices[i]])}
            for name in ('air_temperature','wind_speed','solar_radiation')},
        'weather_units':{'air_temperature':'degC','wind_speed':'m/s','solar_radiation':'W/m^2'}}
    result['efficiency'] = benchmark_inference(model,bundle.datasets['train'],norm,device,repeats,warmup)
    result['efficiency'].update({'gpu_name':expected.get('gpu_name',summary['gpu_name']),
        'historical_training_gpu_name':summary['gpu_name'],'versions':expected['versions'],
        'training_seconds':summary['checkpoint_training_seconds'],'mean_epoch_seconds':summary.get('mean_epoch_seconds'),
        'gpu_peak_allocated_bytes':summary['gpu_peak_allocated_bytes'],
        'parameter_elements':sum(p.numel() for p in model.parameters()),
        'real_scalar_parameters':sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()),
        'actual_retained_modes_per_layer':[list(c.n_modes) for c in model.fno.fno_blocks.convs]})
    directory = create_run_directory(output_root if output_root is not None else run/'evaluation','single_step')
    np.savez_compressed(directory/'predictions.npz',target_time_h=arrays['time'][indices],current_time_h=arrays['time'][indices-1],
        weather_time_index=arrays['weather_time_index'][indices],depth_m=depth,reference_deg_c=reference,
        prediction_deg_c=prediction,persistence_deg_c=current,temperature_unit=np.array('degC'),error_unit=np.array('K difference'))
    for filename,axis,names in (('depth_errors.csv',0,('depth_m','layer')),('time_errors.csv',1,('target_time_h',))):
        with (directory/filename).open('x',encoding='utf-8',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow([*names,'fno_rmse_k','fno_mae_k','fno_bias_k','persistence_rmse_k','persistence_mae_k','persistence_bias_k'])
            for index in range(reference.shape[1-axis]):
                p,r,b = (a[:,index] if axis==0 else a[index] for a in (prediction,reference,current))
                metrics = [error_statistics(a,r) for a in (p,b)]
                coordinates = [float(depth[index]),str(arrays['layer_name'][index])] if axis==0 else [float(indices[index])]
                writer.writerow([*coordinates,*[m[k] for m in metrics for k in ('rmse_k','mae_k','bias_k')]])
    plot_results(directory,arrays['time'][indices],depth,reference,prediction,current,current)
    if (file_sha256(config.data_path)!=bundle.data.sha256 or file_sha256(run/'best.pt')!=best_hash
        or file_sha256(run/'last.pt')!=last_hash or Normalizer.load(run/'normalization.json').to_dict()!=norm.to_dict()):
        raise ValueError('评价期间输入数据、统计量或Checkpoint改变')
    for source in bundle.data.acceptance['source_hashes'].values():
        if file_sha256(source['path']) != source['sha256']:
            raise ValueError('评价期间原始来源哈希变化')
    result['input_hashes_unchanged'] = True
    if policy is not None:
        policy.record()
    write_json(directory/'evaluation.json',result)
    return directory


def main() -> None:
    """正式训练完成后手动调用；不接受权重覆盖或隐式不匹配加载。"""
    # Windows默认GBK终端不一定能显示数学减号；CLI帮助使用普通中文，公式留在文档中。
    parser = argparse.ArgumentParser(description='冻结威海最佳FNO，进行独立测试集单步评价和推理计时；不训练、不调参。')
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--timing-repeats',type=int,default=50)
    parser.add_argument('--timing-warmup',type=int,default=10)
    parser.add_argument('--migration-config',type=Path,help='显式推理迁移授权配置')
    parser.add_argument('--output-root',type=Path,help='新建评价输出根目录，不覆盖历史结果')
    args = parser.parse_args()
    try:
        print(evaluate(args.run,args.timing_repeats,args.timing_warmup,
                       migration_config=args.migration_config,output_root=args.output_root))
    except (OSError,ValueError,TypeError,RuntimeError,KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
