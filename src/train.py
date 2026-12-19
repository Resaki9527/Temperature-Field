"""FNO单步训练及Epoch边界恢复；残差已在模型内部完成，禁止再次添加当前温度。

训练/验证目标为标准化绝对温度(B,1,N)。综合损失由losses.py定义；
模型选择、调度、提前停止均仅依据验证综合损失。测试Loader永不迭代。
默认CLI为2 Epoch smoke，100 Epoch正式训练必须显式选择--mode train。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import time
from typing import Any, Callable
import uuid

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import yaml

from src.dataset import CHANNELS, file_sha256, prepare_data_loaders
from src.fno_official import FNOConfig, OfficialFNO1d
from src.losses import EpochMetrics, TemperatureLoss
from src.normalization import Normalizer


def canonical(value: Any) -> Any:
    """JSON规范化元数据，用于严格比较配置，统一tuple/list存储差异。"""
    return json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))


@dataclass
class TrainConfig:
    """暂定基准配置；Epoch数可覆盖，其余模型/数据约定保持第一、二阶段不变。"""

    grid_size: int = 512
    in_channels: int = 8
    out_channels: int = 1
    n_modes: tuple[int, ...] = (32,)
    hidden_channels: int = 64
    n_layers: int = 4
    residual_prediction: bool = True
    positional_embedding: None = None
    domain_padding: None = None
    activation: str = 'gelu'
    batch_size: int = 16
    epochs: int = 100
    optimizer: str = 'AdamW'
    learning_rate: float = .001
    weight_decay: float = .0001
    rollout_steps: int = 1
    lambda_rollout: float = 0.
    initial_checkpoint: str | None = None
    lambda_pde: float = 0.
    lambda_asphalt: float = 1.
    scheduler: str = 'ReduceLROnPlateau'
    scheduler_factor: float = .5
    scheduler_patience: int = 5
    min_learning_rate: float = .000001
    early_stopping_patience: int = 20
    gradient_clip_norm: float = 1.
    seed: int = 42
    dtype: str = 'float32'
    device: str = 'cuda'
    data_path: str = 'data/processed/weihai/dataset_512.npz'
    normalization_path: str = 'results/metrics/weihai_fno_normalization.json'
    output_root: str = 'results/experiments'
    bottom_boundary_deg_c: float = 13.

    def validate(self) -> None:
        """拒绝未知/不兼容科研配置，不通过隐式设备回退改变运行。"""
        fixed = {'grid_size':512,'in_channels':8,'out_channels':1,'n_modes':(32,),
            'hidden_channels':64,'n_layers':4,
            'positional_embedding':None,'dtype':'float32','optimizer':'AdamW',
            'scheduler':'ReduceLROnPlateau','domain_padding':None,'activation':'gelu'}
        if not isinstance(self.residual_prediction, bool):
            raise ValueError('residual_prediction必须为布尔值')
        if not math.isfinite(self.lambda_pde) or self.lambda_pde < 0:
            raise ValueError('lambda_pde必须非负有限')
        if self.lambda_pde > 0 and self.residual_prediction:
            raise ValueError('第七阶段PINO必须直接输出绝对温度')
        if self.initial_checkpoint is not None:
            if (self.rollout_steps != 24 or type(self.rollout_steps) is not int or self.lambda_rollout != .2
                    or self.lambda_pde != 1 or self.lambda_asphalt != 1 or self.residual_prediction):
                raise ValueError('第八阶段固定24步、0.2权重和首步PINO配置')
            if Path(self.output_root).resolve() != Path('results/experiments/pino_rollout_loss').resolve():
                raise ValueError('第八阶段必须使用独立输出目录')
        elif self.rollout_steps != 1 or self.lambda_rollout != 0:
            raise ValueError('第八阶段必须指定初始化权重')
        for key,value in fixed.items():
            if getattr(self,key) != value:
                raise ValueError(f'本阶段固定配置不一致：{key}')
        for key in ('batch_size','epochs','early_stopping_patience'):
            if not isinstance(getattr(self,key),int) or isinstance(getattr(self,key),bool) or getattr(self,key) <= 0:
                raise ValueError(f'{key}必须为正整数')
        if not isinstance(self.scheduler_patience,int) or self.scheduler_patience < 0:
            raise ValueError('scheduler_patience必须为非负整数')
        for key in ('learning_rate','min_learning_rate','gradient_clip_norm'):
            if not math.isfinite(getattr(self,key)) or getattr(self,key) <= 0:
                raise ValueError(f'{key}必须为正有限数')
        if not 0 < self.scheduler_factor < 1 or self.min_learning_rate > self.learning_rate:
            raise ValueError('调度factor或最小学习率非法')
        if any(not math.isfinite(v) or v < 0 for v in (self.weight_decay,self.lambda_asphalt)):
            raise ValueError('权重衰减和沥青权重必须非负有限')
        if self.device not in ('cpu','cuda'):
            raise ValueError('device仅支持cpu或cuda')
        if not math.isfinite(self.bottom_boundary_deg_c):
            raise ValueError('规定底温必须是有限degC值')

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        """读取YAML（safe_load），不忽略未知配置键。"""
        values = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(values,dict):
            raise ValueError('YAML配置必须为映射')
        if 'n_modes' in values:
            values['n_modes'] = tuple(values['n_modes'])
        result = cls(**values)
        result.validate()
        return result


def configure_randomness(seed: int) -> None:
    """记录且固定Python/NumPy/Torch随机性；不宣称跨版本或跨设备逐位相同。"""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def rng_state(generator: torch.Generator | None) -> dict:
    """将随机状态转为安全可读的Tensor及基础类型，避免pickle函数或NumPy对象。"""
    state = np.random.get_state()
    return {'python':random.getstate(),'numpy':[state[0],state[1].tolist(),state[2],state[3],state[4]],
        'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'loader_generator':generator.get_state() if generator is not None else None}


def restore_rng(state: dict, generator: torch.Generator | None) -> None:
    """恢复Epoch边界随机状态（包括训练集采样器）；恢复后不预先迭代Loader。"""
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state['torch_cuda']:
        if len(state['torch_cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA随机状态设备数量不一致')
        torch.cuda.set_rng_state_all([v.cpu() for v in state['torch_cuda']])
    if (generator is None) != (state['loader_generator'] is None):
        raise ValueError('训练采样器随机状态不匹配')
    if generator is not None:
        generator.set_state(state['loader_generator'].cpu())


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              temperature_std: float, surface_index: int, bottom_index: int,
              device: torch.device, optimizer: torch.optim.Optimizer | None = None,
              gradient_clip_norm: float = 1., metrics_factory: Callable | None = None,
              bottom_reference_normalized: float | None = None) -> dict:
    """训练时更新参数；验证时eval+no_grad，不更新参数。全Epoch按实际元素累计。"""
    training = optimizer is not None
    started = time.perf_counter()
    model.train(training)
    metrics = (metrics_factory() if metrics_factory is not None else
        EpochMetrics(criterion.asphalt_mask,temperature_std,surface_index,bottom_index,criterion.lambda_asphalt,
                     bottom_reference_normalized))
    largest_norm = 0.
    component_sums = {'data_loss':0., 'pde_loss':0., 'pde_raw_w2_m6':0., 'total_loss':0.}
    component_samples = 0
    horizon_sums = None
    rollout_sum = 0.
    from src.pde_loss import PINOTemperatureLoss
    from src.rollout_loss import window_forward
    with torch.enable_grad() if training else torch.no_grad():
        for batch in loader:
            x,target = batch['input'].to(device),batch['target'].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            if 'weather' in batch:
                outputs,reference,losses = window_forward(model,criterion,batch,device,criterion.lambda_rollout)
                prediction,target = outputs[0],reference[:,:1]
                # 仅分离日志副本，损失始终连接所有预测状态。
                sq = ((torch.cat(outputs,1).detach().double()-reference.double())*temperature_std).square()
                values = torch.stack((sq.mean(-1).sum(0),sq[:,:,criterion.asphalt_mask].mean(-1).sum(0)))
                horizon_sums = values if horizon_sums is None else horizon_sums+values
                rollout_sum += float(losses['rollout'].detach())*len(target)
            else:
                prediction = model(x)
                losses = (criterion(prediction,target,x[:,0:1,:]) if isinstance(criterion,PINOTemperatureLoss)
                          else criterion(prediction,target))
            if isinstance(criterion,PINOTemperatureLoss):
                count = len(target)
                component_samples += count
                for key, source in (('data_loss','data'),('pde_loss','pde'),('pde_raw_w2_m6','pde_raw_w2_m6'),('total_loss','total')):
                    component_sums[key] += float(losses[source].detach())*count
            if not bool(torch.isfinite(losses['total'])):
                raise ValueError('训练损失非有限，停止，不跳过异常Batch')
            if training:
                losses['total'].backward()
                gradients = [p.grad for p in model.parameters() if p.requires_grad]
                if any(g is None for g in gradients) or not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()):
                    raise ValueError('参数梯度缺失或含NaN/Inf')
                norm = nn.utils.clip_grad_norm_(model.parameters(),gradient_clip_norm,error_if_nonfinite=True)
                largest_norm = max(largest_norm,float(norm))
                optimizer.step()
                if not bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()):
                    raise ValueError('优化后参数非有限，停止')
            metrics.update(prediction,target)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    result = metrics.compute()
    if component_samples:
        result.update({k:v/component_samples for k,v in component_sums.items()})
        result['loss_total'] = result['total_loss']
    if horizon_sums is not None:
        result['loss_pde'] = result['pde_loss']
        result['loss_rollout'] = rollout_sum/component_samples
        result['loss_single'] = result['data_loss']+criterion.lambda_pde*result['pde_loss']
        for region,values in zip(('global','asphalt'),horizon_sums,strict=True):
            result[f'rollout_{region}_rmse_k'] = float((values.mean()/component_samples).sqrt())
            for j,value in enumerate((values/component_samples).sqrt().tolist(),1):
                result[f'step_{j:02d}_{region}_rmse_k'] = value
    return {**result,'max_gradient_norm_before_clip':largest_norm,
            'elapsed_seconds':time.perf_counter()-started}


@dataclass
class SelectionState:
    """严格下降才算改进；相等也计为一次未改进，阈值0。"""

    best_loss: float = math.inf
    best_epoch: int = 0
    bad_epochs: int = 0

    def update(self, loss: float, epoch: int) -> bool:
        """仅传入验证综合损失；返回是否应保存最佳模型。"""
        if not math.isfinite(loss):
            raise ValueError('验证综合损失非有限')
        if loss < self.best_loss:
            self.best_loss,self.best_epoch,self.bad_epochs = loss,epoch,0
            return True
        self.bad_epochs += 1
        return False


def replace_file(temporary: Path, destination: Path) -> None:
    """Windows索引/杀毒短暂占用时有限重试原子替换；不删除目标或放宽数值检查。"""
    for attempt in range(10):
        try:
            os.replace(temporary,destination)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05*(attempt+1))


def save_checkpoint(path: Path, payload: dict) -> None:
    """先写临时文件再原子替换，仅更新本次实验的目标Checkpoint。"""
    temporary = path.with_name(path.name+'.tmp')
    torch.save(payload,temporary)
    replace_file(temporary,path)


def make_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, scheduler: Any,
                    epoch: int, selection: SelectionState, signature: dict,
                    generator: torch.Generator | None, history: list, elapsed: float) -> dict:
    """完整Epoch边界快照；官方非张量_metadata由签名中的实际模型配置代替。"""
    return {'schema_version':1,'model':{k:v for k,v in model.state_dict().items() if isinstance(v,torch.Tensor)},
        'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,
        'selection':asdict(selection),'signature':canonical(signature),'rng':rng_state(generator),
        'history':history,'elapsed_seconds':elapsed,'checkpoint_boundary':'completed_epoch'}


def load_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler: Any, signature: dict, generator: torch.Generator | None) -> dict:
    """安全weights_only读取；不匹配时在加载参数前拒绝，不静默迁移实验条件。"""
    payload = torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('signature',{}).get('gpu_name') != canonical(signature).get('gpu_name'):
        raise ValueError('恢复训练签名不匹配：GPU硬件迁移需另行审核；推理迁移授权不适用于恢复训练')
    if payload.get('schema_version') != 1 or payload.get('signature') != canonical(signature):
        raise ValueError('Checkpoint模型/数据/归一化/配置/代码或环境签名不匹配')
    if payload.get('checkpoint_boundary') != 'completed_epoch':
        raise ValueError('仅支持完整Epoch边界恢复')
    model.load_state_dict(payload['model'],strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    restore_rng(payload['rng'],generator)
    return payload


def write_json(path: Path, data: Any) -> None:
    """只更新新建实验目录内指定JSON，禁止NaN/Inf序列化。"""
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    replace_file(temporary,path)


def write_history(directory: Path, history: list[dict]) -> None:
    """保存Epoch CSV和完整精度JSON，后续可由Checkpoint重建。"""
    write_json(directory/'history.json',history)
    if history:
        temporary = directory/'history.csv.tmp'
        with temporary.open('w',encoding='utf-8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        replace_file(temporary,directory/'history.csv')


def plot_history(directory: Path, history: list[dict], metric_unit: str = 'K') -> None:
    """绘制Loss（无量纲）、RMSE（K温差）及学习率，使用独立图文件。"""
    if not history:
        return
    epochs = [r['epoch'] for r in history]
    rmse_key = 'global_rmse_k' if metric_unit == 'K' else 'global_rmse_dimensionless'
    for filename,keys,ylabel in (
        ('loss.png',('train_loss_total','val_loss_total'),
         'Standardized composite loss (dimensionless)' if metric_unit == 'K' else 'Standardized global MSE (dimensionless)'),
        ('rmse.png',(f'train_{rmse_key}',f'val_{rmse_key}'),
         'Temperature RMSE (K difference)' if metric_unit == 'K' else 'RMSE (dimensionless original scale)'),
        ('learning_rate.png',('learning_rate',),'Learning rate')):
        fig,ax = plt.subplots(figsize=(7,4))
        for key in keys:
            ax.plot(epochs,[r[key] for r in history],label=key)
        ax.set(xlabel='Epoch / fixed-subset iteration',ylabel=ylabel)
        ax.legend()
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(directory/filename,dpi=160)
        if filename == 'loss.png':
            ax.set_yscale('log')
            fig.savefig(directory/'loss_log.png',dpi=160)
        plt.close(fig)
    if metric_unit == 'K' and 'train_asphalt_rmse_k' in history[0]:
        fig,ax = plt.subplots(figsize=(7,4))
        for split in ('train','val'):
            ax.plot(epochs,[r[f'{split}_asphalt_rmse_k'] for r in history],label=split)
        ax.set(xlabel='Epoch',ylabel='Asphalt RMSE (K difference)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory/'asphalt_rmse.png',dpi=160)
        plt.close(fig)


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
        criterion: nn.Module, temperature_std: float, surface_index: int, bottom_index: int,
        config: TrainConfig, directory: Path, signature: dict, resume: Path | None = None,
        metrics_factory: Callable | None = None, metric_unit: str = 'K',
        bottom_reference_normalized: float | None = None) -> dict:
    """在独立目录执行Epoch；恢复采用新目录，保留父实验并继承完整历史与最佳快照。

    中断时不覆盖last.pt为半个Epoch状态：从最近完整边界重放未完成Epoch。
    """
    if metric_unit not in ('K','1'):
        raise ValueError('指标单位必须显式为K温差或无量纲1')
    for name in ('last.pt','best.pt','history.json','history.csv','summary.json','tensorboard'):
        if (directory/name).exists():
            raise FileExistsError(f'实验输出已经存在，不覆盖：{directory/name}')
    device = torch.device(config.device)
    model.to(device)
    criterion.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=config.scheduler_factor,
        patience=config.scheduler_patience,min_lr=config.min_learning_rate,threshold=0.,threshold_mode='abs')
    selection,history,start,elapsed = SelectionState(),[],0,0.
    best_snapshot = None
    generator = train_loader.generator
    if resume is not None:
        payload = load_checkpoint(resume,model,optimizer,scheduler,signature,generator)
        start,history,elapsed = payload['epoch'],payload['history'],payload['elapsed_seconds']
        selection = SelectionState(**payload['selection'])
        best_snapshot = payload.get('best_snapshot')
        if best_snapshot is None and selection.best_epoch == start and start:
            best_snapshot = {k:v for k,v in payload.items() if k != 'best_snapshot'}
        if start > config.epochs:
            raise ValueError('恢复目标Epoch小于已完成Epoch')
    if best_snapshot is not None:
        save_checkpoint(directory/'best.pt',best_snapshot)
    writer = SummaryWriter(str(directory/'tensorboard'),purge_step=start+1 if resume else None)
    for row in history:
        for key,value in row.items():
            if key != 'epoch':
                writer.add_scalar(key,value,row['epoch'])
    write_history(directory,history)
    # 初始边界可在第一个Epoch中断后恢复；selection含inf，仅进入Tensor checkpoint，不写JSON。
    boundary = make_checkpoint(model,optimizer,scheduler,start,selection,signature,generator,history,elapsed)
    boundary['best_snapshot'] = best_snapshot
    save_checkpoint(directory/'last.pt',boundary)
    interrupted = False
    status = 'completed'
    session_start = time.perf_counter()
    prior_elapsed = elapsed
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for epoch in range(start+1,config.epochs+1):
            if selection.bad_epochs >= config.early_stopping_patience:
                status = 'early_stopped'
                break
            epoch_start = time.perf_counter()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            learning_rate = optimizer.param_groups[0]['lr']
            metric_options = {'metrics_factory':metrics_factory} if metrics_factory is not None else {}
            if bottom_reference_normalized is not None:
                metric_options['bottom_reference_normalized'] = bottom_reference_normalized
            train = run_epoch(model,train_loader,criterion,temperature_std,surface_index,bottom_index,
                              device,optimizer,config.gradient_clip_norm,**metric_options)
            val = run_epoch(model,val_loader,criterion,temperature_std,surface_index,bottom_index,device,**metric_options)
            score = val['rollout_global_rmse_k'] if config.initial_checkpoint else val['loss_total']
            improved = selection.update(score,epoch)
            scheduler.step(score)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            row = {'epoch':epoch,'learning_rate':learning_rate,'next_learning_rate':optimizer.param_groups[0]['lr'],
                'epoch_seconds':time.perf_counter()-epoch_start,
                'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
                'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else 0,
                **{f'train_{k}':v for k,v in train.items()},**{f'val_{k}':v for k,v in val.items()}}
            history.append(row)
            elapsed = prior_elapsed+time.perf_counter()-session_start
            payload = make_checkpoint(model,optimizer,scheduler,epoch,selection,signature,generator,history,elapsed)
            if improved:
                best_snapshot = deepcopy(payload)
                save_checkpoint(directory/'best.pt',best_snapshot)
            payload['best_snapshot'] = best_snapshot
            save_checkpoint(directory/'last.pt',payload)
            write_history(directory,history)
            for key,value in row.items():
                if key != 'epoch':
                    writer.add_scalar(key,value,epoch)
            if 'train_data_loss' in row:
                for split in ('train','val'):
                    for key in ('data_loss','pde_loss','pde_raw_w2_m6','total_loss'):
                        writer.add_scalar(f'{split}/{key}',row[f'{split}_{key}'],epoch)
                writer.add_scalar('val/rmse',row['val_global_rmse_k'],epoch)
                writer.add_scalar('val/mae',row['val_global_mae_k'],epoch)
            writer.flush()
            rmse_key = 'global_rmse_k' if metric_unit == 'K' else 'global_rmse_dimensionless'
            print(json.dumps({'epoch':epoch,'train_loss':train['loss_total'],'val_loss':val['loss_total'],
                f'val_{rmse_key}':val[rmse_key],'lr':learning_rate,'seconds':row['epoch_seconds']},allow_nan=False),flush=True)
        if selection.bad_epochs >= config.early_stopping_patience:
            status = 'early_stopped'
    except KeyboardInterrupt:
        interrupted,status = True,'interrupted_resume_from_last_completed_epoch'
    finally:
        writer.close()
    # 从磁盘完整边界重建报告，防止中断后半Epoch的内存状态污染恢复记录。
    completed = torch.load(directory/'last.pt',map_location='cpu',weights_only=True)
    history = completed['history']
    write_history(directory,history)
    plot_history(directory,history,metric_unit)
    summary = {'status':status,'completed_epochs':completed['epoch'],'best_epoch':completed['selection']['best_epoch'],
        'best_validation_loss':None if not math.isfinite(completed['selection']['best_loss']) else completed['selection']['best_loss'],
        'checkpoint_training_seconds':completed['elapsed_seconds'],
        'session_wall_seconds':time.perf_counter()-session_start,'interrupted':interrupted,
        'gpu_peak_allocated_bytes':max((r.get('gpu_peak_allocated_bytes',0) for r in history),default=0),
        'gpu_peak_reserved_bytes':max((r.get('gpu_peak_reserved_bytes',0) for r in history),default=0),
        'mean_epoch_seconds':float(np.mean([r['epoch_seconds'] for r in history])) if history else None,
        'device':str(device),'metric_unit':metric_unit,
        'gpu_name':torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'test_set_evaluated':False,'manual_scientific_acceptance':'pending',
        'resume_from':str(resume.resolve()) if resume else None}
    if config.initial_checkpoint:
        summary['selection_metric'] = 'val_rollout_global_rmse_k'
        summary['batch_size'] = config.batch_size
    write_json(directory/'summary.json',summary)
    return summary


def create_run_directory(root: Path, mode: str) -> Path:
    """默认创建独立输出，拒绝复用或清空已有实验；仅允许results下，避免触碰数据。"""
    workspace_results = (Path(__file__).resolve().parents[1]/'results').resolve()
    if not root.resolve().is_relative_to(workspace_results):
        raise ValueError('实验输出必须位于本项目results目录内')
    root.mkdir(parents=True,exist_ok=True)
    path = root/f'{mode}_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:8]}'
    path.mkdir(exist_ok=False)
    return path


def road_signature(config: TrainConfig, bundle: Any, model: OfficialFNO1d,
                   mode: str = 'train', fixed_targets: list | None = None) -> dict:
    """训练/独立评价共享严格签名，不读取测试结果或重新拟合统计量。"""
    result = canonical({'model':model.configuration(),
        'training':{k:v for k,v in asdict(config).items() if k not in ('epochs','output_root')},
        'normalization':bundle.normalizer.to_dict(),'dataset_sha256':bundle.data.sha256,
        'normalization_file_sha256':file_sha256(config.normalization_path),
        'mode':mode,'fixed_train_targets':fixed_targets,
        'splits':{k:[int(d.target_indices[0]),int(d.target_indices[-1]),len(d)] for k,d in bundle.datasets.items()},
        'channel_order':CHANNELS,
        'code_sha256':{str(path):file_sha256(path) for path in [Path('src')/n for n in (
            'train.py','losses.py','pde_loss.py','dataset.py','normalization.py','fno_official.py','evaluate.py','preflight.py')]},
        'versions':{'python':platform.python_version(),'cuda_build':torch.version.cuda,
            **{k:importlib.metadata.version(k) for k in ('torch','neuraloperator','numpy','tensorboard','pyyaml')}},
        'gpu_name':torch.cuda.get_device_name(0) if config.device == 'cuda' else None})


    if config.initial_checkpoint:
        result['initial_sha256'] = file_sha256(config.initial_checkpoint)
        result['selection_metric'] = 'val_rollout_global_rmse_k'
        for name in ('rollout_loss.py','fine_tune.py','migration.py'):
            path = Path('src')/name
            result['code_sha256'][str(path)] = file_sha256(path)
    else:
        for key in ('initial_checkpoint','lambda_rollout','rollout_steps'):
            result['training'].pop(key)
    return result


def main() -> None:
    """默认2 Epoch smoke；overfit仅固定4～16个训练样本；train为未来显式正式入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('experiments/fno_baseline.yaml'))
    parser.add_argument('--mode',choices=('smoke','overfit','train'),default='smoke')
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--overfit-samples',type=int,default=8)
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--migration-config',type=Path,help='仅用于数据来源根映射，不授权跨硬件恢复训练')
    args = parser.parse_args()
    try:
        config = TrainConfig.load(args.config)
        config.epochs = args.epochs if args.epochs is not None else (2 if args.mode == 'smoke' else 200 if args.mode == 'overfit' else config.epochs)
        if args.mode == 'smoke' and not 1 <= config.epochs <= 2:
            raise ValueError('smoke只允许1～2 Epoch')
        if args.mode == 'overfit' and not 4 <= args.overfit_samples <= 16:
            raise ValueError('overfit必须固定4～16个训练样本')
        if args.device:
            config.device = args.device
        config.validate()
        if not config.initial_checkpoint and not config.residual_prediction and not Path(config.output_root).resolve().is_relative_to(Path('results/experiments/pino_absolute').resolve()):
            raise ValueError('第七阶段输出必须在results/experiments/pino_absolute内')
        if config.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('配置要求CUDA但不可用；请显式--device cpu，不自动回退')
        configure_randomness(config.seed)
        normalizer = Normalizer.load(config.normalization_path)
        parameter_hash = file_sha256(config.normalization_path)
        bundle = prepare_data_loaders(config.data_path,normalizer=normalizer,batch_size=config.batch_size,
                                      seed=config.seed,migration_config=args.migration_config)
        from src.preflight import check_reviewed_data
        check_reviewed_data(bundle,config.normalization_path)
        model = OfficialFNO1d(FNOConfig(residual=config.residual_prediction))
        train_loader,val_loader = bundle.loaders['train'],bundle.loaders['val']
        fixed_targets = None
        if args.mode == 'overfit':
            subset = Subset(bundle.datasets['train'],range(args.overfit_samples))
            train_loader = DataLoader(subset,batch_size=args.overfit_samples,shuffle=False)
            val_loader = DataLoader(subset,batch_size=args.overfit_samples,shuffle=False)
            fixed_targets = bundle.datasets['train'].target_indices[:args.overfit_samples].tolist()
        if args.mode == 'smoke' and config.lambda_pde > 0:
            train_loader = DataLoader(Subset(bundle.datasets['train'],range(32)),batch_size=config.batch_size,shuffle=False)
            val_loader = DataLoader(Subset(bundle.datasets['val'],range(16)),batch_size=config.batch_size,shuffle=False)
            fixed_targets = {'train':bundle.datasets['train'].target_indices[:32].tolist(),
                             'val':bundle.datasets['val'].target_indices[:16].tolist()}
        mask = torch.tensor(bundle.data.arrays['asphalt_mask'].copy(),dtype=torch.bool)
        depth = bundle.data.arrays['depth']
        surface,bottom = int(np.argmin(depth)),int(np.argmax(depth))
        criterion = TemperatureLoss(mask,config.lambda_asphalt)
        if config.lambda_pde > 0:
            from src.pde_loss import PINOTemperatureLoss
            stats = normalizer.statistics['temperature']
            criterion = PINOTemperatureLoss(mask,config.lambda_asphalt,depth,stats.mean,stats.std,config.lambda_pde)
        temperature_std = normalizer.statistics['temperature'].std
        if config.initial_checkpoint:
            from src.fine_tune import prepare_windows
            train_loader,val_loader,fixed_targets = prepare_windows(config,bundle,model,args.mode)
            criterion.lambda_rollout = config.lambda_rollout
        config_values = asdict(config)
        # Epoch上限/输出根目录允许恢复时变更；其余训练条件和数据签名必须一致。
        signature = road_signature(config,bundle,model,args.mode,fixed_targets)
        directory = create_run_directory(Path(config.output_root)/('smoke_tests' if args.mode != 'train' else 'formal'),args.mode)
        commit = subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
        dirty = subprocess.run(['git','status','--porcelain'],capture_output=True,text=True)
        write_json(directory/'run_config.json',{'config':config_values,'mode':args.mode,'signature':signature,
            'git_commit':commit.stdout.strip(),'working_tree_dirty':bool(dirty.stdout.strip()),
            'created_utc':datetime.now(timezone.utc).isoformat(),'validation_role':
            'training_subset_probe_not_generalization' if args.mode == 'overfit' else 'validation_split',
            'source_hashes':bundle.data.acceptance['source_hashes']})
        normalizer.save(directory/'normalization.json')
        for source_path in (*signature['code_sha256'],'pyproject.toml','uv.lock'):
            target = directory/'source_snapshot'/source_path
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source_path,target)
        shutil.copy2(args.config,directory/'source_snapshot'/'configuration.yaml')
        write_json(directory/'source_snapshot_manifest.json',{
            'files':{p:file_sha256(directory/'source_snapshot'/p) for p in (*signature['code_sha256'],'pyproject.toml','uv.lock','configuration.yaml')},
            'git_status':dirty.stdout,'model_parameter_elements':sum(p.numel() for p in model.parameters()),
            'real_scalar_parameters':sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()),
            'actual_retained_modes_per_layer':[list(c.n_modes) for c in model.fno.fno_blocks.convs]})
        print(f'RUN_DIRECTORY={directory}',flush=True)
        if config.initial_checkpoint and not args.resume:
            from src.rollout_loss import gradient_probe
            model.to(config.device)
            criterion.to(config.device)
            probe = next(iter(DataLoader(Subset(train_loader.dataset,[0]),batch_size=1)))
            write_json(directory/'gradient_diagnostics.json',gradient_probe(
                model,criterion,probe,torch.device(config.device),config.lambda_rollout))
        elif config.lambda_pde > 0 and not config.initial_checkpoint:
            model.to(config.device)
            criterion.to(config.device)
            # 固定训练样本，不消费训练Loader随机状态，不读取验证/测试梯度。
            sample = bundle.datasets['train'][0]
            x = sample['input'][None].to(config.device)
            y = sample['target'][None].to(config.device)
            losses = criterion(model(x),y,x[:,0:1,:])
            norms = {}
            for key in ('data','pde'):
                gradients = torch.autograd.grad(losses[key],tuple(model.parameters()),retain_graph=True)
                if any(not bool(torch.isfinite(g).all()) for g in gradients):
                    raise ValueError('独立损失梯度非有限')
                norms[key] = math.sqrt(sum(float(g.abs().double().square().sum()) for g in gradients))
                if norms[key] == 0:
                    raise ValueError('独立损失参数梯度为零')
            write_json(directory/'gradient_diagnostics.json',{
                'training_target_index':1,'losses':{k:float(v.detach()) for k,v in losses.items()},
                'parameter_gradient_l2':norms,
                'weighted_pde_to_data_gradient_ratio':config.lambda_pde*norms['pde']/norms['data'],
                'scope':'initial fixed training sample; not all epochs or physical validation'})
        # 初始损失使用eval、no_grad；随后训练模式由run_epoch恢复。不消耗训练随机采样器。
        if args.mode == 'overfit' and args.resume is None:
            model.to(config.device)
            criterion.to(config.device)
            initial = run_epoch(model,val_loader,criterion,temperature_std,surface,bottom,torch.device(config.device))
            write_json(directory/'initial_metrics.json',initial)
        summary = fit(model,train_loader,val_loader,criterion,temperature_std,surface,bottom,config,directory,signature,args.resume,
            bottom_reference_normalized=float(normalizer.normalize('temperature',config.bottom_boundary_deg_c)))
        hashes_ok = file_sha256(config.data_path) == bundle.data.sha256 and file_sha256(config.normalization_path) == parameter_hash
        for source in bundle.data.acceptance['source_hashes'].values():
            hashes_ok = hashes_ok and file_sha256(source['path']) == source['sha256']
        if config.initial_checkpoint:
            hashes_ok = hashes_ok and file_sha256(config.initial_checkpoint)==signature['initial_sha256']
        if not hashes_ok:
            raise ValueError('输入数据或既有归一化参数哈希改变，停止并报告')
        summary['input_hashes_unchanged'] = True
        write_json(directory/'summary.json',summary)
        print(json.dumps({'directory':str(directory),**summary},ensure_ascii=True,indent=2),flush=True)
    except (OSError,ValueError,TypeError,RuntimeError,KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
