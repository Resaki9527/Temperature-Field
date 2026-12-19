"""第八阶段。依据用户指定的多步监督，所有温度与气象沿用第七阶段Z-score。"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.utils.data import Dataset

from src.dataset import TemperatureStepDataset, WEATHER_NAMES
from src.losses import TemperatureLoss
from src.pde_loss import PINOTemperatureLoss


class WindowDataset(Dataset):
    """按本划分连续目标构窗。状态(1,N)，气象(H+1,3)，目标(H,N)，索引单位h。"""

    def __init__(self, dataset: TemperatureStepDataset, steps: int) -> None:
        ids = dataset.target_indices
        if type(steps) is not int or not 1 <= steps <= len(ids) or np.any(np.diff(ids) != 1):
            raise ValueError('窗口需要足够的同划分连续目标')
        self.starts = ids[:len(ids)-steps+1] - 1
        self.steps = steps
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = int(self.starts[index])
        data = self.dataset.data.arrays
        norm = self.dataset.normalizer
        times = np.arange(start, start+self.steps+1)
        weather = np.stack([norm.normalize(k, data[k][times]) for k in WEATHER_NAMES], axis=-1)
        field = norm.normalize('temperature', data['temperature'][times]).astype(np.float32)
        return {'input':torch.from_numpy(field[:1]), 'target':torch.from_numpy(field[1:]),
                'weather':torch.tensor(weather, dtype=torch.float32),
                'depth':torch.tensor(self.dataset.scaled_depth, dtype=torch.float32),
                'time_h':torch.from_numpy(times),
                'weather_index':torch.tensor(data['weather_time_index'][times])}


def unroll(model: torch.nn.Module, initial: torch.Tensor, weather: torch.Tensor,
           depth: torch.Tensor) -> list[torch.Tensor]:
    """标准化初值(B,1,N)、气象(B,H+1,3)、深度(B,N)生成H个(B,1,N)绝对场，保留整图。"""
    b, _, n = initial.shape
    if (initial.shape != (b,1,n) or depth.shape != (b,n) or weather.ndim != 3
            or weather.shape[0] != b or weather.shape[2] != 3 or weather.shape[1] < 2):
        raise ValueError('递推输入形状不符')
    state = initial
    outputs = []
    for j in range(weather.shape[1]-1):
        forcing = weather[:,j:j+2].reshape(b,6,1).expand(-1,-1,n)
        state = model(torch.cat((state,forcing,depth[:,None]),dim=1))
        if state.shape != initial.shape:
            raise ValueError('绝对场输出形状不符')
        outputs.append(state)
    return outputs


def objective(criterion: PINOTemperatureLoss, outputs: list[torch.Tensor],
              target: torch.Tensor, initial: torch.Tensor, weight: float) -> dict[str,torch.Tensor]:
    """目标(B,H,N)无量纲。首步完整PINO，第2…H步等权平均全场和沥青MSE。"""
    if not math.isfinite(weight) or weight < 0 or target.shape != (len(initial),len(outputs),initial.shape[-1]):
        raise ValueError('权重或目标形状不符')
    first = criterion(outputs[0],target[:,:1],initial)
    single = first['total']
    rollout = single.new_zeros(())
    if len(outputs) > 1:
        # 展平样本与步长，等价于对每步原Data Loss取算术平均，无首步或额外PDE。
        later = torch.cat(outputs[1:],dim=1).reshape(-1,1,target.shape[-1])
        reference = target[:,1:].reshape_as(later)
        rollout = TemperatureLoss.forward(criterion,later,reference)['total']
    return {**first,'single':single,'rollout':rollout,
            'total':single+weight*rollout if weight and len(outputs)>1 else single}


def window_forward(model: torch.nn.Module, criterion: PINOTemperatureLoss, batch: dict,
                   device: torch.device, weight: float) -> tuple:
    """将窗口送入模型，返回逐步标准化预测、目标和无量纲损失。"""
    initial, weather, depth, target = (batch[k].to(device) for k in ('input','weather','depth','target'))
    outputs = unroll(model,initial,weather,depth)
    losses = objective(criterion,outputs,target,initial,weight)
    if not bool(torch.stack([torch.isfinite(v) for v in losses.values()]).all()):
        raise ValueError('窗口损失含NaN/Inf')
    return outputs,target,losses


def gradient_probe(model: torch.nn.Module, criterion: PINOTemperatureLoss,
                   batch: dict, device: torch.device, weight: float) -> dict:
    """固定训练窗口的裁剪前参数梯度L2及末步到每个状态的梯度，诊断不更新参数。"""
    outputs,target,losses = window_forward(model,criterion,batch,device,weight)
    norms = {}
    for key in ('data','pde','single','rollout','total'):
        grads = torch.autograd.grad(losses[key],tuple(model.parameters()),retain_graph=True)
        norms[key] = float(torch.stack([g.abs().double().square().sum() for g in grads]).sum().sqrt())
    tail = (outputs[-1]-target[:,-1:]).square().mean()
    chain = [float(g.norm()) for g in torch.autograd.grad(tail,outputs)]
    if not all(math.isfinite(v) and v > 0 for v in [*norms.values(),*chain]):
        raise ValueError('梯度非有限或为零，停止核查')
    return {'losses':{k:float(v.detach()) for k,v in losses.items()},'gradient_l2':norms,
            'weighted_rollout_l2':weight*norms['rollout'],
            'weighted_to_single':weight*norms['rollout']/norms['single'],
            'last_mse_to_states_l2':chain,'start_h':batch['time_h'][:,0].tolist()}
