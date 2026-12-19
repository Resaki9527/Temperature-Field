"""标准化损失及物理温差指标；公式依据第三阶段用户要求。

e=prediction-target，形状(B,1,N)，无量纲。
L_global=sum(e²)/(B*N)，L_asphalt=sum(e[:,:,mask]²)/(B*sum(mask))。
L_total=L_global+lambda_asphalt*L_asphalt。
物理误差e_K=sigma_T*e；均值在相减时抵消，摄氏温差与K数值相同。
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def validate_mask(mask: torch.Tensor) -> None:
    """沥青布尔掩码必须为非空(N,)且至少选中一个节点，不推断或替换掩码。"""
    if mask.dtype != torch.bool or mask.ndim != 1 or not mask.numel() or not bool(mask.any()):
        raise ValueError("asphalt_mask必须为(N,)布尔张量且至少选中一个节点")


def validate_pair(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
    """检查(B,1,N)形状、设备及有限性，禁止广播掩盖错误维度。"""
    if (prediction.ndim != 3 or prediction.shape[0] < 1 or prediction.shape[1] != 1
        or target.shape != prediction.shape or prediction.shape[-1] != mask.numel()):
        raise ValueError("prediction/target必须同为非空(B,1,N)，且N与掩码一致")
    if (prediction.device != target.device or prediction.device != mask.device
        or not prediction.is_floating_point() or prediction.dtype != target.dtype):
        raise ValueError("预测、真值及掩码设备必须一致，预测和真值浮点类型必须一致")
    if not bool(torch.isfinite(prediction).all() and torch.isfinite(target).all()):
        raise ValueError("预测或真值含NaN/Inf")


class TemperatureLoss(nn.Module):
    """无量纲全场及沥青MSE；掩码注册为buffer，随to(device)迁移。"""

    def __init__(self, asphalt_mask: torch.Tensor, lambda_asphalt: float = 1.) -> None:
        super().__init__()
        validate_mask(asphalt_mask)
        if not math.isfinite(lambda_asphalt) or lambda_asphalt < 0:
            raise ValueError("lambda_asphalt必须为有限非负数")
        self.register_buffer('asphalt_mask',asphalt_mask.detach().clone())
        self.lambda_asphalt = float(lambda_asphalt)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """输入/真值(B,1,N)无量纲；返回total、global、asphalt三项标量。"""
        validate_pair(prediction,target,self.asphalt_mask)
        error_squared = (prediction-target).square()
        global_loss = error_squared.mean()
        asphalt_loss = error_squared[:,:,self.asphalt_mask].mean()
        return {'total':global_loss+self.lambda_asphalt*asphalt_loss,
                'global':global_loss,'asphalt':asphalt_loss}


class EpochMetrics:
    """按元素累计全Epoch误差，float64累加；不平均Batch RMSE或Batch均值。

    路表/底部索引由调用方依据depth数组定位传入，不硬编码空间节点数。
    temperature_std为训练温度标准差（K温差尺度），不是温度均值。
    """

    def __init__(self, asphalt_mask: torch.Tensor, temperature_std: float,
                 surface_index: int, bottom_index: int, lambda_asphalt: float = 1.,
                 bottom_reference_normalized: float | None = None) -> None:
        validate_mask(asphalt_mask)
        if not math.isfinite(temperature_std) or temperature_std <= 0:
            raise ValueError("训练温度标准差必须为正有限数")
        if not math.isfinite(lambda_asphalt) or lambda_asphalt < 0:
            raise ValueError("lambda_asphalt必须非负且有限")
        if any(not 0 <= i < asphalt_mask.numel() for i in (surface_index,bottom_index)):
            raise ValueError("边界索引超出深度范围")
        self.mask,self.std = asphalt_mask,temperature_std
        self.surface,self.bottom,self.weight = surface_index,bottom_index,lambda_asphalt
        self.sums = torch.zeros(9,dtype=torch.float64,device=asphalt_mask.device)
        self.count = self.samples = 0
        if bottom_reference_normalized is not None and not math.isfinite(bottom_reference_normalized):
            raise ValueError('规定底温的标准化值必须有限')
        self.bottom_reference_normalized = bottom_reference_normalized
        self.bottom_prescribed_absolute_sum = torch.zeros((),dtype=torch.float64,device=asphalt_mask.device)

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """累计一批标准化绝对温度误差；先detach，保留最后不足Batch的真实元素数。"""
        validate_pair(prediction,target,self.mask)
        error = (prediction.detach().double()-target.detach().double())
        physical = error*self.std
        asphalt = physical[:,:,self.mask]
        surface,bottom = physical[:,:,self.surface],physical[:,:,self.bottom]
        values = torch.stack([error.square().sum(),error[:,:,self.mask].square().sum(),
            physical.square().sum(),physical.abs().sum(),asphalt.square().sum(),asphalt.abs().sum(),
            surface.square().sum(),surface.abs().sum(),bottom.abs().sum()])
        self.sums += values
        maximum = physical.abs().max()
        self.maximum = maximum if self.count == 0 else torch.maximum(self.maximum,maximum)
        self.count += error.numel()
        self.samples += error.shape[0]
        if self.bottom_reference_normalized is not None:
            self.bottom_prescribed_absolute_sum += ((prediction.detach().double()[:,:,self.bottom]
                - self.bottom_reference_normalized)*self.std).abs().sum()

    def compute(self) -> dict[str, Any]:
        """输出Epoch Loss（无量纲）及RMSE/MAE（K温差，等价℃温差）。"""
        if not self.count:
            raise ValueError("无法计算空Epoch指标")
        v = self.sums.cpu().tolist()
        a = self.samples*int(self.mask.sum())
        global_loss,asphalt_loss = v[0]/self.count,v[1]/a
        result = {'loss_total':global_loss+self.weight*asphalt_loss,'loss_global':global_loss,
            'loss_asphalt':asphalt_loss,'global_rmse_k':math.sqrt(v[2]/self.count),
            'global_mae_k':v[3]/self.count,'asphalt_rmse_k':math.sqrt(v[4]/a),
            'asphalt_mae_k':v[5]/a,'surface_rmse_k':math.sqrt(v[6]/self.samples),
            'surface_mae_k':v[7]/self.samples,'bottom_mae_k':v[8]/self.samples,
            'max_absolute_error_k':float(self.maximum),'samples':self.samples,
            'elements':self.count,'asphalt_elements':a}
        result['bottom_reference_mae_k'] = result['bottom_mae_k']
        if self.bottom_reference_normalized is not None:
            result['bottom_prescribed_mae_k'] = float(self.bottom_prescribed_absolute_sum)/self.samples
        return result


class GlobalMSELoss(nn.Module):
    """纯全场无量纲MSE，不创建或接收沥青掩码，不计算空区域均值。"""

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """输入同形(B,1,N)标准化绝对值，返回total/global标量。"""
        if (prediction.ndim != 3 or prediction.shape[0] < 1 or prediction.shape[1] != 1
            or prediction.shape != target.shape or prediction.shape[-1] < 2):
            raise ValueError('全场MSE要求同形非空(B,1,N)')
        if prediction.dtype != target.dtype or prediction.device != target.device:
            raise ValueError('预测和真值类型/设备不一致')
        if not prediction.is_floating_point() or not bool(torch.isfinite(prediction).all() and torch.isfinite(target).all()):
            raise ValueError('预测和真值必须为有限浮点数')
        loss = (prediction-target).square().mean()
        return {'total':loss,'global':loss}


class DimensionlessMetrics:
    """解析基准的无量纲原尺度指标，全Epoch按真实元素数累计，无沥青字段或K标签。"""

    def __init__(self, std: float, device: torch.device) -> None:
        if not math.isfinite(std) or std <= 0:
            raise ValueError('无量纲标准差必须为正有限数')
        self.std,self.device = std,device
        self.sums = torch.zeros(5,dtype=torch.float64,device=device)
        self.maximum = torch.zeros((),dtype=torch.float64,device=device)
        self.samples = self.count = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """输入(B,1,N)，ϵ=std*(预测−真值)恢复无量纲原尺度差值。"""
        error = prediction.detach().double()-target.detach().double()
        difference = error*self.std
        self.sums += torch.stack([error.square().sum(),difference.square().sum(),difference.abs().sum(),
            difference[:,:,0].abs().sum(),difference[:,:,-1].abs().sum()])
        self.maximum = torch.maximum(self.maximum,difference.abs().max())
        self.count += error.numel()
        self.samples += error.shape[0]

    def compute(self) -> dict[str, float | int]:
        """返回无量纲Loss、无量纲原尺度误差及边界MAE。"""
        if not self.count:
            raise ValueError('空Epoch')
        s = self.sums.cpu().tolist()
        return {'loss_total':s[0]/self.count,'loss_global':s[0]/self.count,
            'global_rmse_dimensionless':math.sqrt(s[1]/self.count),
            'global_mae_dimensionless':s[2]/self.count,
            'left_boundary_mae_dimensionless':s[3]/self.samples,
            'right_boundary_mae_dimensionless':s[4]/self.samples,
            'max_absolute_error_dimensionless':float(self.maximum),
            'samples':self.samples,'elements':self.count}
