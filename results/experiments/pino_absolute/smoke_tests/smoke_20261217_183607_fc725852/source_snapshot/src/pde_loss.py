"""第七阶段一维守恒热传导约束；公式与参数来源为用户本阶段研究要求。

z向下为正，节点温度(B,1,N)为degC，温差数值等价K，不涉及辐射绝对温标。
内部控制体以相邻节点中点为面；端点不计算残差，不假定边界通量。
R=C_i*(T_next-T_current)/dt-(g_right-g_left)/V_i，单位W/m³。
g=k*dT_star/dz，T_star=(T_current+T_next)/2。
面导通系数用真实材料分段串联热阻，体积热容量按控制体分段积分。
假设一维、无内热源、用户给定常物性及理想接触；不验证COMSOL采用此时间离散。
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

from src.dataset import BOUNDARIES_M
from src.losses import TemperatureLoss


class HeatEquationLoss(nn.Module):
    """实际米制网格上的内部节点残差；输入同形(B,1,N)物理温度degC。

    scale_temperature_k仅用既有训练温度std。逐控制体尺度C_i*std/3600，
    返回原始W²/m⁶均方、无量纲均方和完整残差，保持预测计算图。
    """

    def __init__(self, depth_m: np.ndarray, scale_temperature_k: float) -> None:
        super().__init__()
        z = np.asarray(depth_m, dtype=np.float64)
        if (z.ndim != 1 or z.size < 3 or not np.isfinite(z).all()
                or not np.all(np.diff(z) > 0) or z[0] != 0 or abs(z[-1]-3.74) > 1e-8):
            raise ValueError('深度必须为严格递增且覆盖0…3.74 m的有限一维网格')
        if not math.isfinite(scale_temperature_k) or scale_temperature_k <= 0:
            raise ValueError('温差尺度必须为既有训练std的正有限数')
        # 参数来源：本阶段用户指令，按SMA/AC/base/subbase/subgrade排列。
        k = np.array([2.3, 2.3, 1.5, 1.5, 1.7])  # W/(m K)
        capacity = np.array([2450*960, 2450*960, 2370*802, 2370*802, 2200*1100])

        def integrate(left: np.ndarray, right: np.ndarray, values: np.ndarray) -> np.ndarray:
            overlap = np.maximum(0., np.minimum(right[:, None], BOUNDARIES_M[1:])
                                 - np.maximum(left[:, None], BOUNDARIES_M[:-1]))
            return overlap @ values

        faces = (z[:-1]+z[1:])/2
        volumes = faces[1:]-faces[:-1]  # 单位横截面控制体厚度m
        resistance = integrate(z[:-1], z[1:], 1/k)  # m² K/W
        average_capacity = integrate(faces[:-1], faces[1:], capacity)/volumes
        for name, values in {'conductance':1/resistance, 'volumes':volumes,
                             'capacity':average_capacity}.items():
            self.register_buffer(name, torch.tensor(values, dtype=torch.float64))
        self.dt_s = 3600.
        self.scale_temperature_k = float(scale_temperature_k)

    def forward(self, current_deg_c: torch.Tensor, next_deg_c: torch.Tensor) -> dict[str, torch.Tensor]:
        """返回内部残差(B,1,N-2)、原始均方(W²/m⁶)、无量纲均方。"""
        if (current_deg_c.shape != next_deg_c.shape or next_deg_c.ndim != 3
                or next_deg_c.shape[1] != 1 or next_deg_c.shape[0] < 1
                or next_deg_c.shape[-1] != self.conductance.numel()+1
                or current_deg_c.device != next_deg_c.device
                or current_deg_c.dtype != next_deg_c.dtype
                or not next_deg_c.is_floating_point()
                or not bool(torch.isfinite(current_deg_c).all() and torch.isfinite(next_deg_c).all())):
            raise ValueError('物理温度必须为同设备同形有限浮点(B,1,N)')
        # 双精度残差减少常值附近热流差分的舍入；double()保留自动微分。
        current, predicted = current_deg_c.double(), next_deg_c.double()
        midpoint = (current+predicted)/2
        flux = self.conductance*(midpoint[..., 1:]-midpoint[..., :-1])
        residual = (self.capacity*(predicted[..., 1:-1]-current[..., 1:-1])/self.dt_s
                    - (flux[..., 1:]-flux[..., :-1])/self.volumes)
        scale = self.capacity*self.scale_temperature_k/self.dt_s
        return {'raw_mse':residual.square().mean(), 'normalized_mse':(residual/scale).square().mean(),
                'residual_w_m3':residual}


class PINOTemperatureLoss(TemperatureLoss):
    """保留全场+沥青Data Loss；仅叠加内部PDE项，不增加边界/递推项。"""

    def __init__(self, asphalt_mask: torch.Tensor, lambda_asphalt: float, depth_m: np.ndarray,
                 temperature_mean_deg_c: float, temperature_std_k: float, lambda_pde: float) -> None:
        super().__init__(asphalt_mask, lambda_asphalt)
        if not math.isfinite(lambda_pde) or lambda_pde < 0 or not math.isfinite(temperature_mean_deg_c):
            raise ValueError('PDE权重必须非负有限，温度均值必须有限')
        self.pde = HeatEquationLoss(depth_m, temperature_std_k)
        self.mean, self.std, self.lambda_pde = temperature_mean_deg_c, temperature_std_k, lambda_pde

    def forward(self, prediction: torch.Tensor, target: torch.Tensor,
                current_normalized: torch.Tensor) -> dict[str, torch.Tensor]:
        """标准化输入(B,1,N)，先显式反归一化再计算物理残差，不detach。"""
        data = super().forward(prediction, target)
        physical = self.pde(current_normalized.double()*self.std+self.mean,
                            prediction.double()*self.std+self.mean)
        return {**data, 'data':data['total'], 'pde':physical['normalized_mse'],
                'pde_raw_w2_m6':physical['raw_mse'],
                'total':data['total']+self.lambda_pde*physical['normalized_mse']}
