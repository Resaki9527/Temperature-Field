"""官方一维FNO封装；不实现傅里叶卷积，不执行归一化或训练。

研究映射来源：用户定义。X为无量纲float32张量，路面(B,8,N)、解析基准(B,3,N)，
第0通道为当前标准化温度T_hat(t)。默认delta=FNO(X)，
T_hat(t+1)=T_hat(t)+delta；关闭外部残差时，FNO直接预测T_hat(t+1)。
delta为无量纲温差；共享温度Z-score下，其物理温差为sigma_T*delta，
不能对delta添加温度均值。完整官方结构、适用范围见docs/fno_model.md。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FNOConfig:
    """默认8通道路面配置，显式3通道用于独立解析热传导基准。"""

    n_modes: tuple[int, ...] = (32,)
    in_channels: int = 8
    out_channels: int = 1
    hidden_channels: int = 64
    n_layers: int = 4
    residual: bool = True

    def __post_init__(self) -> None:
        if (not isinstance(self.n_modes, tuple) or len(self.n_modes) != 1
            or not isinstance(self.n_modes[0], int) or isinstance(self.n_modes[0], bool)
            or self.n_modes[0] < 2):
            raise ValueError("一维n_modes必须为包含一个至少为2的整数的tuple")
        if self.in_channels not in (3,8) or self.out_channels != 1:
            raise ValueError("路面/解析基准要求in_channels为8/3、out_channels=1")
        if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0
               for v in (self.hidden_channels, self.n_layers)):
            raise ValueError("hidden_channels及n_layers必须为正整数")
        if not isinstance(self.residual, bool):
            raise ValueError("residual必须为布尔值")


class OfficialFNO1d(nn.Module):
    """输入(B,C,N)→输出(B,1,N)，均为标准化无量纲float32张量。

    官方FNO负责全部频谱/通道计算；本类仅检查接口及添加外部温度残差。
    初始配置保留官方2.0.0内部结构，不接受隐式增添坐标或改变输出网格。
    """

    def __init__(self, config: FNOConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else FNOConfig()
        self.fno = FNO(
            n_modes=self.config.n_modes, in_channels=self.config.in_channels,
            out_channels=self.config.out_channels, hidden_channels=self.config.hidden_channels,
            n_layers=self.config.n_layers, non_linearity=F.gelu, positional_embedding=None,
            # 以下显式记录已审查的官方默认值，防止未来默认变化静默改变实验。
            lifting_channel_ratio=2, projection_channel_ratio=2,
            use_channel_mlp=True, channel_mlp_dropout=0.0, channel_mlp_expansion=0.5,
            channel_mlp_skip="soft-gating", fno_skip="linear", domain_padding=None,
            resolution_scaling_factor=None, norm=None, stabilizer=None,
            preactivation=False, complex_data=False, fno_block_precision="full",
            factorization=None, rank=1.0, fixed_rank_modes=False,
            implementation="factorized", separable=False,
        )
        # full精度：实数参数float32，频域权重complex64。float()不丢弃复权重虚部。
        self.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回下一时刻标准化绝对温度；不偏移时间、不转换物理单位。

        x通道严格沿用Dataset定义，第0通道为当前标准化温度。
        residual=True时FNO输出是标准化增量；False时为直接绝对温度预测。
        """
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] != self.config.in_channels or x.shape[2] < 2:
            raise ValueError(f"输入必须为非空(B,{self.config.in_channels},N)张量，N至少为2")
        if x.dtype != torch.float32:
            raise TypeError("输入必须是float32标准化张量；不执行隐式类型或单位转换")
        delta_or_direct = self.fno(x)
        if delta_or_direct.shape != (x.shape[0], 1, x.shape[2]):
            raise ValueError("官方FNO输出必须为(B,1,N)，不允许广播或改变空间分辨率")
        # 只加当前标准化温度通道；绝不把其他物理量或温度均值混入残差。
        return x[:, 0:1, :] + delta_or_direct if self.config.residual else delta_or_direct

    def configuration(self) -> dict[str, Any]:
        """可序列化的实际配置；仅描述模型，不代表科研人工验收完成。"""
        return {**asdict(self.config), "activation": "gelu", "positional_embedding": None,
            "dtype_real": "float32", "dtype_spectral": "complex64", "domain_padding": None,
            "lifting_channel_ratio": 2, "projection_channel_ratio": 2,
            "use_channel_mlp": True, "channel_mlp_expansion": 0.5, "channel_mlp_dropout": 0.0,
            "channel_mlp_skip": "soft-gating", "fno_skip": "linear", "norm": None,
            "preactivation": False, "stabilizer": None, "resolution_scaling_factor": None,
            "factorization": None, "implementation": "factorized", "separable": False,
            "fno_block_precision": "full", "output": "next_standardized_absolute_temperature"}
