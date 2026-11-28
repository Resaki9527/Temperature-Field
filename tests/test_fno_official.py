"""官方FNO接口与独立数值验证；合成数据、无外网，不依赖真实NPZ。

GPU用例在CUDA不可用时明确跳过，CPU测试始终运行。没有网络训练循环。
"""

import math

import numpy as np
from neuralop.layers.spectral_convolution import SpectralConv
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.fno_official import FNOConfig, OfficialFNO1d


@pytest.fixture(autouse=True)
def isolated_torch_state():
    """限制小型CPU测试线程开销，并恢复随机状态及原线程配置。"""
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


class ConstantOutput(nn.Module):
    """独立模拟FNO，不包含频谱计算；输出已知二进制精确常数。"""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((x.shape[0],1,x.shape[-1]),self.value,device=x.device,dtype=x.dtype)


def assert_same_state(one, two):
    """官方state_dict含配置字典；张量与非张量均严格比较，不忽略任何字段。"""
    left,right = one.state_dict(),two.state_dict()
    assert left.keys() == right.keys()
    for key,value in left.items():
        if isinstance(value,torch.Tensor):
            assert torch.equal(value,right[key]), key
        else:
            assert value == right[key], key


@pytest.mark.parametrize('nodes',[256,512,1024])
def test_shapes_and_no_input_mutation(nodes):
    model = OfficialFNO1d()
    x = torch.randn(2,8,nodes)
    before = x.clone()
    y = model(x)
    assert y.shape == (2,1,nodes)
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()
    assert torch.equal(x,before)


def test_reviewed_official_structure_and_parameter_count():
    model = OfficialFNO1d()
    fno = model.fno
    assert fno.positional_embedding is None
    assert fno.lifting.fcs[0].in_channels == 8  # 自动坐标若开启，此处会变9。
    assert fno.lifting.fcs[0].out_channels == 128
    assert fno.projection.fcs[0].out_channels == 128
    assert fno.non_linearity is F.gelu
    assert fno.domain_padding is None and fno.fno_blocks.norm is None
    assert len(fno.fno_blocks.convs) == 4
    for conv in fno.fno_blocks.convs:
        assert conv.n_modes == [17]  # 官方实数FFT规则32//2+1，不是32个正频率。
        assert tuple(conv.weight.shape) == (64,64,17)
        assert conv.fft_norm == 'forward'
        assert conv.factorization is None
    assert sum(p.numel() for p in model.parameters()) == 330049
    assert sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()) == 608577
    assert all(p.dtype == (torch.complex64 if p.is_complex() else torch.float32)
               for p in model.parameters())


@pytest.mark.parametrize('value',[0.0,0.25,-0.5])
def test_residual_matches_independent_hand_calculation(value):
    model = OfficialFNO1d()
    model.fno = ConstantOutput(value)
    # 明确手算温度[-2,-.5,0,1,4]，其他通道填99，确保不混入其他物理量。
    x = torch.full((2,8,5),99.0)
    x[:,0] = torch.tensor([-2,-.5,0,1,4])
    expected = torch.tensor([-2+value,-.5+value,value,1+value,4+value]).reshape(1,1,5).expand(2,1,5)
    result = model(x)
    assert torch.equal(result,expected)  # 精确二进制数，使用严格相等而非近似。
    if value == 0:
        assert torch.equal(result,x[:,0:1,:])


def test_direct_prediction_returns_fno_output():
    model = OfficialFNO1d(FNOConfig(residual=False))
    model.fno = ConstantOutput(0.25)
    result = model(torch.full((2,8,10),100.0))
    assert torch.equal(result,torch.full((2,1,10),0.25))


def test_residual_input_gradient_is_identity_with_zero_fno():
    model = OfficialFNO1d()
    model.fno = ConstantOutput(0.)
    x = torch.randn(2,8,32,requires_grad=True)
    model(x).sum().backward()
    assert torch.equal(x.grad[:,0],torch.ones(2,32))
    assert torch.equal(x.grad[:,1:],torch.zeros(2,7,32))


def test_cpu_backward_and_synthetic_optimizer_step():
    model = OfficialFNO1d()
    x = torch.randn(2,8,256,requires_grad=True)
    y = torch.randn(2,1,256)
    optimizer = torch.optim.SGD(model.parameters(),lr=1e-3)
    before = {name:p.detach().clone() for name,p in model.named_parameters()}
    loss = F.mse_loss(model(x),y)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()  # 仅合成数据的一次接口检查，不进行真实数据优化或权重保存。
    assert any(not torch.equal(p,before[name]) for name,p in model.named_parameters())
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_cpu_initialization_and_forward_reproducible():
    torch.manual_seed(123)
    one = OfficialFNO1d()
    torch.manual_seed(123)
    two = OfficialFNO1d()
    assert_same_state(one,two)
    x = torch.linspace(-1,1,8*256).reshape(1,8,256)
    with torch.no_grad():
        assert torch.equal(one(x),two(x))
        assert torch.equal(one(x),one(x))


@pytest.mark.parametrize('wave_number',[0,5,16,20])
def test_official_spectral_truncation_against_analytic_cosine(wave_number):
    # 独立解析参考：单位频域权重保留k=0..16的余弦；k=20应被截断。
    # 不自行实现FFT/频谱卷积，也不复用官方输出生成期望值。
    conv = SpectralConv(1,1,n_modes=(32,),bias=False)
    with torch.no_grad():
        conv.weight.tensor.fill_(1+0j)
    coordinates = np.arange(256,dtype=np.float64)/256
    wave = np.cos(2*math.pi*wave_number*coordinates).astype(np.float32)
    x = torch.from_numpy(wave).reshape(1,1,256)
    expected = x if wave_number <= 16 else torch.zeros_like(x)
    # 双精度采样转float32及FFT舍入绝对误差阈值1e-6，非预测精度阈值。
    torch.testing.assert_close(conv(x),expected,rtol=0,atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA不可用：GPU验证未执行，CPU验证独立运行')
def test_cuda_forward_backward_and_reproducibility(monkeypatch):
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    deterministic = torch.backends.cudnn.deterministic
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(123)
            one = OfficialFNO1d().cuda()
            torch.manual_seed(123)
            two = OfficialFNO1d().cuda()
            assert_same_state(one,two)
            for nodes in (256,512,1024):
                x = torch.linspace(-1,1,8*nodes,device='cuda').reshape(1,8,nodes).requires_grad_()
                result = one(x)
                assert result.shape == (1,1,nodes)
                assert torch.isfinite(result).all()
                assert torch.equal(result,two(x))
                one.zero_grad(set_to_none=True)
                result.square().mean().backward()
                assert torch.isfinite(x.grad).all()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in one.parameters())
    finally:
        torch.use_deterministic_algorithms(enabled,warn_only=warn_only)
        torch.backends.cudnn.benchmark = benchmark
        torch.backends.cudnn.deterministic = deterministic


@pytest.mark.parametrize('shape,dtype',[((8,512),torch.float32),((1,7,512),torch.float32),
    ((1,8,1),torch.float32),((1,8,512),torch.float64)])
def test_reject_invalid_input(shape,dtype):
    with pytest.raises((ValueError,TypeError)):
        OfficialFNO1d()(torch.zeros(shape,dtype=dtype))


@pytest.mark.parametrize('config',[{'n_modes':(32,32)},{'in_channels':9},{'out_channels':2},
    {'hidden_channels':0},{'n_layers':0},{'residual':'yes'}])
def test_invalid_configuration(config):
    with pytest.raises(ValueError):
        FNOConfig(**config)
