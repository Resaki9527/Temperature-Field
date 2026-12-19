"""第七阶段独立解析/手算及合成流程验证；不读取真实数据或依赖GPU。"""
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.fno_official import FNOConfig, OfficialFNO1d
from src.losses import TemperatureLoss
from src.pde_loss import HeatEquationLoss, PINOTemperatureLoss
from src.rollout import rollout_normalized
from src.train import TrainConfig, configure_randomness, fit


@pytest.fixture(autouse=True)
def seeded():
    configure_randomness(42)


def test_constant_and_uniform_transient_hand_calculation():
    z = np.linspace(0,3.74,512)
    loss = HeatEquationLoss(z,4.)
    current = torch.full((2,1,512),13.,dtype=torch.float64)
    assert loss(current,current)['raw_mse'] == 0
    result = loss(current,current+2.)
    # 无空间梯度，升温2 K/小时；除以C*4 K/小时后残差=1/2，均方=1/4。
    assert float(result['normalized_mse']) == pytest.approx(.25,abs=1e-14)
    assert float(result['residual_w_m3'][0,0,-1]) == pytest.approx(2200*1100*2/3600,abs=1e-10)


@pytest.mark.parametrize('nodes',[17,512])
def test_interface_constant_flux_exact_series_resistance(nodes):
    z = np.linspace(0,3.74,nodes)
    # 独立解析稳态：g=10 W/m²，T=13+g*累计热阻。界面不要求落在网格节点。
    resistance = np.minimum(z,.18)/2.3+np.clip(z-.18,0,.56)/1.5+np.maximum(z-.74,0)/1.7
    temperature = torch.tensor(13+10*resistance,dtype=torch.float64)[None,None]
    result = HeatEquationLoss(z,4.)(temperature,temperature)
    # 512节点两次相邻差分放大双精度舍入；W/m³绝对容差1e-7。
    assert result['residual_w_m3'].abs().max() < 1e-7


def test_manufactured_quadratic_transient_in_homogeneous_material():
    z = np.linspace(0,3.74,512)
    rate = 2*2.3*3/(2450*960)  # T=13+3*z²+rate*t，解析C*T_t=k*T_zz。
    current = torch.tensor(13+3*z*z,dtype=torch.float64)[None,None]
    result = HeatEquationLoss(z,4.)(current,current+rate*3600)
    # 只验面层内完整控制体，避免把此单材料制造解推广到多材料界面。
    mask = z[1:-1]<.16
    assert result['residual_w_m3'][...,mask].abs().max() < 1e-7


def test_interface_capacity_integrated_by_volume():
    # 控制体中心0.18 m，两侧面0.14/0.24 m，面层占0.04，基层占0.06。
    z = np.array([0.,.1,.18,.3,3.74])
    module = HeatEquationLoss(z,1.)
    assert float(module.capacity[1]) == pytest.approx((.04*2450*960+.06*2370*802)/.1,abs=1e-8)
    # .1→.18全属面层，.18→.3全属基层。
    assert float(module.conductance[1]) == pytest.approx(2.3/.08,abs=1e-12)
    assert float(module.conductance[2]) == pytest.approx(1.5/.12,abs=1e-12)


def test_data_loss_preserved_and_pde_gradient_finite_difference():
    z = np.linspace(0,3.74,9)
    mask = torch.tensor(z<=.18)
    criterion = PINOTemperatureLoss(mask,1.,z,13.,4.,1.)
    current = torch.zeros((1,1,9),dtype=torch.float64)
    target = torch.ones_like(current)
    prediction = torch.linspace(-.1,.2,9,dtype=torch.float64)[None,None].requires_grad_()
    result = criterion(prediction,target,current)
    assert torch.equal(result['data'],TemperatureLoss(mask)(prediction,target)['total'])
    assert result['total'] == result['data']+result['pde']
    for key in ('data','pde'):
        gradient = torch.autograd.grad(result[key],prediction,retain_graph=True)[0]
        assert torch.isfinite(gradient).all() and gradient.abs().sum()>0
    # 独立中心有限差分核查自动微分；eps=1e-6用于双精度平滑二次函数。
    assert torch.autograd.gradcheck(lambda p:criterion(p,target,current)['pde'],(prediction,),
                                  eps=1e-6,atol=1e-6,rtol=1e-5)


class ConstantAbsolute(nn.Module):
    def forward(self,x):
        return torch.full_like(x[:,0:1],.25)


def test_absolute_single_step_and_recursive_no_addition():
    model = OfficialFNO1d(FNOConfig(residual=False))
    model.fno = ConstantAbsolute()
    x = torch.full((1,8,9),100.)
    assert torch.equal(model(x),torch.full((1,1,9),.25))
    result = rollout_normalized(model,x[:,0:1],torch.zeros(1,5,3),torch.linspace(0,1,9),warmup_steps=1)
    assert np.array_equal(result.temperature_normalized[:,1:],np.full((1,4,9),.25))
    assert result.failure is None


def test_pino_fit_checkpoint_reload_and_resume(tmp_path):
    z = np.linspace(0,3.74,9)
    mask = torch.tensor(z<=.18)
    criterion = PINOTemperatureLoss(mask,1.,z,13.,4.,1.)
    model = nn.Conv1d(8,1,1)
    x = torch.zeros(8,9)
    data = [{'input':x,'target':torch.full((1,9),.1)} for _ in range(3)]
    loader = DataLoader(data,batch_size=2)
    config = TrainConfig(device='cpu',epochs=1,residual_prediction=False,lambda_pde=1.)
    config.validate()
    one = tmp_path/'one'; one.mkdir()
    result = fit(model,loader,loader,criterion,4.,0,8,config,one,{'stage':7})
    assert result['completed_epochs']==1
    checkpoint = torch.load(one/'last.pt',weights_only=True)
    assert checkpoint['history'][0]['train_pde_loss']>0
    clone = nn.Conv1d(8,1,1); clone.load_state_dict(checkpoint['model'])
    assert torch.equal(model(x[None]),clone(x[None]))
    two = tmp_path/'two'; two.mkdir()
    config.epochs=2
    resumed = fit(clone,loader,loader,criterion,4.,0,8,config,two,{'stage':7},one/'last.pt')
    assert resumed['completed_epochs']==2
    assert (two/'best.pt').is_file()


@pytest.mark.parametrize('depth',[np.array([0.,3740.]), np.array([0.,1.,.5,3.74]),np.array([0.,np.nan,3.74])])
def test_reject_invalid_depth_or_mm_units(depth):
    with pytest.raises(ValueError):
        HeatEquationLoss(depth,4.)


def test_absolute_configuration():
    config = TrainConfig(residual_prediction=False, lambda_pde=1., output_root='results/experiments/pino_absolute')
    config.validate()
    assert not config.residual_prediction and config.lambda_pde==1.
    assert config.output_root=='results/experiments/pino_absolute'
