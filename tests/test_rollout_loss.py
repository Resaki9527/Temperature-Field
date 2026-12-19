"""第八阶段合成手算、时间边界和完整反向传播检查。"""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from src.dataset import WEATHER_NAMES, split_target_indices
from src.pde_loss import PINOTemperatureLoss
from src.rollout_loss import WindowDataset, objective, unroll
from torch.utils.data import DataLoader
from src.rollout import rollout_normalized
from src.train import TrainConfig, configure_randomness, fit
import json


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = nn.Parameter(torch.tensor(.5,dtype=torch.float64))
        self.inputs = []

    def forward(self,x):
        self.inputs.append(x)
        return self.factor*x[:,:1]


def criterion():
    return PINOTemperatureLoss(torch.tensor([True,False,False]),1.,np.array([0.,1.,3.74]),13.,2.,1.)


def test_windows_preserve_hourly_weather_and_target_splits():
    ids = split_target_indices(8762)
    hours = np.arange(8762)
    index = np.maximum(1,hours)
    arrays = dict(temperature=hours[:,None]+np.arange(3),weather_time_index=index,
                  **{k:index+j*10000 for j,k in enumerate(WEATHER_NAMES)})
    for split,lo,hi in [('train',0,6132),('val',6132,7446),('test',7446,8761)]:
        ds = SimpleNamespace(data=SimpleNamespace(arrays=arrays),target_indices=ids[split],
                             normalizer=SimpleNamespace(normalize=lambda k,x:x),scaled_depth=np.arange(3))
        windows = WindowDataset(ds,24)
        assert len(windows)==hi-lo-23
        assert windows[0]['time_h'][0]==lo and windows[-1]['time_h'][-1]==hi
        assert windows[-1]['target'][-1,0]==hi
        batch = windows[0]
        model = Scale()
        unroll(model,batch['input'][None],batch['weather'][None],batch['depth'][None])
        for j,x in enumerate(model.inputs):
            expected = [max(1,t)+offset for t in (lo+j,lo+j+1) for offset in (0,10000,20000)]
            assert x[0,1:7,0].tolist()==expected
        ds.target_indices = np.array([1,2,4])
        with pytest.raises(ValueError):
            WindowDataset(ds,2)


def test_last_step_gradient_through_all_states_and_no_teacher_forcing():
    model = Scale()
    initial = torch.ones(1,1,3,dtype=torch.float64)*2
    outputs = unroll(model,initial,torch.zeros(1,25,3),torch.zeros(1,3))
    for j,state in enumerate(outputs):
        assert torch.equal(state,initial*.5**(j+1))
        assert torch.equal(model.inputs[j][:,:1],initial*.5**j)
    grads = torch.autograd.grad(outputs[-1].sum(),[*outputs,model.factor])
    for j,g in enumerate(grads[:-1]):
        assert torch.equal(g,torch.full_like(g,.5**(23-j)))
    assert grads[-1]==6*24*.5**23


def test_manual_average_and_first_step_only_pde():
    initial = torch.zeros(1,1,3,dtype=torch.float64)
    outputs = [initial+v for v in (1.,2.,4.)]
    target = torch.zeros(1,3,3,dtype=torch.float64)
    losses = objective(criterion(),outputs,target,initial,.2)
    # 首步空间常温升一个std，PDE=1，两个数据项各1。后两步(8+32)/2=20。
    assert losses['single']==3 and losses['rollout']==20 and losses['total']==7
    target[0,1,0]=float('nan')
    with pytest.raises(ValueError):
        objective(criterion(),outputs,target,initial,.2)


@pytest.mark.parametrize('steps,weight',[(1,.2),(24,0.)])
def test_exact_stage7_fallback_and_gradient(steps,weight):
    model = Scale()
    initial = torch.ones(1,1,3,dtype=torch.float64)
    outputs = unroll(model,initial,torch.zeros(1,steps+1,3),torch.zeros(1,3))
    target = torch.zeros(1,steps,3,dtype=torch.float64)
    old = criterion()(outputs[0],target[:,:1],initial)['total']
    new = objective(criterion(),outputs,target,initial,weight)['total']
    assert torch.equal(old,new)
    assert torch.equal(torch.autograd.grad(old,model.factor,retain_graph=True)[0],
                       torch.autograd.grad(new,model.factor)[0])


def test_window_configuration():
    cfg = TrainConfig(
        residual_prediction=False, lambda_pde=1., rollout_steps=24, lambda_rollout=.2,
        initial_checkpoint='synthetic-parent.pt', output_root='results/experiments/pino_rollout_loss',
    )
    cfg.validate()
    assert cfg.rollout_steps==24 and cfg.lambda_rollout==.2 and not cfg.residual_prediction
    assert cfg.lambda_asphalt==cfg.lambda_pde==1


def test_window_selection_and_resume(tmp_path):
    configure_randomness(42)
    cfg = TrainConfig(
        residual_prediction=False, lambda_pde=1., rollout_steps=24, lambda_rollout=.2,
        initial_checkpoint='synthetic-parent.pt', output_root='results/experiments/pino_rollout_loss',
    )
    cfg.validate()
    cfg.device = 'cpu'
    cfg.epochs = 1
    model = torch.nn.Conv1d(8,1,1)
    z = np.linspace(0,3.74,9)
    loss = PINOTemperatureLoss(torch.tensor(z<=.18),1.,z,13.,2.,1.)
    loss.lambda_rollout = .2
    sample = {'input':torch.ones(1,9),'weather':torch.zeros(25,3),
              'depth':torch.linspace(0,1,9),'target':torch.zeros(24,9)}
    loader = DataLoader([sample]*3,batch_size=2)
    one = tmp_path/'one'
    one.mkdir()
    result = fit(model,loader,loader,loss,2.,0,8,cfg,one,{'synthetic':True})
    saved = torch.load(one/'best.pt',weights_only=True)
    independent = torch.nn.Conv1d(8,1,1)
    independent.load_state_dict(saved['model'],strict=True)
    pred = rollout_normalized(independent,sample['input'][None],sample['weather'][None],sample['depth'],warmup_steps=1)
    error = pred.temperature_normalized[0,1:].astype(float)*2
    # CPU卷积批量大小不同引入float32舍入误差。
    np.testing.assert_allclose(np.mean(error**2)**.5,result['best_validation_loss'],atol=1e-6,rtol=0)
    assert saved['history'][0]['val_loss_total'] != result['best_validation_loss']
    cfg.epochs = 2
    two = tmp_path/'two'
    two.mkdir()
    resumed = fit(independent,loader,loader,loss,2.,0,8,cfg,two,{'synthetic':True},one/'last.pt')
    rows = json.loads((two/'history.json').read_text())
    assert resumed['completed_epochs']==2 and rows[0]==saved['history'][0]
    assert resumed['best_validation_loss']==min(r['val_rollout_global_rmse_k'] for r in rows)
    assert all(np.isfinite(list(r.values())).all() for r in rows)
