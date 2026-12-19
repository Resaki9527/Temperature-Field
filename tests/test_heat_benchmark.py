"""解析基准独立合成测试；不读取真实路面数据或使用测试轨迹选模型。"""

from copy import deepcopy
import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from experiments.benchmark.heat_equation import (HeatConfig, HeatDataset, HeatNormalizer,
    analytic_temperature, generate_data, rollout, verify_analytic)
from src.fno_official import FNOConfig, OfficialFNO1d
from src.losses import GlobalMSELoss, DimensionlessMetrics
from src.train import TrainConfig, configure_randomness, fit


@pytest.fixture
def data():
    return generate_data(HeatConfig(grid_size=33,trajectories=12,time_step=.1,split_counts=(6,3,3)))


def test_independent_single_sine_half_life_and_energy():
    # n=2、A=.5、alpha=ln2/(4pi²)，t=1时振幅=.25；z=.25是正峰。
    coefficients = np.array([[0,.5,0,0,0]])
    alpha = np.array([math.log(2)/(4*math.pi**2)])
    z = np.linspace(0,1,65)
    u = analytic_temperature(coefficients,alpha,np.array([0.,1.,2.]),z)
    np.testing.assert_allclose(u[0,:,16],[.5,.25,.125],rtol=0,atol=1e-15)
    np.testing.assert_allclose(.5*np.trapezoid(u[0]**2,z,axis=-1),[.0625,.015625,.00390625],rtol=0,atol=1e-15)


def test_initial_boundaries_pde_modes_energy_and_partition(data):
    report = verify_analytic(data)
    assert report['passed'] and report['trajectory_splits_disjoint']
    assert report['pde_autograd_max_absolute_residual'] < 1e-10
    assert report['modal_projection_max_absolute_error'] < 1e-12
    assert report['energy_integral_max_absolute_error'] < 1e-12
    sets = [set(data[k].tolist()) for k in ('train_ids','val_ids','test_ids')]
    assert len(sets[0]) == 6 and len(sets[1]) == len(sets[2]) == 3
    assert not sets[0]&sets[1] and not sets[1]&sets[2] and not sets[0]&sets[2]


@pytest.mark.parametrize('mode',[1,2,3,4,5])
def test_each_mode_independent_decay(mode):
    a = np.zeros((1,5))
    a[0,mode-1] = -.8
    # 在z=1/(2n)处sin(n*pi*z)=1，t=ln3/(alpha*n²*pi²)衰减至1/3。
    alpha = .06
    time = math.log(3)/(alpha*(mode*math.pi)**2)
    result = analytic_temperature(a,np.array([alpha]),np.array([0,time]),np.array([1/(2*mode)]))
    np.testing.assert_allclose(result[0,:,0],[-.8,-.8/3],rtol=0,atol=1e-15)


def test_modified_analytic_labels_or_overlapping_splits_fail(data):
    wrong = deepcopy(data)
    wrong['temperature'][0,1,-1] = .001
    with pytest.raises(ValueError):
        verify_analytic(wrong)
    wrong = deepcopy(data)
    wrong['test_ids'][0] = wrong['train_ids'][0]
    with pytest.raises(ValueError):
        verify_analytic(wrong)


def test_training_only_normalization_and_inverse(data):
    norm = HeatNormalizer.fit(data)
    heldout = np.concatenate([data['val_ids'],data['test_ids']])
    modified = deepcopy(data)
    modified['temperature'][heldout] += 1e6
    modified['alpha'][heldout] += 100
    assert HeatNormalizer.fit(modified) == norm
    np.testing.assert_allclose(norm.inverse(norm.normalize(data['temperature'])),data['temperature'],rtol=0,atol=1e-15)
    assert norm.metadata()['units'] == '1'


def test_dataset_three_channels_and_trajectory_boundaries(data):
    norm = HeatNormalizer.fit(data)
    dataset = HeatDataset(data,norm,'train')
    assert len(dataset) == 60
    for index,current,target,trajpos in [(0,0,1,0),(1,1,2,0),(9,9,10,0),(10,0,1,1),(59,9,10,5)]:
        sample = dataset[index]
        trajectory = int(data['train_ids'][trajpos])
        assert (sample['trajectory_id'],sample['current_index'],sample['target_index']) == (trajectory,current,target)
        assert sample['input'].shape == (3,33) and sample['target'].shape == (1,33)
        np.testing.assert_allclose(sample['input'][0].numpy(),norm.normalize(data['temperature'][trajectory,current]),atol=1e-7,rtol=1e-7)
        np.testing.assert_allclose(sample['input'][1].numpy(),(data['alpha'][trajectory]-norm.alpha_mean)/norm.alpha_std,atol=1e-7,rtol=1e-7)
        np.testing.assert_allclose(sample['input'][2].numpy(),data['z'],atol=1e-7,rtol=0)
        np.testing.assert_allclose(norm.inverse(sample['target'][0].numpy()),data['temperature'][trajectory,target],atol=2e-7,rtol=1e-7)
    represented = {name:{HeatDataset(data,norm,name)[i]['trajectory_id'] for i in range(len(HeatDataset(data,norm,name)))}
                   for name in ('train','val','test')}
    assert not represented['train']&represented['test']


def test_three_channel_residual_and_official_forward():
    configure_randomness(42)
    model = OfficialFNO1d(FNOConfig(in_channels=3))
    x = torch.randn(2,3,256)
    output = model(x)
    assert output.shape == (2,1,256)
    assert model.fno.positional_embedding is None
    class Zero(nn.Module):
        def forward(self,x):
            return torch.zeros_like(x[:,0:1])
    model.fno = Zero()
    assert torch.equal(model(x),x[:,0:1])
    # 默认路面模型仍必须保留8通道，而不是随基准改成3。
    assert OfficialFNO1d().config.in_channels == 8


def test_rollout_uses_own_prediction_and_does_not_fix_boundaries():
    class AddHalf(nn.Module):
        def __init__(self):
            super().__init__()
            self.received = []
        def forward(self,x):
            self.received.append(x.clone())
            return x[:,0:1]+.5
    model = AddHalf()
    norm = HeatNormalizer(.3,.2,.05,.01,(0,1))
    prediction = rollout(model,np.full((1,17),.1),np.array([.04]),np.linspace(0,1,17),norm,3,torch.device('cpu'))
    np.testing.assert_allclose(prediction[0,:,0],[.1,.2,.3,.4],rtol=0,atol=1e-7)
    np.testing.assert_allclose(prediction[0,:,-1],[.1,.2,.3,.4],rtol=0,atol=1e-7)
    for step in range(1,3):
        assert torch.equal(model.received[step][:,0:1],model.received[step-1][:,0:1]+.5)


def test_pure_mse_and_dimensionless_accumulation():
    criterion = GlobalMSELoss()
    assert not hasattr(criterion,'asphalt_mask')
    prediction = torch.tensor([[[2.,0.]]],requires_grad=True)
    loss = criterion(prediction,torch.zeros_like(prediction))
    assert set(loss) == {'total','global'} and loss['total'] == 2
    loss['total'].backward()
    assert torch.equal(prediction.grad,torch.tensor([[[2.,0.]]]))
    metrics = DimensionlessMetrics(.5,torch.device('cpu'))
    metrics.update(prediction,torch.zeros_like(prediction))
    result = metrics.compute()
    assert result['global_rmse_dimensionless'] == math.sqrt(.5)
    assert result['global_mae_dimensionless'] == .5
    assert not any(key.endswith('_k') or 'asphalt' in key for key in result)


def test_shared_training_engine_dimensionless_path(tmp_path,data):
    configure_randomness(42)
    norm = HeatNormalizer.fit(data)
    dataset = HeatDataset(data,norm,'train')
    train = DataLoader(SubsetForTest(dataset),batch_size=2,shuffle=False)
    model = OfficialFNO1d(FNOConfig(in_channels=3,n_modes=(8,),hidden_channels=8,n_layers=1))
    result = fit(model,train,train,GlobalMSELoss(),norm.std,0,32,TrainConfig(device='cpu',epochs=1),
        tmp_path,{'unit':'1','synthetic':'heat'},metrics_factory=lambda:DimensionlessMetrics(norm.std,torch.device('cpu')),metric_unit='1')
    assert result['completed_epochs'] == 1
    import json
    history = json.loads((tmp_path/'history.json').read_text())
    assert 'val_global_rmse_dimensionless' in history[0]
    assert not any(key.endswith('_k') or 'asphalt' in key for key in history[0])


class SubsetForTest(Dataset):
    def __init__(self,dataset):
        self.dataset = dataset
    def __len__(self):
        return 3
    def __getitem__(self,i):
        return self.dataset[i]


def test_transient_windows_replace_retries_without_deleting(tmp_path,monkeypatch):
    import src.train as module
    source,destination = tmp_path/'new.tmp',tmp_path/'existing.json'
    source.write_text('new')
    destination.write_text('old')
    original = module.os.replace
    calls = []
    def locked_once(src,dst):
        calls.append((src,dst))
        if len(calls) == 1:
            raise PermissionError('synthetic transient Windows lock')
        return original(src,dst)
    monkeypatch.setattr(module.os,'replace',locked_once)
    monkeypatch.setattr(module.time,'sleep',lambda delay:None)
    module.replace_file(source,destination)
    assert len(calls) == 2 and destination.read_text() == 'new'


def test_persistent_windows_lock_stops_and_preserves_files(tmp_path,monkeypatch):
    import src.train as module
    source,destination = tmp_path/'new.tmp',tmp_path/'existing.json'
    source.write_text('new')
    destination.write_text('old')
    calls = []
    def locked(src,dst):
        calls.append(1)
        raise PermissionError('synthetic persistent lock')
    monkeypatch.setattr(module.os,'replace',locked)
    monkeypatch.setattr(module.time,'sleep',lambda delay:None)
    with pytest.raises(PermissionError):
        module.replace_file(source,destination)
    assert len(calls) == 10
    assert source.read_text() == 'new' and destination.read_text() == 'old'
