"""人工5节点算例及小型合成训练；不读取真实数据，不依赖GPU或外网。"""

from copy import deepcopy
from dataclasses import replace
import json
import inspect
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.fno_official import OfficialFNO1d
from src.losses import EpochMetrics, TemperatureLoss
from src.train import (SelectionState, TrainConfig, configure_randomness, fit,
                       load_checkpoint, make_checkpoint, run_epoch, save_checkpoint)


@pytest.fixture(autouse=True)
def seeded():
    configure_randomness(42)


def example(dtype=torch.float64,device='cpu'):
    target = torch.tensor([10,11,12,13,14],dtype=dtype,device=device).reshape(1,1,5)
    prediction = torch.tensor([12,13,12,13,14],dtype=dtype,device=device).reshape(1,1,5)
    mask = torch.tensor([True,True,False,False,False],device=device)
    return prediction,target,mask


def test_hand_calculated_loss_and_gradient():
    prediction,target,mask = example()
    prediction.requires_grad_()
    losses = TemperatureLoss(mask)(prediction,target)
    # 手算：8/5=1.6，8/2=4，综合=5.6；梯度2e/5+2e/2=2.8。
    assert float(losses['global'].detach()) == pytest.approx(1.6,abs=1e-14)
    assert float(losses['asphalt'].detach()) == 4
    assert float(losses['total'].detach()) == pytest.approx(5.6,abs=1e-14)
    losses['total'].backward()
    torch.testing.assert_close(prediction.grad,torch.tensor([2.8,2.8,0,0,0],dtype=torch.float64).reshape(1,1,5),rtol=0,atol=1e-14)
    assert all(float(v) == 0 for v in TemperatureLoss(mask)(target,target).values())
    zero_weight = TemperatureLoss(mask,0)(prediction,target)
    assert torch.equal(zero_weight['total'],zero_weight['global'])


def test_mask_selects_actual_boolean_positions():
    prediction,target,_ = example()
    mask = torch.tensor([True,False,True,False,False])
    assert TemperatureLoss(mask)(prediction,target)['asphalt'] == 2


@pytest.mark.parametrize('mask',[torch.zeros(5,dtype=torch.bool),torch.ones(5),
    torch.ones(1,5,dtype=torch.bool),torch.tensor([],dtype=torch.bool)])
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        TemperatureLoss(mask)


def test_wrong_shape_and_nonfinite_rejected():
    prediction,target,mask = example()
    criterion = TemperatureLoss(mask)
    for bad in (prediction.squeeze(0),prediction[:,:,:4]):
        with pytest.raises(ValueError):
            criterion(bad,target)
    prediction[0,0,0] = float('nan')
    with pytest.raises(ValueError):
        criterion(prediction,target)


def test_physical_metrics_independent_hand_calculation():
    prediction,target,mask = example()
    metrics = EpochMetrics(mask,2.,0,4)
    metrics.update(prediction,target)
    r = metrics.compute()
    # 标准化误差[2,2,0,0,0]×std=2 → 物理温差[4,4,0,0,0] K。
    assert r['global_rmse_k'] == pytest.approx(math.sqrt(32/5),abs=1e-14)
    assert r['global_mae_k'] == 8/5
    assert r['asphalt_rmse_k'] == r['asphalt_mae_k'] == 4
    assert r['surface_rmse_k'] == r['surface_mae_k'] == 4
    assert r['bottom_mae_k'] == 0
    assert r['max_absolute_error_k'] == 4
    assert r['loss_total'] == pytest.approx(5.6,abs=1e-14)


def test_incomplete_last_batch_is_element_weighted():
    mask = torch.tensor([True,True,False,False,False])
    metrics = EpochMetrics(mask,2.,0,4)
    metrics.update(torch.ones(2,1,5),torch.zeros(2,1,5))
    metrics.update(torch.full((1,1,5),3.),torch.zeros(1,1,5))
    r = metrics.compute()
    assert r['samples'] == 3 and r['elements'] == 15 and r['asphalt_elements'] == 6
    assert r['loss_global'] == pytest.approx(11/3,abs=1e-14)
    assert r['global_rmse_k'] == pytest.approx(math.sqrt(44/3),abs=1e-14)
    assert r['global_mae_k'] == pytest.approx(10/3,abs=1e-14)
    assert r['bottom_mae_k'] == pytest.approx(10/3,abs=1e-14)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA不可用，CPU手算测试仍执行')
def test_cuda_loss_matches_cpu():
    p,t,m = example(torch.float32)
    cpu = TemperatureLoss(m)(p,t)
    gpu = TemperatureLoss(m).cuda()(p.cuda(),t.cuda())
    for name in cpu:
        torch.testing.assert_close(cpu[name],gpu[name].cpu(),rtol=1e-6,atol=1e-6)


def small_loader(shuffle=True):
    # 合成8通道输入，5节点；仅验证训练/恢复控制逻辑，不代表路面物理数据。
    rows = []
    for i in range(5):
        x = torch.full((8,5),float(i)/5)
        rows.append({'input':x,'target':torch.full((1,5),float(i)/4)})
    return DataLoader(rows,batch_size=2,shuffle=shuffle,
        generator=torch.Generator().manual_seed(77) if shuffle else None)


def test_validation_does_not_update_or_double_add_temperature():
    model = nn.Conv1d(8,1,1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    before = deepcopy(model.state_dict())
    criterion = TemperatureLoss(torch.tensor([True,True,False,False,False]))
    result = run_epoch(model,small_loader(False),criterion,2.,0,4,torch.device('cpu'))
    # 模型返回全0；真值为0,.25,.5,.75,1 → MSE=(0+1+4+9+16)/16/5=3/8。
    assert result['loss_global'] == 3/8
    assert not model.training
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())


def test_best_selection_and_plateau_scheduler():
    selection = SelectionState()
    flags = [selection.update(v,i+1) for i,v in enumerate([5,4,4,3,3])]
    assert flags == [True,True,False,True,False]
    assert selection.best_epoch == 4 and selection.best_loss == 3 and selection.bad_epochs == 1
    p = nn.Parameter(torch.tensor(1.))
    optimizer = torch.optim.AdamW([p],lr=.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=1,factor=.5,threshold=0.,threshold_mode='abs')
    for value in [3,3,3]:
        scheduler.step(value)
    assert optimizer.param_groups[0]['lr'] == .0005


def run_small_fit(path,epochs,resume=None):
    configure_randomness(42)
    model = nn.Conv1d(8,1,1)
    criterion = TemperatureLoss(torch.tensor([True,True,False,False,False]))
    config = TrainConfig(epochs=epochs,device='cpu',early_stopping_patience=20)
    path.mkdir()
    signature = {'model':'synthetic_conv','normalization':{'std':2},'data_sha':'synthetic'}
    result = fit(model,small_loader(),small_loader(False),criterion,2.,0,4,config,path,signature,resume)
    return model,result


def test_checkpoint_resume_equals_uninterrupted_training(tmp_path):
    continuous,summary = run_small_fit(tmp_path/'continuous',3)
    _,first = run_small_fit(tmp_path/'first',1)
    resumed,last = run_small_fit(tmp_path/'resumed',3,tmp_path/'first'/'last.pt')
    assert summary['completed_epochs'] == last['completed_epochs'] == 3
    assert all(torch.equal(v,resumed.state_dict()[k]) for k,v in continuous.state_dict().items())
    a = torch.load(tmp_path/'continuous'/'last.pt',weights_only=True)
    b = torch.load(tmp_path/'resumed'/'last.pt',weights_only=True)
    assert a['selection'] == b['selection']
    assert a['scheduler'] == b['scheduler']
    for ra,rb in zip(a['history'],b['history'],strict=True):
        # 新增的墙钟耗时/显存观测不是可复现数值结果；科学指标及优化器轨迹仍逐项严格相等。
        telemetry = {'epoch_seconds','train_elapsed_seconds','val_elapsed_seconds',
                     'gpu_peak_allocated_bytes','gpu_peak_reserved_bytes'}
        assert {k:v for k,v in ra.items() if k not in telemetry} == {k:v for k,v in rb.items() if k not in telemetry}
        for row in (ra,rb):
            assert row['epoch_seconds'] >= row['train_elapsed_seconds']+row['val_elapsed_seconds'] > 0
            assert row['gpu_peak_allocated_bytes'] >= 0 and row['gpu_peak_reserved_bytes'] >= 0
    best = torch.load(tmp_path/'resumed'/'best.pt',weights_only=True)
    assert best['epoch'] == last['best_epoch']
    assert best['selection']['best_loss'] == last['best_validation_loss']
    assert (tmp_path/'resumed'/'loss.png').exists()
    assert list((tmp_path/'resumed'/'tensorboard').glob('events.*'))
    assert len(json.loads((tmp_path/'resumed'/'history.json').read_text())) == 3
    assert best['selection']['best_loss'] == min(row['val_loss_total'] for row in a['history'])
    with pytest.raises(FileExistsError):
        # 不允许同一目录再次fit而静默覆盖。
        model = nn.Conv1d(8,1,1)
        fit(model,small_loader(),small_loader(False),TemperatureLoss(torch.tensor([True]*5)),
            2.,0,4,TrainConfig(device='cpu'),tmp_path/'resumed',{'different':'run'})


def test_interrupt_keeps_last_completed_epoch(tmp_path,monkeypatch):
    import src.train as module
    original = module.run_epoch
    calls = 0
    def interrupted(*args,**kwargs):
        nonlocal calls
        calls += 1
        result = original(*args,**kwargs)
        if calls == 3:  # 已更新第2 Epoch训练参数，但尚未完成该Epoch验证。
            raise KeyboardInterrupt()
        return result
    monkeypatch.setattr(module,'run_epoch',interrupted)
    _,summary = run_small_fit(tmp_path/'interrupted',3)
    assert summary['interrupted'] and summary['completed_epochs'] == 1
    saved = torch.load(tmp_path/'interrupted'/'last.pt',weights_only=True)
    assert saved['epoch'] == 1 and len(saved['history']) == 1
    monkeypatch.setattr(module,'run_epoch',original)
    resumed,_ = run_small_fit(tmp_path/'resumed_after_interrupt',3,tmp_path/'interrupted'/'last.pt')
    continuous,_ = run_small_fit(tmp_path/'not_interrupted',3)
    assert all(torch.equal(v,resumed.state_dict()[k]) for k,v in continuous.state_dict().items())


def test_best_checkpoint_is_not_overwritten_by_worse_epoch(tmp_path,monkeypatch):
    import src.train as module
    original = module.run_epoch
    losses = iter([3.,2.,4.,5.])
    def controlled(*args,**kwargs):
        result = original(*args,**kwargs)
        # 按具名签名识别验证调用，避免手数位置参数导致模拟值未注入。
        if inspect.signature(original).bind(*args,**kwargs).arguments.get('optimizer') is None:
            result['loss_total'] = next(losses)
        return result
    monkeypatch.setattr(module,'run_epoch',controlled)
    _,summary = run_small_fit(tmp_path/'selection',3)
    assert summary['best_epoch'] == 2 and summary['best_validation_loss'] == 2.
    best = torch.load(tmp_path/'selection'/'best.pt',weights_only=True)
    last = torch.load(tmp_path/'selection'/'last.pt',weights_only=True)
    assert best['epoch'] == 2 and last['epoch'] == 3
    assert any(not torch.equal(v,last['model'][k]) for k,v in best['model'].items())
    _,resumed = run_small_fit(tmp_path/'selection_resumed',4,tmp_path/'selection'/'last.pt')
    resumed_best = torch.load(tmp_path/'selection_resumed'/'best.pt',weights_only=True)
    assert resumed['best_epoch'] == 2
    assert all(torch.equal(v,resumed_best['model'][k]) for k,v in best['model'].items())


def test_early_stopping_counts_nonimproving_epochs(tmp_path,monkeypatch):
    import src.train as module
    original = module.run_epoch
    def constant_validation(*args,**kwargs):
        result = original(*args,**kwargs)
        if inspect.signature(original).bind(*args,**kwargs).arguments.get('optimizer') is None:
            result['loss_total'] = 1.
        return result
    monkeypatch.setattr(module,'run_epoch',constant_validation)
    directory = tmp_path/'early_stop'
    directory.mkdir()
    summary = fit(nn.Conv1d(8,1,1),small_loader(),small_loader(False),
        TemperatureLoss(torch.tensor([True,True,False,False,False])),2.,0,4,
        TrainConfig(device='cpu',epochs=10,early_stopping_patience=2),directory,{'synthetic':'early_stop'})
    assert summary['status'] == 'early_stopped'
    assert summary['completed_epochs'] == 3 and summary['best_epoch'] == 1


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA不可用，CPU完整恢复测试仍执行')
def test_cuda_official_fno_adamw_resume_is_exact(tmp_path):
    # 补充复数谱参数的非空AdamW状态恢复，不读取真实NPZ。
    def execute(name,epochs,resume=None):
        configure_randomness(19)
        model = OfficialFNO1d()
        rows = [{'input':torch.linspace(-1,1,8*256).reshape(8,256),
                 'target':torch.ones(1,256)*.1} for _ in range(2)]
        train = DataLoader(rows,batch_size=2,shuffle=True,generator=torch.Generator().manual_seed(9))
        val = DataLoader(rows,batch_size=2,shuffle=False)
        directory = tmp_path/name
        directory.mkdir()
        fit(model,train,val,TemperatureLoss(torch.tensor([True]*8+[False]*248)),2.,0,255,
            TrainConfig(device='cuda',epochs=epochs),directory,{'synthetic':'cuda_complex_adamw'},resume)
        return model
    continuous = execute('continuous_cuda',2)
    execute('first_cuda',1)
    resumed = execute('resumed_cuda',2,tmp_path/'first_cuda'/'last.pt')
    assert all(torch.equal(a,b) for a,b in zip(continuous.parameters(),resumed.parameters(),strict=True))


def test_official_model_checkpoint_safe_roundtrip_and_mismatch(tmp_path):
    model = OfficialFNO1d()
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    generator = torch.Generator().manual_seed(10)
    signature = {'model':model.configuration(),'normalization':{'std':2},'data_sha':'synthetic'}
    state = make_checkpoint(model,optimizer,scheduler,0,SelectionState(),signature,generator,[],0.)
    path = tmp_path/'official.pt'
    save_checkpoint(path,state)
    other = OfficialFNO1d()
    load_checkpoint(path,other,optimizer,scheduler,signature,generator)
    assert all(torch.equal(p,q) for p,q in zip(model.parameters(),other.parameters(),strict=True))
    for key in ('model','normalization','data_sha'):
        bad = {**signature,key:'mismatched'}
        before = [p.detach().clone() for p in other.parameters()]
        with pytest.raises(ValueError,match='签名不匹配'):
            load_checkpoint(path,other,optimizer,scheduler,bad,generator)
        assert all(torch.equal(p,q) for p,q in zip(other.parameters(),before,strict=True))


def test_baseline_configuration():
    c = TrainConfig.load('experiments/fno_baseline.yaml')
    assert c.epochs == 100 and c.device == 'cuda' and c.lambda_asphalt == 1
    assert c.n_modes == (32,) and c.residual_prediction and c.positional_embedding is None
    with pytest.raises(ValueError):
        replace(c,n_modes=(16,)).validate()
