"""第六阶段独立合成验证：手算递推、防真值泄漏、底部单节点及指标。"""
from dataclasses import replace
import inspect
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from src.dataset import FieldData, TemperatureStepDataset, file_sha256
from src.fno_official import OfficialFNO1d
from src.normalization import Normalizer, VARIABLE_UNITS, ZScoreStats
from src.rollout import (RolloutConfig, analyze, check_hashes, execute, forecast,
                         plan_cases, rollout_normalized)
from src.rollout_metrics import aggregate, assess, errors, persistence, regions, representative_nodes, diurnal_blocks
from src.train import configure_randomness


@pytest.fixture
def normalizer():
    return Normalizer({k:ZScoreStats(10.,2.,10,u) for k,u in VARIABLE_UNITS.items()},(0,1),'a'*64)


class Increment(nn.Module):
    def __init__(self,delta=.5):
        super().__init__()
        self.delta = nn.Parameter(torch.tensor(delta))
    def forward(self,x):
        assert not torch.is_grad_enabled() and torch.is_inference_mode_enabled()
        return x[:,0:1]+self.delta


def inputs(steps=3,n=5):
    return torch.zeros(1,1,n),torch.zeros(1,steps+1,3),torch.linspace(0,1,n)


def test_recursive_state_is_previous_prediction_and_no_double_residual():
    model = Increment(.5)
    before = model.delta.detach().clone()
    result = rollout_normalized(model,*inputs(),warmup_steps=1)
    assert np.array_equal(result.temperature_normalized[0,:,0],[0,.5,1.,1.5])
    assert result.temperature_normalized.shape==(1,4,5)
    assert result.timing['completed_steps']==3 and result.failure is None
    assert torch.equal(model.delta,before) and model.delta.grad is None and not model.training


class ChannelFormula(nn.Module):
    def forward(self,x):
        return (x[:,0:1]+x[:,1:2]+2*x[:,4:5]+3*x[:,2:3]+5*x[:,5:6]
                +7*x[:,3:4]+11*x[:,6:7]+13*x[:,7:8])


def test_all_eight_channels_and_weather_pairing_hand_calculation():
    initial = torch.tensor([[[0.,2.]]])
    weather = torch.tensor([[[1.,2.,3.],[4.,5.,6.],[7.,8.,9.]]])
    result = rollout_normalized(ChannelFormula(),initial,weather,torch.tensor([0.,1.]),warmup_steps=1)
    # 第一步气象项127，第二步214；深度项0/13；必须使用上一步127/142继续推进。
    assert np.array_equal(result.temperature_normalized[0],[[0,2],[127,142],[341,369]])


def test_future_reference_changes_metrics_but_not_prediction():
    args = inputs(steps=2)
    first = rollout_normalized(Increment(),*args,warmup_steps=1).temperature_normalized.copy()
    future_reference = np.zeros_like(first[0])
    future_reference[1:] = 999.
    second = rollout_normalized(Increment(),*args,warmup_steps=1).temperature_normalized
    assert np.array_equal(first,second)
    assert not any('truth' in k or 'reference' in k for k in inspect.signature(rollout_normalized).parameters)
    mask = regions(np.array([True,True,False,False,False]),np.array([0,1,2,3,4]))
    a = assess(first[0],np.zeros_like(first[0]),np.arange(3),np.linspace(0,3.74,5),mask,2)[0]
    b = assess(first[0],future_reference,np.arange(3),np.linspace(0,3.74,5),mask,2)[0]
    assert a['regions']['global']['whole_trajectory']!=b['regions']['global']['whole_trajectory']


def test_bottom_standardization_and_only_bottom_changes(normalizer):
    initial = np.array([10.,12.,14.])
    weather = {k:np.ones(4)*10 for k in ('air_temperature','wind_speed','solar_radiation')}
    z = np.array([0.,.18,3.74])
    raw = forecast(Increment(),initial,weather,z,normalizer,torch.device('cpu'),warmup_steps=1)
    bc = forecast(Increment(),initial,weather,z,normalizer,torch.device('cpu'),bottom_bc=True,warmup_steps=1)
    raw_c = normalizer.inverse('temperature',raw.temperature_normalized[0])
    bc_c = normalizer.inverse('temperature',bc.temperature_normalized[0])
    assert float(normalizer.normalize('temperature',13.))==1.5
    assert np.array_equal(bc_c[0],initial)  # 不预先修正初值。
    assert np.array_equal(bc_c[1:,-1],[13,13,13])
    assert np.array_equal(bc_c[:,:-1],raw_c[:,:-1])
    assert np.array_equal(normalizer.inverse('temperature',bc.raw_bottom_normalized[0]),[15,14,14])
    assert np.array_equal(bc.correction_normalized[0]*2,[-2,-1,-1])
    assert np.array_equal(raw_c[:,-1],[14,15,16,17])
    assert np.array_equal(initial,[10,12,14])


def test_official_one_step_matches_existing_dataset(normalizer,tmp_path):
    configure_randomness(42)
    n = 512
    arrays = {'depth':np.linspace(0,3.74,n),'temperature':np.tile(np.linspace(10,20,n),(3,1)),
        'time':np.array([0.,1.,2.]),'weather_time_index':np.array([1,1,2]),
        **{k:np.array([10.,10.,14.]) for k in ('air_temperature','wind_speed','solar_radiation')}}
    data = FieldData(arrays,tmp_path/'synthetic.npz','a'*64,{})
    dataset = TemperatureStepDataset(data,normalizer,np.array([1]),'test')
    x = dataset[0]['input'][None]
    model = OfficialFNO1d().eval()
    with torch.inference_mode():
        expected = model(x)[:,0].numpy()
    result = forecast(model,arrays['temperature'][0],{k:arrays[k][:2] for k in ('air_temperature','wind_speed','solar_radiation')},
        arrays['depth'],normalizer,torch.device('cpu'),warmup_steps=1)
    np.testing.assert_array_equal(result.temperature_normalized[:,1],expected)
    assert np.array_equal(x[0,1:4].numpy(),x[0,4:7].numpy())  # 0/1h相同气象保留。


@pytest.mark.parametrize('h',[24,72,168,720,1315])
def test_declared_starts_and_exact_endpoints(h):
    cases = [c for c in plan_cases(RolloutConfig(),'test') if c['steps']==h]
    assert len(cases)==(1 if h==1315 else 5)
    starts = [c['start_h'] for c in cases]
    assert starts[0]==7446 and starts[-1]==8761-h
    assert len(starts)==len(set(starts))
    assert all(7446<=s<=8761-h for s in starts)
    assert all(s+h<=8761 and s+1>=7447 for s in starts)


def test_annual_and_fresh_timing_plan():
    annual = plan_cases(RolloutConfig(),'year')
    assert annual[0]['start_h']==0 and annual[0]['steps']==8761
    assert 'not independent' in annual[0]['role']
    assert plan_cases(RolloutConfig(),'timing',1315)[0]['start_h']==7446
    assert plan_cases(RolloutConfig(),'timing',8761)[0]['start_h']==0
    with pytest.raises(ValueError):
        plan_cases(RolloutConfig(),'timing',72)
    with pytest.raises(ValueError):
        replace(RolloutConfig(),test_end_h=8762).validate()


def test_metrics_hand_calculation_and_initial_excluded():
    assert errors(np.array([1.,2.,3.,4.,5.]),np.ones(5))['p95_absolute_k']==3.8
    assert errors(np.array([1.,2.,3.,4.,5.]),np.ones(5))['p99_absolute_k']==3.96
    pred = np.array([[999.,999.],[1.,1.],[3.,3.]])
    ref = np.zeros_like(pred)
    masks = regions(np.array([True,True]),np.array([0,1]))
    result,depth_rows,time_rows = assess(pred,ref,np.arange(3),np.array([0.,.18]),masks,2)
    whole = result['regions']['global']['whole_trajectory']
    assert whole['rmse_k']==np.sqrt(5.) and whole['mae_k']==2. and whole['bias_k']==2.
    assert whole['max_absolute_error_k']==3. and whole['elements']==4
    assert result['regions']['global']['terminal']['rmse_k']==3.
    assert time_rows[-1]['cumulative_global_rmse_k']==np.sqrt(5.)
    assert len(depth_rows)==2 and len(time_rows)==2
    assert time_rows[0]['rolling24_global_rmse_k'] is None


def test_rolling_24_uses_sums_not_mean_rmse():
    pred = np.repeat(np.arange(26,dtype=float)[:,None],2,axis=1)
    masks = regions(np.array([True,True]),np.array([0,1]))
    report,_,rows = assess(pred,np.zeros_like(pred),np.arange(26),np.array([0.,.18]),masks,25)
    assert rows[22]['rolling24_global_rmse_k'] is None
    assert rows[23]['rolling24_global_rmse_k']==pytest.approx(np.sqrt(sum(i*i for i in range(1,25))/24))
    assert rows[24]['rolling24_global_rmse_k']==pytest.approx(np.sqrt(sum(i*i for i in range(2,26))/24))
    assert rows[24]['cumulative_global_rmse_k']==pytest.approx(np.sqrt(26*51/6))
    assert report['error_trend_diagnostics']['last_block_global_rmse_k']==pytest.approx(np.sqrt(sum(i*i for i in range(2,26))/24))


def test_persistence_is_initial_forever_and_no_shared_writable_tensor():
    initial = np.array([12.,13.,14.])
    value = persistence(initial,10)
    assert value.shape==(11,3) and np.array_equal(value,np.tile(initial,(11,1)))
    assert not value.flags.writeable


def test_asphalt_bottom_node_uses_source_mask_not_nearest_base_side():
    z = np.array([0.,.02,.10,.17565,.18297,3.74])
    mask = np.array([True,True,True,True,False,False])
    assert np.argmin(np.abs(z-.18))==4
    assert representative_nodes(z,mask)[-1]==(.18,3)
    rows = diurnal_blocks(np.arange(25),np.tile(np.arange(6),(25,1)),z,mask)
    bottom = [r for r in rows if r['requested_depth_m']==.18][0]
    assert bottom['depth_m']==.17565


class NonfiniteAfterTwo(nn.Module):
    def forward(self,x):
        if bool((x[:,0:1]>1).any()):
            return torch.full_like(x[:,0:1],float('inf'))
        return x[:,0:1]+1.


def test_divergence_keeps_prefix_and_does_not_fake_requested_terminal():
    result = rollout_normalized(NonfiniteAfterTwo(),*inputs(steps=5),warmup_steps=1)
    assert result.failure['step']==3 and result.temperature_normalized.shape==(1,3,5)
    assert np.isfinite(result.temperature_normalized).all()
    mask = regions(np.array([True,True,False,False,False]),np.array([0,1,2,3,4]))
    evaluated,_,_ = assess(result.temperature_normalized[0],np.zeros((3,5)),np.arange(3),np.linspace(0,3.74,5),mask,5)
    assert not evaluated['requested_endpoint_reached']
    assert evaluated['regions']['global']['terminal'] is None
    assert evaluated['regions']['global']['last_finite_state']['rmse_k']==2.


def test_source_hash_mutation_rejected(tmp_path):
    path = tmp_path/'synthetic.txt'
    path.write_bytes(b'original')
    expected = {str(path):file_sha256(path)}
    check_hashes(expected)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        check_hashes(expected)


def test_summary_mean_and_pooled_rmse_are_not_confused():
    a = []
    for i,(rmse,count) in enumerate(((1.,2),(3.,6))):
        a.append({'case_id':str(i),'experiment':'synthetic','requested_steps':4,'method':'raw',
            'metrics':{'regions':{'global':{'whole_trajectory':{'rmse_k':rmse,'elements':count},'terminal':{'rmse_k':rmse}}}}})
    row = aggregate(a)[0]
    assert row['whole_rmse_mean_k']==2 and row['whole_rmse_std_k']==1
    assert row['pooled_rmse_k']==np.sqrt(7.)


@pytest.mark.parametrize('bad',[
    (torch.zeros(1,2,5),torch.zeros(1,3,3),torch.zeros(5)),
    (torch.zeros(1,1,5,dtype=torch.float64),torch.zeros(1,3,3),torch.zeros(5)),
    (torch.zeros(1,1,5),torch.zeros(1,3,4),torch.zeros(5)),
    (torch.full((1,1,5),float('nan')),torch.zeros(1,3,3),torch.zeros(5)),
])
def test_bad_input_rejected(bad):
    with pytest.raises(ValueError):
        rollout_normalized(Increment(),*bad,warmup_steps=1)


def test_full_small_flow_outputs_and_protection(tmp_path,monkeypatch,normalizer):
    """真实CLI组织的合成替身：4步A/B、指标/NPZ/图表、无覆盖和哈希检查。"""
    import src.rollout as module
    source_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for name in ('rollout.py','rollout_metrics.py','rollout_plots.py'):
        target = tmp_path/'src'/name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source_root/'src'/name,target)
    trained = Path('results/trained')
    trained.mkdir(parents=True)
    single = trained/'evaluation'
    single.mkdir()
    n = 5
    temp = 10+np.arange(8762)[:,None]*.001+np.arange(n)[None,:]
    temp[:,-1] = 13.
    a = {'temperature':temp,'time':np.arange(8762,dtype=float),'depth':np.array([0.,.02,.1,.54,3.74]),
        'asphalt_mask':np.array([True,True,True,False,False]),'layer_id':np.array([0,0,1,2,4]),
        'weather_time_index':np.r_[1,np.arange(1,8762)],
        **{k:np.linspace(10,12,8762) for k in ('air_temperature','wind_speed','solar_radiation')}}
    data = tmp_path/'synthetic.npz'
    np.savez(data,**a)
    meta = {'config':{'data_path':str(data)},'signature':{'versions':{'torch':'synthetic'},'gpu_name':None}}
    (trained/'run_config.json').write_text(json.dumps(meta))
    (single/'evaluation.json').write_text('{}')
    np.savez(single/'predictions.npz',target_time_h=a['time'][7447:],prediction_deg_c=temp[7447:])
    model = Increment()
    context = {'bundle':SimpleNamespace(data=SimpleNamespace(arrays=a)),'model':model,'normalizer':normalizer,
        'device':torch.device('cpu'),'audit':{'initial_condition':{'source':'synthetic'}},
        'protected_hashes':{str(data):file_sha256(data)},'evaluation':{},'metadata':meta,
        'model_state':{k:v.detach().clone() for k,v in model.state_dict().items()}}
    monkeypatch.setattr(module,'load_context',lambda config:context)
    def temporary_directory(root,mode):
        path = root/'synthetic_unique_run'
        path.mkdir(parents=True,exist_ok=False)
        return path
    monkeypatch.setattr(module,'create_run_directory',temporary_directory)
    config = replace(RolloutConfig(),trained_run=str(trained),single_step_evaluation=str(single),warmup_steps=1)
    before = file_sha256(data)
    directory = execute(config,'smoke','compare')
    analyze(directory)
    assert file_sha256(data)==before
    report = json.loads((directory/'rollout_evaluation.json').read_text(encoding='utf-8'))
    assert report['protected_files_unchanged'] and not report['nonfinite_cases']
    assert report['paired_bottom_bc_comparisons'][0]['common_finite_steps']==4
    assert len(report['trajectories'])==4  # 原始/BC/持续性/已存Teacher Forcing。
    assert (directory/'REVIEW_REPORT.md').is_file() and (directory/'trajectory_metrics.csv').is_file()
    assert list((directory/'figures').rglob('*.png'))
    with np.load(directory/'rollout_predictions.npz',allow_pickle=False) as saved:
        assert saved['SMOKE_s7446_raw_prediction_deg_c'].shape==(5,5)
        assert saved['SMOKE_s7446_bottom_bc_prediction_deg_c'][1:,-1].tolist()==[13.]*4
        assert np.array_equal(saved['SMOKE_s7446_initial_temperature_deg_c'],temp[7446])
    with pytest.raises(FileExistsError):
        analyze(directory)
