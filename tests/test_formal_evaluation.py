"""第五阶段独立合成验证：手算误差、选样、计时、源保护及正式评价入口。"""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from experiments.heat_equation import audit_protected, check_protected
from src.dataset import file_sha256
from src.evaluate import error_statistics, select_cases, summarize, timing_summary, evaluate, benchmark_inference
from src.losses import EpochMetrics
from src.normalization import Normalizer, VARIABLE_UNITS, ZScoreStats
from src.preflight import check_reviewed_data
from src.train import TrainConfig


def test_error_statistics_hand_calculation_and_no_broadcast():
    p,r = np.array([[12,13,12,13,14.]]),np.array([[10,11,12,13,14.]])
    assert error_statistics(p,r) == {'rmse_k':np.sqrt(1.6),'mae_k':.8,'bias_k':.8,'max_absolute_error_k':2.,'elements':5}
    for bad in (np.zeros(5),np.empty((0,5)),np.full((1,5),np.nan),np.full((1,5),np.inf)):
        with pytest.raises(ValueError):
            error_statistics(bad,r)


def test_layer_and_bottom_metrics_are_distinct():
    truth = np.array([[10,11,12,13,14.]])
    pred = np.array([[12,13,12,13,14.]])
    result = summarize(pred,truth,truth,np.array([0,.02,.1,.2,3.74]),
        np.array([True,True,True,False,False]),np.array([0,0,1,2,4]),13.)
    assert result['SMA']['rmse_k'] == 2
    assert result['AC']['rmse_k'] == 0
    assert result['asphalt']['rmse_k'] == np.sqrt(8/3)
    assert result['bottom_vs_comsol']['mae_k'] == 0
    assert result['bottom_vs_prescribed']['mae_k'] == 1


def test_epoch_bottom_prescribed_and_incomplete_batch():
    metrics = EpochMetrics(torch.tensor([True,False]),2.,0,1,bottom_reference_normalized=1.)
    # 三个样本，底温标准化预测分别0/2/2，真值均0；规定值1。
    p = torch.tensor([[[0.,0.]],[[0.,2.]],[[0.,2.]]])
    metrics.update(p[:2],torch.zeros_like(p[:2]))
    metrics.update(p[2:],torch.zeros_like(p[2:]))
    result = metrics.compute()
    assert result['bottom_reference_mae_k'] == pytest.approx(8/3)
    assert result['bottom_prescribed_mae_k'] == 2
    assert result['global_rmse_k'] == pytest.approx(np.sqrt(32/6))


def test_case_selection_uses_reference_only_and_first_tie():
    reference = np.array([[3.,0],[8,0],[8,0],[1,0]])
    current = np.array([[0.,0],[7,0],[2,0],[9,0]])
    assert select_cases(reference,current) == {'hottest_surface':1,'coldest_surface':3,
        'largest_surface_rise':2,'largest_surface_drop':3}


def test_timing_summary_hand_calculation():
    result = timing_summary([.01,.03],16)
    assert result['mean_ms'] == 20 and result['samples_per_second'] == 800
    with pytest.raises(ValueError):
        timing_summary([0.],1)


def test_scientific_protection_stays_strict_and_placeholder_separate(tmp_path):
    scientific,placeholder = tmp_path/'original.txt',tmp_path/'.gitkeep'
    scientific.write_bytes(b'protected scientific input')
    placeholder.write_bytes(b'')
    expected = {str(p):file_sha256(p) for p in (scientific,placeholder)}
    placeholder.unlink()
    result = audit_protected(expected)
    assert not result['scientific_mismatches'] and str(placeholder) in result['placeholder_differences']
    check_protected(expected)
    scientific.write_bytes(b'corrupted')
    with pytest.raises(ValueError):
        check_protected(expected)
    # 名称为.gitkeep但原本非空时，不可被当作历史空占位文件豁免。
    with pytest.raises(ValueError):
        check_protected({str(placeholder):expected[str(scientific)]})


def test_reviewed_parameters_mismatch_stops(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = Path('results/metrics')
    directory.mkdir(parents=True)
    review = {'source_sha256':'a'*64,'normalization':{'fixed':'reviewed'}}
    (directory/'weihai_fno_data_validation.json').write_text(json.dumps(review))
    params = Path('params.json')
    params.write_text('{}')
    bundle = SimpleNamespace(data=SimpleNamespace(sha256='a'*64),normalizer=SimpleNamespace(to_dict=lambda:{'fixed':'reviewed'}))
    assert check_reviewed_data(bundle,params)['reviewed_statistics_unchanged']
    bundle.normalizer = SimpleNamespace(to_dict=lambda:{'fixed':'changed'})
    with pytest.raises(ValueError,match='不一致'):
        check_reviewed_data(bundle,params)


def test_formal_config_retains_physics():
    config = TrainConfig.load('experiments/fno_baseline.yaml')
    assert config.output_root == 'results/experiments'
    assert config.domain_padding is None and config.activation == 'gelu' and config.bottom_boundary_deg_c == 13.
    with pytest.raises(ValueError):
        replace(config,domain_padding=.1).validate()


class MockResidual(nn.Module):
    """合成已知标准化增量0.01；用于证明评价没有重复外加当前温度。"""
    def __init__(self):
        super().__init__()
        self.increment = nn.Parameter(torch.tensor(.01))
        self.fno = SimpleNamespace(fno_blocks=SimpleNamespace(convs=[SimpleNamespace(n_modes=[17])]))

    def forward(self,x):
        return x[:,0:1]+self.increment


class SyntheticSteps(Dataset):
    def __init__(self, arrays, normalizer, indices):
        self.arrays,self.norm,self.target_indices = arrays,normalizer,np.asarray(indices)
    def __len__(self):
        return len(self.target_indices)
    def __getitem__(self,i):
        target = int(self.target_indices[i])
        x = torch.zeros(8,5)
        x[0] = torch.tensor(self.norm.normalize('temperature',self.arrays['temperature'][target-1]),dtype=torch.float32)
        return {'input':x,'target_index':target}


def test_formal_evaluation_end_to_end_synthetic(tmp_path,monkeypatch):
    """1315个合成时间对、模拟残差模型；不读取真实路面数据，不依赖GPU。"""
    import src.evaluate as module
    import src.preflight as preflight
    monkeypatch.chdir(tmp_path)
    run = Path('results/synthetic_run')
    run.mkdir(parents=True)
    datafile = Path('synthetic.npz')
    datafile.write_bytes(b'not real research data; loader mocked')
    indices = np.arange(7447,8762)
    arrays = {'temperature':np.arange(8762)[:,None]*.1+np.arange(5)[None,:],
        'depth':np.array([0.,.02,.10,.20,3.74]),'asphalt_mask':np.array([True,True,True,False,False]),
        'layer_id':np.array([0,0,1,2,4]),'layer_name':np.array(['SMA','SMA','AC','base','subgrade']),
        'time':np.arange(8762),'weather_time_index':np.r_[1,np.arange(1,8762)],
        **{k:np.arange(8762,dtype=float) for k in ('air_temperature','wind_speed','solar_radiation')}}
    norm = Normalizer({k:ZScoreStats(10.,2.,10,u) for k,u in VARIABLE_UNITS.items()},(0,1),file_sha256(datafile))
    norm.save(run/'normalization.json')
    norm.save('normalization.json')
    config = TrainConfig(device='cpu',data_path=str(datafile),normalization_path='normalization.json')
    from dataclasses import asdict
    signature = {'synthetic':'strict-signature','versions':{'torch':'synthetic'}}
    (run/'run_config.json').write_text(json.dumps({'mode':'train','config':asdict(config),'signature':signature}))
    (run/'summary.json').write_text(json.dumps({'status':'completed','interrupted':False,'input_hashes_unchanged':True,
        'best_epoch':1,'best_validation_loss':1.,'gpu_name':None,'checkpoint_training_seconds':1.,'gpu_peak_allocated_bytes':0}))
    (run/'history.json').write_text(json.dumps([{'epoch':1,'val_loss_total':1.}]))
    model = MockResidual()
    for name in ('best.pt','last.pt'):
        torch.save({'model':model.state_dict(),'signature':signature,'epoch':1},run/name)
    test = SyntheticSteps(arrays,norm,indices)
    train = SyntheticSteps(arrays,norm,np.arange(1,17))
    bundle = SimpleNamespace(data=SimpleNamespace(arrays=arrays,sha256=file_sha256(datafile),acceptance={'source_hashes':{}}),
        datasets={'train':train,'test':test},loaders={'test':DataLoader(test,batch_size=16,shuffle=False)})
    monkeypatch.setattr(module,'prepare_data_loaders',lambda *a,**kw:bundle)
    monkeypatch.setattr(module,'road_signature',lambda *a,**kw:signature)
    monkeypatch.setattr(module,'OfficialFNO1d',MockResidual)
    monkeypatch.setattr(preflight,'check_reviewed_data',lambda *a:None)
    def temporary_output(root,mode):
        # 只替换生产环境results路径限制，将合成产物限定在pytest临时目录。
        path = root/mode
        path.mkdir(parents=True,exist_ok=False)
        return path
    monkeypatch.setattr(module,'create_run_directory',temporary_output)
    before = {name:file_sha256(run/name) for name in ('best.pt','last.pt','normalization.json')}
    # 实际计时与完整输出，包括最后3个样本的不完整Batch；绘图本身也在临时目录执行。
    directory = evaluate(run,repeats=2,warmup=1)
    result = json.loads((directory/'evaluation.json').read_text(encoding='utf-8'))
    assert result['test_samples'] == 1315 and result['input_hashes_unchanged']
    assert result['fno']['global']['rmse_k'] == pytest.approx(.08,abs=5e-5)
    assert result['persistence']['global']['rmse_k'] == pytest.approx(.1,abs=1e-12)
    assert all(file_sha256(run/name)==h for name,h in before.items())
    assert (directory/'heatmaps_asphalt.png').exists() and (directory/'depth_errors.csv').exists()
    a = np.load(directory/'predictions.npz')
    assert a['prediction_deg_c'].shape == (1315,5)
    assert np.array_equal(a['target_time_h'],indices)
    assert np.isfinite(a['prediction_deg_c']).all()
    # 错配签名应在第二次输出创建前停止。
    monkeypatch.setattr(module,'road_signature',lambda *a,**kw:{'mismatch':True})
    with pytest.raises(ValueError,match='签名不匹配'):
        evaluate(run,repeats=1,warmup=1)
