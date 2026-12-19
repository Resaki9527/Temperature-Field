"""独立合成例：8个时刻、6个均匀深度点；不依赖真实数据或GPU。"""

from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from src.rollout_loss import WindowDataset
from src.dataset import (FieldData, TemperatureStepDataset, WEATHER_NAMES, file_sha256, load_field_data,
                         prepare_data_loaders, split_target_indices, build_validation_report, main)
from src.normalization import Normalizer, fit_normalizer, training_time_nodes


@pytest.fixture
def synthetic_arrays():
    # 手工定义T(t,j)=2t+2j；t=0..7，j=0..5。仅为接口验证，不代表物理解。
    return {
        "time": np.arange(8, dtype=float), "depth": np.linspace(0, 3.74, 6),
        "temperature": np.array([[2*t+2*j for j in range(6)] for t in range(8)], dtype=float),
        "array_axes": np.array(["time", "depth"]), "metadata_json": np.array('{}'),
        "time_unit": np.array('h'), "depth_unit": np.array('m'),
        "temperature_unit": np.array('degC'),
        "air_temperature": np.array([10,10,12,14,16,18,20,22], dtype=float),
        "wind_speed": np.array([1,1,3,5,7,9,11,13], dtype=float),
        "solar_radiation": np.array([0,0,20,40,60,80,100,120], dtype=float),
        "air_temperature_unit": np.array('degC'), "wind_speed_unit": np.array('m/s'),
        "solar_radiation_unit": np.array('W/m^2'), "weather_units_confirmed": np.array(True),
        "weather_time_index": np.array([1,1,2,3,4,5,6,7]),
        "layer_names": np.array(['SMA','AC','base','subbase','subgrade']),
        "layer_id": np.array([0,4,4,4,4,4]),
        "layer_name": np.array(['SMA','subgrade','subgrade','subgrade','subgrade','subgrade']),
        "interface_depths_m": np.array([0.,.04,.18,.54,.74,3.74]),
        "interface_id": np.array([0,-1,-1,-1,-1,5]),
        "is_interface": np.array([True,False,False,False,False,True]),
        "asphalt_mask": np.array([True,False,False,False,False,False]),
        "alignment_metadata_json": np.array(json.dumps({
            "time_mapping": {"mode":"comsol_hour_index_with_initial_constant_extrapolation", "confirmed":True},
            "extrapolation": {"confirmed":True,"time_h":[0]},
            "interpolation": {"applied":False,"confirmed":False},
            "units": {"weather_confirmed":True,"weather":{
                "air_temperature":"degC","wind_speed":"m/s","solar_radiation":"W/m^2"}}
        }))
    }


def save_synthetic(tmp_path, arrays):
    path = tmp_path / 'synthetic.npz'
    np.savez(path, **arrays)
    return path


def make_bundle(path, **kwargs):
    return prepare_data_loaders(path, expected_times=8, expected_depths=6,
        train_count=3, val_count=2, test_count=2, batch_size=2, verify_sources=False, **kwargs)


def test_hand_calculated_statistics_and_inverse(tmp_path, synthetic_arrays):
    bundle = make_bundle(save_synthetic(tmp_path, synthetic_arrays))
    norm = bundle.normalizer
    # 训练实际节点0..3各计一次。E[T]=8；Var(T)=4Var(t)+4Var(j)=5+35/3。
    # 气温[10,10,12,14]均值11.5，方差11/4；风速同方差；辐射方差275。
    references = {'temperature': (8, math.sqrt(50/3),24),
                  'air_temperature': (11.5,math.sqrt(11)/2,4),
                  'wind_speed': (2.5,math.sqrt(11)/2,4),
                  'solar_radiation': (15,5*math.sqrt(11),4)}
    assert norm.fit_time_indices == (0,1,2,3)
    for name, (mean, std, count) in references.items():
        actual = norm.statistics[name]
        assert actual.mean == pytest.approx(mean, abs=1e-14)
        assert actual.std == pytest.approx(std, abs=1e-14)
        assert actual.count == count
        values = synthetic_arrays[name]
        np.testing.assert_allclose(norm.inverse(name,norm.normalize(name,values)),values,rtol=0,atol=1e-12)
    np.testing.assert_allclose(norm.inverse_depth(norm.normalize_depth(synthetic_arrays['depth'])),
                               synthetic_arrays['depth'],rtol=0,atol=1e-15)
    params = tmp_path/'existing_directory'/'params.json'
    params.parent.mkdir()
    keep = params.parent/'keep.txt'
    keep.write_text('keep')
    norm.save(params)
    assert Normalizer.load(params) == norm
    with pytest.raises(FileExistsError, match='--overwrite'):
        norm.save(params)
    norm.save(params, overwrite=True)
    assert keep.read_text() == 'keep'
    with pytest.raises(ValueError):
        norm.save(tmp_path/'data'/'raw'/'params.json', overwrite=True)


@pytest.mark.parametrize('split,position,current,target',[
    ('train',0,0,1),('train',1,1,2),('train',-1,2,3),
    ('val',0,3,4),('val',-1,4,5),('test',0,5,6),('test',-1,6,7)])
def test_manual_eight_channels_and_indices(tmp_path,synthetic_arrays,split,position,current,target):
    path = save_synthetic(tmp_path,synthetic_arrays)
    before = file_sha256(path)
    bundle = make_bundle(path)
    sample = bundle.datasets[split][position]
    assert sample['current_index'] == current
    assert sample['target_index'] == target
    assert sample['sample_index'] == current
    assert sample['current_time_h'] == current
    assert sample['target_time_h'] == target
    assert sample['current_weather_time_index'] == max(1,current)
    assert sample['target_weather_time_index'] == target
    # 独立手算参考，不调用实现中的归一化或通道组装函数。
    expected = np.empty((8,6))
    expected[0] = (np.array([0,2,4,6,8,10])+2*current-8)/math.sqrt(50/3)
    for row,t in ((1,current),(4,target)):
        weather_record = max(1,t)
        expected[row] = (10+2*(weather_record-1)-11.5)/(math.sqrt(11)/2)
        expected[row+1] = (1+2*(weather_record-1)-2.5)/(math.sqrt(11)/2)
        expected[row+2] = (20*(weather_record-1)-15)/(5*math.sqrt(11))
    expected[7] = [0,.2,.4,.6,.8,1]
    # float32舍入量级约1e-7；使用1e-6绝对/相对容差，非物理模型误差容差。
    np.testing.assert_allclose(sample['input'].numpy(),expected,rtol=1e-6,atol=1e-6)
    expected_y = (np.array([[0,2,4,6,8,10]])+2*target-8)/math.sqrt(50/3)
    np.testing.assert_allclose(sample['target'].numpy(),expected_y,rtol=1e-6,atol=1e-6)
    assert sample['input'].dtype == sample['target'].dtype == torch.float32
    assert file_sha256(path) == before
    assert not bundle.data.arrays['temperature'].flags.writeable


def test_default_splits_and_boundary_states():
    splits = split_target_indices(8762)
    assert [(len(v),int(v[0]),int(v[-1])) for v in splits.values()] == [
        (6132,1,6132),(1314,6133,7446),(1315,7447,8761)]
    np.testing.assert_array_equal(np.concatenate(list(splits.values())),np.arange(1,8762))
    assert splits['val'][0]-1 == splits['train'][-1]
    assert splits['test'][0]-1 == splits['val'][-1]


def test_no_heldout_statistics_leakage(tmp_path,synthetic_arrays):
    original = make_bundle(save_synthetic(tmp_path,synthetic_arrays)).normalizer
    # 仅验证/测试专属节点4..7变化，统计量不变；节点3是训练目标，必须参与。
    for name in ['temperature',*WEATHER_NAMES]:
        synthetic_arrays[name][4:] += 100000
    changed = make_bundle(save_synthetic(tmp_path,synthetic_arrays)).normalizer
    assert changed.statistics == original.statistics
    synthetic_arrays['temperature'][3] += 24
    with_training_node = make_bundle(save_synthetic(tmp_path,synthetic_arrays)).normalizer
    assert with_training_node.statistics['temperature'].mean == 14
    assert with_training_node.statistics['air_temperature'] == original.statistics['air_temperature']


def test_loaders_share_arrays_and_keep_heldout_order(tmp_path,synthetic_arrays):
    path = save_synthetic(tmp_path,synthetic_arrays)
    one,two = make_bundle(path),make_bundle(path)
    assert isinstance(one.loaders['train'].sampler,RandomSampler)
    for split in ('val','test'):
        assert isinstance(one.loaders[split].sampler,SequentialSampler)
        targets = [i for batch in one.loaders[split] for i in batch['target_index'].tolist()]
        assert targets == ([4,5] if split=='val' else [6,7])
    order_one = [i for batch in one.loaders['train'] for i in batch['target_index'].tolist()]
    order_two = [i for batch in two.loaders['train'] for i in batch['target_index'].tolist()]
    assert order_one == order_two
    assert sorted(order_one) == [1,2,3]
    for dataset in one.datasets.values():
        assert dataset.data is one.data
        assert dataset.normalizer is one.normalizer
    batch = next(iter(one.loaders['val']))
    assert batch['input'].shape == (2,8,6)
    assert batch['target'].shape == (2,1,6)
    assert torch.isfinite(batch['input']).all() and torch.isfinite(batch['target']).all()
    reused = make_bundle(path, normalizer=one.normalizer)
    assert reused.normalizer is one.normalizer
    with pytest.raises(ValueError):
        make_bundle(path, normalizer=replace(one.normalizer,fit_time_indices=(0,1,2)))
    with pytest.raises(ValueError):
        make_bundle(path, normalizer=replace(one.normalizer,dataset_sha256='0'*64))


def test_independent_report_preserves_sampling_state(tmp_path,synthetic_arrays):
    path = save_synthetic(tmp_path,synthetic_arrays)
    one,two = make_bundle(path),make_bundle(path)
    report = build_validation_report(one,batch_size=2,seed=42)
    assert report['independent_statistics_check']['passed']
    assert report['manual_scientific_acceptance'] == 'pending'
    assert report['source_sha256'] == file_sha256(path)
    assert [batch['target_index'].tolist() for batch in one.loaders['train']] == [
        batch['target_index'].tolist() for batch in two.loaders['train']]


def test_cli_rejects_existing_output_before_reading_data(tmp_path,monkeypatch,capsys):
    parameters = tmp_path/'parameters.json'
    parameters.write_text('existing parameters')
    report = tmp_path/'report.json'
    monkeypatch.setattr('sys.argv',['dataset','--data',str(tmp_path/'absent.npz'),
        '--normalization-output',str(parameters),'--report-output',str(report)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert '--overwrite' in capsys.readouterr().err
    assert parameters.read_text() == 'existing parameters'
    assert not report.exists()


def test_cli_failed_acceptance_writes_no_outputs(tmp_path,monkeypatch,synthetic_arrays):
    # 小型文件不满足正式512×8762验收，必须停止，不能创建参数/报告。
    path = save_synthetic(tmp_path,synthetic_arrays)
    before = file_sha256(path)
    parameters,report = tmp_path/'parameters.json',tmp_path/'report.json'
    monkeypatch.setattr('sys.argv',['dataset','--data',str(path),
        '--normalization-output',str(parameters),'--report-output',str(report)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not parameters.exists() and not report.exists()
    assert file_sha256(path) == before


@pytest.mark.parametrize('field,position,value',[
    ('temperature',(2,0),np.nan),('wind_speed',3,np.inf),
    ('time',2,1),('depth',2,1.7),('weather_time_index',2,3),
    ('air_temperature',0,11),('temperature_unit',None,'K'),
    ('weather_units_confirmed',None,False),('layer_id',2,1),
    ('interface_id',1,1),('asphalt_mask',1,True)])
def test_acceptance_rejects_invalid_data(tmp_path,synthetic_arrays,field,position,value):
    if position is None:
        synthetic_arrays[field] = np.array(value)
    else:
        synthetic_arrays[field][position] = value
    path = save_synthetic(tmp_path,synthetic_arrays)
    before = file_sha256(path)
    with pytest.raises(ValueError):
        make_bundle(path)
    assert file_sha256(path) == before


def test_unconfirmed_mapping_rejected(tmp_path,synthetic_arrays):
    metadata = json.loads(synthetic_arrays['alignment_metadata_json'].item())
    metadata['time_mapping']['confirmed'] = False
    synthetic_arrays['alignment_metadata_json'] = np.array(json.dumps(metadata))
    with pytest.raises(ValueError):
        make_bundle(save_synthetic(tmp_path,synthetic_arrays))


def test_constant_variable_and_invalid_indices_rejected(synthetic_arrays):
    weather = {k:synthetic_arrays[k].copy() for k in WEATHER_NAMES}
    weather['wind_speed'][:] = 1
    with pytest.raises(ValueError):
        fit_normalizer(synthetic_arrays['temperature'],weather,np.array([1,2,3]),'0'*64)
    for indices in (np.array([0,1]),np.array([1,1]),np.array([8]),np.array([1.5])):
        with pytest.raises(ValueError):
            training_time_nodes(indices,8)
    with pytest.raises(ValueError):
        split_target_indices(8)


def test_independent_source_comparison_and_raw_hash(tmp_path,synthetic_arrays):
    # 合成来源链，既验证哈希，也检查真实源字段和按编号查询的气象值。
    source_npz = tmp_path/'uniform.npz'
    base = {k:v for k,v in synthetic_arrays.items() if k not in {
        *WEATHER_NAMES,*(k+'_unit' for k in WEATHER_NAMES),'weather_time_index',
        'weather_units_confirmed','alignment_metadata_json'}}
    np.savez(source_npz,**base)
    weather_csv = tmp_path/'weather.csv'
    weather_csv.write_text('time_index,air_temperature,wind_speed,solar_radiation\n'+
        ''.join(f'{i},{10+2*(i-1)},{1+2*(i-1)},{20*(i-1)}\n' for i in range(1,9)))
    raw_paths = []
    for name in ('temperature',*WEATHER_NAMES):
        path = tmp_path/(name+'.txt')
        path.write_text('synthetic raw data')
        raw_paths.append(path)
    def record(path):
        return {'path':str(path),'sha256':file_sha256(path)}
    metadata = json.loads(synthetic_arrays['alignment_metadata_json'].item())
    metadata['sources'] = {'temperature_npz':record(source_npz),'weather_csv':record(weather_csv),
        'raw_temperature_file':record(raw_paths[0]),
        'raw_weather_files':{k:record(path) for k,path in zip(WEATHER_NAMES,raw_paths[1:])}}
    synthetic_arrays['alignment_metadata_json'] = np.array(json.dumps(metadata))
    path = save_synthetic(tmp_path,synthetic_arrays)
    before = {str(p):file_sha256(p) for p in [path,source_npz,weather_csv,*raw_paths]}
    data = load_field_data(path,expected_times=8,expected_depths=6)
    assert data.acceptance['verified_source_file_count'] == 6
    assert before == {p:file_sha256(p) for p in before}
    synthetic_arrays['temperature'][2,0] += 1
    save_synthetic(tmp_path,synthetic_arrays)
    with pytest.raises(ValueError,match='temperature'):
        load_field_data(path,expected_times=8,expected_depths=6)
    synthetic_arrays['temperature'][2,0] -= 1
    synthetic_arrays['air_temperature'][:2] += 1
    save_synthetic(tmp_path,synthetic_arrays)
    with pytest.raises(ValueError,match='air_temperature'):
        load_field_data(path,expected_times=8,expected_depths=6)
    synthetic_arrays['air_temperature'][:2] -= 1
    save_synthetic(tmp_path,synthetic_arrays)
    raw_paths[0].write_text('changed synthetic source')
    with pytest.raises(ValueError,match='raw_temperature_file'):
        load_field_data(path,expected_times=8,expected_depths=6)


def test_actual_hour_partition_and_cross_year():
    split = split_target_indices(175201, 17520, 8760, 148920)
    assert [len(split[k]) for k in ("train", "val", "test")] == [17520, 8760, 148920]
    assert split["train"][-1] == 17520 and split["val"][0] == 17521 and split["test"][0] == 26281
    for key in split:
        starts = split[key][:-23] - 1
        assert (starts + 24 <= split[key][-1]).all()
        assert (starts + 1 >= split[key][0]).all()
    assert 8759 in split["train"][:-23] - 1


def test_training_statistics_and_window_do_not_read_heldout_targets(tmp_path):
    # 合成的24小时“年”仅用于索引和统计检验，不代表真实路面数据。
    split = split_target_indices(121, 48, 24, 48)
    temperature = np.arange(121 * 5, dtype=float).reshape(121, 5)
    weather = {k: np.arange(121, dtype=float) + i for i, k in enumerate(WEATHER_NAMES)}
    norm = fit_normalizer(temperature, weather, split["train"], "a" * 64)
    assert norm.fit_time_indices == tuple(range(49))
    assert norm.statistics["temperature"].mean == temperature[:49].mean()
    changed = temperature.copy()
    changed[49:] += 1e8
    heldout = {k: v.copy() for k, v in weather.items()}
    for value in heldout.values():
        value[49:] += 1e8
    assert fit_normalizer(changed, heldout, split["train"], "a" * 64) == norm
    arrays = {
        "temperature": temperature,
        "depth": np.linspace(0, 3.74, 5),
        "time": np.arange(121),
        "weather_time_index": np.maximum(1, np.arange(121)),
        **weather,
    }
    data = FieldData(arrays, tmp_path / "synthetic.npz", "a" * 64, {})
    ds = TemperatureStepDataset(data, norm, split["train"], "train")
    windows = WindowDataset(ds, 24)
    assert len(windows) == 25 and windows[-1]["time_h"].tolist() == list(range(24, 49))
    cross = windows[23]
    assert cross["time_h"].tolist() == list(range(23, 48))
    assert torch.isfinite(cross["target"]).all()
