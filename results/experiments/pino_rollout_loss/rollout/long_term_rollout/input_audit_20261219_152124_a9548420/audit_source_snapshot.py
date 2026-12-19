"""只读检查第九阶段真实导出文件，不推断未声明的时间单位或求解设置。"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from src.process import TIME_PATTERN, group_nodes
from src.train import create_run_directory, write_json


def digest(path: Path) -> str:
    """返回原文件SHA-256，仅顺序读取。"""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def weather(path: Path) -> tuple[np.ndarray, dict]:
    """逐行读取真实两列数据，保留原编号和值，不赋予未知单位。"""
    values=[]
    encoding='utf-8-sig'
    try:
        text=path.read_text(encoding=encoding)
    except UnicodeDecodeError:
        encoding='gbk'
        text=path.read_text(encoding=encoding)
    for line in text.splitlines():
        parts=line.split()
        if len(parts)<2: raise ValueError('缺少气象列')
        values.append((float(parts[0]),float(parts[1])))
    a=np.array(values)
    if not np.isfinite(a).all() or not np.array_equal(a[:,0],np.arange(1,len(a)+1)):
        raise ValueError('气象编号不连续或非有限')
    checks={str(period):bool(np.array_equal(a[period:,1],a[:-period,1])) for period in (8760,8761,8762)}
    return a,{'encoding':encoding,'records':len(a),'index_range':a[[0,-1],0].tolist(),
              'range': [float(a[:,1].min()),float(a[:,1].max())],
              'exact_repetition_at_index_lag':checks,'nonfinite_count':0,'unit':'unconfirmed_for_new_source'}


def main() -> None:
    """生成唯一的检查目录，完整扫描所有温度数值并记录待确认项。"""
    started=time.perf_counter()
    root=Path('data/raw/weihai-20a')
    out=create_run_directory(Path('results/experiments/pino_rollout_loss/rollout/long_term_rollout'),'input_audit')
    print(out,flush=True)
    files={p.name:{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for p in root.iterdir() if p.is_file()}
    met={}; arrays={}
    for name in ('Air-Temperature.txt','Wind-Speed.txt','Solar-Radiation.txt'):
        arrays[name],met[name]=weather(root/name)
        old,_=weather(Path('data/raw/weihai')/name)
        met[name]['same_first_single_year_records']=bool(np.array_equal(arrays[name][:len(old)],old))
    coords=[]; initial=[]; headers=[]; extrema=[float('inf'),float('-inf')]
    bottom_candidates=[]; row_count=0; nonfinite=0; times=None
    with (root/'Temperature_Field-Export.txt').open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.startswith('%'):
                if re.match(r'%\s*X\s+Y\s+',line):
                    matches=list(TIME_PATTERN.finditer(line))
                    if not matches or {m.group(1).strip() for m in matches}!={'degC'}: raise ValueError('温度列不符')
                    times=np.array([float(m.group(2)) for m in matches])
                    remaining=TIME_PATTERN.sub('',re.sub(r'^%\s*X\s+Y\s+','',line))
                    if remaining.strip():raise ValueError('存在未识别时间列')
                    bad=np.flatnonzero(np.diff(times)<=0)
                    if not np.isfinite(times).all() or len(bad):
                        report={'status':'blocked_invalid_exported_time_coordinates','source_files':files,
                            'headers':headers,'weather':met,
                            'temperature':{'time_count':len(times),'coordinate_range':times[[0,-1]].tolist(),
                                'unique_time_values':len(np.unique(times)), 'nonincreasing_adjacent_pairs':len(bad),
                                'first_bad_pair_column_zero_based':int(bad[0]) if len(bad) else None,
                                'tokens_near_first_bad_pair':[m.group(0) for m in matches[max(0,int(bad[0])-1):int(bad[0])+4]] if len(bad) else [],
                                'time_unit':'unconfirmed','numeric_field_scan_in_this_run':False},
                            'unresolved':['exact per-column time vector and time unit',
                                'weather units and time-index mapping; 176280 weather records',
                                'material/layer and boundary configuration equality',
                                'continuous solve versus annual resets and year definition'],
                            'execution':{'smoke_performed':False,'full_rollout_performed':False,'metrics_computed':False},
                            'scan_elapsed_seconds':time.perf_counter()-started}
                        write_json(out/'data_validation.json',report)
                        print(json.dumps({'status':report['status'],'temperature':report['temperature'],'weather':met},ensure_ascii=True),flush=True)
                        return
                else: headers.append(line.strip())
                continue
            if not line.strip():continue
            if times is None:raise ValueError('缺少时间列')
            row=np.fromstring(line,sep=' ')
            if len(row)!=len(times)+2:raise ValueError('温度列数不符')
            coords.append(row[:2]); initial.append(row[2]); row_count+=1
            nonfinite+=int(np.count_nonzero(~np.isfinite(row)))
            extrema=[min(extrema[0],float(row[2:].min())),max(extrema[1],float(row[2:].max()))]
            bottom_candidates.append((row[1],float(row[2:].min()),float(row[2:].max())))
    if times is None or not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('时间重复或非有限')
    coords=np.array(coords)
    depth,indices=group_nodes(coords)
    bottom=min(c[0] for c in bottom_candidates)
    bottom_ranges=[c[1:] for c in bottom_candidates if abs(c[0]-bottom)<=1e-8]
    oldcoords=[]
    with Path('data/raw/weihai/Temperature_Field-Export.txt').open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip() and not line.startswith('%'):oldcoords.append([float(v) for v in line.split(maxsplit=2)[:2]])
    units={k:'unconfirmed' for k in arrays}
    train={}
    with np.load('data/processed/weihai/dataset_512.npz',allow_pickle=False) as f:
        for name,key in [('Air-Temperature.txt','air_temperature'),('Wind-Speed.txt','wind_speed'),('Solar-Radiation.txt','solar_radiation')]:
            v=f[key][:6133]; x=arrays[name][:,1]
            train[name]={'training_range': [float(v.min()),float(v.max())],
                         'new_source_range':met[name]['range'],
                         'outside_training_range_fraction_numeric_only':float(((x<v.min())|(x>v.max())).mean()),
                         'comparison_requires_unit_confirmation':True}
    report={'status':'input_inspection_complete_execution_pending_metadata', 'source_files':files,
       'headers':headers,'temperature':{'nodes':row_count,'time_count':len(times),
       'time_coordinate_range':times[[0,-1]].tolist(),'time_step_min':float(np.diff(times).min()),
       'time_step_max':float(np.diff(times).max()),'time_unit':'not_declared_in_export',
       'temperature_unit':'degC','coordinate_unit':'m','temperature_range_deg_c':extrema,
       'nonfinite_values':nonfinite,'depth_range_m':depth[[0,-1]].tolist(),
       'depth_groups':len(depth),'nodes_per_depth':indices.shape[1],
       'same_coordinates_and_order_as_single_year':bool(np.array_equal(coords,np.array(oldcoords))),
       'initial_range_deg_c':[float(min(initial)),float(max(initial))],
       'bottom_all_time_range_deg_c':[float(np.min(bottom_ranges)),float(np.max(bottom_ranges))]},
       'weather':met,'training_weather_comparison':train,
       'unresolved':['time coordinate unit and weather index mapping for new source',
                     'new weather units and year/calendar definition',
                     'layer/material and boundary configuration equality',
                     'single continuous solve versus yearly temperature resets',
                     'COMSOL actual solver elapsed time unavailable'],
       'execution':{'smoke_performed':False,'full_rollout_performed':False,'metrics_computed':False},
       'manual_scientific_acceptance':'pending','scan_elapsed_seconds':time.perf_counter()-started}
    for record in files.values():
        if Path(record['path']).stat().st_size!=record['bytes']:raise ValueError('扫描期间源文件大小变化')
    write_json(out/'data_validation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_files','headers')},ensure_ascii=True),flush=True)


if __name__=='__main__':main()
