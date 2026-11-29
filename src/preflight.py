"""威海正式训练只读前置检查；不拟合新参数、不训练、不评价测试集。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.dataset import CHANNELS, DataBundle, file_sha256, prepare_data_loaders
from src.normalization import Normalizer


def check_reviewed_data(bundle: DataBundle, normalization_path: str | Path) -> dict[str, Any]:
    """对照第一阶段已存报告核验数据SHA与全部归一化字段，不重新拟合。"""
    review_path = Path('results/metrics/weihai_fno_data_validation.json')
    review = json.loads(review_path.read_text(encoding='utf-8'))
    if (bundle.data.sha256 != review['source_sha256'] or
        bundle.normalizer.to_dict() != review['normalization']):
        raise ValueError('数据或归一化参数与已审核第一阶段报告不一致，停止')
    return {'review_path':str(review_path),'review_sha256':file_sha256(review_path),
        'dataset_sha256':bundle.data.sha256,'normalization_sha256':file_sha256(normalization_path),
        'reviewed_statistics_unchanged':True}


def inspect(config: Any) -> dict[str, Any]:
    """读取8762×512原数据，核查来源、小时映射、材料掩码及已审统计量。"""
    norm = Normalizer.load(config.normalization_path)
    bundle = prepare_data_loaders(config.data_path,normalizer=norm,batch_size=config.batch_size,seed=config.seed)
    reviewed = check_reviewed_data(bundle,config.normalization_path)
    a = bundle.data.arrays
    alignment = json.loads(a['alignment_metadata_json'].item())
    bottom = a['temperature'][:,-1]
    report = {'stage':5,'manual_scientific_acceptance':'pending','training_started':False,
        'data_acceptance':bundle.data.acceptance,'reviewed':reviewed,
        'temperature_shape':list(a['temperature'].shape),'channel_order':list(CHANNELS),
        'normalization':norm.to_dict(),
        'splits':{k:{'count':len(d),'current_indices':[int(d.target_indices[0]-1),int(d.target_indices[-1]-1)],
            'target_time_h':[int(d.target_indices[0]),int(d.target_indices[-1])]} for k,d in bundle.datasets.items()},
        'weather_mapping_first5':a['weather_time_index'][:5].tolist(),
        'weather_mapping_last3':a['weather_time_index'][-3:].tolist(),
        'interpolation':alignment['interpolation'],
        'asphalt_nodes':int(a['asphalt_mask'].sum()),
        'layer_names':a['layer_names'].tolist(),'layer_interfaces_m':a['interface_depths_m'].tolist(),
        'bottom_temperature_range_deg_c':[float(bottom.min()),float(bottom.max())],
        'bottom_vs_prescribed_max_absolute_k':float(np.max(np.abs(bottom-config.bottom_boundary_deg_c))),
        'physical_evidence':{
            'transient_source':'用户提供的COMSOL瞬态温度场研究背景；8762个连续小时导出可核验，未读取求解器设置',
            'structure':'沿用SMA 4 cm + AC合计14 cm的既有层标记；4+6+8 cm中的6/8 cm未在NPZ单独编码，不新增界面',
            'bottom_boundary':'用户本阶段指定13 degC；导出底部所有时刻数值均可独立核查',
            'unconfirmed':['COMSOL区间内部气象插值方式','原COMSOL求解器设置及AC 6/8 cm子层材料属性未随NPZ记录']}}
    if file_sha256(config.data_path) != bundle.data.sha256:
        raise ValueError('检查期间数据哈希变化')
    if file_sha256(config.normalization_path) != reviewed['normalization_sha256']:
        raise ValueError('检查期间归一化参数哈希变化')
    for record in bundle.data.acceptance['source_hashes'].values():
        if file_sha256(record['path']) != record['sha256']:
            raise ValueError('检查期间来源文件哈希变化')
    report['input_hashes_unchanged'] = True
    return report


def main() -> None:
    """写入独立preflight目录；无覆盖开关，不修改原数据或已有报告。"""
    from src.train import TrainConfig, create_run_directory, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('experiments/fno_baseline.yaml'))
    args = parser.parse_args()
    config = TrainConfig.load(args.config)
    report = inspect(config)
    directory = create_run_directory(Path(config.output_root)/'preflight','check')
    write_json(directory/'report.json',report)
    print(json.dumps({'report':str(directory/'report.json'),'reviewed':report['reviewed'],
        'splits':report['splits'],'unconfirmed':report['physical_evidence']['unconfirmed']},ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()
