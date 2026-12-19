"""仅用验证窗口和既有推理核心复算第八阶段smoke，不评价测试集。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import prepare_data_loaders, WEATHER_NAMES, file_sha256
from src.fine_tune import initialize_weights
from src.fno_official import FNOConfig, OfficialFNO1d
from src.normalization import Normalizer
from src.preflight import check_reviewed_data
from src.rollout import rollout_normalized
from src.train import TrainConfig, configure_randomness, road_signature


def main() -> None:
    """只读加载smoke权重，对照独立推理和NumPy统计，输出新JSON。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    run = parser.parse_args().run
    if not run.resolve().is_relative_to(Path('results/experiments/pino_rollout_loss/smoke_tests').resolve()):
        raise ValueError('只允许第八阶段smoke')
    meta = json.loads((run/'run_config.json').read_text(encoding='utf8'))
    cfg = TrainConfig(**{**meta['config'],'n_modes':tuple(meta['config']['n_modes'])})
    cfg.validate()
    configure_randomness(cfg.seed)
    norm = Normalizer.load(run/'normalization.json')
    bundle = prepare_data_loaders(cfg.data_path,normalizer=norm,migration_config='experiments/migration_20261217.json')
    check_reviewed_data(bundle,cfg.normalization_path)
    model = OfficialFNO1d(FNOConfig(residual=False))
    initialize_weights(Path(cfg.initial_checkpoint),model,bundle,cfg.normalization_path)
    signature = road_signature(cfg,bundle,model,'smoke',meta['signature']['fixed_train_targets'])
    if signature != meta['signature'] or meta['mode']!='smoke':
        raise ValueError('smoke签名不符')
    a = bundle.data.arrays
    times = np.arange(6132,6148)[:,None]+np.arange(25)
    def tensor(values: np.ndarray) -> torch.Tensor:
        return torch.tensor(values,dtype=torch.float32,device=cfg.device)
    initial = tensor(norm.normalize('temperature',a['temperature'][times[:,:1]]))
    weather = tensor(np.stack([norm.normalize(k,a[k][times]) for k in WEATHER_NAMES],axis=-1))
    depth = tensor(norm.normalize_depth(a['depth']))
    reference = a['temperature'][times[:,1:]]
    history = json.loads((run/'history.json').read_text())
    best = min(history,key=lambda r:r['val_rollout_global_rmse_k'])
    result = {}
    for name in ('parent','best','last'):
        if name!='parent':
            saved = torch.load(run/(name+'.pt'),map_location='cpu',weights_only=True)
            row = best if name=='best' else history[-1]
            if saved['signature']!=signature or saved['epoch']!=row['epoch']:
                raise ValueError('模型选择或checkpoint不符')
            model.load_state_dict(saved['model'],strict=True)
        pred = rollout_normalized(model.to(cfg.device),initial,weather,depth,warmup_steps=1)
        if pred.failure:
            raise ValueError(pred.failure)
        error = norm.inverse('temperature',pred.temperature_normalized[:,1:].astype(float))-reference
        metrics = {}
        for region,values in [('global',error),('asphalt',error[:,:,a['asphalt_mask']])]:
            metrics[f'val_rollout_{region}_rmse_k'] = float(np.sqrt(np.mean(values**2)))
            for j,v in enumerate(np.sqrt(np.mean(values**2,axis=(0,2))),1):
                metrics[f'val_step_{j:02d}_{region}_rmse_k'] = float(v)
        if name!='parent':
            # 生产日志使用float32标准化目标，独立参考为原物理温度。
            # RMSE差由目标往返量化的最大绝对误差上界控制（三角不等式）。
            bound = np.max(np.abs(norm.inverse('temperature',norm.normalize('temperature',reference)
                               .astype(np.float32).astype(float))-reference))+1e-12
            delta = max(abs(v-row[k]) for k,v in metrics.items())
            if delta > bound:
                raise ValueError((name,delta,bound))
            metrics.update(max_difference_k=float(delta),roundtrip_bound_k=float(bound))
        result[name] = metrics
    result['script_sha256'] = file_sha256(__file__)
    result['rollout_sha256'] = file_sha256('src/rollout.py')
    with (run/'independent_validation.json').open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print({k:(v['val_rollout_global_rmse_k'],v.get('max_difference_k')) for k,v in result.items() if isinstance(v,dict)})


if __name__=='__main__':
    main()
