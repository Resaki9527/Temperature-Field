"""第七阶段smoke后检查：真实训练参考残差、冻结单步/8步递推及文件完整性。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import WEATHER_NAMES, file_sha256, prepare_data_loaders
from src.fno_official import FNOConfig, OfficialFNO1d
from src.normalization import Normalizer
from src.pde_loss import HeatEquationLoss
from src.preflight import check_reviewed_data
from src.rollout import forecast
from src.rollout_metrics import assess, regions
from src.train import TrainConfig, canonical, configure_randomness, create_run_directory, road_signature, write_json


def main() -> None:
    """输入独立smoke运行目录；输出其新postchecks子目录，拒绝覆盖。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--migration-config',type=Path,required=True)
    args = parser.parse_args()
    run = args.run
    if not run.resolve().is_relative_to(Path('results/experiments/pino_absolute').resolve()):
        raise ValueError('仅允许第七阶段新运行')
    metadata = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    config = TrainConfig(**{**metadata['config'],'n_modes':tuple(metadata['config']['n_modes'])})
    config.validate()
    if metadata['mode']!='smoke' or config.residual_prediction:
        raise ValueError('此脚本仅用于直接绝对温度smoke，不进行正式评价')
    configure_randomness(config.seed)
    norm = Normalizer.load(run/'normalization.json')
    bundle = prepare_data_loaders(config.data_path,normalizer=norm,migration_config=args.migration_config)
    check_reviewed_data(bundle,config.normalization_path)
    model = OfficialFNO1d(FNOConfig(residual=False))
    expected = road_signature(config,bundle,model,'smoke',metadata['signature']['fixed_train_targets'])
    if canonical(expected)!=metadata['signature']:
        raise ValueError('smoke源码、配置、数据或环境签名不符')
    protected = [Path(config.data_path),Path(config.normalization_path),run/'best.pt',run/'last.pt']
    protected += [Path(r['path']) for r in bundle.data.acceptance['source_hashes'].values()]
    protected += [p for p in Path('results').rglob('*.pt') if not p.is_relative_to(Path('results/experiments/pino_absolute'))]
    hashes = {str(p):file_sha256(p) for p in protected}
    checkpoint = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint['signature']!=expected:
        raise ValueError('checkpoint签名不符')
    model.load_state_dict(checkpoint['model'],strict=True)
    model.to(config.device).eval()
    a = bundle.data.arrays
    stats = norm.statistics['temperature']
    pde = HeatEquationLoss(a['depth'],stats.std).to(config.device)
    with torch.inference_mode():
        current = torch.tensor(a['temperature'][:32].copy(),device=config.device)[:,None]
        following = torch.tensor(a['temperature'][1:33].copy(),device=config.device)[:,None]
        truth_residual = pde(current,following)
        # 单步验证子集，不读取测试集，不改变归一化、模型选择或超参数。
        inputs = torch.stack([bundle.datasets['val'][i]['input'] for i in range(16)]).to(config.device)
        pred = model(inputs).cpu().numpy()[:,0].astype(np.float64)
    prediction_deg_c = norm.inverse('temperature',pred)
    reference = a['temperature'][6133:6149]
    difference = prediction_deg_c-reference
    single = {'rmse_k':float(np.sqrt(np.mean(difference**2))),
              'mae_k':float(np.abs(difference).mean()),'samples':16,'target_indices':[6133,6148]}
    predicted = forecast(model,a['temperature'][0].copy(),{k:a[k][:9].copy() for k in WEATHER_NAMES},
                         a['depth'],norm,torch.device(config.device),warmup_steps=1)
    physical = norm.inverse('temperature',predicted.temperature_normalized[0].astype(np.float64))
    n = len(physical)
    metrics,depth_rows,time_rows = assess(physical,a['temperature'][:n],a['time'][:n],a['depth'],
                                         regions(a['asphalt_mask'],a['layer_id']),8)
    destination = create_run_directory(run/'postchecks','check')
    np.savez_compressed(destination/'short_rollout.npz',prediction_deg_c=physical,
                        time_h=a['time'][:n],weather_time_index=a['weather_time_index'][:n],depth_m=a['depth'])
    np.savez_compressed(destination/'validation_single_step.npz',prediction_deg_c=prediction_deg_c,
                        target_time_h=a['time'][6133:6149])
    write_json(destination/'time_metrics.json',time_rows)
    if any(file_sha256(p)!=digest for p,digest in hashes.items()):
        raise ValueError('保护文件发生变化')
    write_json(destination/'verification.json',{
        'scope':'short real-data GPU flow check only; no test-set evaluation or annual rollout',
        'checkpoint_epoch':checkpoint['epoch'],'strict_signature_and_state_load':'passed',
        'gpu':torch.cuda.get_device_name(),'single_step_validation':single,
        'rollout':metrics,'nonfinite_failure':predicted.failure,
        'first_nonfinite_time_h':predicted.failure['step'] if predicted.failure else None,
        'reference_pde_training_targets_1_to_32':{
            'raw_mse_w2_m6':float(truth_residual['raw_mse']),
            'normalized_mse':float(truth_residual['normalized_mse']),
            'maximum_absolute_residual_w_m3':float(truth_residual['residual_w_m3'].abs().max()),
            'interpretation':'hourly exported/interpolated COMSOL data need not satisfy midpoint spatial discrete equation'},
        'protected_hashes':hashes,'protected_files_unchanged':True,
        'script_sha256':file_sha256(__file__),
        'evaluation_code_sha256':{p:file_sha256(p) for p in ('src/rollout.py','src/rollout_metrics.py')},
        'manual_scientific_acceptance':'pending'})
    print(destination)


if __name__=='__main__':
    main()
