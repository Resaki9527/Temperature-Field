"""正式微调完成后显式运行。冻结单步、同起点raw递推及第七阶段对比。"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.dataset import file_sha256
from src.evaluate import evaluate
from src.rollout import RolloutConfig, execute, analyze
from src.train import write_json

ROOT = Path('results/experiments/pino_rollout_loss')
BASE = Path('results/experiments/pino_absolute/rollout/rollout_20261217_191557_53be5ec7')


def read(path: Path) -> dict:
    """读取既有JSON记录。"""
    return json.loads(path.read_text(encoding='utf8'))


def compare(old: Path, new: Path) -> dict:
    """对相同raw窗口比较全场与沥青时空误差、深层偏差及年度早期误差，单位K。"""
    result = {}
    plans = []
    for label,run in [('stage7',old),('stage8',new)]:
        cfg = yaml.safe_load((run/'rollout_config.yaml').read_text(encoding='utf8'))
        report = read(run/'rollout_evaluation.json')
        raw = [r for r in report['trajectories'] if r['method']=='raw']
        plans.append((cfg['preflight']['dataset_sha256'],cfg['normalization'],
                      [(r['case_id'],r['start_h'],r['requested_steps']) for r in raw]))
        if len(raw)!=22 or not report['protected_files_unchanged']:
            raise ValueError('轨迹数量或来源核查失败')
        trained = Path(cfg['settings']['trained_run'])
        single = read(Path(cfg['settings']['single_step_evaluation'])/'evaluation.json')
        training = read(trained/'summary.json')
        data = {'single':{k:single['fno'][k] for k in ('global','asphalt')},
                'mean_epoch_seconds':training['mean_epoch_seconds'],'epochs':training['completed_epochs'],
                'peak_allocated_bytes':training['gpu_peak_allocated_bytes'],'horizons':{},
                'failures':[r['failure'] for r in raw if r['failure']]}
        for h in (24,72,168,720,1315,8761):
            group = [r['metrics'] for r in raw if r['requested_steps']==h]
            full = [m for m in group if m['completed_steps']==h]
            item = {'requested':len(group),'complete':len(full)}
            if len(full)==len(group) and group:
                for region in ('global','asphalt','soil','bottom'):
                    for key in ('rmse_k','mae_k','bias_k'):
                        item[region+'_'+key] = float(np.mean([m['regions'][region]['whole_trajectory'][key] for m in full]))
            data['horizons'][h] = item
        # 固定取年度前2000 h作为描述性诊断，沿用第七阶段报告所述前期高估区间。
        with np.load(run/'rollout_predictions.npz',allow_pickle=False) as f:
            pred = f['E6_6_s0_raw_prediction_deg_c'][1:2001]
            ref = f['E6_6_s0_reference_deg_c'][1:2001]
            if len(pred)==2000:
                error = (pred-ref)[:,f['layer_id']==4]
                data['early_soil_1_2000h'] = {'bias_k':float(error.mean()),'rmse_k':float(np.mean(error**2)**.5),
                                             'max_overprediction_k':float(error.max())}
        result[label] = data
    if plans[0]!=plans[1]:
        raise ValueError('窗口、数据集或归一化不一致')
    return result


def main() -> None:
    """只接收已完成的第八阶段正式目录，自动绑定新评价和新递推目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    run = parser.parse_args().run
    if not run.resolve().is_relative_to((ROOT/'formal').resolve()) or not read(run/'run_config.json')['config'].get('initial_checkpoint'):
        raise ValueError('需要第八阶段正式训练目录')
    policy = 'experiments/migration_20261217.json'
    single = evaluate(run,migration_config=policy)
    print('SINGLE_STEP',single,flush=True)
    config = RolloutConfig(trained_run=str(run),single_step_evaluation=str(single),
                           output_root=str(ROOT/'rollout'),migration_config=policy)
    directory = execute(config,'all','raw')
    print('ROLLOUT',directory,flush=True)
    analyze(directory)
    write_json(directory/'stage7_comparison.json',{'results':compare(BASE,directory),
               'script_sha256':file_sha256(__file__),'annual_includes_training':True,
               'manual_acceptance':'pending'})


if __name__=='__main__':
    main()
