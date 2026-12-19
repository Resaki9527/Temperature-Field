"""只读复核第七阶段训练快照。临时目录隔离签名源码，默认只验签，不评价测试集。"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from src.dataset import file_sha256
from src.fine_tune import BEST_SHA256


def main() -> None:
    """按原模型签名恢复临时源码和相对数据路径，独立核查完整签名及严格加载。"""
    parent = Path('results/experiments/pino_absolute/formal/train_20261217_185453_39ac1b76')
    if file_sha256(parent/'best.pt') != BEST_SHA256:
        raise ValueError('正式权重不匹配')
    signature = torch.load(parent/'best.pt',map_location='cpu',weights_only=True)['signature']
    root = Path('results/experiments/pino_rollout_loss')
    root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        folder = Path(temp)
        for name,digest in signature['code_sha256'].items():
            source = parent/'source_snapshot'/name
            if file_sha256(source)!=digest:
                raise ValueError(f'原签名源码不符 {name}')
            (folder/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,folder/name)
        for name in ('src/__init__.py','src/migration.py',signature['training']['data_path'],
                     signature['training']['normalization_path'],'results/metrics/weihai_fno_data_validation.json'):
            (folder/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(name,folder/name)
        result = subprocess.run([sys.executable,'-c',CHECK,str(parent.resolve()),
                                 str(Path('experiments/migration_20261217.json').resolve())],
                                cwd=folder,check=True,capture_output=True,text=True,encoding='utf8')
        print(json.loads(result.stdout))


CHECK = """
import json,sys,torch
from pathlib import Path
from src.train import TrainConfig, road_signature
from src.fno_official import OfficialFNO1d,FNOConfig
from src.dataset import prepare_data_loaders
from src.normalization import Normalizer
from src.preflight import check_reviewed_data
from src.evaluate import evaluate
run = Path(sys.argv[1])
cfg = json.loads((run/'run_config.json').read_text(encoding='utf8'))['config']
cfg['n_modes'] = tuple(cfg['n_modes'])
cfg = TrainConfig(**cfg)
cfg.validate()
bundle = prepare_data_loaders(cfg.data_path,normalizer=Normalizer.load(run/'normalization.json'),
                              migration_config=sys.argv[2])
check_reviewed_data(bundle,cfg.normalization_path)
model = OfficialFNO1d(FNOConfig(residual=False))
saved = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
if saved['epoch']!=94 or saved['signature']!=road_signature(cfg,bundle,model):
    raise ValueError('original signature mismatch')
model.load_state_dict(saved['model'],strict=True)
print(json.dumps({'epoch':94,'exact_stage7_signature':True,'strict_weight_load':True}))
"""


if __name__=='__main__':
    main()
