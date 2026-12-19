"""第八阶段固定来源、模型初始化及连续窗口加载。"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.dataset import CHANNELS, DataBundle, file_sha256
from src.fno_official import OfficialFNO1d
from src.rollout_loss import WindowDataset

BEST_SHA256 = 'aa74e25d7003c458f2e15ef4751a9e3e501008f68c72317b5634c89d4c7795bf'


def initialize_weights(path: Path, model: OfficialFNO1d, bundle: DataBundle, normalization_path: str) -> None:
    """核对第七阶段签名、来源和结构，仅加载已审核Epoch94模型张量。"""
    if file_sha256(path) != BEST_SHA256:
        raise ValueError('初始化权重SHA-256不符')
    saved = torch.load(path,map_location='cpu',weights_only=True)
    signature = saved['signature']
    actual = json.loads(json.dumps(model.configuration()))
    splits = {k:[int(d.target_indices[0]),int(d.target_indices[-1]),len(d)] for k,d in bundle.datasets.items()}
    if (saved['epoch'] != 94 or signature['mode'] != 'train' or signature['model'] != actual
            or actual['residual'] or signature['training']['residual_prediction']
            or signature['dataset_sha256'] != bundle.data.sha256 or signature['splits'] != splits
            or signature['normalization'] != bundle.normalizer.to_dict()
            or signature['normalization_file_sha256'] != file_sha256(normalization_path)
            or signature['channel_order'] != list(CHANNELS)):
        raise ValueError('初始化模型、划分、数据或归一化不兼容')
    for name,digest in signature['code_sha256'].items():
        # 训练/评价入口已扩展，核对其历史快照。网络和原损失等须仍与第七阶段逐字节一致。
        source = Path(name)
        if source.name in ('train.py','evaluate.py'):
            source = path.parent/'source_snapshot'/source
        if file_sha256(source) != digest:
            raise ValueError(f'第七阶段源文件哈希不符 {source}')
    model.load_state_dict(saved['model'],strict=True)


def prepare_windows(config, bundle: DataBundle, model: OfficialFNO1d, mode: str) -> tuple:
    """生成训练和验证窗口加载器及起点记录。正式训练打乱窗口，验证保持时序。"""
    if mode not in ('smoke','train'):
        raise ValueError('多步训练只支持smoke和train')
    initialize_weights(Path(config.initial_checkpoint),model,bundle,config.normalization_path)
    loaders = []
    ranges = {}
    for split in ('train','val'):
        windows = WindowDataset(bundle.datasets[split],config.rollout_steps)
        count = len(windows) if mode=='train' else (32 if split=='train' else 16)
        ranges[split] = {'start_h':[int(windows.starts[0]),int(windows.starts[count-1])],
                         'windows':count,'steps':config.rollout_steps}
        dataset = windows if mode=='train' else Subset(windows,range(count))
        loaders.append(DataLoader(dataset,batch_size=config.batch_size,shuffle=split=='train',
                                  generator=torch.Generator().manual_seed(config.seed) if split=='train' else None))
    return loaders[0],loaders[1],ranges if mode=='smoke' else None
