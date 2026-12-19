"""合成窗口微调的验证选择、独立推理、保存与恢复检查。"""
import json

import torch
from torch.utils.data import DataLoader

from src.rollout import rollout_normalized
from src.train import TrainConfig, configure_randomness, fit
from src.pde_loss import PINOTemperatureLoss
import numpy as np


def test_window_selection_and_resume(tmp_path):
    configure_randomness(42)
    cfg = TrainConfig.load('experiments/pino_absolute_rollout_loss.yaml')
    cfg.device = 'cpu'
    cfg.epochs = 1
    model = torch.nn.Conv1d(8,1,1)
    z = np.linspace(0,3.74,9)
    loss = PINOTemperatureLoss(torch.tensor(z<=.18),1.,z,13.,2.,1.)
    loss.lambda_rollout = .2
    sample = {'input':torch.ones(1,9),'weather':torch.zeros(25,3),
              'depth':torch.linspace(0,1,9),'target':torch.zeros(24,9)}
    loader = DataLoader([sample]*3,batch_size=2)
    one = tmp_path/'one'
    one.mkdir()
    result = fit(model,loader,loader,loss,2.,0,8,cfg,one,{'synthetic':True})
    saved = torch.load(one/'best.pt',weights_only=True)
    independent = torch.nn.Conv1d(8,1,1)
    independent.load_state_dict(saved['model'],strict=True)
    pred = rollout_normalized(independent,sample['input'][None],sample['weather'][None],sample['depth'],warmup_steps=1)
    error = pred.temperature_normalized[0,1:].astype(float)*2
    # CPU卷积批量大小不同引入float32舍入误差。
    np.testing.assert_allclose(np.mean(error**2)**.5,result['best_validation_loss'],atol=1e-6,rtol=0)
    assert saved['history'][0]['val_loss_total'] != result['best_validation_loss']
    cfg.epochs = 2
    two = tmp_path/'two'
    two.mkdir()
    resumed = fit(independent,loader,loader,loss,2.,0,8,cfg,two,{'synthetic':True},one/'last.pt')
    rows = json.loads((two/'history.json').read_text())
    assert resumed['completed_epochs']==2 and rows[0]==saved['history'][0]
    assert resumed['best_validation_loss']==min(r['val_rollout_global_rmse_k'] for r in rows)
    assert all(np.isfinite(list(r.values())).all() for r in rows)
