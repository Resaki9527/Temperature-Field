"""第二阶段接口验证入口：合成数值检查，可选真实训练Batch前反向，无正式训练。

从项目根目录运行python -m experiments.verify_fno_official --real-batch。
不保存权重；只在一次合成CPU数据检查中执行一次优化器更新。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
from neuralop.layers.channel_mlp import ChannelMLP
from neuralop.layers.fno_block import FNOBlocks
from neuralop.layers.skip_connections import SoftGating
from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F

from src.dataset import file_sha256, prepare_data_loaders
from src.fno_official import OfficialFNO1d
from src.normalization import Normalizer, check_parameter_output


def check(condition: bool, description: str) -> None:
    """独立检查失败立即停止，不保存成功报告或静默放宽阈值。"""
    if not condition:
        raise ValueError(description)


def parameter_counts(model: nn.Module) -> dict[str, int]:
    """同时报告PyTorch元素计数和复数参数对应的实标量自由度。"""
    return {"pytorch_numel": sum(p.numel() for p in model.parameters()),
            "real_scalar_count": sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()),
            "complex_numel": sum(p.numel() for p in model.parameters() if p.is_complex())}


def assert_states_identical(one: nn.Module, two: nn.Module) -> None:
    """精确比较全部参数、buffer和官方非张量配置字典。"""
    left, right = one.state_dict(), two.state_dict()
    check(left.keys() == right.keys(), "初始化状态字段不同")
    for name, value in left.items():
        check(torch.equal(value,right[name]) if isinstance(value,torch.Tensor) else value == right[name],
              f"同种子初始化不一致：{name}")


def backward_probe(model: nn.Module, x: torch.Tensor, target: torch.Tensor) -> dict:
    """只检查一次前反向及有限性，不更新参数；输入(B,8,N)、目标(B,1,N)无量纲。"""
    model.zero_grad(set_to_none=True)
    before = {k:p.detach().clone() for k,p in model.named_parameters()}
    prediction = model(x)
    check(tuple(prediction.shape) == tuple(target.shape), "输出形状不符")
    check(bool(torch.isfinite(prediction).all()), "前向输出非有限")
    objective = F.mse_loss(prediction,target)
    check(bool(torch.isfinite(objective)), "反向检查标量非有限")
    objective.backward()
    gradients = [p.grad for p in model.parameters()]
    check(all(g is not None and bool(torch.isfinite(g).all()) for g in gradients), "梯度缺失或非有限")
    check(all(torch.equal(p,before[k]) for k,p in model.named_parameters()), "仅反向检查不应更新参数")
    return {"input_shape":list(x.shape), "output_shape":list(prediction.shape),
        "input_dtype":str(x.dtype), "output_dtype":str(prediction.dtype),
        "output_finite":True, "all_parameter_gradients_finite":True,
        "parameter_tensor_count":len(gradients), "parameters_unchanged":True,
        "optimizer_step_performed":False}


def inspect_shapes(model: OfficialFNO1d, nodes: int = 512) -> dict:
    """前向hook记录实际阶段形状，不复制官方核心算法。"""
    names = ['lifting.fcs.0','lifting.fcs.1','lifting',
        *[f'fno_blocks.convs.{i}' for i in range(4)],
        'fno_blocks.fno_skips.0','fno_blocks.channel_mlp_skips.0',
        'fno_blocks.channel_mlp.0.fcs.0','fno_blocks.channel_mlp.0.fcs.1',
        'projection.fcs.0','projection.fcs.1','projection']
    result, handles = {}, []
    def hook(name):
        def record(module, inputs, output):
            result[name] = {'input':list(inputs[0].shape),'output':list(output.shape)}
        return record
    try:
        modules = dict(model.fno.named_modules())
        for name in names:
            handles.append(modules[name].register_forward_hook(hook(name)))
        with torch.no_grad():
            model(torch.zeros(2,8,nodes))
    finally:
        for handle in handles:
            handle.remove()
    result['rfft_source_derived'] = {'shape':[2,64,nodes//2+1],
        'retained_shape':[2,64,17], 'note':'FFT为函数调用；维度来自已审查源码，非module hook'}
    return result


def independent_numerical_checks() -> dict:
    """已知残差手算及余弦解析验证，使用独立参考，不实现傅里叶卷积。"""
    class Constant(nn.Module):
        def __init__(self,value):
            super().__init__()
            self.value = value
        def forward(self,x):
            return torch.full_like(x[:,0:1],self.value)
    from src.fno_official import FNOConfig
    x = torch.full((2,8,5),99.)
    x[:,0] = torch.tensor([-2.,-.5,0.,1.,4.])
    residual_checks = {}
    for value in (0.,.25,-.5):
        model = OfficialFNO1d()
        model.fno = Constant(value)
        expected = torch.tensor([-2+value,-.5+value,value,1+value,4+value]).reshape(1,1,5).expand(2,1,5)
        check(torch.equal(model(x),expected), "残差手算不一致")
        residual_checks[str(value)] = {"strict_equal":True,"maximum_absolute_error":0.}
    direct = OfficialFNO1d(FNOConfig(residual=False))
    direct.fno = Constant(.25)
    check(torch.equal(direct(x),torch.full((2,1,5),.25)), "直接预测模式不符")
    conv = SpectralConv(1,1,n_modes=(32,),bias=False)
    with torch.no_grad():
        conv.weight.tensor.fill_(1+0j)
    errors = {}
    for k in (0,5,16,20):
        wave = np.cos(2*math.pi*k*np.arange(256,dtype=np.float64)/256).astype(np.float32)
        wave = torch.from_numpy(wave).reshape(1,1,256)
        expected = wave if k <= 16 else torch.zeros_like(wave)
        with torch.no_grad():
            error = float((conv(wave)-expected).abs().max())
        check(error <= 1e-6, "余弦解析截断验证失败")
        errors[str(k)] = error
    return {"residual_hand_calculation":residual_checks,"direct_prediction_strict_equal":True,
        "spectral_analytic_cosine_max_absolute_error":errors,"spectral_absolute_tolerance":1e-6}


def run_verification(*, real_batch: bool, seed: int) -> dict:
    """执行本阶段明确授权的接口检查；真实数据仅取训练集，不使用验证/测试集选择模型。"""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    model = OfficialFNO1d()
    stages = inspect_shapes(model)
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    synthetic = {}
    for device in devices:
        torch.manual_seed(seed)
        one = OfficialFNO1d().to(device)
        torch.manual_seed(seed)
        two = OfficialFNO1d().to(device)
        assert_states_identical(one,two)
        for nodes in (256,512,1024):
            x = torch.linspace(-1,1,2*8*nodes,device=device).reshape(2,8,nodes)
            with torch.no_grad():
                a,b = one(x),two(x)
                check(torch.equal(a,b) and torch.equal(a,one(x)), "同设备固定种子计算不一致")
            probe = backward_probe(one,x,torch.zeros(2,1,nodes,device=device))
            probe['seeded_initialization_strict_equal'] = True
            probe['forward_repeated_strict_equal'] = True
            synthetic[f'{device}_{nodes}'] = probe
    # 合成CPU单次优化器检查；不保存权重，真实训练Batch永不执行step。
    torch.manual_seed(seed)
    updated = OfficialFNO1d()
    backward_probe(updated,torch.randn(2,8,256),torch.randn(2,1,256))
    before = {k:p.detach().clone() for k,p in updated.named_parameters()}
    torch.optim.SGD(updated.parameters(),lr=1e-3).step()
    changed = [k for k,p in updated.named_parameters() if not torch.equal(p,before[k])]
    check(bool(changed), "优化器未更新任何参数")
    real = {'executed':False}
    if real_batch:
        params_path = Path('results/metrics/weihai_fno_normalization.json')
        params_hash = file_sha256(params_path)
        params = Normalizer.load(params_path)
        bundle = prepare_data_loaders(normalizer=params,batch_size=16,seed=seed)
        # 本入口只使用train；验证/测试DataLoader不迭代，不查看其模型输出。
        batch = next(iter(bundle.loaders['train']))
        real = {'executed':True,'split':'train','target_indices':batch['target_index'].tolist(),
            'dataset_sha256_before':bundle.data.sha256,'normalization_sha256_before':params_hash,
            'probes':{},'source_hashes':bundle.data.acceptance['source_hashes']}
        for device in devices:
            torch.manual_seed(seed)
            real_model = OfficialFNO1d().to(device)
            real['probes'][device] = backward_probe(real_model,batch['input'].to(device),batch['target'].to(device))
        digest_after = file_sha256(bundle.data.source_path)
        check(digest_after == bundle.data.sha256, "输入NPZ发生变化")
        check(file_sha256(params_path) == params_hash, "原归一化参数发生变化")
        for source in real['source_hashes'].values():
            check(file_sha256(source['path']) == source['sha256'], "来源文件哈希变化")
        real.update(dataset_sha256_after=digest_after,normalization_sha256_after=file_sha256(params_path),
                    all_source_hashes_unchanged=True)
    sources = {}
    for cls in (FNO,FNOBlocks,SpectralConv,ChannelMLP,SoftGating):
        path = Path(inspect.getfile(cls))
        sources[cls.__name__] = {'path':str(path),'sha256':file_sha256(path),
                                'class_start_line':inspect.getsourcelines(cls)[1]}
    commit = subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
    status = subprocess.run(['git','status','--porcelain'],capture_output=True,text=True)
    return {'created_utc':datetime.now(timezone.utc).isoformat(),'seed':seed,
        'versions':{'python':platform.python_version(),'neuraloperator':importlib.metadata.version('neuraloperator'),
                    'torch':torch.__version__,'numpy':np.__version__,'cuda_build':torch.version.cuda},
        'cuda':{'available':torch.cuda.is_available(),
                'name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'status':'executed' if torch.cuda.is_available() else 'unavailable_not_executed'},
        'configuration':model.configuration(),'parameter_counts':parameter_counts(model),
        'stages':stages,'official_sources':sources,'synthetic_device_checks':synthetic,
        'independent_numerical_checks':independent_numerical_checks(),
        'synthetic_optimizer_check':{'steps':1,'changed_parameter_names':changed,'weights_saved':False},
        'real_training_batch':real,'formal_training_performed':False,'hyperparameter_search_performed':False,
        'test_set_used_for_model_selection':False,'manual_scientific_acceptance':'pending',
        'determinism':{'algorithms':True,'cudnn_benchmark':False,'cudnn_deterministic':True,
            'tf32':False,'cublas_workspace_config':os.environ['CUBLAS_WORKSPACE_CONFIG'],
            'claim_scope':'same device/software/config; no cross-device bitwise equality claim'},
        'code_version':{'git_commit':commit.stdout.strip(),'working_tree_dirty':bool(status.stdout.strip()),
            'sha256':{name:file_sha256(name) for name in ('src/fno_official.py',
                       'experiments/verify_fno_official.py','tests/test_fno_official.py')}}}


def main() -> None:
    """默认仅合成检查；--real-batch显式启用既有训练Batch，输出默认禁止覆盖。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-batch',action='store_true')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--report-output',type=Path,default=Path('results/metrics/weihai_fno_model_validation.json'))
    parser.add_argument('--overwrite',action='store_true')
    args = parser.parse_args()
    try:
        check_parameter_output(args.report_output,overwrite=args.overwrite)
        report = run_verification(real_batch=args.real_batch,seed=args.seed)
        args.report_output.parent.mkdir(parents=True,exist_ok=True)
        with args.report_output.open('w' if args.overwrite else 'x',encoding='utf-8') as stream:
            json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    except (OSError,ValueError,TypeError,RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps({'report':str(args.report_output),'parameter_counts':report['parameter_counts'],
        'cuda':report['cuda'],'synthetic_checks':len(report['synthetic_device_checks']),
        'real_training_batch_executed':report['real_training_batch']['executed'],
        'manual_scientific_acceptance':'pending'},ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()
