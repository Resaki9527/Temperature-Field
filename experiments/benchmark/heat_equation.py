"""全无量纲解析热传导基准；生成、独立验证、官方FNO训练和冻结测试评价。

u_t=alpha*u_zz，u(0,t)=u(1,t)=0；标签由5阶正弦解析公式直接生成。
训练映射[当前u_hat,alpha_hat,z]→下一时刻u_hat，残差在复用FNO内部完成。
70/15/15整轨迹划分；递推仅首时刻读真值，之后使用模型预测，不裁剪边界。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import yaml

from src.dataset import file_sha256
from src.fno_official import FNOConfig, OfficialFNO1d
from src.losses import GlobalMSELoss, DimensionlessMetrics
from src.train import (TrainConfig, canonical, configure_randomness, create_run_directory,
                       fit, run_epoch, write_json)


@dataclass
class HeatConfig:
    """解析数据/网络/优化配置，全部物理量单位为1。"""

    grid_size: int = 512
    trajectories: int = 100
    modes: int = 5
    time_end: float = 1.
    time_step: float = .01
    coefficient_range: tuple[float,float] = (-1.,1.)
    alpha_range: tuple[float,float] = (.01,.1)
    split_counts: tuple[int,int,int] = (70,15,15)
    n_modes: tuple[int,...] = (32,)
    hidden_channels: int = 64
    n_layers: int = 4
    batch_size: int = 16
    epochs: int = 100
    optimizer: str = 'AdamW'
    learning_rate: float = .001
    weight_decay: float = .0001
    scheduler_factor: float = .5
    scheduler_patience: int = 5
    min_learning_rate: float = .000001
    early_stopping_patience: int = 20
    gradient_clip_norm: float = 1.
    seed: int = 42
    dtype: str = 'float32'
    device: str = 'cuda'

    @classmethod
    def load(cls, path: Path) -> HeatConfig:
        """safe_load且拒绝未知键；数据完整轨迹划分不得有遗漏或交叉。"""
        values = yaml.safe_load(path.read_text(encoding='utf-8'))
        for name in ('coefficient_range','alpha_range','split_counts','n_modes'):
            if name in values:
                values[name] = tuple(values[name])
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        """检查可复现配置，不自动改变数学模型或单位。"""
        if (self.grid_size < 12 or self.modes != 5 or len(self.split_counts) != 3
            or min(self.split_counts) < 1 or sum(self.split_counts) != self.trajectories):
            raise ValueError('需要5模态、足够空间点及覆盖全部轨迹的三个正整数划分')
        if not (0 < self.time_step <= self.time_end and np.isfinite(self.time_end)):
            raise ValueError('时间参数非法')
        if not math.isclose(self.time_end/self.time_step,round(self.time_end/self.time_step),abs_tol=1e-12):
            raise ValueError('时间范围必须为步长的整数倍')
        if not (self.coefficient_range[0] < self.coefficient_range[1]
                and 0 < self.alpha_range[0] < self.alpha_range[1]):
            raise ValueError('采样区间非法')
        if self.dtype != 'float32' or self.device not in ('cpu','cuda') or self.optimizer != 'AdamW':
            raise ValueError('本阶段使用float32、AdamW及显式cpu/cuda设备')
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError('Epoch及Batch必须为正整数')


def analytic_temperature(coefficients: np.ndarray, alpha: np.ndarray,
                         time: np.ndarray, z: np.ndarray) -> np.ndarray:
    """解析标签u[r,t,z]=ΣA[r,n]sin(nπz)exp(-alpha[r](nπ)²t)，所有量无量纲。

    输入系数(R,5)、alpha(R,)、time(T,)、z(N,)，输出float64(R,T,N)。
    不通过离散PDE求解器生成标签，不强制置零端点掩盖浮点舍入。
    """
    coefficients,alpha,time,z = [np.asarray(v,dtype=np.float64) for v in (coefficients,alpha,time,z)]
    if (coefficients.ndim != 2 or coefficients.shape[1] != 5 or alpha.shape != (len(coefficients),)
        or time.ndim != 1 or z.ndim != 1 or np.any(alpha <= 0)
        or any(not np.isfinite(v).all() for v in (coefficients,alpha,time,z))):
        raise ValueError('解析输入维度、有限性或alpha不合法')
    wave = np.arange(1,6,dtype=np.float64)*np.pi
    amplitudes = coefficients[:,None,:]*np.exp(-alpha[:,None,None]*time[None,:,None]*wave[None,None,:]**2)
    return amplitudes @ np.sin(wave[:,None]*z[None,:])


def generate_data(config: HeatConfig) -> dict[str,np.ndarray]:
    """独立均匀采样模态/alpha并随机整轨迹划分；输出含完整生成参数。"""
    config.validate()
    rng = np.random.default_rng(config.seed)
    a = rng.uniform(*config.coefficient_range,size=(config.trajectories,5))
    alpha = rng.uniform(*config.alpha_range,size=config.trajectories)
    z = np.linspace(0,1,config.grid_size)
    time = np.linspace(0,config.time_end,round(config.time_end/config.time_step)+1)
    ids = rng.permutation(config.trajectories)
    n_train,n_val,_ = config.split_counts
    return {'coefficients':a,'alpha':alpha,'time':time,'z':z,
        'temperature':analytic_temperature(a,alpha,time,z),
        'train_ids':ids[:n_train],'val_ids':ids[n_train:n_train+n_val],'test_ids':ids[n_train+n_val:],
        'units':np.array('1'),'array_axes':np.array(['trajectory','time','space']),
        'generation_metadata_json':np.array(json.dumps(canonical(asdict(config)),ensure_ascii=False))}


def verify_analytic(data: dict[str,np.ndarray]) -> dict:
    """独立初值标量求和、Torch自动微分PDE、模态和能量解析参考检查。

    容差针对float64舍入：初值/能量1e-12、边界1e-13、PDE绝对1e-10。
    """
    u,z,t,a,alpha = (data[k] for k in ('temperature','z','time','coefficients','alpha'))
    n = len(a)
    if (u.shape != (n,len(t),len(z)) or not np.isfinite(u).all()
        or data['units'].item() != '1' or t[0] != 0 or z[0] != 0 or z[-1] != 1):
        raise ValueError('解析数据形状、单位或坐标不符')
    ids = np.concatenate([data[k] for k in ('train_ids','val_ids','test_ids')])
    if not np.array_equal(np.sort(ids),np.arange(n)):
        raise ValueError('轨迹划分交叉、遗漏或越界')
    reference = np.array([[math.fsum(float(row[k-1])*math.sin(k*math.pi*float(x)) for k in range(1,6))
                           for x in z] for row in a])
    initial_error = float(np.max(np.abs(u[:,0]-reference)))
    boundary_error = float(np.max(np.abs(u[:,:,[0,-1]])))
    # 独立导数路径：直接标量Torch表达式，autograd求t一阶、z二阶，不复用NumPy标签导数。
    derivative_error = 0.
    for i in range(min(n,12)):
        x = torch.tensor(.17+.05*(i%10),dtype=torch.float64,requires_grad=True)
        tau = torch.tensor(.031*(i+1),dtype=torch.float64,requires_grad=True)
        value = sum(float(a[i,k-1])*torch.sin(k*math.pi*x)*torch.exp(-float(alpha[i])*(k*math.pi)**2*tau)
                    for k in range(1,6))
        dt = torch.autograd.grad(value,tau,create_graph=True)[0]
        dz = torch.autograd.grad(value,x,create_graph=True)[0]
        dzz = torch.autograd.grad(dz,x)[0]
        derivative_error = max(derivative_error,abs(float((dt-float(alpha[i])*dzz).detach())))
    # 正交性：积分sin(nπz)sin(mπz)=delta_nm/2，E=1/4 ΣA_n²exp(-2α(nπ)²t)。
    wave = np.arange(1,6)*np.pi
    energy_reference = .25*np.sum(a[:,None,:]**2*np.exp(-2*alpha[:,None,None]*t[None,:,None]*wave[None,None,:]**2),axis=-1)
    energy_numerical = .5*np.trapezoid(u**2,z,axis=-1)
    energy_error = float(np.max(np.abs(energy_reference-energy_numerical)))
    projected = 2*np.trapezoid(u[:,:,:,None]*np.sin(z[:,None]*wave)[None,None,:,:],z,axis=2)
    mode_reference = a[:,None,:]*np.exp(-alpha[:,None,None]*t[None,:,None]*wave[None,None,:]**2)
    modal_error = float(np.max(np.abs(projected-mode_reference)))
    if (initial_error > 1e-12 or boundary_error > 1e-13 or derivative_error > 1e-10
        or energy_error > 1e-12 or modal_error > 1e-12
        or np.max(np.diff(energy_reference,axis=1)) > 1e-12):
        raise ValueError('解析/PDE/边界/模态/能量独立验证未通过，禁止训练')
    return {'passed':True,'initial_max_absolute_error':initial_error,'boundary_max_absolute_error':boundary_error,
        'pde_autograd_max_absolute_residual':derivative_error,'energy_integral_max_absolute_error':energy_error,
        'modal_projection_max_absolute_error':modal_error,'trajectory_splits_disjoint':True,
        'tolerances':{'initial':1e-12,'boundary':1e-13,'pde':1e-10,'energy':1e-12,'modes':1e-12},
        'units':'1','label_source':'closed_form_five_sine_modes','manual_scientific_acceptance':'pending'}


@dataclass(frozen=True)
class HeatNormalizer:
    """仅训练轨迹的温度/alpha总体Z-score；z保持0～1，不复用路面参数。"""

    mean: float
    std: float
    alpha_mean: float
    alpha_std: float
    train_ids: tuple[int,...]

    @classmethod
    def fit(cls, data: dict[str,np.ndarray]) -> HeatNormalizer:
        """u取训练轨迹全部时间/空间点各一次；alpha每条训练轨迹一次，ddof=0。"""
        ids = data['train_ids']
        temperature = data['temperature'][ids]
        alpha = data['alpha'][ids]
        values = (float(temperature.mean()),float(temperature.std()),float(alpha.mean()),float(alpha.std()))
        if not all(math.isfinite(v) for v in values) or values[1] <= 0 or values[3] <= 0:
            raise ValueError('训练归一化参数无效或标准差为0')
        return cls(*values,tuple(int(i) for i in ids))

    def normalize(self, u: np.ndarray) -> np.ndarray:
        """无量纲原尺度u→无量纲标准化u_hat。"""
        return (u-self.mean)/self.std

    def inverse(self, u_hat: np.ndarray) -> np.ndarray:
        """还原无量纲原尺度，不标记为℃。"""
        return u_hat*self.std+self.mean

    def metadata(self) -> dict:
        """记录拟合轨迹和单位，不包含验证/测试统计。"""
        return {**asdict(self),'ddof':0,'units':'1','depth_scaling':'z unchanged in [0,1]',
            'temperature_fit_axes':['training_trajectory','all_time_nodes','all_space_nodes'],
            'alpha_fit':'one alpha per training trajectory'}


class HeatDataset(Dataset):
    """动态相邻样本：(3,N)→(1,N)，float32；不跨轨迹、不在Dataset中加残差。"""

    def __init__(self, data: dict[str,np.ndarray], norm: HeatNormalizer, split: str) -> None:
        self.data,self.norm = data,norm
        self.ids = data[f'{split}_ids']
        self.steps = len(data['time'])-1
        self.z = data['z'].astype(np.float32)

    def __len__(self) -> int:
        return len(self.ids)*self.steps

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self):
            raise IndexError(index)
        trajectory = int(self.ids[index//self.steps])
        current = index%self.steps
        x = np.empty((3,len(self.z)),dtype=np.float32)
        x[0] = self.norm.normalize(self.data['temperature'][trajectory,current])
        x[1].fill((self.data['alpha'][trajectory]-self.norm.alpha_mean)/self.norm.alpha_std)
        x[2] = self.z
        y = self.norm.normalize(self.data['temperature'][trajectory,current+1]).astype(np.float32)[None,:]
        return {'input':torch.from_numpy(x),'target':torch.from_numpy(y),
            'trajectory_id':trajectory,'current_index':current,'target_index':current+1}


def load_data(path: Path) -> dict[str,np.ndarray]:
    """只读加载解析NPZ，不接受pickle对象；正式训练前重新验收。"""
    with np.load(path,allow_pickle=False) as source:
        data = {k:source[k] for k in source.files}
    for array in data.values():
        array.setflags(write=False)
    return data


def protected_hashes() -> dict[str,str]:
    """保护原路面data全部文件及已有威海JSON报告，基准输出独立存放。"""
    paths = [p for p in Path('data').rglob('*') if p.is_file() and (p.name != '.gitkeep' or p.stat().st_size != 0)]
    paths += list(Path('results/metrics').glob('weihai*.json'))
    return {str(p):file_sha256(p) for p in sorted(paths)}


def check_protected(expected: dict[str,str]) -> None:
    """科研数据/报告始终严格校验；历史空Git占位文件单独记录，不影响科研验收。"""
    report = audit_protected(expected)
    if report['scientific_mismatches']:
        raise ValueError('路面数据/既有报告哈希变化，停止并报告')
    if report['placeholder_differences']:
        print(json.dumps({'git_placeholder_notice':report['placeholder_differences']},ensure_ascii=True),flush=True)


def audit_protected(expected: dict[str,str]) -> dict:
    """区分科研输入和原哈希为空的.gitkeep；不更改历史清单、数据或阈值。"""
    empty_hash = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
    scientific, placeholders = {}, {}
    for path, digest in expected.items():
        actual = file_sha256(path) if Path(path).is_file() else None
        if actual != digest:
            category = placeholders if Path(path).name == '.gitkeep' and digest == empty_hash else scientific
            category[path] = {'expected':digest,'actual':actual}
    return {'scientific_mismatches':scientific,'placeholder_differences':placeholders}


def prepare(config: HeatConfig) -> Path:
    """独立目录保存完整解析数据、参数、归一化及独立数值验收。"""
    directory = create_run_directory(Path('results/benchmark'),'data')
    before = protected_hashes()
    data = generate_data(config)
    audit = verify_analytic(data)
    norm = HeatNormalizer.fit(data)
    np.savez_compressed(directory/'heat_data.npz',**data)
    write_json(directory/'generation.json',{'config':asdict(config),'data_sha256':file_sha256(directory/'heat_data.npz'),
        'shape':list(data['temperature'].shape),'units':'1','protected_weihai_hashes':before})
    write_json(directory/'analytic_checks.json',audit)
    write_json(directory/'normalization.json',norm.metadata())
    check_protected(before)
    return directory/'heat_data.npz'


def training_signature(config: HeatConfig, data_path: Path, norm: HeatNormalizer,
                       model: OfficialFNO1d, stage: str, fixed_count: int) -> dict:
    """严格记录基准模型、数据、统计、单位及代码版本；Epoch上限允许恢复时改变。"""
    return canonical({'benchmark':'dimensionless_heat_equation','model':model.configuration(),
        'config':{k:v for k,v in asdict(config).items() if k != 'epochs'},'normalization':norm.metadata(),
        'data_sha256':file_sha256(data_path),'stage':stage,'overfit_sample_count':fixed_count if stage=='overfit' else None,
        'metric_unit':'1','loss':'global_mse_only','code_sha256':{p:file_sha256(p) for p in (
            'src/train.py','src/losses.py','src/fno_official.py','experiments/benchmark/heat_equation.py')},
        'versions':{p:importlib.metadata.version(p) for p in ('torch','neuraloperator','numpy','pyyaml','tensorboard')}})


def train_benchmark(config: HeatConfig, data_path: Path, stage: str, epochs: int,
                    samples: int = 8, gates: list[Path] | None = None, resume: Path | None = None) -> Path:
    """复用src.train.fit；完整训练前要求同数据/配置的过拟合和smoke验收通过。"""
    config.validate()
    if config.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA不可用，请显式选CPU')
    data = load_data(data_path)
    verify_analytic(data)
    norm = HeatNormalizer.fit(data)
    if stage == 'smoke' and not 1 <= epochs <= 2:
        raise ValueError('smoke仅1～2 Epoch')
    if stage == 'overfit' and not 4 <= samples <= 16:
        raise ValueError('过拟合仅固定4～16组样本')
    model = OfficialFNO1d(FNOConfig(in_channels=3,n_modes=config.n_modes,
        hidden_channels=config.hidden_channels,n_layers=config.n_layers))
    signature = training_signature(config,data_path,norm,model,stage,samples)
    if stage == 'train':
        if not gates or len(gates) != 2:
            raise ValueError('完整训练需提供overfit和smoke两个通过的目录')
        approved_stages = set()
        for gate in gates:
            result = json.loads((gate/'benchmark_result.json').read_text(encoding='utf-8'))
            prior = json.loads((gate/'run_config.json').read_text(encoding='utf-8'))['signature']
            if not result['passed'] or any(prior[k] != signature[k] for k in (
                'model','config','normalization','data_sha256','metric_unit','loss','code_sha256','versions')):
                raise ValueError('前置检查未通过或数据/配置/代码不匹配')
            approved_stages.add(prior['stage'])
        if approved_stages != {'smoke','overfit'}:
            raise ValueError('必须同时通过两类前置检查')
    configure_randomness(config.seed)
    # 模型必须在设置种子后初始化（前一个对象只用于签名，不参与训练）。
    model = OfficialFNO1d(FNOConfig(in_channels=3,n_modes=config.n_modes,
        hidden_channels=config.hidden_channels,n_layers=config.n_layers))
    train_set,val_set = HeatDataset(data,norm,'train'),HeatDataset(data,norm,'val')
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_set,batch_size=config.batch_size,shuffle=True,generator=generator)
    val_loader = DataLoader(val_set,batch_size=config.batch_size,shuffle=False)
    if stage == 'overfit':
        subset = Subset(train_set,range(samples))
        train_loader = DataLoader(subset,batch_size=samples,shuffle=False)
        val_loader = DataLoader(subset,batch_size=samples,shuffle=False)
    directory = create_run_directory(Path('results/benchmark'),stage)
    commit = subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
    write_json(directory/'run_config.json',{'config':asdict(config),'actual_epochs':epochs,'signature':signature,
        'data_path':str(data_path.resolve()),'git_commit':commit.stdout.strip(),
        'actual_batch_size':samples if stage=='overfit' else config.batch_size,
        'selection_split':'fixed_training_subset_probe' if stage=='overfit' else 'validation_trajectories',
        'gates':[str(p) for p in gates] if gates else [],'manual_scientific_acceptance':'pending'})
    write_json(directory/'normalization.json',norm.metadata())
    device = torch.device(config.device)
    factory = lambda: DimensionlessMetrics(norm.std,device)
    criterion = GlobalMSELoss()
    if stage == 'overfit' and resume is None:
        initial = run_epoch(model.to(device),val_loader,criterion,norm.std,0,len(data['z'])-1,
                            device,metrics_factory=factory)
        write_json(directory/'initial_metrics.json',initial)
    engine = TrainConfig(in_channels=3,epochs=epochs,device=config.device,batch_size=config.batch_size,
        learning_rate=config.learning_rate,weight_decay=config.weight_decay,
        scheduler_factor=config.scheduler_factor,scheduler_patience=config.scheduler_patience,
        min_learning_rate=config.min_learning_rate,early_stopping_patience=config.early_stopping_patience,
        gradient_clip_norm=config.gradient_clip_norm,seed=config.seed)
    print(f'BENCHMARK_RUN={directory}',flush=True)
    summary = fit(model,train_loader,val_loader,criterion,norm.std,0,len(data['z'])-1,
        engine,directory,signature,resume,metrics_factory=factory,metric_unit='1')
    passed = summary['completed_epochs'] > 0 and not summary['interrupted']
    if stage == 'overfit':
        initial = json.loads((directory/'initial_metrics.json').read_text()) if resume is None else None
        passed = passed and (initial is None or summary['best_validation_loss'] < initial['loss_total'])
    check_protected(json.loads((data_path.parent/'generation.json').read_text(encoding='utf-8'))['protected_weihai_hashes'])
    write_json(directory/'benchmark_result.json',{'passed':passed,'summary':summary,
        'test_set_evaluated':False,'protected_weihai_files_unchanged':True})
    return directory


def rollout(model: torch.nn.Module, initial: np.ndarray, alpha: np.ndarray, z: np.ndarray,
            norm: HeatNormalizer, steps: int, device: torch.device) -> np.ndarray:
    """仅接受初始真值(R,N)，不接收未来真值；后续完全由预测递推，不修正边界/能量。

    输出无量纲原尺度(R,steps+1,N)，alpha与坐标每步沿空间广播。
    """
    if initial.ndim != 2 or initial.shape != (len(alpha),len(z)):
        raise ValueError('递推初始形状必须为(R,N)，不允许传入完整真值轨迹')
    state = torch.as_tensor(norm.normalize(initial),dtype=torch.float32,device=device)[:,None,:]
    alpha_channel = torch.tensor((alpha-norm.alpha_mean)/norm.alpha_std,dtype=torch.float32,device=device)[:,None,None].expand(-1,1,len(z))
    coordinate = torch.tensor(z.copy(),dtype=torch.float32,device=device)[None,None,:].expand(len(alpha),1,-1)
    result = np.empty((len(alpha),steps+1,len(z)),dtype=np.float64)
    result[:,0] = initial
    model.eval()
    with torch.no_grad():
        for step in range(1,steps+1):
            state = model(torch.cat((state,alpha_channel,coordinate),dim=1))
            if not bool(torch.isfinite(state).all()):
                raise ValueError(f'第{step}步预测非有限，停止并报告，不截断或补值')
            result[:,step] = norm.inverse(state[:,0].cpu().numpy().astype(np.float64))
    return result


def errors(prediction: np.ndarray, truth: np.ndarray) -> dict[str,float]:
    """无量纲原尺度RMSE/MAE/最大误差，元素等权；不平均分组RMSE。"""
    if prediction.shape != truth.shape or not prediction.size:
        raise ValueError('评价形状不一致或空数组')
    e = prediction-truth
    return {'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(np.abs(e))),
            'max_absolute_error':float(np.max(np.abs(e)))}


def plot_evaluation(directory: Path, time: np.ndarray, z: np.ndarray,
                    truth: np.ndarray, prediction: np.ndarray, persistence: np.ndarray,
                    modal_truth: np.ndarray, modal_prediction: np.ndarray) -> None:
    """固定首条测试轨迹作图（不挑选最好样本），全部坐标/误差/能量单位为1。"""
    fig,axes = plt.subplots(1,4,figsize=(14,3.5),sharex=True)
    for ax,step in zip(axes,[0,10,50,100],strict=True):
        ax.plot(z,truth[0,step],label='Analytic')
        ax.plot(z,prediction[0,step],'--',label='FNO rollout')
        ax.plot(z,persistence[0,step],':',label='Persistence')
        ax.set(title=f't={time[step]:.2f}',xlabel='z (dimensionless)',ylabel='u (dimensionless)')
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory/'profiles.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(13,4))
    limit = max(float(np.abs(truth[0]).max()),float(np.abs(prediction[0]).max()))
    for ax,array,title in zip(axes,[truth[0],prediction[0],prediction[0]-truth[0]],
            ['Analytic','FNO autoregressive','Prediction minus analytic'],strict=True):
        scale = limit if title != 'Prediction minus analytic' else float(np.abs(array).max())
        im = ax.imshow(array,aspect='auto',extent=[z[0],z[-1],time[-1],time[0]],
                       cmap='coolwarm',vmin=-max(scale,1e-15),vmax=max(scale,1e-15))
        ax.set(title=title,xlabel='z (dimensionless)',ylabel='t (dimensionless)')
        fig.colorbar(im,ax=ax,label='u / error (dimensionless)')
    fig.tight_layout()
    fig.savefig(directory/'space_time.png',dpi=160)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(7,4))
    for array,name in ((prediction,'FNO rollout'),(persistence,'Persistence rollout')):
        ax.plot(time,np.sqrt(np.mean((array-truth)**2,axis=(0,2))),label=name)
    ax.set(xlabel='t (dimensionless)',ylabel='Test-trajectory RMSE (dimensionless)')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory/'rollout_error.png',dpi=160)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(7,4))
    for n in range(5):
        color = f'C{n}'
        ax.plot(time,modal_truth[0,:,n],color=color,label=f'n={n+1} analytic')
        ax.plot(time,modal_prediction[0,:,n],'--',color=color,label=f'n={n+1} FNO')
    ax.set(xlabel='t (dimensionless)',ylabel='Sine projection coefficient (dimensionless)')
    ax.legend(fontsize=8,ncol=2)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(directory/'modal_decay.png',dpi=160)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(7,4))
    for array,name in ((truth,'Analytic'),(prediction,'FNO rollout'),(persistence,'Persistence')):
        energy = .5*np.trapezoid(array**2,z,axis=-1)
        ax.plot(time,energy.mean(axis=0),label=name)
    ax.set(xlabel='t (dimensionless)',ylabel='Mean E(t)=0.5 integral(u^2 dz) (dimensionless)')
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(directory/'energy.png',dpi=160)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(7,4))
    for array,name in ((prediction,'FNO'),(persistence,'Persistence')):
        ax.plot(time,np.mean(np.abs(array[:,:,0]),axis=0),label=f'{name} left')
        ax.plot(time,np.mean(np.abs(array[:,:,-1]),axis=0),'--',label=f'{name} right')
    ax.set(xlabel='t (dimensionless)',ylabel='Boundary MAE to prescribed zero (dimensionless)')
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(directory/'boundary_error.png',dpi=160)
    plt.close(fig)


def evaluate(run: Path) -> Path:
    """仅完整训练完成且冻结best后评价测试轨迹；测试结果不得反馈到调参。"""
    metadata = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    summary = json.loads((run/'benchmark_result.json').read_text(encoding='utf-8'))
    if metadata['signature']['stage'] != 'train' or not summary['passed']:
        raise ValueError('只能评价已经完成模型选择的完整基准训练')
    config = HeatConfig(**{**metadata['config'],
        **{k:tuple(metadata['config'][k]) for k in ('n_modes','split_counts','coefficient_range','alpha_range')}})
    config.validate()
    data_path = Path(metadata['data_path'])
    if file_sha256(data_path) != metadata['signature']['data_sha256']:
        raise ValueError('基准数据哈希变化')
    data = load_data(data_path)
    norm = HeatNormalizer.fit(data)
    configure_randomness(config.seed)
    model = OfficialFNO1d(FNOConfig(in_channels=3,n_modes=config.n_modes,
        hidden_channels=config.hidden_channels,n_layers=config.n_layers))
    expected = training_signature(config,data_path,norm,model,'train',8)
    if expected != metadata['signature']:
        raise ValueError('评价代码/模型/归一化/数据签名不匹配')
    checkpoint_hash = file_sha256(run/'best.pt')
    checkpoint = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint['signature'] != expected:
        raise ValueError('最佳模型签名不匹配')
    model.load_state_dict(checkpoint['model'],strict=True)
    device = torch.device(config.device)
    model.to(device).eval()
    directory = create_run_directory(run/'evaluation','test')
    ids = data['test_ids']
    truth = data['temperature'][ids]
    alpha = data['alpha'][ids]
    z,time = data['z'],data['time']
    if len(time) != 101:
        raise ValueError('本阶段完整评价要求101个时间节点')
    teacher_forced = np.empty_like(truth[:,1:])
    loader = DataLoader(HeatDataset(data,norm,'test'),batch_size=config.batch_size,shuffle=False)
    offset = 0
    with torch.no_grad():
        for batch in loader:
            values = model(batch['input'].to(device))[:,0].cpu().numpy().astype(np.float64)
            count = len(values)
            teacher_forced.reshape(-1,len(z))[offset:offset+count] = norm.inverse(values)
            offset += count
    prediction = rollout(model,truth[:,0],alpha,z,norm,100,device)
    persistence = np.repeat(truth[:,0:1,:],101,axis=1)
    sine = np.sin(z[:,None]*np.arange(1,6)[None,:]*np.pi)
    modal_prediction = 2*np.trapezoid(prediction[:,:,:,None]*sine[None,None,:,:],z,axis=2)
    modal_truth = data['coefficients'][ids,None,:]*np.exp(-alpha[:,None,None]*time[None,:,None]*(np.arange(1,6)[None,None,:]*np.pi)**2)
    energy_true = .25*np.sum(modal_truth**2,axis=-1)
    energy_prediction = .5*np.trapezoid(prediction**2,z,axis=-1)
    energy_persistence = .5*np.trapezoid(persistence**2,z,axis=-1)
    per_step_rmse = np.sqrt(np.mean((prediction-truth)**2,axis=(0,2)))
    horizons = {str(h):{'terminal':errors(prediction[:,h],truth[:,h]),
        'cumulative_steps_1_to_h':errors(prediction[:,1:h+1],truth[:,1:h+1]),
        'persistence_terminal':errors(persistence[:,h],truth[:,h])} for h in (10,50,100)}
    per_alpha = []
    for low,high in ((.01,.04),(.04,.07),(.07,.100000000001)):
        mask = (alpha >= low)&(alpha < high)
        per_alpha.append({'range':[low,min(high,.1)],'count':int(mask.sum()),
            'rollout':errors(prediction[mask,1:],truth[mask,1:]) if mask.any() else None,
            'terminal_100':errors(prediction[mask,100],truth[mask,100]) if mask.any() else None})
    # 预先声明的单模态诊断：每个n×alpha={.01,.055,.1}，不训练、不选择超参数。
    probe_coefficients = np.repeat(np.eye(5),3,axis=0)
    probe_alpha = np.tile(np.array([.01,.055,.1]),5)
    probe_truth = analytic_temperature(probe_coefficients,probe_alpha,time,z)
    probe_prediction = rollout(model,probe_truth[:,0],probe_alpha,z,norm,100,device)
    probe_metrics = [{'mode':i//3+1,'alpha':float(probe_alpha[i]),
        'terminal_100':errors(probe_prediction[i,100],probe_truth[i,100]),
        'whole_rollout':errors(probe_prediction[i,1:],probe_truth[i,1:])} for i in range(15)]
    result = {'units':'1','selected_checkpoint_sha256':checkpoint_hash,'selected_epoch':checkpoint['epoch'],
        'selection':'validation_global_mse; frozen before test','test_trajectory_ids':ids.tolist(),
        'single_step':errors(teacher_forced,truth[:,1:]),
        'single_step_persistence':errors(truth[:,:-1],truth[:,1:]),'rollout_horizons':horizons,
        'boundaries':{'left_mae':float(np.abs(prediction[:,1:,0]).mean()),
            'right_mae':float(np.abs(prediction[:,1:,-1]).mean()),
            'maximum_absolute':float(np.abs(prediction[:,1:,[0,-1]]).max()),
            'persistence_maximum_absolute':float(np.abs(persistence[:,1:,[0,-1]]).max())},
        'modal_projection':{str(n+1):errors(modal_prediction[:,1:,n],modal_truth[:,1:,n]) for n in range(5)},
        'conditional_alpha':per_alpha,'pure_mode_diagnostic_probes':probe_metrics,
        'energy':{'prediction_vs_analytic':errors(energy_prediction[:,1:],energy_true[:,1:]),
            'persistence_vs_analytic':errors(energy_persistence[:,1:],energy_true[:,1:]),
            'increasing_transition_count':int(np.sum(np.diff(energy_prediction,axis=1)>1e-12)),
            'largest_increase':float(np.diff(energy_prediction,axis=1).max()),
            'analytic_largest_increase':float(np.diff(energy_true,axis=1).max())},
        'autoregressive_truth_usage':'initial state only; no boundary/energy correction',
        'test_results_used_for_tuning':False,'manual_scientific_acceptance':'pending'}
    np.savez_compressed(directory/'test_predictions.npz',test_ids=ids,time=time,z=z,truth=truth,
        prediction=prediction,persistence=persistence,teacher_forced=teacher_forced,
        modal_truth=modal_truth,modal_prediction=modal_prediction,
        energy_truth=energy_true,energy_prediction=energy_prediction,energy_persistence=energy_persistence,
        per_step_rmse=per_step_rmse,units=np.array('1'))
    write_json(directory/'evaluation.json',result)
    import csv
    with (directory/'trajectory_errors.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=['trajectory_id','alpha','rmse_step10','rmse_step50','rmse_step100'])
        writer.writeheader()
        for i,traj in enumerate(ids):
            writer.writerow({'trajectory_id':int(traj),'alpha':float(alpha[i]),
                **{f'rmse_step{h}':errors(prediction[i,h],truth[i,h])['rmse'] for h in (10,50,100)}})
    plot_evaluation(directory,time,z,truth,prediction,persistence,modal_truth,modal_prediction)
    check_protected(json.loads((data_path.parent/'generation.json').read_text(encoding='utf-8'))['protected_weihai_hashes'])
    if file_sha256(run/'best.pt') != checkpoint_hash:
        raise ValueError('评价中最佳模型被改变')
    return directory


def main() -> None:
    """显式阶段运行；完整训练有前置门槛，测试评价只允许冻结的完整训练模型。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('prepare','overfit','smoke','train','evaluate'),required=True)
    parser.add_argument('--config',type=Path,default=Path('experiments/benchmark/heat_benchmark.yaml'))
    parser.add_argument('--data',type=Path)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--gates',nargs=2,type=Path)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--samples',type=int,default=8)
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--resume',type=Path)
    args = parser.parse_args()
    try:
        config = HeatConfig.load(args.config)
        if args.device:
            config.device = args.device
        if args.stage == 'prepare':
            result = prepare(config)
        elif args.stage == 'evaluate':
            if args.run is None:
                raise ValueError('评价需--run完整训练目录')
            result = evaluate(args.run)
        else:
            if args.data is None:
                raise ValueError('训练需--data解析NPZ路径')
            epochs = args.epochs or (200 if args.stage=='overfit' else 2 if args.stage=='smoke' else config.epochs)
            result = train_benchmark(config,args.data,args.stage,epochs,args.samples,args.gates,args.resume)
        print(f'RESULT={result}',flush=True)
    except (OSError,ValueError,TypeError,RuntimeError,KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
