"""自主递推事后图表和审核报告；不平滑、不修正预测，不参与模型选择。"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.rollout_metrics import representative_nodes

LABELS = {'raw':'FNO Autoregressive','bottom_bc':'FNO Autoregressive + Bottom BC',
    'teacher_forcing':'FNO Teacher Forcing','persistence':'Persistence'}
COLORS = {'raw':'C1','bottom_bc':'C2','teacher_forcing':'C3','persistence':'C4'}


def save(fig: plt.Figure,path: Path) -> None:
    """保存新图并关闭，禁止覆盖或用平滑处理掩盖误差。"""
    if path.exists():
        raise FileExistsError(path)
    fig.tight_layout()
    fig.savefig(path,dpi=140)
    plt.close(fig)


def plot_case(root: Path,case: dict,time_h: np.ndarray,depth: np.ndarray,reference: np.ndarray,
              predictions: dict[str,np.ndarray],tf_time: np.ndarray,tf_pred: np.ndarray,
              weather: dict[str,np.ndarray],bottom_traces: dict | None = None,soil_mask: np.ndarray | None = None,
              asphalt_mask: np.ndarray | None = None) -> None:
    """每个H最早起点作图；完整/沥青域并列，时序只显示实际完成的有限前缀。"""
    directory = root/case['case_id']
    directory.mkdir(exist_ok=False)
    if asphalt_mask is None:
        raise ValueError('图表必须使用源沥青掩码选择层内底部代表节点')
    nodes = representative_nodes(depth,asphalt_mask)
    def lines(ax,j: int,lo: float,hi: float) -> None:
        mask = (time_h>=lo)&(time_h<=hi)
        ax.plot(time_h[mask],reference[mask,j],color='black',label='COMSOL Reference',linewidth=1.2)
        for name,values in predictions.items():
            t = time_h[:len(values)]
            selected = (t>=lo)&(t<=hi)
            ax.plot(t[selected],values[selected,j],color=COLORS[name],label=LABELS[name],alpha=.85,
                linestyle='--' if name in ('bottom_bc','persistence') else '-')
        if 'teacher_forcing' not in predictions:
            selected = (tf_time>=lo)&(tf_time<=hi)
            if selected.any():
                ax.plot(tf_time[selected],tf_pred[selected,j],color=COLORS['teacher_forcing'],
                    label='FNO Teacher Forcing (saved test coverage only)',linewidth=.9)
        ax.set(xlabel='Simulation time (h)',ylabel='Temperature (degC)',title=f'Actual depth {depth[j]:.6f} m')
        ax.grid(alpha=.25)
    for length,label in ((case['steps'],'full'),(24,'first24'),(168,'first168')):
        if label!='full' and case['steps']<length:
            continue
        fig,axes = plt.subplots(4,1,figsize=(11,9))
        for ax,(_,node) in zip(axes,nodes,strict=True):
            lines(ax,node,time_h[0],min(time_h[-1],time_h[0]+length))
        axes[0].legend(fontsize=7,ncol=2)
        save(fig,directory/f'temperature_{label}.png')
    for zoom,mask in (('full',np.ones(len(depth),dtype=bool)),('asphalt',depth<=.18+1e-8)):
        steps = list(dict.fromkeys([0,min(24,case['steps']),min(168,case['steps']),case['steps']]))
        fig,axes = plt.subplots(1,len(steps),figsize=(4*len(steps),4),squeeze=False)
        for ax,index in zip(axes[0],steps,strict=True):
            ax.plot(reference[index,mask],depth[mask],color='black',label='COMSOL Reference')
            for name,values in predictions.items():
                if index<len(values):
                    ax.plot(values[index,mask],depth[mask],label=LABELS[name],color=COLORS[name],linestyle='--')
            if 'teacher_forcing' not in predictions:
                tf_index = np.searchsorted(tf_time,time_h[index])
                if tf_index<len(tf_time) and tf_time[tf_index]==time_h[index]:
                    ax.plot(tf_pred[tf_index,mask],depth[mask],label='FNO Teacher Forcing (saved)',color=COLORS['teacher_forcing'],linestyle=':')
            ax.set(title=f't={time_h[index]:g} h',xlabel='Temperature (degC)',ylabel='Depth (m)')
            ax.invert_yaxis()
            ax.legend(fontsize=6)
        save(fig,directory/f'profiles_{zoom}.png')
        for name in ('raw','bottom_bc'):
            if name not in predictions or len(predictions[name])<2:
                continue
            pred = predictions[name]
            ref = reference[:len(pred)]
            low,high = min(float(pred[:,mask].min()),float(ref[:,mask].min())),max(float(pred[:,mask].max()),float(ref[:,mask].max()))
            error = pred-ref
            scale = max(float(np.abs(error[:,mask]).max()),1e-12)
            fig,axes = plt.subplots(1,3,figsize=(14,4))
            for ax,a,title in zip(axes,(ref,pred,error),('COMSOL Reference',LABELS[name],'Prediction - Reference'),strict=True):
                is_error = title=='Prediction - Reference'
                im = ax.imshow(a[:,mask].T,aspect='auto',interpolation='nearest',
                    extent=[time_h[0],time_h[len(pred)-1],depth[mask][-1],depth[mask][0]],
                    cmap='coolwarm',vmin=-scale if is_error else low,vmax=scale if is_error else high)
                ax.set(xlabel='Simulation time (h)',ylabel='Depth (m)',title=title)
                fig.colorbar(im,ax=ax,label='Error (K difference)' if is_error else 'Temperature (degC)')
            save(fig,directory/f'heatmap_{zoom}_{name}.png')
        fig,axes = plt.subplots(1,2,figsize=(10,4))
        for name,values in predictions.items():
            if len(values)<2:
                continue
            err = values[1:]-reference[1:len(values)]
            axes[0].plot(depth[mask],np.sqrt(np.mean(err[:,mask]**2,axis=0)),label=LABELS[name],color=COLORS[name])
            if name in ('raw','bottom_bc'):
                ref = reference[1:len(values),mask].ravel()
                pred = values[1:,mask].ravel()
                stride = max(1,int(np.ceil(len(ref)/20000)))
                axes[1].scatter(ref[::stride],pred[::stride],s=2,alpha=.25,label=LABELS[name],color=COLORS[name])
        axes[0].set(xlabel='Depth (m)',ylabel='RMSE (K difference)',title='Initial state excluded')
        axes[1].set(xlabel='COMSOL (degC)',ylabel='Prediction (degC)',title='Fixed-stride scatter (up to 20000/method)')
        axes[0].legend(fontsize=6)
        axes[1].legend(fontsize=6)
        save(fig,directory/f'depth_rmse_scatter_{zoom}.png')
    fig,axes = plt.subplots(2,1,figsize=(10,6))
    axes[0].axhline(13.,color='black',label='Prescribed 13 degC')
    soil = soil_mask if soil_mask is not None else np.zeros(len(depth),dtype=bool)
    for name,values in predictions.items():
        axes[0].plot(time_h[:len(values)],values[:,-1],label=LABELS[name],color=COLORS[name])
        if len(values)>1 and soil.any():
            axes[1].plot(time_h[1:len(values)],(values[1:,soil]-reference[1:len(values),soil]).mean(axis=1),label=LABELS[name],color=COLORS[name])
    axes[0].set(xlabel='Simulation time (h)',ylabel='Bottom temperature (degC)')
    axes[1].set(xlabel='Simulation time (h)',ylabel='Deep-domain mean bias (K)')
    axes[0].legend(fontsize=7)
    save(fig,directory/'bottom_and_deep_drift.png')
    if bottom_traces:
        fig,axes = plt.subplots(2,1,figsize=(10,6))
        for name,values in bottom_traces.items():
            raw,correction = values
            axes[0].plot(time_h[1:len(raw)+1],raw,label=f'{LABELS[name]} raw bottom before correction')
            axes[1].plot(time_h[1:len(raw)+1],correction,label=LABELS[name])
        axes[0].axhline(13.,color='black',linestyle='--')
        axes[0].set(xlabel='Simulation time (h)',ylabel='Raw bottom prediction (degC)')
        axes[1].set(xlabel='Simulation time (h)',ylabel='Applied bottom correction (K)')
        axes[0].legend(fontsize=7)
        axes[1].legend(fontsize=7)
        save(fig,directory/'bottom_correction.png')
    if time_h[0]<=8553<=time_h[-1]:
        lo,hi = max(time_h[0],8529),min(time_h[-1],8577)
        fig,axes = plt.subplots(5,1,figsize=(11,10))
        for ax,j in zip(axes[:2],(0,int(np.argmin(np.abs(depth-.0073189823874755386)))),strict=True):
            lines(ax,j,lo,hi)
            ax.axvline(8553,color='gray',linestyle=':')
        for ax,(key,unit) in zip(axes[2:],(('air_temperature','degC'),('wind_speed','m/s'),('solar_radiation','W/m2')),strict=True):
            mask = (time_h>=lo)&(time_h<=hi)
            ax.plot(time_h[mask],weather[key][mask])
            ax.set(xlabel='Simulation time (h)',ylabel=f'{key} ({unit})')
        axes[0].legend(fontsize=6,ncol=2)
        save(fig,directory/'known_8553h_diagnostic.png')
    if case['start_h']==0:
        fig,axes = plt.subplots(1,2,figsize=(9,4))
        for ax,mask in zip(axes,(np.ones(len(depth),dtype=bool),depth<=.18+1e-8),strict=True):
            ax.plot(reference[0,mask],depth[mask],label='Actual COMSOL exported t=0')
            ax.axvline(13.,linestyle=':',label='13 degC comparison only')
            ax.set(xlabel='Temperature (degC)',ylabel='Depth (m)')
            ax.invert_yaxis()
            ax.legend(fontsize=7)
        save(fig,directory/'actual_initial_profile.png')
        methods = {'COMSOL Reference':reference,**{LABELS[k]:v for k,v in predictions.items() if k in ('raw','bottom_bc')}}
        fig,axes = plt.subplots(len(methods),2,figsize=(10,3*len(methods)),squeeze=False)
        for row,(name,values) in zip(axes,methods.items(),strict=True):
            for ax,mask in zip(row,(np.ones(len(depth),dtype=bool),depth<=.18+1e-8),strict=True):
                for step in (0,1,6,24,72,168):
                    if step<len(values):
                        ax.plot(values[step,mask],depth[mask],label=f't={step} h')
                ax.set(title=name,xlabel='Temperature (degC)',ylabel='Depth (m)')
                ax.invert_yaxis()
                ax.legend(fontsize=6)
        save(fig,directory/'early_adjustment_profiles.png')


def plot_summary(root: Path,horizons: list[dict],times: list[dict]) -> None:
    """多起点及长轨迹误差，均值/标准差是描述量，非独立样本置信区间。"""
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for ax,region in zip(axes,('global','asphalt'),strict=True):
        for method in ('raw','bottom_bc','teacher_forcing','persistence'):
            rows = sorted([r for r in horizons if r['region']==region and r['method']==method and r['terminal_rmse_mean_k'] is not None],key=lambda r:r['horizon_h'])
            if rows:
                ax.errorbar([r['horizon_h'] for r in rows],[r['terminal_rmse_mean_k'] for r in rows],
                    yerr=[r['terminal_rmse_std_k'] for r in rows],marker='o',label=LABELS[method],color=COLORS[method])
        ax.set(xlabel='Requested horizon (h)',ylabel=f'{region} endpoint RMSE (K)',title='Mean and population SD over declared starts')
        ax.legend(fontsize=6)
    save(fig,root/'horizon_endpoint_comparison.png')
    experiments = list(dict.fromkeys(r['experiment'] for r in times))
    for experiment in experiments:
        fig,axes = plt.subplots(2,2,figsize=(12,7))
        for method in ('raw','bottom_bc'):
            case_ids = list(dict.fromkeys(r['case_id'] for r in times if r['experiment']==experiment and r['method']==method))
            for case_id in case_ids:
                rows = [r for r in times if r['case_id']==case_id and r['method']==method]
                for ax,key in zip(axes[0],('global_rmse_k','asphalt_rmse_k'),strict=True):
                    ax.plot([r['step'] for r in rows],[r[key] for r in rows],
                        linestyle='-' if method=='raw' else '--',label=f'{case_id}: {LABELS[method]}')
                # 完整测试/全年/最早窗口的累计与滚动曲线，避免用时刻RMSE均值替代总体RMSE。
                if case_id==case_ids[0]:
                    for ax,key in zip(axes[1],('cumulative_global_rmse_k','rolling24_global_rmse_k'),strict=True):
                        valid = [r for r in rows if r[key] is not None]
                        ax.plot([r['step'] for r in valid],[r[key] for r in valid],label=LABELS[method],color=COLORS[method])
        for ax,title in zip(axes.ravel(),('Full-field per-time RMSE','Asphalt per-time RMSE','Cumulative pooled RMSE (earliest start)','Trailing complete 24 h RMSE (earliest start)'),strict=True):
            ax.set(xlabel='Autonomous step (h)',ylabel='Error (K difference)',title=title)
            if ax.lines:
                ax.legend(fontsize=5,ncol=2)
        save(fig,root/f'{experiment}_error_curves.png')


def review_text(report: dict,timing: dict) -> str:
    """生成真实结果审核草稿；不依据测试通过或短程稳定声明科学验收完成。"""
    lines = [f"# 第{report.get('stage',6)}阶段自主递推审核报告",'',f"实验范围：{report['suite']}。人工科研验收待完成。",
        '本次未训练/调参/修改权重；自主核心不接收未来参考温度，只有起始场使用真值。',
        '自主递推方法以本次实际运行记录为准；Teacher Forcing每步使用真实状态，与自主递推有本质区别。',
        '初始状态不计误差；终点与全轨迹分别统计；窗口可能重叠，不是独立随机样本。','',
        '## 初始条件与来源','',
        f"导出0 h场：{report['preflight']['initial_condition']}。不替换为均匀13℃；求解器设置与导出差异原因尚未确认。",
        '训练summary的test_set_evaluated=false是训练结束时历史状态；后续单步评价另存，已核对来源与验证集最佳轮，不回写历史标记。','',
        '## 全场与沥青误差（K温差）','',
        '| 实验 | H(h) | 方法 | 区域 | 全轨迹RMSE均值 | 标准差 | 最差 | 终点RMSE均值 |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |']
    for r in report['horizon_summary']:
        if r['region'] in ('global','asphalt'):
            terminal = f"{r['terminal_rmse_mean_k']:.7g}" if r['terminal_rmse_mean_k'] is not None else '未到达'
            lines.append(f"| {r['experiment']} | {r['horizon_h']} | {LABELS[r['method']]} | {r['region']} | {r['whole_rmse_mean_k']:.7g} | {r['whole_rmse_std_k']:.7g} | {r['whole_rmse_worst_k']:.7g} | {terminal} |")
    lines += ['', '逐轨迹、SMA/AC、路表/底部、P95/P99、最差时空位置及全年各前缀见JSON和CSV。均值是轨迹描述均值，另存pooled_rmse_k才是按元素合并RMSE。',
        '', '## 计时及完整性','',
        f"预测会话{timing['prediction_session_seconds']:.3f} s，事后指标/图表/输出{timing['analysis_and_output_seconds']:.3f} s；实际逐轨迹前向、递推及读入到分片写盘时间见timing_report.json，不能以单步耗时乘步数代替实测。",
        f"数值非有限案例：{report['nonfinite_cases']}。非有限输出不裁剪、不重置；如发生，只保留有限前缀，不将其作为完整终点。",
        '本次受保护来源文件前后哈希一致；未测量多轨迹并行吞吐，不宣称COMSOL加速倍数。',
        '', '## 诊断与适用范围','',
        '图中温度/梯度/误差均为原始输出，不平滑。diurnal_metrics.csv给出固定24 h块的峰谷、振幅、峰时误差及相对路表的峰时滞后（1 h分辨率，不是确认时区的自然日或唯一物理相位）。',
        '参考范围外温度、空间极值与离散梯度只是诊断，没有给定工程容许标准，不能自动判定全部非物理或验收通过。受气候驱动，不采用无源热方程能量单调衰减标准。',
        '全年轨迹包含训练/验证区间，只是给定导出初值的全年演示，不证明跨初值或独立全年泛化。硬约束结果不替代原始模型，也不以同一测试集重新选择正式模型。',
        '正式长轨迹完成后需结合累计/24 h误差、峰谷相位、梯度/深部漂移及8553 h诊断图进行人工分析；不预设一定稳定，不据本报告自动提出测试集调参。',
        '', '本文件为自动生成的独立审核材料，需用户完成结果分析后提交ChatGPT人工审核。']
    if report['suite']=='smoke':
        lines += ['', '**本次仅为4步级流程检查，不代表任何正式24～8761 h结果或长期稳定性。**']
    return '\n'.join(lines)+'\n'
