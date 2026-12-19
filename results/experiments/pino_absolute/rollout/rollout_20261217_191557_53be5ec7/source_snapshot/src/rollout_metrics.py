"""自主预测之后的参考解评价；不持有模型、不向递推反馈真值或误差。

温度输入degC，误差K温差；数组轴(time,depth)，第0行初始真值不计误差。
来源：第六阶段用户要求。梯度/峰值等只作离散诊断，不设置工程合格阈值。
"""
from __future__ import annotations
from typing import Any
import numpy as np
from src.evaluate import error_statistics


def regions(asphalt_mask: np.ndarray, layer_id: np.ndarray) -> dict[str,np.ndarray]:
    """沿用(N,)源掩码/层号，不按假设节点索引重新分层。"""
    if asphalt_mask.ndim!=1 or asphalt_mask.dtype!=np.bool_ or layer_id.shape!=asphalt_mask.shape or not asphalt_mask.any():
        raise ValueError('源材料层/沥青掩码不合法')
    n = len(asphalt_mask)
    surface,bottom = np.zeros(n,dtype=bool),np.zeros(n,dtype=bool)
    surface[0],bottom[-1] = True,True
    return {'global':np.ones(n,dtype=bool),'asphalt':asphalt_mask,'SMA':layer_id==0,'AC':layer_id==1,
        'surface':surface,'bottom':bottom,'soil':layer_id==4}


def errors(prediction_deg_c: np.ndarray, reference_deg_c: np.ndarray) -> dict:
    """全元素温差统计，分位数使用NumPy linear规则，禁止形状广播。"""
    result = error_statistics(prediction_deg_c,reference_deg_c)
    absolute = np.abs(np.asarray(prediction_deg_c,dtype=np.float64)-reference_deg_c)
    result.update(p95_absolute_k=float(np.quantile(absolute,.95,method='linear')),
        p99_absolute_k=float(np.quantile(absolute,.99,method='linear')))
    return result


def persistence(initial_deg_c: np.ndarray, steps: int) -> np.ndarray:
    """始终保持初始(N,)场，返回(steps+1,N)含初始的只读广播视图。"""
    if initial_deg_c.ndim!=1 or steps<1 or not np.isfinite(initial_deg_c).all():
        raise ValueError('持续性初始状态/步数不合法')
    return np.broadcast_to(initial_deg_c,(steps+1,len(initial_deg_c)))


def representative_nodes(depth: np.ndarray, asphalt_mask: np.ndarray) -> list[tuple[float,int]]:
    """路表、约2/10 cm及源沥青掩码内最深节点；不误取界面基层侧网格点。"""
    if depth.ndim!=1 or asphalt_mask.shape!=depth.shape or asphalt_mask.dtype!=np.bool_ or not asphalt_mask.any():
        raise ValueError('代表深度需要合法坐标与源沥青掩码')
    return [(0.,int(np.argmin(depth))),(.02,int(np.argmin(np.abs(depth-.02)))),
        (.10,int(np.argmin(np.abs(depth-.10)))),(.18,int(np.flatnonzero(asphalt_mask)[-1]))]


def diurnal_blocks(time_h: np.ndarray, temperature: np.ndarray, depth: np.ndarray,
                   asphalt_mask: np.ndarray) -> list[dict]:
    """每24个预测时刻一个块；不是自然日，峰值并列取最早，输出实际网格深度。"""
    rows = []
    for start in range(1,len(time_h)-23,24):
        for desired,j in representative_nodes(depth,asphalt_mask):
            values = temperature[start:start+24,j]
            rows.append({'block_start_h':float(time_h[start]),'requested_depth_m':desired,'depth_m':float(depth[j]),
                'minimum_deg_c':float(values.min()),'maximum_deg_c':float(values.max()),
                'amplitude_k':float(np.ptp(values)),'peak_time_h':float(time_h[start+int(np.argmax(values))])})
    return rows


def assess(prediction: np.ndarray, reference: np.ndarray, time_h: np.ndarray, depth: np.ndarray,
           masks: dict[str,np.ndarray], requested_steps: int, bottom_deg_c: float = 13.) -> tuple[dict,list,list]:
    """评价一个完整/有限前缀轨迹；初始不计，未达请求终点不伪造终点误差。

    返回分区域汇总、逐深度行、逐时刻行。reference应仅在预测完成后传入。
    """
    if (prediction.ndim!=2 or prediction.shape!=reference.shape or len(time_h)!=len(prediction)
        or prediction.shape[1]!=len(depth) or not np.isfinite(prediction).all() or not np.isfinite(reference).all()):
        raise ValueError('评价需要同形有限(time,depth)预测及参考和匹配坐标')
    steps = len(prediction)-1
    result = {'completed_steps':steps,'requested_steps':requested_steps,'initial_excluded':True,
        'requested_endpoint_reached':steps==requested_steps,'regions':{}}
    result['first_obvious_divergence_time_h'] = None
    result['divergence_criterion_status'] = 'pending_user_error_threshold; nonfinite failure separately recorded'
    if steps==0:
        result['reason'] = 'no finite predicted step'
        return result,[],[]
    p,r = prediction[1:],reference[1:]
    difference = p-r
    for name,mask in masks.items():
        if not mask.any():
            result['regions'][name] = {'unavailable':'source mask has no nodes'}
            continue
        result['regions'][name] = {'whole_trajectory':errors(p[:,mask],r[:,mask]),
            'terminal':errors(p[-1,mask],r[-1,mask]) if steps==requested_steps else None,
            'last_finite_state':errors(p[-1,mask],r[-1,mask])}
    result['bottom_vs_13_deg_c'] = errors(p[:,-1],np.full(steps,bottom_deg_c))
    result['temperature_range_deg_c'] = [float(p.min()),float(p.max())]
    result['outside_observed_reference_range_count'] = int(((p<r.min())|(p>r.max())).sum())
    result['range_diagnostic_note'] = 'outside reference range is diagnostic, not a physical acceptability threshold'
    where = np.unravel_index(np.argmax(np.abs(difference)),difference.shape)
    result['maximum_error_location'] = {'time_h':float(time_h[where[0]+1]),'depth_m':float(depth[where[1]]),
        'reference_deg_c':float(r[where]),'prediction_deg_c':float(p[where]),'signed_error_k':float(difference[where])}
    asphalt = masks['asphalt']
    if asphalt.sum()>=3:
        grad_p = np.gradient(p[:,asphalt],depth[asphalt],axis=1,edge_order=2)
        grad_r = np.gradient(r[:,asphalt],depth[asphalt],axis=1,edge_order=2)
        g = grad_p-grad_r
        result['asphalt_gradient'] = {'rmse_k_per_m':float(np.sqrt(np.mean(g*g))),
            'maximum_absolute_error_k_per_m':float(np.abs(g).max()),'method':'finite difference within source asphalt nodes; not heat flux'}
    # 极值计数只作诊断；不平滑、不把真实温度梯度或材料界面自动判为非物理。
    def extrema_count(a: np.ndarray) -> int:
        delta = np.diff(a,axis=1)
        return int(((delta[:,:-1]*delta[:,1:]<0)&(np.abs(delta[:,:-1])>1e-9)&(np.abs(delta[:,1:])>1e-9)).sum())
    result['spatial_extrema_count'] = {'prediction':extrema_count(p),'reference':extrema_count(r),
        'roundoff_screen_k':1e-9,'interpretation':'diagnostic only; no automatic physical rejection'}
    result['max_hourly_change_k'] = {'prediction':float(np.abs(np.diff(prediction,axis=0)).max()),
        'reference':float(np.abs(np.diff(reference,axis=0)).max())}
    soil = masks.get('soil',np.zeros(len(depth),dtype=bool))
    result['deep_soil_mean_bias_k'] = float(difference[:,soil].mean()) if soil.any() else None
    depth_rows = []
    for j,z in enumerate(depth):
        row = {'depth_m':float(z),**errors(p[:,j],r[:,j]),'range_amplitude_k':float(np.ptp(p[:,j])),
            'reference_range_amplitude_k':float(np.ptp(r[:,j]))}
        surface_amplitude = np.ptp(p[:,0])
        row['amplitude_relative_to_surface'] = float(np.ptp(p[:,j])/surface_amplitude) if surface_amplitude>0 else None
        depth_rows.append(row)
    time_rows = []
    ss_global = np.sum(difference**2,axis=1)
    ss_asphalt = np.sum(difference[:,asphalt]**2,axis=1)
    cumulative_g,cumulative_a = np.cumsum(ss_global),np.cumsum(ss_asphalt)
    block = min(24,steps)
    result['error_trend_diagnostics'] = {
        'block_steps':block,'first_block_global_rmse_k':float(np.sqrt(ss_global[:block].sum()/(block*len(depth)))),
        'last_block_global_rmse_k':float(np.sqrt(ss_global[-block:].sum()/(block*len(depth)))),
        'first_block_asphalt_rmse_k':float(np.sqrt(ss_asphalt[:block].sum()/(block*asphalt.sum()))),
        'last_block_asphalt_rmse_k':float(np.sqrt(ss_asphalt[-block:].sum()/(block*asphalt.sum()))),
        'note':'descriptive early/late pooled errors, not proof of long-term stability'}
    for i in range(steps):
        count = i+1
        rolling_g = (cumulative_g[i]-(cumulative_g[i-24] if i>=24 else 0))/(24*len(depth)) if count>=24 else None
        rolling_a = (cumulative_a[i]-(cumulative_a[i-24] if i>=24 else 0))/(24*int(asphalt.sum())) if count>=24 else None
        time_rows.append({'time_h':float(time_h[i+1]),'step':count,
            'global_rmse_k':float(np.sqrt(ss_global[i]/len(depth))),
            'global_mae_k':float(np.abs(difference[i]).mean()),
            'max_absolute_error_k':float(np.abs(difference[i]).max()),
            'asphalt_rmse_k':float(np.sqrt(ss_asphalt[i]/asphalt.sum())),
            'cumulative_global_rmse_k':float(np.sqrt(cumulative_g[i]/(count*len(depth)))),
            'cumulative_asphalt_rmse_k':float(np.sqrt(cumulative_a[i]/(count*asphalt.sum()))),
            'rolling24_global_rmse_k':float(np.sqrt(rolling_g)) if rolling_g is not None else None,
            'rolling24_asphalt_rmse_k':float(np.sqrt(rolling_a)) if rolling_a is not None else None,
            'surface_signed_error_k':float(difference[i,0]),'bottom_deg_c':float(p[i,-1]),
            'bottom_deviation_13_k':float(p[i,-1]-bottom_deg_c),
            'deep_soil_bias_k':float(difference[i,soil].mean()) if soil.any() else None})
    return result,depth_rows,time_rows


def aggregate(trajectories: list[dict]) -> list[dict]:
    """同H/方法/区域的描述汇总及元素合并RMSE；重叠窗口不视为独立样本。"""
    groups: dict[tuple,list] = {}
    for item in trajectories:
        for region,values in item['metrics']['regions'].items():
            if 'whole_trajectory' in values:
                groups.setdefault((item['experiment'],item['requested_steps'],item['method'],region),[]).append((item,values))
    rows = []
    for (experiment,h,method,region),items in groups.items():
        rmses = np.array([v['whole_trajectory']['rmse_k'] for _,v in items])
        terminals = [v['terminal']['rmse_k'] for _,v in items if v['terminal'] is not None]
        counts = [v['whole_trajectory']['elements'] for _,v in items]
        row = {'experiment':experiment,'horizon_h':h,'method':method,'region':region,'trajectories_with_finite_steps':len(items),
            'whole_rmse_mean_k':float(rmses.mean()),'whole_rmse_std_k':float(rmses.std(ddof=0)),
            'whole_rmse_worst_k':float(rmses.max()),'worst_case':items[int(np.argmax(rmses))][0]['case_id'],
            'pooled_rmse_k':float(np.sqrt(sum(float(v*v)*c for v,c in zip(rmses,counts,strict=True))/sum(counts))),
            'completed_requested_horizons':len(terminals),'terminal_rmse_mean_k':float(np.mean(terminals)) if terminals else None,
            'terminal_rmse_std_k':float(np.std(terminals,ddof=0)) if terminals else None,
            'terminal_rmse_worst_k':float(np.max(terminals)) if terminals else None,'overlapping_windows':'not independent samples'}
        rows.append(row)
    return rows
