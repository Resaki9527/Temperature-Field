"""只读复核既有第五阶段评价并生成集中报告，不推理、不训练、不修改权重。"""
from pathlib import Path
import csv
import json
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
import numpy as np
from src.dataset import file_sha256


def main() -> None:
    """独立补偿求和验证误差，保留边界/深部劣于基线的结果。"""
    run = Path(__file__).resolve().parent
    directory = run/'evaluation/single_step_20261129_150600_5dd27475'
    e = json.loads((directory/'evaluation.json').read_text(encoding='utf-8'))
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    config = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    history = json.loads((run/'history.json').read_text(encoding='utf-8'))
    selected = min(history,key=lambda r:r['val_loss_total'])
    assert selected['epoch'] == summary['best_epoch'] == e['selected_epoch'] == 92
    assert e['input_hashes_unchanged'] and not e['test_used_for_tuning']
    assert file_sha256(run/'best.pt') == e['best_sha256']
    assert file_sha256(run/'last.pt') == e['last_sha256']
    assert file_sha256(config['config']['data_path']) == e['dataset_sha256']
    assert file_sha256(config['config']['normalization_path']) == config['signature']['normalization_file_sha256']
    for record in config['source_hashes'].values():
        assert file_sha256(record['path']) == record['sha256']
    with np.load(directory/'predictions.npz',allow_pickle=False) as a:
        p,r,b,z = a['prediction_deg_c'],a['reference_deg_c'],a['persistence_deg_c'],a['depth_m']
        assert p.shape == r.shape == b.shape == (1315,512)
        assert np.array_equal(a['target_time_h'],np.arange(7447,8762))
        assert all(np.isfinite(a[k]).all() for k in a.files if a[k].dtype.kind in 'fiu')
        with np.load(config['config']['data_path'],allow_pickle=False) as source:
            assert np.array_equal(r,source['temperature'][7447:8762])
            assert np.array_equal(b,source['temperature'][7446:8761])
            mask = source['asphalt_mask']
            assert np.array_equal(a['weather_time_index'],source['weather_time_index'][7447:8762])
        independent = {}
        for model,array in (('fno',p),('persistence',b)):
            for region,selection in (('global',np.ones(len(z),dtype=bool)),('asphalt',mask)):
                error = (array[:,selection]-r[:,selection]).ravel()
                rmse = math.sqrt(math.fsum(float(v)*float(v) for v in error)/len(error))
                mae = math.fsum(abs(float(v)) for v in error)/len(error)
                assert abs(rmse-e[model][region]['rmse_k']) < 1e-12
                assert abs(mae-e[model][region]['mae_k']) < 1e-12
                independent[f'{model}_{region}'] = {'rmse_k':rmse,'mae_k':mae}
        rmses = [np.sqrt(np.mean((v-r)**2,axis=0)) for v in (p,b)]
        worse = rmses[0]>rmses[1]
        with (directory/'depth_errors.csv').open(encoding='utf-8',newline='') as stream:
            depths = list(csv.DictReader(stream))
        with (directory/'time_errors.csv').open(encoding='utf-8',newline='') as stream:
            times = list(csv.DictReader(stream))
        assert len(depths)==512 and len(times)==1315
        assert np.allclose([float(row['fno_rmse_k']) for row in depths],rmses[0],rtol=0,atol=1e-12)
        per_time = np.sqrt(np.mean((p-r)**2,axis=1))
        assert np.allclose([float(row['fno_rmse_k']) for row in times],per_time,rtol=0,atol=1e-12)
        worst_time = int(np.argmax(per_time))
        depth_analysis = {'nodes_worse_than_persistence_rmse':int(worse.sum()),'total_nodes':512,
            'depth_range_of_worse_nodes_m':[float(z[worse].min()),float(z[worse].max())] if worse.any() else None,
            'note':'range may contain disjoint depths; not a claim that every node within range is worse',
            'worst_full_field_sample':{'target_time_h':float(a['target_time_h'][worst_time]),'rmse_k':float(per_time[worst_time])}}
    reductions = {name:100*(1-e['fno'][name]['rmse_k']/e['persistence'][name]['rmse_k'])
        for name in ('global','asphalt','SMA','AC','surface')}
    report = {'stage':5,'run':str(run),'evaluation_directory':str(directory),
        'evaluation_sha256':file_sha256(directory/'evaluation.json'),'evaluation':e,'training_summary':summary,
        'selected_validation_metrics':selected,'independent_validation':{'method':'math.fsum direct physical errors',
            'absolute_tolerance':1e-12,'results':independent,'prediction_shape':[1315,512],
            'reference_and_persistence_equal_to_source':True,'csv_counts_and_rmse_verified':True,
            'all_numeric_arrays_finite':True,'data_normalization_sources_checkpoints_hashes_unchanged':True},
        'depth_analysis':depth_analysis,'rmse_reduction_percent_vs_persistence':reductions,
        'manual_scientific_acceptance':'pending','scope':'single city/year, fixed structure, one-hour teacher forcing only',
        'known_limitations':['bottom constant boundary not enforced','some depths worse than persistence',
            'no autonomous rollout accuracy or stability validation','no multi-city/year/structure validation',
            'no test-based tuning','COMSOL interior meteorological interpolation and AC6/8cm metadata still unconfirmed']}
    output = Path('results/metrics/weihai_fno_formal_evaluation.json')
    md_path = output.with_suffix('.md')
    if output.exists() or md_path.exists():
        raise FileExistsError('集中评价报告已存在，不覆盖')
    table = '\n'.join(f"| {label} | {e['fno'][name]['rmse_k']:.8f} | {e['fno'][name]['mae_k']:.8f} | {e['persistence'][name]['rmse_k']:.8f} | {reductions[name]:.2f}% |"
        for name,label in (('global','全场'),('asphalt','沥青层'),('SMA','SMA'),('AC','AC合计14 cm'),('surface','路表')))
    extreme = e['fno']['extremes']
    efficiency = e['efficiency']
    worst = e['worst_absolute_error']
    text = f'''# 威海实际路面FNO正式训练与独立单步评价

日期：2026-11-29。训练目录：`{run.name}`。评价目录：`evaluation/{directory.name}`。科研人工验收待完成。

## 训练与模型选择

完成100 Epoch，未中断或提前停止。仅以验证集综合Loss选出第92轮best，最优验证Loss为{summary['best_validation_loss']:.10g}（标准化空间），验证全场RMSE为{selected['val_global_rmse_k']:.8f} K温差，沥青RMSE为{selected['val_asphalt_rmse_k']:.8f} K温差。训练总耗时{summary['checkpoint_training_seconds']:.2f}秒（{summary['checkpoint_training_seconds']/60:.2f}分钟），平均Epoch耗时{summary['mean_epoch_seconds']:.2f}秒。

训练/验证Loss前期波动、后期趋平，没有观察到验证Loss持续恶化。该有限曲线证据不能替代独立数据泛化检验，也不说明最优配置已被找到。100轮上限未因测试结果调整。

## 测试口径及总体误差

测试目标时刻7447～8761 h，共1315组×512节点（673280个温度值）。每对输入均为COMSOL真实当前温度，使用当前/下一时刻气象；输出下一小时绝对温度。不是自主连续递推。持续性基线为该对真实当前温度场不变。两者共用相同目标，不重新拟合归一化，不使用测试结果调参。

以下误差单位均为K温差（等价℃温差）；绝对温度保存degC。RMSE、MAE按全部实际元素累计，包含最后3个样本的不完整Batch，不平均Batch RMSE。

| 区域 | FNO RMSE | FNO MAE | 持续性RMSE | RMSE相对降低 |
| --- | ---: | ---: | ---: | ---: |
{table}

FNO全场平均偏差为{e['fno']['global']['bias_k']:.8f} K，路表平均偏差为{e['fno']['surface']['bias_k']:.8f} K。相对基线误差降低不是“准确率”，不能据此宣称99%以上物理求解精度。

## 不能被平均指标掩盖的问题

1. 底部相对COMSOL/规定13℃的FNO MAE均为{e['fno']['bottom_vs_comsol']['mae_k']:.8f} K，RMSE为{e['fno']['bottom_vs_comsol']['rmse_k']:.8f} K，最大偏差{e['fno']['bottom_vs_comsol']['max_absolute_error_k']:.8f} K。原参考底温恒为13℃，持续性底部误差严格为0，因此FNO在该边界劣于持续性，未严格满足规定边界。没有硬修正预测。
2. 按每个深度的整体RMSE比较，512个节点中有{depth_analysis['nodes_worse_than_persistence_rmse']}个劣于持续性；这些节点的最浅/最深位置为{depth_analysis['depth_range_of_worse_nodes_m']} m。该范围可能含不连续区域，逐节点详情见depth_errors.csv。深部温度变化慢，持续性本身很强，不能把路表的改进推广到所有深度。
3. 全场RMSE较低还受3.74 m中大量深部节点权重影响，应同时审查沥青、SMA、路表和最大误差。
4. 测试高温组路表RMSE为{extreme['hot']['surface']['rmse_k']:.8f} K，低温组为{extreme['cold']['surface']['rmse_k']:.8f} K。阈值为COMSOL测试路表95%/5%分位，分别{extreme['thresholds_deg_c'][1]:.6f}℃、{extreme['thresholds_deg_c'][0]:.6f}℃，每组66个时刻。高温子集存在更大绝对误差；尚未验证其他季节、年份或更极端工况。

## 最差样本与典型时刻

最大点误差为{abs(worst['signed_error_k']):.8f} K，发生于目标{worst['target_time_h']:.0f} h、深度{worst['depth_m']:.8f} m（SMA），COMSOL为{worst['reference_deg_c']:.8f}℃，FNO为{worst['prediction_deg_c']:.8f}℃，即低估{abs(worst['signed_error_k']):.8f}℃。

该对气温由11.77到9.31℃、风速由1.231665539到1.350296264 m/s、太阳辐射由308.7288889到149.9733333 W/m²。这是相关气象记录，不构成误差原因的因果证明。全场RMSE最差的样本单独记录在JSON，避免与最大单点误差混淆。

预先声明的典型时刻规则只看COMSOL路表：最高温7615 h、最低温8712 h、最大升温7707 h、最大降温7619 h；并列取最早，没有按预测效果挑样。完整剖面和沥青放大图均已输出，真值/预测热图采用同色标。

## 初步推理效率

GPU：{summary['gpu_name']}；PyTorch {efficiency['versions']['torch']}，CUDA build {efficiency['versions']['cuda_build']}，NeuralOperator {efficiency['versions']['neuraloperator']}。参数元素330049（608577个实标量自由度），n_modes配置32、每层实际非负系数17。训练峰值张量显存{summary['gpu_peak_allocated_bytes']/2**20:.2f} MiB，缓存预留{summary['gpu_peak_reserved_bytes']/2**20:.2f} MiB，不能当作整卡显存占用。

使用训练集首16个样本，预热10次、重复50次，每次前后CUDA同步：

| Batch | 纯模型平均耗时(ms) | 端到端平均耗时(ms) | 纯模型吞吐(样本/s) | 端到端吞吐(样本/s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | {efficiency['batch_1']['model_forward']['mean_ms']:.4f} | {efficiency['batch_1']['end_to_end']['mean_ms']:.4f} | {efficiency['batch_1']['model_forward']['samples_per_second']:.2f} | {efficiency['batch_1']['end_to_end']['samples_per_second']:.2f} |
| 16 | {efficiency['batch_16']['model_forward']['mean_ms']:.4f} | {efficiency['batch_16']['end_to_end']['mean_ms']:.4f} | {efficiency['batch_16']['model_forward']['samples_per_second']:.2f} | {efficiency['batch_16']['end_to_end']['samples_per_second']:.2f} |

纯模型使用缓存设备输入；端到端含动态输入构造/归一化、stack、CPU-GPU传输、前向、结果回传及反标准化，不含磁盘NPZ加载、模型初始化或写盘。两段独立计时受负载波动影响，Batch1端到端均值略低于纯模型均值不代表负开销，不能将两段均值相减解释为传输耗时。中位数及P95原样保存在evaluation.json。不报告相对COMSOL加速倍数，不将并行teacher forcing吞吐率解释为自主逐步求解效率。

## 独立复核与完整性

math.fsum独立补偿求和核对FNO/持续性的全场和沥青RMSE、MAE，与原评价差异均小于1e-12 K；直接核查预测NPZ形状、连续目标时间、参考温度和持续性温度与源NPZ逐值一致，所有数值数组无NaN/Inf。逐深度512行、逐时刻1315行CSV及RMSE均已复核。

最佳/末次Checkpoint、原NPZ、归一化文件和6个来源文件哈希保持一致。最佳Epoch确为验证Loss最小值；测试只在模型冻结后读取。源程序和原训练summary未修改，训练summary中的test_set_evaluated=false是训练结束当时的历史状态，本次评价记录单独保存，不回写历史状态。

本次仅执行已有评价程序和只读结果汇总，没有修改生产源代码，未重复跑180项回归测试；180项通过属于第五阶段准备时的已有证据。本次独立数值复核记录在集中JSON，不能等同于新的模型训练或科研人工验收。

## 文件及复现命令

评价目录含evaluation.json、predictions.npz、depth_errors.csv、time_errors.csv、全域/沥青热图及剖面、温度时序、深度RMSE/散点图和逐时刻误差曲线。集中JSON保留完整指标、选中验证记录、哈希及本次独立复核结果。

```powershell
uv run --locked python -m src.evaluate --run results/fno/formal/{run.name}
```

再次运行会生成新的独立评价目录，不覆盖既有结果。本次没有重训或按测试结果调整模型。结论仅支持固定结构、这一城市年份数据的小时级teacher forcing单步预测；长期递推、跨城市/年份/结构、传热方程与边界物理一致性以及实测路面精度仍未验证。原气象区间内部插值设置和AC6/8 cm子层材料元数据仍待确认。人工科研验收状态保持待完成。
'''
    with output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    with md_path.open('x',encoding='utf-8') as stream:
        stream.write(text)
    print(json.dumps({'report':str(md_path),'depth_analysis':depth_analysis,'rmse_reduction_percent':reductions},indent=2))


if __name__ == '__main__':
    main()
