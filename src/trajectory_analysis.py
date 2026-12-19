"""连续预测完整时空评价与绘图。误差K温差，时间h，深度m，不改变预测。"""

from __future__ import annotations
import csv
import json
from pathlib import Path
import time
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import file_sha256
from src.train import write_json


def annual_blocks(steps: int) -> list[tuple[int, int]]:
    """返回逐时误差数组完整 8760 h 年块的半开区间，误差下标零对应首次预测。"""
    return [(end - 8760, end) for end in range(8760, steps + 1, 8760)]


def statistics(error: np.ndarray) -> dict:
    """完整误差元素等权统计，不按层厚加权，分位数为NumPy linear规则。"""
    x = np.asarray(error).reshape(-1)
    absolute = np.abs(x)
    maximum = float(absolute.max())
    p95, p99 = np.quantile(absolute, [0.95, 0.99], method="linear", overwrite_input=True)
    return {
        "rmse_k": float(np.sqrt(np.einsum("i,i->", x, x) / x.size)),
        "mae_k": float(np.mean(np.abs(x))),
        "bias_k": float(x.mean()),
        "max_absolute_k": maximum,
        "p95_absolute_k": float(p95),
        "p99_absolute_k": float(p99),
        "elements": x.size,
    }


def rows(path: Path, data: list[dict]) -> None:
    """写入新的轻量指标CSV，已有目标拒绝覆盖。"""
    with path.open("x", encoding="utf8", newline="") as stream:
        if not data:
            stream.write("status\nno_complete_interval_available\n")
            return
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def analyze(out: Path, *, stage: int | str = "连续预测") -> None:
    """按完整有限前缀评价，未达到的年度终点不伪造结果。"""
    started = time.perf_counter()
    if "raw" in {part.lower() for part in out.resolve().parts}:
        raise ValueError("仅分析 results 内运行")
    if (out / "rollout_evaluation.json").exists():
        raise FileExistsError("分析已存在")
    validation = json.loads((out / "data_validation.json").read_text(encoding="utf8"))
    execution = json.loads((out / "execution.json").read_text(encoding="utf8"))
    start_h = execution.get("start_h", 0)
    requested = execution["requested_steps"]
    if not execution["successful"] or execution["completed_steps"] < 24:
        raise ValueError("仅分析完整且不少于 24 h 的轨迹，失败记录保留")
    processed = Path(validation["processed_directory"])
    if "dataset_spec" in validation:
        from src.experiment_data import open_field

        source = open_field(validation["dataset_spec"])
        arrays = dict(source.arrays, depth_m=source.arrays["depth"])
        reference = arrays["temperature"]
    else:
        with np.load(processed / "coordinates_weather.npz") as f:
            arrays = {k: f[k] for k in f.files}
        reference = np.load(processed / "reference_deg_c.npy", mmap_mode="r")
    reference = reference[start_h : start_h + execution["completed_steps"] + 1]
    normalized = np.load(out / "prediction_normalized.npy", mmap_mode="r")
    n = execution["completed_steps"]
    z = arrays["depth_m"]
    t = np.arange(1, n + 1)
    norm = execution["normalization"]["statistics"]["temperature"]
    mu, sd = norm["mean"], norm["std"]
    error = np.array(normalized[1 : n + 1], dtype=np.float64)
    error *= sd
    error += mu
    for i in range(0, n, 4096):
        error[i : i + 4096] -= reference[i + 1 : i + 4097]
    if not np.isfinite(error).all():
        raise ValueError("误差非有限")
    mask = {
        "global": slice(None),
        "asphalt": arrays["asphalt_mask"],
        "surface": np.arange(len(z)) == 0,
        "base": arrays["layer_id"] == 2,
        "subbase": arrays["layer_id"] == 3,
        "base_subbase": np.isin(arrays["layer_id"], [2, 3]),
        "subgrade": arrays["layer_id"] == 4,
        "bottom": np.arange(len(z)) == len(z) - 1,
    }
    global_metrics = {k: statistics(error[:, m]) for k, m in mask.items()}
    hourly_ss = np.einsum("ij,ij->i", error, error)
    hourly_rmse = np.sqrt(hourly_ss / len(z))
    asphalt_ss = np.einsum("ij,ij->i", error[:, mask["asphalt"]], error[:, mask["asphalt"]])
    na = int(mask["asphalt"].sum())
    asphalt_rmse = np.sqrt(asphalt_ss / na)
    cumulative = np.sqrt(np.cumsum(hourly_ss) / (t * len(z)))
    cumulative_a = np.sqrt(np.cumsum(asphalt_ss) / (t * na))
    rolling = np.sqrt(
        (np.cumsum(np.r_[0.0, hourly_ss])[24:] - np.cumsum(np.r_[0.0, hourly_ss])[:-24]) / (24 * len(z))
    )
    annual = []
    horizons = []
    for year, (start, end) in enumerate(annual_blocks(n), 1):
        for region, m in mask.items():
            annual.append(
                {
                    "year": year,
                    "absolute_year": year + start_h // 8760 if start_h % 8760 == 0 else None,
                    "start_h": start_h + start + 1,
                    "end_h": start_h + end,
                    "region": region,
                    **statistics(error[start:end, m]),
                    "cumulative_rmse_k": float(np.sqrt(np.mean(error[:end, m] ** 2))),
                }
            )
    for end in sorted(set([24, 168, 720, requested, *[8760 * y for y in (1, 2, 3, 5, 10, 15, 20)]])):
        if end > n:
            continue
        for region, m in mask.items():
            horizons.append(
                {
                    "end_h": start_h + end,
                    "relative_steps": end,
                    "region": region,
                    **statistics(error[:end, m]),
                }
            )
    time_rows = []
    for i in range(n):
        e = error[i]
        time_rows.append(
            {
                "time_h": start_h + i + 1,
                "step": i + 1,
                "global_rmse_k": float(hourly_rmse[i]),
                "asphalt_rmse_k": float(asphalt_rmse[i]),
                "global_mae_k": float(np.abs(e).mean()),
                "mean_bias_k": float(e.mean()),
                "max_absolute_k": float(np.abs(e).max()),
                "cumulative_global_rmse_k": float(cumulative[i]),
                "cumulative_asphalt_rmse_k": float(cumulative_a[i]),
                "rolling24_rmse_k": float(rolling[i - 23]) if i >= 23 else None,
                "bottom_bias_k": float(e[-1]),
            }
        )
    depth_rows = [{"depth_m": float(depth), **statistics(error[:, j])} for j, depth in enumerate(z)]
    rows(out / "annual_metrics.csv", annual)
    rows(out / "horizon_metrics.csv", horizons)
    rows(out / "time_metrics.csv", time_rows)
    rows(out / "depth_metrics.csv", depth_rows)
    del time_rows
    # 固定高温阈值30℃，只作用户后续老化研究的描述性分组，不参与调参。
    aging = []
    diurnal = []
    nodes = [int(np.argmin(abs(z - v))) for v in (0, 0.02, 0.10, 0.18)]
    for year in range(1, n // 8760 + 1):
        start, end = (year - 1) * 8760 + 1, year * 8760 + 1
        ref = reference[start:end][:, mask["asphalt"]]
        pred = np.array(normalized[start:end][:, mask["asphalt"]], dtype=float) * sd + mu
        hot = ref >= 30
        aging.append(
            {
                "year": year,
                "asphalt_mean_bias_k": float((pred - ref).mean()),
                "maximum_temperature_error_k": float(pred.max() - ref.max()),
                "minimum_temperature_error_k": float(pred.min() - ref.min()),
                "hot_threshold_deg_c": 30,
                "hot_elements": int(hot.sum()),
                "hot_rmse_k": float(np.sqrt(np.mean((pred[hot] - ref[hot]) ** 2)))
                if hot.any()
                else None,
                "hot_bias_k": float((pred[hot] - ref[hot]).mean()) if hot.any() else None,
            }
        )
        for j in nodes:
            r = reference[start:end, j].reshape(-1, 24)
            p = (np.array(normalized[start:end, j], dtype=float) * sd + mu).reshape(-1, 24)
            delta = np.ptp(p, axis=1) - np.ptp(r, axis=1)
            diurnal.append(
                {
                    "year": year,
                    "depth_m": float(z[j]),
                    "amplitude_mae_k": float(np.abs(delta).mean()),
                    "amplitude_bias_k": float(delta.mean()),
                    "amplitude_rmse_k": float(np.sqrt(np.mean(delta**2))),
                }
            )
    rows(out / "aging_temperature_metrics.csv", aging)
    rows(out / "diurnal_metrics.csv", diurnal)
    figures = out / "figures"
    figures.mkdir(exist_ok=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / (name + ".png"), dpi=140)
        plt.close(fig)

    # 所有绘图的抽样仅影响显示，数值统计均已使用完整数据。
    stride = max(1, n // 3000)
    sample = np.arange(0, n, stride)
    display_t = t[sample] / 8760
    for label, m in [("full", slice(None)), ("asphalt", mask["asphalt"])]:
        r = reference[1 : n + 1 : stride, m]
        e = error[::stride, m]
        p = r + e
        fig, axs = plt.subplots(3, 1, figsize=(13, 9))
        for ax, values, title in zip(axs, (r, p, e), ("COMSOL", "PINO", "PINO - COMSOL"), strict=True):
            im = ax.pcolormesh(
                display_t,
                z[m],
                values.T,
                shading="auto",
                cmap="coolwarm" if title == "PINO - COMSOL" else "viridis",
            )
            ax.invert_yaxis()
            ax.set(xlabel="Year (8760 h)", ylabel="Depth (m)", title=title)
            fig.colorbar(im, ax=ax, label="K difference" if title == "PINO - COMSOL" else "degC")
        save(fig, "heatmap_" + label)
    for name, series, ylabel in [
        ("hourly_global_rmse", hourly_rmse, "Global RMSE (K)"),
        ("hourly_asphalt_rmse", asphalt_rmse, "Asphalt RMSE (K)"),
        ("cumulative_rmse", cumulative, "Cumulative RMSE (K)"),
        ("rolling24_rmse", np.r_[np.full(23, np.nan), rolling], "24 h rolling RMSE (K)"),
    ]:
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(display_t, series[::stride])
        ax.set(xlabel="Year", ylabel=ylabel)
        ax.grid(alpha=0.25)
        save(fig, name)
    for key, name in [("rmse_k", "annual_rmse"), ("bias_k", "annual_bias")]:
        fig, ax = plt.subplots(figsize=(11, 4))
        for region in ("global", "asphalt", "subgrade", "bottom"):
            selected = [r for r in annual if r["region"] == region]
            ax.plot([r["year"] for r in selected], [r[key] for r in selected], marker="o", label=region)
        ax.set(xlabel="Independent annual block", ylabel=key + " (K)")
        ax.legend()
        ax.grid(alpha=0.25)
        save(fig, name)
    fig, axs = plt.subplots(4, 1, figsize=(13, 10))
    for ax, j in zip(
        axs, [0, int(np.argmin(abs(z - 0.1))), int(np.argmin(abs(z - 1.5))), len(z) - 1], strict=True
    ):
        ax.plot(display_t, reference[1 : n + 1 : stride, j], label="COMSOL", lw=0.7)
        ax.plot(display_t, reference[1 : n + 1 : stride, j] + error[::stride, j], label="PINO", lw=0.7)
        ax.set(title=f"Depth {z[j]:.6f} m", ylabel="degC")
        ax.legend()
    save(fig, "representative_depths")
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.plot([r["rmse_k"] for r in depth_rows], z)
    ax.invert_yaxis()
    ax.set(xlabel="Trajectory RMSE (K)", ylabel="Depth (m)")
    save(fig, "depth_rmse")
    r = reference[1 : n + 1 : stride, ::4].ravel()
    p = (reference[1 : n + 1 : stride, ::4] + error[::stride, ::4]).ravel()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(r, p, s=1, alpha=0.08)
    lo = min(r.min(), p.min())
    hi = max(r.max(), p.max())
    ax.plot([lo, hi], [lo, hi], c="black")
    ax.set(xlabel="COMSOL degC", ylabel="PINO degC")
    save(fig, "scatter")
    fig, axs = plt.subplots(1, 5, figsize=(18, 5))
    for ax, year in zip(axs, (1, 5, 10, 15, max(1, n // 8760)), strict=True):
        i = year * 8760
        if i <= n:
            ax.plot(reference[i], z, label="COMSOL")
            ax.plot(np.array(normalized[i], dtype=float) * sd + mu, z, label="PINO")
            ax.invert_yaxis()
            ax.set(title=f"Year {year}", xlabel="degC", ylabel="Depth (m)")
            ax.legend()
    save(fig, "annual_end_profiles")
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(display_t, reference[1 : n + 1 : stride, -1], label="COMSOL")
    ax.plot(display_t, reference[1 : n + 1 : stride, -1] + error[::stride, -1], label="PINO")
    ax.set(xlabel="Year", ylabel="Bottom temperature degC")
    ax.legend()
    save(fig, "bottom_temperature")
    for year in sorted({1, 10, max(1, n // 8760)}):
        start = (year - 1) * 8760
        end = min(year * 8760, n)
        if end <= start:
            continue
        fig, axs = plt.subplots(3, 1, figsize=(12, 8))
        for ax, j in zip(
            axs, (0, int(np.argmin(abs(z - 0.1))), int(np.argmin(abs(z - 1.5)))), strict=True
        ):
            hours = np.arange(start + 1, end + 1)
            ref = reference[start + 1 : end + 1, j]
            ax.plot(hours, ref, label="COMSOL", lw=0.6)
            ax.plot(hours, ref + error[start:end, j], label="PINO", lw=0.6)
            ax.set(title=f"Year {year}, depth {z[j]:.6f} m", ylabel="degC")
            ax.legend()
        save(fig, f"year_{year}_zoom")
    # 单份压缩归档保存预测；参考保留processed中，避免反复复制完整参考矩阵。
    with zipfile.ZipFile(
        out / "rollout_predictions.npz", "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as archive:
        with archive.open("prediction_normalized.npy", "w", force_zip64=True) as member:
            np.lib.format.write_array(member, normalized[: n + 1], allow_pickle=False)
        for name, values in [
            ("time_h", start_h + np.arange(n + 1)),
            ("depth_m", z),
            ("temperature_mean_deg_c", np.array(mu)),
            ("temperature_std_k", np.array(sd)),
        ]:
            import io

            buffer = io.BytesIO()
            np.save(buffer, values)
            archive.writestr(name + ".npy", buffer.getvalue())
    maxhour = int(np.argmax(hourly_rmse)) + 1
    delta = np.diff(hourly_rmse)
    j = int(np.argmax(delta)) + 1
    report = {
        "stage": stage,
        "start_h": start_h,
        "global_metrics": global_metrics,
        "completed_steps": n,
        "requested_steps": requested,
        "prediction_temperature_range_deg_c": [
            float(normalized[1 : n + 1].min()) * sd + mu,
            float(normalized[1 : n + 1].max()) * sd + mu,
        ],
        "reference_temperature_range_deg_c": [
            float(reference[1 : n + 1].min()),
            float(reference[1 : n + 1].max()),
        ],
        "failure": execution["failure"],
        "max_hourly_rmse_k": float(hourly_rmse.max()),
        "max_hourly_rmse_time_h": start_h + maxhour,
        "max_one_hour_rmse_rise_k": float(delta[j - 1]),
        "max_rise_time_h": start_h + j + 1,
        "year_definition_h": 8760,
        "annual_initialization": False,
        "raw_mode": True,
        "manual_acceptance": "pending",
        "asphalt_temperature_metrics": aging,
        "initial_not_in_metrics": True,
        "plot_time_stride": stride,
        "metrics_use_all_points": True,
        "high_temperature_threshold_basis": "analyst-selected descriptive 30degC; no engineering acceptance threshold",
        "normalization": execution["normalization"],
        "source_validation": "data_validation.json",
    }
    write_json(out / "rollout_evaluation.json", report)
    # 按用户定义的8760 h年考察描述性趋势，不以任意工程阈值判定合格。
    years = np.arange(1, len(aging) + 1)
    annual_global = np.array([r["rmse_k"] for r in annual if r["region"] == "global"])
    lag = 8760
    correlation = (
        float(np.corrcoef(hourly_rmse[:-lag], hourly_rmse[lag:])[0, 1]) if n > 2 * lag else None
    )
    trend = {
        "annual_global_rmse_slope_k_per_year": float(np.polyfit(years, annual_global, 1)[0])
        if len(years) > 1
        else None,
        "last5_year_global_rmse_range_k": [
            float(annual_global[-5:].min()),
            float(annual_global[-5:].max()),
        ]
        if len(years)
        else None,
        "last5_year_global_rmse_slope_k_per_year": float(
            np.polyfit(years[-5:], annual_global[-5:], 1)[0]
        )
        if len(years) >= 5
        else None,
        "hourly_rmse_lag8760_correlation": correlation,
        "interpretation": "descriptive statistics; annual forcing differs; no universal boundedness or engineering acceptance proof",
    }
    write_json(out / "stability_diagnostics.json", trend)
    phase_rows = []
    for phase in range(12):
        selected = (
            np.concatenate(
                [
                    hourly_rmse[y * 8760 + phase * 730 : y * 8760 + (phase + 1) * 730]
                    for y in range(n // 8760)
                ]
            )
            if n >= 8760
            else np.array([])
        )
        if len(selected):
            phase_rows.append(
                {
                    "phase_730h": phase + 1,
                    "rmse_of_errors_k": float(np.sqrt(np.mean(selected**2))),
                    "note": "12 equal annual phases; not calendar months",
                }
            )
    rows(out / "annual_phase_metrics.csv", phase_rows)
    timing = {
        **execution["timing"],
        "preprocessing_seconds": validation.get("preprocessing_seconds"),
        "analysis_and_save_seconds": time.perf_counter() - started,
        "COMSOL_speedup": None,
        "reason": "no actual COMSOL elapsed time record supplied",
    }
    write_json(out / "timing_report.json", timing)
    unchanged = bool(validation.get("source_files")) and all(
        file_sha256(v["path"]) == v["sha256"] for v in validation["source_files"].values()
    )
    if validation.get("source_files") and not unchanged:
        raise ValueError("原始来源变化")
    write_json(
        out / "summary.json",
        {
            "status": "complete" if n == requested else "nonfinite_failure",
            "completed_steps": n,
            "raw_sources_unchanged": unchanged if validation.get("source_files") else None,
            "global": global_metrics["global"],
            "asphalt": global_metrics["asphalt"],
            "manual_scientific_acceptance": "pending",
        },
    )
    lines = [
        f"# {stage} {n // 8760}年raw自主递推报告",
        "",
        f"实际完成{n}/{requested}步，真实起点{start_h} h。首次非有限事件 {execution['failure']}。",
        "按数据清单的逐时物理时间，按8760 h分年。原舍入时间标签保留。连续状态只用初始一次COMSOL温度，块间传递预测。",
        "",
        "| 区域 | RMSE K | MAE K | Bias K | 最大绝对误差 K | P95 K | P99 K |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for region, v in global_metrics.items():
        lines.append(
            "| "
            + region
            + " | "
            + " | ".join(
                f"{v[k]:.6g}"
                for k in (
                    "rmse_k",
                    "mae_k",
                    "bias_k",
                    "max_absolute_k",
                    "p95_absolute_k",
                    "p99_absolute_k",
                )
            )
            + " |"
        )
    lines += [
        "",
        "## 分年误差",
        "",
        "| 年 | 独立全场RMSE K | 累计全场RMSE K | 独立面层RMSE K | 全场Bias K |",
        "|---|---:|---:|---:|---:|",
    ]
    for year in range(1, n // 8760 + 1):
        g = next(r for r in annual if r["year"] == year and r["region"] == "global")
        a = next(r for r in annual if r["year"] == year and r["region"] == "asphalt")
        lines.append(
            f"| {year} | {g['rmse_k']:.6g} | {g['cumulative_rmse_k']:.6g} | {a['rmse_k']:.6g} | {g['bias_k']:.6g} |"
        )
    lines += [
        "",
        f"最大全场逐时RMSE {report['max_hourly_rmse_k']:.6g} K，时刻{start_h + maxhour} h。最大单小时RMSE上升{report['max_one_hour_rmse_rise_k']:.6g} K，时刻{start_h + j + 1} h。",
        f"递推墙钟时间{timing['rollout_wall_seconds']:.6g} s，平均纯模型前向{timing['mean_step_forward_seconds']:.6g} s/步，GPU {timing['gpu']}。无COMSOL实际求解计时，不计算加速比。",
        "高温按参考面层温度≥30℃做描述性分组，日温差按起点后的连续24 h块计算，非自然日。逐年极值误差与对应阈值样本数见aging_temperature_metrics.csv。",
        "全部定量统计使用完整时空数据。图表仅降采样显示，短时峰值请以time_metrics.csv为准。年度与累计指标见annual_metrics.csv、horizon_metrics.csv。",
        "新来源结构/物性/恒底温13℃/连续求解依据为既有验证记录，未读取原COMSOL求解配置。未据此推断各年气象独立。",
        "工程误差容许阈值未给定，不能据完整执行或有限误差判定科研/工程精度通过。全年初期包含训练工况相同气象，需结合独立时段看待泛化。当前冻结测试不据结果调参。",
        "",
        "## 图表",
        "",
    ]
    lines += [f"![{p.stem}](figures/{p.name})" for p in sorted(figures.glob("*.png"))]
    (out / "REPORT.md").write_text("\n\n".join(lines), encoding="utf8")
    print(
        json.dumps(
            {
                "global": global_metrics["global"],
                "asphalt": global_metrics["asphalt"],
                "report": str(out / "REPORT.md"),
            },
            ensure_ascii=True,
        ),
        flush=True,
    )
