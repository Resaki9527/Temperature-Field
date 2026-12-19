"""COMSOL 温度导出检查、横向统计和深度线性插值。

坐标单位 m，温度 degC，温差 K。时间单位必须从导出设置确认。
公式 z = surface_y_m - Y；横向温差 = max_x(T) - min_x(T)。
均值为节点算术平均，不是有限元积分意义的面积/体积加权平均。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree

Array = NDArray[np.float64]
LAYER_NAMES = np.array(["SMA", "AC", "base", "subbase", "subgrade"])
INTERFACES_M = np.array([0.0, 0.04, 0.18, 0.54, 0.74, 3.74])
INTERFACE_NAMES = np.array(["surface", "SMA/AC", "AC/base", "base/subbase",
                            "subbase/subgrade", "bottom"])
TIME_PATTERN = re.compile(r"T\s*\(([^)]+)\)\s*@\s*t\s*=\s*"
                          r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")


@dataclass
class TemperatureExport:
    """坐标 (node,2)，时间 (time,)，温度 (node,time)，原表头。"""

    coordinates_m: Array
    time: Array
    temperature_deg_c: Array
    headers: list[str]
    metadata: dict[str, Any]


def read_temperature_txt(path: str | Path, *, time_unit: str = "unknown",
                         encoding: str = "utf-8-sig") -> TemperatureExport:
    """读取已验证的空白分隔 COMSOL 2D TXT 格式，拒绝歧义表头。

    支持 % 注释、X Y 坐标、重复的 T (degC) @ t=... 表头。
    不自动推断时间单位、不排序时间、不丢弃额外时刻。
    非有限温度保留给质量报告；非有限坐标/时间在后续处理前拒绝。
    """
    path = Path(path)
    headers: list[str] = []
    with path.open(encoding=encoding) as stream:
        for line in stream:
            if not line.strip():
                continue
            if not line.lstrip().startswith("%"):
                break
            headers.append(line.strip())
    candidates = [h for h in headers if re.match(r"%\s*X\s+Y\s+", h)]
    if len(candidates) != 1:
        raise ValueError("需要唯一的 % X Y 温度列标题；不支持网格 .mphtxt 作为温度文件")
    column_header = candidates[0]
    matches = list(TIME_PATTERN.finditer(column_header))
    if not matches:
        raise ValueError("没有解析到 T (degC) @ t=... 列")
    remaining = TIME_PATTERN.sub("", re.sub(r"^%\s*X\s+Y\s+", "", column_header))
    if remaining.strip():
        raise ValueError(f"表头含有未识别列或时间单位表达式：{remaining[:160]}")
    if {m.group(1).strip() for m in matches} != {"degC"}:
        raise ValueError("当前读取器只接受已明确标注的 degC 温度")
    fields = {}
    for header in headers:
        match = re.match(r"%\s*([^:]+):\s*(.*)", header)
        if match:
            fields[match.group(1).strip()] = match.group(2).strip()
    if fields.get("Length unit") != "m":
        raise ValueError("坐标单位必须明确为 m")
    if fields.get("Dimension") != "2":
        raise ValueError("当前只支持二维坐标导出")
    time = np.array([float(m.group(2)) for m in matches])
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("时间必须有限且严格递增，不能有重复时刻")
    values = np.loadtxt(path, comments="%", encoding=encoding, ndmin=2)
    if values.shape[1] != time.size + 2:
        raise ValueError(f"数值列数 {values.shape[1]} 与表头时间数 {time.size} 不匹配")
    for key, actual in (("Nodes", values.shape[0]), ("Expressions", time.size)):
        if key in fields and int(fields[key]) != actual:
            raise ValueError(f"{key} 声明与实际数值不符")
    return TemperatureExport(values[:, :2], time, values[:, 2:], headers,
                             {"header_fields": fields, "time_unit": time_unit,
                              "time_unit_source": "user_confirmed" if time_unit != "unknown" else "unconfirmed",
                              "encoding": encoding, "source": str(path.resolve())})


def quality_report(data: TemperatureExport, tolerance_m: float = 1e-8) -> dict[str, Any]:
    """报告形状、非有限数和容差内重复坐标；不删除或修复节点。"""
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("坐标容差必须是正的有限数（m）")
    xy, temp = data.coordinates_m, data.temperature_deg_c
    finite_xy = np.isfinite(xy).all()
    pairs = sorted(cKDTree(xy).query_pairs(tolerance_m, p=np.inf)) if finite_xy else []
    finite_temp = np.isfinite(temp)
    valid = temp[finite_temp]
    report: dict[str, Any] = {
        "node_count": len(xy), "time_count": len(data.time),
        "temperature_shape_node_time": list(temp.shape),
        "coordinate_nan_count": int(np.isnan(xy).sum()),
        "coordinate_inf_count": int(np.isinf(xy).sum()),
        "temperature_nan_count": int(np.isnan(temp).sum()),
        "temperature_inf_count": int(np.isinf(temp).sum()),
        "duplicate_coordinate_pair_count": len(pairs),
        "duplicate_coordinate_pairs_first_20_zero_based": pairs[:20],
        "coordinate_tolerance_m": tolerance_m,
        "temperature_min_degC": float(valid.min()) if valid.size else None,
        "temperature_max_degC": float(valid.max()) if valid.size else None,
        "time_start": float(data.time[0]), "time_end": float(data.time[-1]),
        "time_step_min": float(np.diff(data.time).min()) if len(data.time) > 1 else None,
        "time_step_max": float(np.diff(data.time).max()) if len(data.time) > 1 else None,
        "time_unit": data.metadata["time_unit"],
    }
    for kind, func in (("min", np.argmin), ("max", np.argmax)):
        if valid.size:
            masked = np.where(finite_temp, temp, np.inf if kind == "min" else -np.inf)
            node, time_index = np.unravel_index(func(masked), temp.shape)
            report[f"temperature_{kind}_location"] = {
                "node_index": int(node), "x_m": float(xy[node, 0]) if finite_xy else None,
                "y_m": float(xy[node, 1]) if finite_xy else None,
                "time": float(data.time[time_index])}
    report["valid"] = bool(finite_xy and finite_temp.all() and not pairs)
    return report


def group_nodes(coordinates_m: Array, *, tolerance_m: float = 1e-8,
                expected_depths: int = 171, expected_lateral: int = 9,
                surface_y_m: float = 0.18) -> tuple[Array, NDArray[np.int64]]:
    """按 Y 容差分组、深度升序排列、组内按 X 排序，返回 depth 和原节点索引。

    每组的 Y 跨度不超过 tolerance_m；拒绝链式聚类造成的歧义分组。
    验证每层节点数与 X 可区分性；允许不同深度的内部 X 网格不同。
    绝不按原节点顺序 reshape。
    """
    xy = np.asarray(coordinates_m, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("坐标必须是有限的 (node,2) 数组")
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("坐标容差必须是正的有限数")
    if cKDTree(xy).query_pairs(tolerance_m, p=np.inf):
        raise ValueError("发现容差内重复坐标")
    order = np.argsort(-xy[:, 1], kind="stable")
    groups: list[list[int]] = []
    for index in order:
        if not groups or abs(xy[index, 1] - xy[groups[-1][0], 1]) > tolerance_m:
            if groups and abs(xy[index, 1] - xy[groups[-1][-1], 1]) <= tolerance_m:
                raise ValueError("Y 分组在当前容差下有歧义，请检查容差和网格")
            groups.append([int(index)])
        else:
            groups[-1].append(int(index))
    counts = [len(g) for g in groups]
    if len(groups) != expected_depths or any(n != expected_lateral for n in counts):
        raise ValueError(f"实际深度数 {len(groups)}，各深度节点数 {counts}；"
                         f"期望 {expected_depths}×{expected_lateral}")
    indices = np.array([sorted(g, key=lambda i: xy[i, 0]) for g in groups], dtype=np.int64)
    x = xy[indices, 0]
    if np.any(np.diff(x, axis=1) <= tolerance_m):
        raise ValueError("组内 X 节点无法在当前容差下区分")
    depth = surface_y_m - xy[indices, 1].mean(axis=1)
    if np.any(np.diff(depth) <= tolerance_m):
        raise ValueError("深度必须严格递增")
    if abs(depth[0]) > tolerance_m or abs(depth[-1] - INTERFACES_M[-1]) > tolerance_m:
        raise ValueError("网格未覆盖用户指定的路表或底部，禁止外推")
    depth[0], depth[-1] = 0.0, INTERFACES_M[-1]
    return depth, indices


def layer_labels(depth_m: Array, *, tolerance_m: float = 1e-8) -> dict[str, NDArray]:
    """标记层与界面；界面节点归入较深层，同时保留独立界面标记。"""
    depth = np.asarray(depth_m, dtype=float).copy()
    if not np.isfinite(depth).all() or np.any(depth < -tolerance_m) or np.any(depth > 3.74 + tolerance_m):
        raise ValueError("深度超出结构范围 [0,3.74] m")
    interface_id = np.full(depth.shape, -1, dtype=np.int64)
    for index, boundary in enumerate(INTERFACES_M):
        close = np.isclose(depth, boundary, rtol=0, atol=tolerance_m)
        interface_id[close] = index
        depth[close] = boundary
    layer_id = np.clip(np.searchsorted(INTERFACES_M[1:], depth, side="right"), 0, 4)
    return {"layer_id": layer_id, "layer_name": LAYER_NAMES[layer_id],
            "interface_id": interface_id, "is_interface": interface_id >= 0,
            "asphalt_mask": (depth >= 0) & (depth <= 0.18)}


def summarize(values: Array) -> dict[str, float]:
    """有限数组的均值、最大值、95% 分位数，单位由调用处注明。"""
    return {"mean": float(np.mean(values)), "max": float(np.max(values)),
            "p95": float(np.quantile(values, 0.95))}


def lateral_statistics(data: TemperatureExport, indices: NDArray[np.int64],
                       depth_m: Array, *, screening_threshold_k: float = 0.1,
                       tolerance_m: float = 1e-8) -> tuple[dict[str, Array], dict[str, Any]]:
    """统计每个时间/深度的横向分布及端点偏差，不默认可以降维。

    temperature_mean/max/p95 在横向节点上计算；spread 的汇总在时间/深度上计算。
    筛查阈值只是可配置的初步误差标准，不代表物理模型精度认证。
    """
    if not np.isfinite(screening_threshold_k) or screening_threshold_k < 0:
        raise ValueError("横向筛查阈值必须为非负有限数，单位 K")
    cube = data.temperature_deg_c[indices].transpose(2, 0, 1)
    if not np.isfinite(cube).all():
        raise ValueError("温度含 NaN 或 Inf，不能执行横向统计和降维")
    mean = cube.mean(axis=2)
    maximum = cube.max(axis=2)
    spread = maximum - cube.min(axis=2)
    left = cube[:, :, 0] - mean
    right = cube[:, :, -1] - mean
    arrays = {"temperature_mean": mean, "temperature_max": maximum,
              "temperature_p95": np.quantile(cube, 0.95, axis=2),
              "lateral_spread": spread, "left_minus_mean": left,
              "right_minus_mean": right}
    asphalt = layer_labels(depth_m, tolerance_m=tolerance_m)["asphalt_mask"]
    report: dict[str, Any] = {"difference_unit": "K", "temperature_unit": "degC",
        "mean_method": "equal_weight_node_arithmetic_mean",
        "asphalt_definition": "0 <= depth_m <= 0.18 (including bottom interface)",
        "screening_threshold_K": screening_threshold_k,
        "screening_is_provisional": True,
        "per_depth": {"depth_m": depth_m.tolist(),
                      "spread_mean_K": spread.mean(axis=0).tolist(),
                      "spread_max_K": spread.max(axis=0).tolist(),
                      "spread_p95_K": np.quantile(spread, 0.95, axis=0).tolist()}}
    for label, mask in (("all", np.ones(len(depth_m), dtype=bool)), ("asphalt", asphalt)):
        report[label] = {"depth_count": int(mask.sum()),
                         "spread_K": summarize(spread[:, mask]),
                         "left_absolute_deviation_K": summarize(np.abs(left[:, mask])),
                         "right_absolute_deviation_K": summarize(np.abs(right[:, mask])),
                         "left_signed_mean_K": float(left[:, mask].mean()),
                         "right_signed_mean_K": float(right[:, mask].mean()),
                         "fraction_spread_above_threshold": float((spread[:, mask] > screening_threshold_k).mean())}
    for label, difference in (("left", left), ("right", right)):
        report["per_depth"][f"{label}_absolute_mean_K"] = np.abs(difference).mean(axis=0).tolist()
        report["per_depth"][f"{label}_absolute_max_K"] = np.abs(difference).max(axis=0).tolist()
        report["per_depth"][f"{label}_absolute_p95_K"] = np.quantile(np.abs(difference), 0.95, axis=0).tolist()
    report["passes_provisional_screen"] = bool(spread.max() <= screening_threshold_k)
    report["decision"] = ("横向温差满足暂定阈值，可将算术平均作为一维候选数据；仍需结合目标误差判断。"
                          if report["passes_provisional_screen"] else
                          "横向温差超过暂定阈值；输出仅为平均降维候选，不能宣称一维近似已验证。")
    return arrays, report


def interpolate_uniform(depth_m: Array, temperature_deg_c: Array,
                        n_points: int = 512) -> tuple[Array, Array, dict[str, Any]]:
    """在原深度闭区间内做一维分段线性插值，数组均为 (time,depth)。

    误差包括原网格→均匀网格→原网格的往返偏差，以及原节点内部留一法偏差。
    两者是数值诊断，不是相对于真实连续温度场的误差估计；无边界外推。
    """
    depth, temp = np.asarray(depth_m, dtype=float), np.asarray(temperature_deg_c, dtype=float)
    if depth.ndim != 1 or len(depth) < 3 or not np.isfinite(depth).all() or np.any(np.diff(depth) <= 0):
        raise ValueError("原深度必须为至少三个有限、严格递增的节点")
    if temp.ndim != 2 or temp.shape[1] != len(depth) or not np.isfinite(temp).all():
        raise ValueError("温度必须是有限的 (time,depth) 数组")
    if not isinstance(n_points, (int, np.integer)) or isinstance(n_points, bool) or n_points < 3:
        raise ValueError("均匀网格点数必须是至少为3的整数")
    grid = np.linspace(depth[0], depth[-1], n_points)
    interpolated = interp1d(depth, temp, axis=1, kind="linear", bounds_error=True)(grid)
    back = interp1d(grid, interpolated, axis=1, kind="linear", bounds_error=True)(depth)
    weight = (depth[1:-1] - depth[:-2]) / (depth[2:] - depth[:-2])
    leave_one_out = temp[:, :-2] + (temp[:, 2:] - temp[:, :-2]) * weight
    report = {"method": "piecewise_linear", "n_points": int(n_points),
              "spacing_m": float(grid[1] - grid[0]), "extrapolation": False,
              "roundtrip_absolute_error_K": summarize(np.abs(back - temp)),
              "roundtrip_rmse_K": float(np.sqrt(np.mean((back - temp) ** 2))),
              "interior_leave_one_depth_out_absolute_error_K": summarize(np.abs(leave_one_out - temp[:, 1:-1])),
              "surface_error_K": float(np.max(np.abs(interpolated[:, 0] - temp[:, 0]))),
              "bottom_error_K": float(np.max(np.abs(interpolated[:, -1] - temp[:, -1]))),
              "original_interface_distance_to_grid_m": [float(np.min(np.abs(grid - b))) for b in INTERFACES_M],
              "warning": "均匀网格不保证命中内部层界面；往返与留一偏差不等于真实物理误差。"}
    return grid, interpolated, report


def _check_output_file(path: Path, *, overwrite: bool) -> None:
    """检查目标文件；原始目录、链接目标和目录不允许作为覆盖目标。"""
    if "raw" in {part.lower() for part in path.resolve().parts}:
        raise ValueError(f"不得写入 raw 原始数据目录：{path}")
    if path.is_symlink():
        raise ValueError(f"不允许写入符号链接目标：{path}")
    if path.exists():
        if not path.is_file():
            raise IsADirectoryError(f"目标输出路径不是普通文件：{path}")
        if not overwrite:
            raise FileExistsError(f"目标输出文件已存在：{path}；默认拒绝覆盖。"
                                  "如需覆盖本次目标文件，请显式指定 --overwrite。")
        if path.stat().st_nlink > 1:
            raise ValueError(f"不允许覆盖具有硬链接的文件，以免改动原始数据：{path}")


@contextmanager
def _open_output(path: Path, *, overwrite: bool = False, binary: bool = True):
    """按显式覆盖策略打开单个输出文件；不删除目录或其他文件。"""
    _check_output_file(path, overwrite=overwrite)
    mode = ("w" if overwrite else "x") + ("b" if binary else "")
    try:
        with path.open(mode, **({} if binary else {"encoding": "utf-8"})) as stream:
            yield stream
    except FileExistsError as error:
        raise FileExistsError(f"目标输出文件已存在：{path}；如需覆盖请指定 --overwrite。") from error


def save_temperature_npz(path: str | Path, depth_m: Array, time: Array,
                         temperature_deg_c: Array, metadata: dict[str, Any],
                         *, tolerance_m: float = 1e-8, overwrite: bool = False) -> None:
    """保存 NPZ，默认拒绝覆盖；包含单位、层标记和元数据，无 pickle 对象。"""
    path = Path(path)
    if temperature_deg_c.shape != (len(time), len(depth_m)):
        raise ValueError("保存温度数组必须是 (time,depth)")
    labels = layer_labels(depth_m, tolerance_m=tolerance_m)
    with _open_output(path, overwrite=overwrite) as stream:
        np.savez_compressed(stream, depth=depth_m, time=time, temperature=temperature_deg_c,
                            depth_unit=np.array("m"), time_unit=np.array(metadata["time_unit"]),
                            temperature_unit=np.array("degC"), array_axes=np.array(["time", "depth"]),
                            interface_depths_m=INTERFACES_M, interface_names=INTERFACE_NAMES,
                            layer_names=LAYER_NAMES,
                            metadata_json=np.array(json.dumps(metadata, ensure_ascii=False, allow_nan=False)),
                            **labels)


def write_json(path: Path, report: dict[str, Any], *, overwrite: bool = False) -> None:
    """保存中文 JSON；仅显式允许时覆盖旧报告。"""
    with _open_output(path, overwrite=overwrite, binary=False) as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)


def plot_diagnostics(output: Path, data: TemperatureExport, depth: Array,
                     indices: NDArray[np.int64], lateral: dict[str, Array],
                     interpolated: dict[int, tuple[Array, Array]], *, overwrite: bool = False) -> None:
    """生成带单位的节点图、全年曲线、温差分布和插值对比，不调用交互后端。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    def figure():
        fig = Figure(figsize=(10, 6), layout="constrained")
        FigureCanvasAgg(fig)
        return fig

    def save(fig, name):
        with _open_output(output / name, overwrite=overwrite) as stream:
            fig.savefig(stream, format="png", dpi=160)

    fig = figure()
    ax = fig.subplots()
    ax.scatter(data.coordinates_m[:, 0], 0.18 - data.coordinates_m[:, 1], s=5)
    for boundary in INTERFACES_M:
        ax.axhline(boundary, color="gray", linewidth=0.5)
    ax.set(xlabel="X (m)", ylabel="Depth (m)", title="Exported spatial nodes (axes scaled independently)")
    ax.invert_yaxis()
    save(fig, "nodes.png")

    mean, time = lateral["temperature_mean"], data.time
    time_label = f"Time ({data.metadata['time_unit']})"
    fig = figure()
    ax = fig.subplots()
    for target in INTERFACES_M:
        j = int(np.argmin(np.abs(depth - target)))
        ax.plot(time, mean[:, j], linewidth=0.65, label=f"z={depth[j]:.3f} m")
    ax.set(xlabel=time_label, ylabel="Lateral mean temperature (degC)", title="Full exported time series")
    ax.legend()
    save(fig, "temperature_series.png")

    fig = figure()
    axes = fig.subplots(1, 2)
    mesh = axes[0].pcolormesh(time, depth, lateral["lateral_spread"].T, shading="auto", rasterized=True)
    fig.colorbar(mesh, ax=axes[0], label="Lateral max-min (K)")
    axes[0].set(xlabel=time_label, ylabel="Depth (m)")
    axes[0].invert_yaxis()
    spread = lateral["lateral_spread"]
    for values, label in ((spread.mean(axis=0), "Time mean"), (spread.max(axis=0), "Time max"),
                          (np.quantile(spread, .95, axis=0), "Time p95")):
        axes[1].plot(values, depth, label=label)
    axes[1].set(xlabel="Lateral max-min (K)", ylabel="Depth (m)")
    axes[1].invert_yaxis()
    axes[1].legend()
    save(fig, "lateral_spread.png")

    fig = figure()
    axes = fig.subplots(1, 2)
    selected = sorted(set([0, int(np.argmax(mean[:, 0])), int(np.argmin(mean[:, 0]))]))
    for i in selected:
        line, = axes[0].plot(mean[i], depth, "o", markersize=2, label=f"Original t={time[i]:g}")
        for n, (grid, temp) in interpolated.items():
            axes[0].plot(temp[i], grid, linewidth=.6, alpha=.6, color=line.get_color(), label=f"{n} t={time[i]:g}")
    axes[0].set(xlabel="Temperature (degC)", ylabel="Depth (m)")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=6)
    for n, (grid, temp) in interpolated.items():
        back = interp1d(grid, temp, axis=1, bounds_error=True)(depth)
        axes[1].plot(np.max(np.abs(back - mean), axis=0), depth, label=f"{n} points")
    axes[1].set(xlabel="Maximum roundtrip error over time (K)", ylabel="Depth (m)")
    axes[1].invert_yaxis()
    axes[1].legend()
    save(fig, "interpolation_comparison.png")


def run_preprocessing(source: Path, output: Path, *, time_unit: str = "unknown",
                      grid_sizes: tuple[int, ...] = (256, 512, 1024),
                      tolerance_m: float = 1e-8, screening_threshold_k: float = .1,
                      expected_depths: int = 171, expected_lateral: int = 9,
                      encoding: str = "utf-8-sig", overwrite: bool = False) -> dict[str, Any]:
    """允许复用输出目录，先报告质量和横向偏差，再保存候选降维结果。

    失败时保留已写的检查报告供排错。输入源只读，不写入原始目录。
    """
    output, source = Path(output), Path(source)
    if not grid_sizes or len(set(grid_sizes)) != len(grid_sizes):
        raise ValueError("网格点数不可为空或重复")
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 3 for n in grid_sizes):
        raise ValueError("每个均匀网格至少需要3个节点")
    if "raw" in {part.lower() for part in output.resolve().parts}:
        raise ValueError("输出不能位于 raw 原始数据目录内")
    output_names = ["quality_report.json", "lateral_report_before_reduction.json",
                    "original_depth_mean.npz", "lateral_diagnostics.npz",
                    *[f"uniform_{n}.npz" for n in grid_sizes], "nodes.png",
                    "temperature_series.png", "lateral_spread.png",
                    "interpolation_comparison.png", "report.json"]
    # 在写入任何结果前检查所有常规目标，避免后期发现同名文件时已有部分新结果。
    for name in [*output_names, "structure_failure.json"]:
        target = output / name
        if target.resolve() == source.resolve() or (
            target.exists() and source.exists() and target.samefile(source)
        ):
            raise ValueError(f"输出目标与原始输入是同一文件，禁止覆盖：{target}")
        if name != "structure_failure.json":
            _check_output_file(target, overwrite=overwrite)
    data = read_temperature_txt(source, time_unit=time_unit, encoding=encoding)
    report: dict[str, Any] = {"quality": quality_report(data, tolerance_m),
                              "source_metadata": data.metadata,
                              "expected_time_description": "用户初始描述 0..8760，实际表头优先，保留全部时刻"}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "quality_report.json", report, overwrite=overwrite)
    if not report["quality"]["valid"]:
        raise ValueError(f"数据质量检查失败，见 {output / 'quality_report.json'}")
    try:
        depth, indices = group_nodes(data.coordinates_m, tolerance_m=tolerance_m,
                                     expected_depths=expected_depths, expected_lateral=expected_lateral)
    except ValueError as error:
        write_json(output / "structure_failure.json", {"error": str(error)}, overwrite=overwrite)
        raise
    lateral, stats = lateral_statistics(data, indices, depth,
                                        screening_threshold_k=screening_threshold_k, tolerance_m=tolerance_m)
    report["structure"] = {"depth_count": len(depth), "lateral_count": indices.shape[1],
        "surface_x_positions_m": data.coordinates_m[indices[0], 0].tolist(),
        "x_grid_identical_across_depths": bool(np.allclose(data.coordinates_m[indices, 0], data.coordinates_m[indices[0], 0], rtol=0, atol=tolerance_m)),
        "maximum_x_deviation_from_surface_grid_m": float(np.max(np.abs(data.coordinates_m[indices, 0] - data.coordinates_m[indices[0], 0]))),
        "x_extent_m": [float(data.coordinates_m[:, 0].min()), float(data.coordinates_m[:, 0].max())],
        "minimum_depth_spacing_m": float(np.diff(depth).min()),
        "maximum_within_group_y_span_m": float(np.ptp(data.coordinates_m[indices, 1], axis=1).max()),
        "interface_node_counts": [int(np.isclose(depth, b, rtol=0, atol=tolerance_m).sum()) for b in INTERFACES_M]}
    report["lateral"] = stats
    write_json(output / "lateral_report_before_reduction.json", report, overwrite=overwrite)
    print(json.dumps({"quality": report["quality"], "structure": report["structure"],
                      "all_lateral": stats["all"], "asphalt_lateral": stats["asphalt"],
                      "decision": stats["decision"]}, ensure_ascii=True, indent=2), flush=True)
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {**data.metadata, "source_sha256": digest, "source_size_bytes": source.stat().st_size,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "surface_y_m": .18, "bottom_y_m": -3.56, "depth_formula": "z = 0.18 - Y",
        "coordinate_tolerance_m": tolerance_m, "reduction": "equal_weight_lateral_node_mean",
        "lateral_screen_passed": stats["passes_provisional_screen"],
        "screening_threshold_K": screening_threshold_k, "screening_is_provisional": True,
        "interface_assignment": "deeper layer; surface and bottom clamped; interface_id marks boundaries",
        "source_header_lines": data.headers}
    save_temperature_npz(output / "original_depth_mean.npz", depth, data.time,
                         lateral["temperature_mean"], {**metadata, "grid": "original_depth"},
                         tolerance_m=tolerance_m, overwrite=overwrite)
    with _open_output(output / "lateral_diagnostics.npz", overwrite=overwrite) as stream:
        np.savez_compressed(stream, depth=depth, time=data.time, node_indices=indices,
            x_coordinates=data.coordinates_m[indices, 0], depth_unit=np.array("m"),
            time_unit=np.array(time_unit), temperature_unit=np.array("degC"),
            difference_unit=np.array("K"), array_axes=np.array(["time", "depth"]), **lateral)
    report["interpolation"] = {}
    interpolated = {}
    for n in grid_sizes:
        grid, temp, error = interpolate_uniform(depth, lateral["temperature_mean"], n)
        report["interpolation"][str(n)] = error
        save_temperature_npz(output / f"uniform_{n}.npz", grid, data.time, temp,
                             {**metadata, "grid": "uniform", "interpolation": error},
                             tolerance_m=tolerance_m, overwrite=overwrite)
        interpolated[n] = (grid, temp)
    plot_diagnostics(output, data, depth, indices, lateral, interpolated, overwrite=overwrite)
    report["provenance"] = {"source_sha256": digest, "numpy_version": np.__version__}
    report["output_files"] = sorted(output_names)
    write_json(output / "report.json", report, overwrite=overwrite)
    return report


def main() -> None:
    """命令行入口；默认拒绝覆盖目标文件，可显式使用 --overwrite。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖本次目标输出文件；保留目录中的其他文件，原始数据始终只读")
    parser.add_argument("--time-unit", choices=["unknown", "h", "s"], default="unknown")
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--coordinate-tolerance-m", type=float, default=1e-8)
    parser.add_argument("--screening-threshold-k", type=float, default=.1)
    parser.add_argument("--expected-depths", type=int, default=171)
    parser.add_argument("--expected-lateral", type=int, default=9)
    parser.add_argument("--encoding", default="utf-8-sig")
    args = parser.parse_args()
    run_preprocessing(args.source, args.output, time_unit=args.time_unit,
        grid_sizes=tuple(args.grid_sizes), tolerance_m=args.coordinate_tolerance_m,
        screening_threshold_k=args.screening_threshold_k,
        expected_depths=args.expected_depths, expected_lateral=args.expected_lateral,
        encoding=args.encoding, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
