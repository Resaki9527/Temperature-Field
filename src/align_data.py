"""按COMSOL全局计算验证的物理时间映射对齐气象数据，保留温度原时间轴。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.process_weather import ASSUMED_UNITS, CSV_COLUMNS, WEATHER_FILES


WEATHER_NAMES = tuple(WEATHER_FILES)
ADDED_FIELDS = {*(WEATHER_NAMES), *(f"{name}_unit" for name in WEATHER_NAMES),
                "weather_time_index", "weather_units_confirmed", "alignment_metadata_json"}
CONFIRMATION_SOURCE = "用户提供COMSOL全局计算Tair(t)、Uwind(t)、Qsolar(t)在0～4 h的实际验证结果"
COMSOL_VERIFICATION = {
    "time_h": [0, 1, 2, 3, 4],
    "air_temperature_K": [278.19, 278.19, 279.44, 283.91, 284.00],
    "wind_speed_m_s": [0.80000, 0.80000, 0.80957, 1.5772, 2.3742],
    "solar_radiation_W_m2": [78.098, 78.098, 225.94, 346.51, 450.70],
    "note": "原始COMSOL表格为显示舍入值；数据集继续保存CSV中的degC气温和原数值精度",
}


def read_weather_csv(path: str | Path) -> tuple[NDArray[np.int64], dict[str, NDArray[np.float64]]]:
    """读取(record,4) CSV，返回原编号和三个(record,)数组；不转换单位。

    CSV不被改写。统一数据集的新增气象值使用float64；原始文本精度仍由CSV保留。
    """
    indices: list[int] = []
    values: list[list[float]] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != list(CSV_COLUMNS):
            raise ValueError(f"CSV列名及顺序必须是{CSV_COLUMNS}")
        for line_number, row in enumerate(reader, start=2):
            if len(row) != 4 or any(not field.strip() for field in row):
                raise ValueError(f"CSV第{line_number}行有缺失值或列数不为4")
            if not row[0].isascii() or not row[0].isdigit():
                raise ValueError(f"CSV第{line_number}行的时间编号不是整数")
            indices.append(int(row[0]))
            try:
                values.append([float(field) for field in row[1:]])
            except ValueError as error:
                raise ValueError(f"CSV第{line_number}行包含非数值气象数据") from error
    if len(indices) < 2:
        raise ValueError("气象数据至少需要两条记录")
    if len(set(indices)) != len(indices):
        raise ValueError("气象数据存在重复时间编号")
    if indices != list(range(1, len(indices) + 1)):
        raise ValueError("气象时间编号必须按原顺序连续为1…N，不允许排序或补齐")
    matrix = np.array(values, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("气象数据包含NaN或Inf")
    return np.array(indices, dtype=np.int64), {name: matrix[:, j] for j, name in enumerate(WEATHER_NAMES)}


def read_temperature_npz(path: str | Path, grid_size: int) -> dict[str, NDArray]:
    """读取并检查全部NPZ字段；temperature为(time,depth)，不改动字段或元数据。"""
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    required = {"temperature", "time", "depth", "time_unit", "depth_unit", "temperature_unit",
                "array_axes", "metadata_json"}
    if not required.issubset(arrays):
        raise ValueError(f"温度NPZ缺少字段：{sorted(required - arrays.keys())}")
    if ADDED_FIELDS.intersection(arrays):
        raise ValueError("源NPZ已含气象/对齐字段，禁止覆盖原字段或重复构建")
    for name, array in arrays.items():
        if array.dtype.kind in "fc" and not np.isfinite(array).all():
            raise ValueError(f"温度NPZ字段{name}包含NaN或Inf")
    time, depth, temperature = (arrays[name] for name in ("time", "depth", "temperature"))
    for name, array in (("time", time), ("depth", depth)):
        if array.dtype.kind not in "fiu" or array.ndim != 1 or len(array) < 2 or np.any(np.diff(array.astype(float)) <= 0):
            raise ValueError(f"温度NPZ的{name}必须为严格递增的一维有限数值数组")
    if temperature.dtype.kind not in "fiu" or temperature.shape != (len(time), len(depth)) or len(depth) != grid_size:
        raise ValueError(f"温度维度应为(time,{grid_size})且匹配time和depth")
    if arrays["array_axes"].tolist() != ["time", "depth"]:
        raise ValueError("温度数组轴顺序必须明确为(time,depth)")
    for name in ("time_unit", "depth_unit", "temperature_unit"):
        if arrays[name].shape != () or not str(arrays[name].item()).strip() or arrays[name].item() == "unknown":
            raise ValueError(f"温度NPZ字段{name}的单位未明确")
    if arrays["metadata_json"].shape != () or not isinstance(json.loads(arrays["metadata_json"].item()), dict):
        raise ValueError("原温度metadata_json必须是JSON字典标量")
    return arrays


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def align_weather_by_time(time_h: NDArray, weather_indices: NDArray,
                           weather: dict[str, NDArray]) -> tuple[NDArray[np.int64], dict[str, NDArray]]:
    """按已验证规则查找原始编号：0 h→1，整数h>=1→同号记录。

    time_h单位h，须从0开始连续且无重复；拒绝非整数时刻、缺失编号及负时间。
    以编号字典查找源行，不通过温度行位置或简单数组平移建立映射。
    仅0 h复制编号1，非整数时刻的内部插值方式未确认，不执行额外插值或外推。
    """
    time_h = np.asarray(time_h)
    indices = np.asarray(weather_indices)
    if time_h.ndim != 1 or len(time_h) < 2 or not np.isfinite(time_h).all() or not np.array_equal(
        time_h, np.arange(len(time_h))
    ):
        raise ValueError("仿真时间必须是从0开始连续、无重复的整数小时；不允许未确认的内部插值")
    if time_h[-1] > 8761:
        raise ValueError("已确认映射仅覆盖0…8761 h，禁止使用8762号记录或扩展验证范围")
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(set(indices.tolist())) != len(indices):
        raise ValueError("原始气象编号必须是一维整数数组且无重复")
    lookup = {int(index): row for row, index in enumerate(indices)}
    used_indices = np.maximum(time_h, 1).astype(np.int64)
    missing = sorted(set(used_indices.tolist()) - lookup.keys())
    if missing:
        raise ValueError(f"缺少仿真物理时间对应的原始气象编号：{missing[:10]}；禁止额外外推")
    positions = np.array([lookup[int(index)] for index in used_indices], dtype=np.int64)
    aligned = {}
    for name in WEATHER_NAMES:
        values = np.asarray(weather[name])
        if values.shape != indices.shape or not np.isfinite(values).all():
            raise ValueError(f"气象变量{name}维度不匹配或包含NaN/Inf")
        aligned[name] = values[positions].copy()
    return used_indices, aligned


def _check_outputs(targets: list[Path], sources: list[Path], *, overwrite: bool) -> None:
    for path in targets:
        if "raw" in {part.lower() for part in path.resolve().parts}:
            raise ValueError(f"禁止向raw原始数据目录写入：{path}")
        if path.is_symlink():
            raise ValueError(f"禁止写入符号链接目标：{path}")
        for source in sources:
            if path.resolve() == source.resolve() or (path.exists() and path.samefile(source)):
                raise ValueError(f"目标与源数据为同一文件，禁止覆盖：{path}")
        if path.exists():
            if not path.is_file():
                raise IsADirectoryError(f"目标不是普通文件：{path}")
            if not overwrite:
                raise FileExistsError(f"目标文件已存在：{path}；需要显式指定 --overwrite 才能覆盖")
            if path.stat().st_nlink > 1:
                raise ValueError(f"禁止覆盖硬链接文件：{path}")


def build_datasets(weather_csv: str | Path = "data/processed/weihai/weather.csv",
                   temperature_dir: str | Path = "data/processed/weihai_temperature",
                   output_dir: str | Path = "data/processed/weihai", *,
                   confirmed_comsol_mapping: bool = False,
                   confirmation_source: str = CONFIRMATION_SOURCE,
                   raw_weather_dir: str | Path = "data/raw/weihai",
                   grid_sizes: tuple[int, ...] = (256, 512, 1024),
                   overwrite: bool = False) -> dict[str, Any]:
    """按确认的COMSOL整数小时映射生成dataset_N.npz，气象数组为(time,)。

    0 h复现编号1的初始常值外推，>=1 h按物理时间查编号。原NPZ字段原样保留，
    气象单位标记已确认，气温仍为degC。原始气象文件只读并记录真实SHA-256。
    """
    if confirmed_comsol_mapping is not True or not confirmation_source.strip():
        raise ValueError("尚未显式确认COMSOL时间映射，禁止生成正式数据集；确认后使用 --confirm-comsol-mapping")
    if not grid_sizes or len(set(grid_sizes)) != len(grid_sizes) or any(
        not isinstance(n, int) or isinstance(n, bool) or n < 2 for n in grid_sizes
    ):
        raise ValueError("网格点数必须是不重复且至少为2的整数")
    weather_csv, temperature_dir, output_dir = Path(weather_csv), Path(temperature_dir), Path(output_dir)
    temperature_paths = [temperature_dir / f"uniform_{n}.npz" for n in grid_sizes]
    targets = [output_dir / f"dataset_{n}.npz" for n in grid_sizes]
    raw_weather_paths = {name: Path(raw_weather_dir) / filename for name, filename in WEATHER_FILES.items()}
    sources = [weather_csv, *temperature_paths, *raw_weather_paths.values()]
    _check_outputs(targets, sources, overwrite=overwrite)
    indices, weather = read_weather_csv(weather_csv)
    # 写文件前加载并验证全部输入，避免第三个网格出错时已生成前两个文件。
    inputs = [read_temperature_npz(path, n) for path, n in zip(temperature_paths, grid_sizes, strict=True)]
    reference = inputs[0]
    for arrays in inputs:
        for name in ("time", "time_unit", "depth_unit", "temperature_unit"):
            if not np.array_equal(arrays[name], reference[name]):
                raise ValueError(f"不同温度网格的{name}不一致，不能建立统一数据集")
    if reference["time_unit"].item() != "h":
        raise ValueError("已验证时间映射使用小时h；不允许静默转换温度时间单位")
    used_indices, aligned_weather = align_weather_by_time(reference["time"], indices, weather)
    unused_indices = sorted(set(indices.tolist()) - set(used_indices.tolist()))
    raw_weather_sources = {name: {"path": str(path.resolve()), "sha256": _sha256(path)}
                           for name, path in raw_weather_paths.items()}
    weather_hash = _sha256(weather_csv)
    created_utc = datetime.now(timezone.utc).isoformat()
    payloads = []
    records = []
    for path, arrays, target, n in zip(temperature_paths, inputs, targets, grid_sizes, strict=True):
        original = json.loads(arrays["metadata_json"].item())
        original_temperature = None
        if original.get("source"):
            original_path = Path(original["source"])
            original_hash = _sha256(original_path)
            if original.get("source_sha256") and original_hash != original["source_sha256"]:
                raise ValueError(f"原始温度文件哈希与预处理记录不符：{original_path}")
            original_temperature = {"path": str(original_path.resolve()), "sha256": original_hash}
            sources.append(original_path)
        metadata = {
            "schema_version": 2, "created_utc": created_utc,
            "sources": {"temperature_npz": {"path": str(path.resolve()), "sha256": _sha256(path)},
                        "weather_csv": {"path": str(weather_csv.resolve()), "sha256": weather_hash},
                        "raw_weather_files": raw_weather_sources, "raw_temperature_file": original_temperature},
            "time_mapping": {"mode": "comsol_hour_index_with_initial_constant_extrapolation", "confirmed": True,
                "confirmation_source": confirmation_source,
                "comsol_global_evaluation": COMSOL_VERIFICATION,
                "rule": "t_h=0 -> weather index 1; integer t_h>=1 -> weather index int(t_h)",
                "lookup_key": "simulation physical time in h and original weather index, not row position",
                "weather_index_start": int(used_indices.min()), "weather_index_end": int(used_indices.max()),
                "unused_weather_indices": unused_indices,
                "weather_record_8762_used": bool(np.any(used_indices == 8762)),
                "temperature_time_start": float(arrays["time"][0]),
                "temperature_time_end": float(arrays["time"][-1]),
                "temperature_time_unit": str(arrays["time_unit"].item()),
                "weather_time_index_unit": "原始编号；编号n在仿真n h被使用，0 h特殊使用编号1",
                "time_axis_modified": False},
            "interpolation": {"applied": False, "confirmed": False,
                              "rule": "仅整数小时原编号查找，不求非整数时刻",
                              "comsol_function_setting": "区间内部插值尚未经设置或非整数时刻验证，保持未确认"},
            "extrapolation": {"applied": True, "confirmed": True, "time_h": [0],
                              "rule": "仅0 h复制编号1，复现COMSOL全局计算验证的初始常值外推",
                              "other_times_allowed": False,
                              "scope": "只确认本数据集0 h；不推断任意区间外时刻的COMSOL行为"},
            "units": {"depth": str(arrays["depth_unit"].item()),
                      "temperature": str(arrays["temperature_unit"].item()),
                      "weather": ASSUMED_UNITS,
                      "weather_confirmed": True,
                      "weather_status": "用户已用COMSOL全局计算确认；CSV和数据集气温仍保存degC，不转换为K",
                      "confirmation_source": confirmation_source},
            "quality": {"temperature_shape": list(arrays["temperature"].shape),
                        "weather_shape_per_variable": [len(used_indices)], "missing_count": 0,
                        "nan_count": 0, "inf_count": 0, "source_weather_duplicate_time_count": 0,
                        "aligned_weather_duplicate_index_count": int(len(used_indices) - len(set(used_indices.tolist()))),
                        "initial_duplicate_index_expected": True,
                        "temperature_duplicate_time_count": 0,
                        "aligned_weather_ranges": {name: {"min": float(v.min()), "max": float(v.max())}
                                                   for name, v in aligned_weather.items()},
                        "temperature_time_consistent_across_grids": True},
            "source_fields_preserved": sorted(arrays),
            "weather_storage_dtype": "float64; original numeric text remains in source CSV",
            "normalization": False, "standardization": False, "dataset_split": False,
        }
        payload = {**arrays, **aligned_weather, "weather_time_index": used_indices,
                   "weather_units_confirmed": np.array(True),
                   "alignment_metadata_json": np.array(json.dumps(metadata, ensure_ascii=False, allow_nan=False)),
                   **{f"{name}_unit": np.array(unit) for name, unit in ASSUMED_UNITS.items()}}
        payloads.append(payload)
        records.append({"output": str(target.resolve()), "grid_size": n,
                        "temperature_shape": list(arrays["temperature"].shape),
                        "weather_shape": [len(used_indices)], "alignment_metadata": metadata})
    output_dir.mkdir(parents=True, exist_ok=True)
    _check_outputs(targets, sources, overwrite=overwrite)
    for target, payload in zip(targets, payloads, strict=True):
        with target.open("wb" if overwrite else "xb") as stream:
            np.savez_compressed(stream, **payload)
    return {"mapping": "confirmed_comsol_hour_index_with_initial_constant_extrapolation", "outputs": records}


def main() -> None:
    """命令行入口；确认参数是生成正式数据集的必需条件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather-csv", type=Path, default=Path("data/processed/weihai/weather.csv"))
    parser.add_argument("--temperature-dir", type=Path, default=Path("data/processed/weihai_temperature"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/weihai"))
    parser.add_argument("--raw-weather-dir", type=Path, default=Path("data/raw/weihai"), help="原始气象目录，仅只读记录文件SHA-256")
    parser.add_argument("--confirm-comsol-mapping", action="store_true", help="确认采用COMSOL验证规则：0 h用编号1，>=1 h用同号记录")
    parser.add_argument("--confirmation-source", default=CONFIRMATION_SOURCE)
    parser.add_argument("--overwrite", action="store_true", help="仅允许覆盖本次dataset文件，不修改源数据或其他文件")
    args = parser.parse_args()
    try:
        report = build_datasets(args.weather_csv, args.temperature_dir, args.output_dir,
                                confirmed_comsol_mapping=args.confirm_comsol_mapping,
                                confirmation_source=args.confirmation_source,
                                raw_weather_dir=args.raw_weather_dir, overwrite=args.overwrite)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
