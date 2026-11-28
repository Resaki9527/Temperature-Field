"""按用户确认的原顺序一一配对温度场与气象数据，不重采样或改变源时间轴。"""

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


def read_weather_csv(path: str | Path) -> tuple[NDArray[np.int64], dict[str, NDArray[np.float64]]]:
    """读取(record,4) CSV，返回原编号和三个(record,)数组；单位暂定且不转换。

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
                   confirmed_one_to_one: bool = False,
                   confirmation_source: str = "用户确认气象与温度场按现有顺序一一对应并授权生成正式数据集",
                   grid_sizes: tuple[int, ...] = (256, 512, 1024),
                   overwrite: bool = False) -> dict[str, Any]:
    """为每个网格生成dataset_N.npz；逐行配对，气象数组形状均为(time,)。

    必须显式确认现有顺序的一一对应，不能仅凭行数相等自动对齐。温度全部字段
    原样保存，新增气象单位仍待确认；不进行插值、外推、单位转换、归一化或划分。
    """
    if confirmed_one_to_one is not True or not confirmation_source.strip():
        raise ValueError("尚未显式确认逐行一一对应，禁止生成正式数据集；确认后使用 --confirm-one-to-one")
    if not grid_sizes or len(set(grid_sizes)) != len(grid_sizes) or any(
        not isinstance(n, int) or isinstance(n, bool) or n < 2 for n in grid_sizes
    ):
        raise ValueError("网格点数必须是不重复且至少为2的整数")
    weather_csv, temperature_dir, output_dir = Path(weather_csv), Path(temperature_dir), Path(output_dir)
    temperature_paths = [temperature_dir / f"uniform_{n}.npz" for n in grid_sizes]
    targets = [output_dir / f"dataset_{n}.npz" for n in grid_sizes]
    sources = [weather_csv, *temperature_paths]
    _check_outputs(targets, sources, overwrite=overwrite)
    indices, weather = read_weather_csv(weather_csv)
    # 写文件前加载并验证全部输入，避免第三个网格出错时已生成前两个文件。
    inputs = [read_temperature_npz(path, n) for path, n in zip(temperature_paths, grid_sizes, strict=True)]
    reference = inputs[0]
    for arrays in inputs:
        if len(arrays["time"]) != len(indices):
            raise ValueError("气象行数与温度时刻数不相等；禁止截断、补齐或插值")
        for name in ("time", "time_unit", "depth_unit", "temperature_unit"):
            if not np.array_equal(arrays[name], reference[name]):
                raise ValueError(f"不同温度网格的{name}不一致，不能建立统一数据集")
    weather_hash = _sha256(weather_csv)
    created_utc = datetime.now(timezone.utc).isoformat()
    payloads = []
    records = []
    for path, arrays, target, n in zip(temperature_paths, inputs, targets, grid_sizes, strict=True):
        metadata = {
            "schema_version": 1, "created_utc": created_utc,
            "sources": {"temperature_npz": {"path": str(path.resolve()), "sha256": _sha256(path)},
                        "weather_csv": {"path": str(weather_csv.resolve()), "sha256": weather_hash}},
            "time_mapping": {"mode": "ordered_one_to_one", "confirmed": True,
                "confirmation_source": confirmation_source,
                "rule": "weather_time_index[i] pairs with original temperature time[i]; i is zero-based",
                "weather_index_start": int(indices[0]), "weather_index_end": int(indices[-1]),
                "temperature_time_start": float(arrays["time"][0]),
                "temperature_time_end": float(arrays["time"][-1]),
                "temperature_time_unit": str(arrays["time_unit"].item()),
                "weather_time_index_unit": "原始编号，未推断为物理时间单位",
                "time_axis_modified": False},
            "interpolation": {"applied": False, "rule": "exact row pairing; no intermediate time evaluation",
                              "comsol_function_setting": "未提供；逐行配对不使用该设置"},
            "extrapolation": {"applied": False, "rule": "not allowed; unequal row counts are rejected",
                              "comsol_function_setting": "未提供；没有区间外求值"},
            "units": {"depth": str(arrays["depth_unit"].item()),
                      "temperature": str(arrays["temperature_unit"].item()),
                      "weather_assumed": ASSUMED_UNITS,
                      "weather_confirmed": False,
                      "weather_status": "待原始数据来源及COMSOL设置确认；不进行单位转换"},
            "quality": {"temperature_shape": list(arrays["temperature"].shape),
                        "weather_shape_per_variable": [len(indices)], "missing_count": 0,
                        "nan_count": 0, "inf_count": 0, "weather_duplicate_time_count": 0,
                        "temperature_time_consistent_across_grids": True},
            "source_fields_preserved": sorted(arrays),
            "weather_storage_dtype": "float64; original numeric text remains in source CSV",
            "normalization": False, "standardization": False, "dataset_split": False,
        }
        payload = {**arrays, **weather, "weather_time_index": indices,
                   "weather_units_confirmed": np.array(False),
                   "alignment_metadata_json": np.array(json.dumps(metadata, ensure_ascii=False, allow_nan=False)),
                   **{f"{name}_unit": np.array(unit) for name, unit in ASSUMED_UNITS.items()}}
        payloads.append(payload)
        records.append({"output": str(target.resolve()), "grid_size": n,
                        "temperature_shape": list(arrays["temperature"].shape),
                        "weather_shape": [len(indices)], "alignment_metadata": metadata})
    output_dir.mkdir(parents=True, exist_ok=True)
    _check_outputs(targets, sources, overwrite=overwrite)
    for target, payload in zip(targets, payloads, strict=True):
        with target.open("wb" if overwrite else "xb") as stream:
            np.savez_compressed(stream, **payload)
    return {"mapping": "confirmed_ordered_one_to_one", "outputs": records}


def main() -> None:
    """命令行入口；确认参数是生成正式数据集的必需条件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather-csv", type=Path, default=Path("data/processed/weihai/weather.csv"))
    parser.add_argument("--temperature-dir", type=Path, default=Path("data/processed/weihai_temperature"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/weihai"))
    parser.add_argument("--confirm-one-to-one", action="store_true", help="显式确认按现有顺序逐行一一对应")
    parser.add_argument("--confirmation-source", default="用户确认气象与温度场按现有顺序一一对应并授权生成正式数据集")
    parser.add_argument("--overwrite", action="store_true", help="仅允许覆盖本次dataset文件，不修改源数据或其他文件")
    args = parser.parse_args()
    try:
        report = build_datasets(args.weather_csv, args.temperature_dir, args.output_dir,
                                confirmed_one_to_one=args.confirm_one_to_one,
                                confirmation_source=args.confirmation_source, overwrite=args.overwrite)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
