"""温度场单步推进Dataset及连续时间划分，不实现网络或训练。

研究映射（来源：本阶段用户要求）：
X_t=[T_t,a_t,u_t,q_t,a_(t+1),u_(t+1),q_(t+1),z]，Y_t=T_(t+1)。
气象标量沿深度广播；X为(8,depth)，Y为(1,depth)，不计算温度增量。
先验收数据，再按目标时刻划分，最后仅由训练节点拟合归一化参数。
"""

from __future__ import annotations

import argparse
import csv
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch
from torch.utils.data import DataLoader, Dataset

from src.normalization import (Normalizer, VARIABLE_UNITS, check_parameter_output,
                               fit_normalizer, training_time_nodes)
from src.migration import MigrationPolicy, load_migration_policy


CHANNELS = ("temperature_current", "air_temperature_current", "wind_speed_current",
            "solar_radiation_current", "air_temperature_next", "wind_speed_next",
            "solar_radiation_next", "depth_scaled")
WEATHER_NAMES = ("air_temperature", "wind_speed", "solar_radiation")
LAYER_NAMES = np.array(["SMA", "AC", "base", "subbase", "subgrade"])
BOUNDARIES_M = np.array([0., .04, .18, .54, .74, 3.74])
COORDINATE_TOLERANCE_M = 1e-8  # 沿用原始坐标分组容差，不放宽物理结构检查。


def file_sha256(path: str | Path) -> str:
    """只读计算源文件SHA-256。"""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class FieldData:
    """验收后的只读源数组；三份Dataset共享，不预先保存重复训练张量。"""

    arrays: dict[str, NDArray]
    source_path: Path
    sha256: str
    acceptance: dict[str, Any]


def _verify_provenance(arrays: dict[str, NDArray], alignment: dict[str, Any],
                       migration_policy: MigrationPolicy | None = None) -> dict[str, Any]:
    # 仅内存中的来源记录可变，原NPZ和alignment中的历史路径完全保留。
    sources = copy.deepcopy(alignment["sources"])
    records = {"temperature_npz": sources["temperature_npz"], "weather_csv": sources["weather_csv"],
               "raw_temperature_file": sources["raw_temperature_file"],
               **{f"raw_{k}": sources["raw_weather_files"][k] for k in WEATHER_NAMES}}
    for name, record in records.items():
        if migration_policy is not None and isinstance(record, dict):
            record["historical_path"] = record["path"]
            record["path"] = str(migration_policy.resolve_source(record["path"]))
        if not isinstance(record, dict) or not Path(record["path"]).is_file():
            raise ValueError(f"验收失败：缺少来源文件{name}")
        if file_sha256(record["path"]) != record["sha256"]:
            raise ValueError(f"验收失败：来源文件{name}的哈希不符")
    # 与源温度NPZ独立逐字段比较，不调用数据集构建实现来重算预期值。
    with np.load(sources["temperature_npz"]["path"], allow_pickle=False) as source:
        for name in source.files:
            if name not in arrays or source[name].dtype != arrays[name].dtype or not np.array_equal(source[name], arrays[name]):
                raise ValueError(f"验收失败：原温度字段{name}未完整保留")
    with Path(sources["weather_csv"]["path"]).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["time_index", *WEATHER_NAMES]:
            raise ValueError("验收失败：来源气象CSV列不匹配")
        lookup = {}
        for row in reader:
            index = int(row["time_index"])
            if index in lookup:
                raise ValueError("验收失败：来源CSV编号重复")
            lookup[index] = tuple(float(row[k]) for k in WEATHER_NAMES)
    for j, name in enumerate(WEATHER_NAMES):
        expected = np.array([lookup[int(index)][j] for index in arrays["weather_time_index"]])
        if not np.array_equal(arrays[name], expected):
            raise ValueError(f"验收失败：{name}与原CSV按气象编号查得的值不符")
    return {"verified_source_file_count": len(records), "source_hashes": records,
            "temperature_fields_equal_to_source": True, "weather_values_equal_to_csv": True,
            **({"source_path_migration": migration_policy.record()} if migration_policy is not None else {})}


def load_field_data(path: str | Path, *, expected_depths: int = 512,
                     expected_times: int = 8762, verify_sources: bool = True,
                     migration_config: str | Path | MigrationPolicy | None = None) -> FieldData:
    """验收时间、维度、单位、材料层和已修正映射，失败即拒绝构建训练数据。

    verify_sources=False仅用于独立合成数据测试；正式数据默认核对全部来源哈希。
    不修正、填补、删除或转换物理数据，源数组验收后设为只读。
    migration_config只指定来源查找根映射；原SHA256与原元数据保持不变。
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    required = {"time", "depth", "temperature", "array_axes", "metadata_json", "alignment_metadata_json",
                "layer_id", "layer_name", "layer_names", "interface_id", "is_interface", "asphalt_mask",
                "interface_depths_m", "weather_time_index", "weather_units_confirmed",
                "time_unit", "depth_unit", "temperature_unit", *WEATHER_NAMES,
                *(f"{k}_unit" for k in WEATHER_NAMES)}
    if not required.issubset(arrays):
        raise ValueError(f"验收失败：缺少字段{sorted(required - arrays.keys())}")
    for name, array in arrays.items():
        if array.dtype.kind in "fc" and not np.isfinite(array).all():
            raise ValueError(f"验收失败：字段{name}含NaN或Inf")
    n, d = expected_times, expected_depths
    if n < 3 or d < 2 or arrays["temperature"].shape != (n, d):
        raise ValueError("验收失败：温度形状与预期(time,depth)不一致")
    if arrays["temperature"].dtype.kind != "f" or arrays["time"].shape != (n,) or not np.array_equal(arrays["time"], np.arange(n)):
        raise ValueError("验收失败：温度须为浮点数，时间须从0开始连续为整数小时且无重复")
    if arrays["array_axes"].tolist() != ["time", "depth"]:
        raise ValueError("验收失败：温度轴顺序不符")
    if arrays["depth"].shape != (d,) or not np.allclose(arrays["depth"], np.linspace(0, 3.74, d), rtol=0, atol=COORDINATE_TOLERANCE_M):
        raise ValueError("验收失败：深度不为覆盖0…3.74 m的预期均匀网格")
    for name, unit in {"time_unit": "h", "depth_unit": "m", "temperature_unit": "degC",
                       **{f"{k}_unit": VARIABLE_UNITS[k] for k in WEATHER_NAMES}}.items():
        if arrays[name].shape != () or arrays[name].item() != unit:
            raise ValueError(f"验收失败：{name}单位不符；不允许自动转换")
    if arrays["weather_units_confirmed"].shape != () or arrays["weather_units_confirmed"].item() is not True:
        raise ValueError("验收失败：气象单位未确认")
    for name in WEATHER_NAMES:
        if arrays[name].shape != (n,) or arrays[name].dtype.kind != "f" or arrays[name][0] != arrays[name][1]:
            raise ValueError(f"验收失败：{name}维度/类型不符或0 h与1 h不相同")
    # 独立预期：第一个编号1 + 正常小时编号1…N-1，不调用align_data的max映射函数。
    expected_index = np.concatenate(([1], np.arange(1, n)))
    if arrays["weather_time_index"].dtype.kind not in "iu" or not np.array_equal(arrays["weather_time_index"], expected_index):
        raise ValueError("验收失败：气象编号不符合[1,1,2,…]的已验证映射")
    alignment = json.loads(arrays["alignment_metadata_json"].item())
    if not isinstance(json.loads(arrays["metadata_json"].item()), dict):
        raise ValueError("验收失败：原温度metadata_json必须是JSON对象")
    if (alignment["time_mapping"]["mode"] != "comsol_hour_index_with_initial_constant_extrapolation"
        or alignment["time_mapping"]["confirmed"] is not True
        or alignment["units"]["weather_confirmed"] is not True
        or alignment["extrapolation"]["confirmed"] is not True
        or alignment["extrapolation"]["time_h"] != [0]
        or alignment["interpolation"]["applied"] is not False):
        raise ValueError("验收失败：alignment_metadata_json的确认状态/规则不一致")
    for name, unit in VARIABLE_UNITS.items():
        if name != "temperature" and alignment["units"]["weather"].get(name) != unit:
            raise ValueError("验收失败：对齐元数据中的气象单位不一致")
    layer_id = arrays["layer_id"]
    if layer_id.shape != (d,) or layer_id.dtype.kind not in "iu" or np.any((layer_id < 0) | (layer_id > 4)):
        raise ValueError("验收失败：材料层编号不合法")
    if not np.array_equal(arrays["layer_names"], LAYER_NAMES) or not np.array_equal(arrays["layer_name"], LAYER_NAMES[layer_id]):
        raise ValueError("验收失败：材料层名称和编号不一致")
    depth = arrays["depth"]
    # 依据用户结构层厚度逐层验证物理范围，不复用预处理分层实现。
    for layer in range(5):
        selected = depth[layer_id == layer]
        if np.any(selected < BOUNDARIES_M[layer] - COORDINATE_TOLERANCE_M) or np.any(selected > BOUNDARIES_M[layer + 1] + COORDINATE_TOLERANCE_M):
            raise ValueError("验收失败：材料层与物理深度范围不一致")
    expected_interfaces = np.full(d, -1, dtype=int)
    for i, boundary in enumerate(BOUNDARIES_M):
        mask = np.abs(depth - boundary) <= COORDINATE_TOLERANCE_M
        expected_interfaces[mask] = i
        if np.any(layer_id[mask] != min(i, 4)):
            raise ValueError("验收失败：界面节点未按既有约定归入较深层")
    if not np.array_equal(arrays["interface_depths_m"], BOUNDARIES_M):
        raise ValueError("验收失败：结构界面深度不符")
    if not np.array_equal(arrays["interface_id"], expected_interfaces) or not np.array_equal(arrays["is_interface"], expected_interfaces >= 0):
        raise ValueError("验收失败：界面标记与坐标不一致")
    if not np.array_equal(arrays["asphalt_mask"], depth <= .18 + COORDINATE_TOLERANCE_M):
        raise ValueError("验收失败：沥青层标记不符")
    policy = load_migration_policy(migration_config)
    if policy is not None and not verify_sources:
        raise ValueError("迁移验收禁止关闭来源SHA256验证")
    provenance = _verify_provenance(arrays, alignment, policy) if verify_sources else {"source_verification": "disabled_for_synthetic_test"}
    digest = file_sha256(path)
    acceptance = {"automatic_data_checks": "passed", "manual_scientific_acceptance": "pending",
        "temperature_shape": [n, d], "time_range_h": [0, n - 1], "weather_first_indices": expected_index[:3].tolist(),
        "units": {"temperature": "degC", "depth": "m", "time": "h", **{k: VARIABLE_UNITS[k] for k in WEATHER_NAMES}},
        "layer_counts": {str(LAYER_NAMES[i]): int(np.sum(layer_id == i)) for i in range(5)}, **provenance}
    for array in arrays.values():
        array.setflags(write=False)
    return FieldData(arrays, path.resolve(), digest, acceptance)


def split_target_indices(n_times: int, train_count: int = 6132, val_count: int = 1314,
                          test_count: int = 1315) -> dict[str, NDArray[np.int64]]:
    """按预测目标索引连续划分；样本目标k的输入状态索引为k-1，不随机划分。"""
    counts = (train_count, val_count, test_count)
    if any(not isinstance(c, int) or isinstance(c, bool) or c <= 0 for c in counts) or sum(counts) != n_times - 1:
        raise ValueError("三个正整数样本数必须恰好覆盖n_times-1个推进样本")
    boundaries = (1, 1 + train_count, 1 + train_count + val_count, n_times)
    return {name: np.arange(start, end, dtype=np.int64) for name, start, end in
            zip(("train", "val", "test"), boundaries[:-1], boundaries[1:], strict=True)}


class TemperatureStepDataset(Dataset):
    """共享只读物理数据，每次仅构造一个float32样本；目标是T下一时刻而非增量。"""

    def __init__(self, data: FieldData, normalizer: Normalizer, target_indices: NDArray,
                 split: str) -> None:
        if data.sha256 != normalizer.dataset_sha256:
            raise ValueError("归一化参数的数据集哈希不匹配")
        training_time_nodes(target_indices, len(data.arrays["time"]))  # 检查索引合法性，不拟合。
        self.data, self.normalizer, self.split = data, normalizer, split
        self.target_indices = np.asarray(target_indices, dtype=np.int64).copy()
        self.target_indices.setflags(write=False)
        self.scaled_depth = normalizer.normalize_depth(data.arrays["depth"]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.target_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        target = int(self.target_indices[index])
        current = target - 1
        arrays, norm = self.data.arrays, self.normalizer
        x = np.empty((8, len(self.scaled_depth)), dtype=np.float32)
        x[0] = norm.normalize("temperature", arrays["temperature"][current])
        # 气象是时刻标量，分别用训练均值/标准差后沿深度广播。
        for position, time_index in ((1, current), (4, target)):
            for j, name in enumerate(WEATHER_NAMES):
                x[position + j].fill(float(norm.normalize(name, arrays[name][time_index])))
        x[7] = self.scaled_depth
        # 同一温度统计量用于当前状态和下一时刻绝对温度；不计算T_next-T_current。
        y = norm.normalize("temperature", arrays["temperature"][target]).astype(np.float32)[None, :]
        return {"input": torch.from_numpy(x), "target": torch.from_numpy(y),
                "sample_index": current, "current_index": current, "target_index": target,
                "current_time_h": float(arrays["time"][current]), "target_time_h": float(arrays["time"][target]),
                "current_weather_time_index": int(arrays["weather_time_index"][current]),
                "target_weather_time_index": int(arrays["weather_time_index"][target]), "split": self.split}


@dataclass
class DataBundle:
    """一次验收与一次拟合，供三个共享数据的Dataset/DataLoader使用。"""

    data: FieldData
    normalizer: Normalizer
    datasets: dict[str, TemperatureStepDataset]
    loaders: dict[str, DataLoader]


def prepare_data_loaders(path: str | Path = "data/processed/weihai/dataset_512.npz", *,
                         train_count: int = 6132, val_count: int = 1314, test_count: int = 1315,
                         expected_depths: int = 512, expected_times: int = 8762,
                         batch_size: int = 16, seed: int = 42, num_workers: int = 0,
                         verify_sources: bool = True, normalizer: Normalizer | None = None,
                         migration_config: str | Path | MigrationPolicy | None = None) -> DataBundle:
    """先验收和顺序划分，再拟合训练节点；训练内部可打乱，验证/测试顺序不变。"""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size必须为正整数，num_workers不能为负")
    data = load_field_data(path, expected_depths=expected_depths, expected_times=expected_times,
                           verify_sources=verify_sources, migration_config=migration_config)
    splits = split_target_indices(len(data.arrays["time"]), train_count, val_count, test_count)
    weather = {k: data.arrays[k] for k in WEATHER_NAMES}
    if normalizer is None:
        normalizer = fit_normalizer(data.arrays["temperature"], weather, splits["train"], data.sha256)
    expected_nodes = tuple(int(i) for i in training_time_nodes(splits["train"], expected_times))
    if normalizer.dataset_sha256 != data.sha256 or normalizer.fit_time_indices != expected_nodes:
        raise ValueError("归一化参数的源数据或拟合节点与当前训练划分不匹配")
    datasets = {k: TemperatureStepDataset(data, normalizer, indices, k) for k, indices in splits.items()}
    generator = torch.Generator().manual_seed(seed)
    loaders = {k: DataLoader(dataset, batch_size=batch_size, shuffle=(k == "train"),
                              num_workers=num_workers, drop_last=False, generator=generator if k == "train" else None)
               for k, dataset in datasets.items()}
    return DataBundle(data, normalizer, datasets, loaders)


def build_validation_report(bundle: DataBundle, *, batch_size: int, seed: int) -> dict[str, Any]:
    """记录索引、通道及批次检查；不把自动测试通过标记为科研人工验收完成。"""
    splits = {}
    cases = {}
    batches = {}
    for name, dataset in bundle.datasets.items():
        start, end = int(dataset.target_indices[0]), int(dataset.target_indices[-1])
        splits[name] = {"sample_count": len(dataset), "current_index_range": [start - 1, end - 1],
                        "target_index_range": [start, end], "target_time_range_h": [start, end]}
        for label, position in (("first", 0), ("second", 1), ("last", len(dataset) - 1)):
            sample = dataset[position]
            cases[f"{name}_{label}"] = {k: v for k, v in sample.items() if k not in ("input", "target")}
            cases[f"{name}_{label}"].update(input_shape=list(sample["input"].shape), target_shape=list(sample["target"].shape),
                input_at_surface=sample["input"][:, 0].tolist(), target_at_surface=float(sample["target"][0, 0]))
        # 报告不应消耗训练采样器随机状态，保证有无生成报告时的首轮顺序一致。
        generator = bundle.loaders[name].generator
        generator_state = generator.get_state() if generator is not None else None
        batch = next(iter(bundle.loaders[name]))
        if generator is not None:
            generator.set_state(generator_state)
        batches[name] = {"input_shape": list(batch["input"].shape), "target_shape": list(batch["target"].shape),
                         "input_dtype": str(batch["input"].dtype), "target_dtype": str(batch["target"].dtype),
                         "shuffle": name == "train", "drop_last": False}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    # 独立参考：math.fsum补偿求和，两遍计算总体方差；不调用fit_normalizer/NumPy统计。
    # 固定训练边界来自本任务6132组的划分结果，逐节点检查，未读验证/测试专属节点。
    independent = {}
    nodes = bundle.normalizer.fit_time_indices
    for name, stats in bundle.normalizer.statistics.items():
        values = bundle.data.arrays[name][list(nodes)].ravel()
        mean = math.fsum(float(x) for x in values) / len(values)
        std = math.sqrt(math.fsum((float(x)-mean)**2 for x in values) / len(values))
        # 双精度求和顺序造成的舍入差异使用1e-12绝对容差；不是物理误差阈值。
        mean_error, std_error = abs(mean-stats.mean), abs(std-stats.std)
        if mean_error > 1e-12 or std_error > 1e-12:
            raise ValueError(f"独立统计量验证失败：{name}")
        independent[name] = {"mean": mean, "std": std, "count": len(values),
                             "mean_absolute_error": mean_error, "std_absolute_error": std_error}
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "source": str(bundle.data.source_path),
            "source_sha256": bundle.data.sha256, "acceptance": bundle.data.acceptance,
            "splits": splits, "normalization": bundle.normalizer.to_dict(), "channel_order": list(CHANNELS),
            "batch_size": batch_size, "seed": seed, "batches": batches, "sample_checks": cases,
            "validation_mode": "one_step_ground_truth_input; not autoregressive rollout",
            "implementation_status": "implemented; automated and independent checks require evidence in tests/report",
            "manual_scientific_acceptance": "pending", "model_training_performed": False,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
            "independent_statistics_check": {"method": "math.fsum two-pass population variance",
                "absolute_tolerance": 1e-12, "passed": True, "variables": independent},
            "code_version": {"git_commit": commit.stdout.strip(), "working_tree_dirty": bool(dirty.stdout.strip()),
                             "module_sha256": {str(Path(__file__).name): file_sha256(__file__),
                                               "normalization.py": file_sha256(Path(__file__).with_name("normalization.py"))}}}


def main() -> None:
    """验收及DataLoader检查入口，只保存参数和报告，不保存重复训练张量或训练模型。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/weihai/dataset_512.npz"))
    parser.add_argument("--normalization-output", type=Path, default=Path("results/metrics/weihai_fno_normalization.json"))
    parser.add_argument("--report-output", type=Path, default=Path("results/metrics/weihai_fno_data_validation.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--migration-config", type=Path, help="显式来源根映射配置，仍严格核验原SHA256")
    args = parser.parse_args()
    try:
        if args.normalization_output.resolve() == args.report_output.resolve():
            raise ValueError("参数和报告不能使用同一输出文件")
        for path in (args.normalization_output, args.report_output):
            check_parameter_output(path, overwrite=args.overwrite)
        bundle = prepare_data_loaders(args.data, batch_size=args.batch_size, seed=args.seed,
                                      migration_config=args.migration_config)
        report = build_validation_report(bundle, batch_size=args.batch_size, seed=args.seed)
        if file_sha256(args.data) != bundle.data.sha256:
            raise ValueError("源NPZ在检查过程中发生变化，停止保存参数和报告")
        report["source_sha256_after_check"] = bundle.data.sha256
        # 再核对来源文件，记录原始数据在本次只读构建前后保持不变。
        for record in report["acceptance"]["source_hashes"].values():
            if file_sha256(record["path"]) != record["sha256"]:
                raise ValueError(f"来源文件在检查期间变化：{record['path']}")
        report["all_source_hashes_unchanged_after_check"] = True
        bundle.normalizer.save(args.normalization_output, overwrite=args.overwrite)
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        with args.report_output.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({"acceptance": report["acceptance"]["automatic_data_checks"], "splits": report["splits"],
                      "statistics": report["normalization"]["statistics"], "batches": report["batches"],
                      "manual_scientific_acceptance": "pending"}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
