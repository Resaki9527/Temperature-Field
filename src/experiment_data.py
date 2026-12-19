"""配置驱动的只读路面场访问。共享原 FieldData、样本、划分和标准化定义。"""

from pathlib import Path
import json

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.dataset import (
    BOUNDARIES_M,
    LAYER_NAMES,
    WEATHER_NAMES,
    DataBundle,
    FieldData,
    TemperatureStepDataset,
    file_sha256,
    load_field_data,
    split_target_indices,
)
from src.normalization import Normalizer, fit_normalizer
from src.process import layer_labels


class _StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("YAML 有重复键或覆盖键")
        return result


def settings(path: Path, keys: str) -> dict:
    """读取 YAML 映射，keys 为空格分隔的完整字段集，缺失或多余均报错。"""
    data = yaml.load(path.read_text(encoding="utf8"), Loader=_StrictLoader)
    if not isinstance(data, dict) or set(data) != set(keys.split()):
        raise ValueError(f"{path} 的字段必须恰为 {keys}")
    return data


def dataset_settings(path: Path) -> dict:
    """加载数据源与已审核结构。边界 m，底温 degC，时间为逐时节点数。"""
    spec = settings(path, "path sha256 time_nodes structure")
    structure = settings(Path(spec["structure"]), "layers boundaries_m bottom_deg_c nodes")
    if (
        structure["layers"] != LAYER_NAMES.tolist()
        or structure["boundaries_m"] != BOUNDARIES_M.tolist()
        or structure["bottom_deg_c"] != 13
        or structure["nodes"] != 512
    ):
        raise ValueError("结构与已审核的 PDE、材料、网格或底边界不符")
    if type(spec["time_nodes"]) is not int or spec["time_nodes"] < 4:
        raise ValueError("时间节点数不合法")
    return {**spec, **structure}


def _mapped(path: Path, n: int, nodes: int) -> FieldData:
    manifest = json.loads(path.read_text(encoding="utf8"))
    if (
        manifest["effective_time_h"] != [0, n - 1]
        or manifest["nonfinite_count"] != 0
        or manifest["steps"] != n - 1
        or manifest["normalization_refit"] is not False
        or manifest["spatial_grid_equal_to_training_source"] is not True
        or manifest["units"] != {"temperature": "degC", "time": "h", "depth": "m"}
        or Path(manifest["processed_directory"]).resolve() != path.parent.resolve()
    ):
        raise ValueError("时间、单位或空间来源不一致")
    for name in ("reference_deg_c.npy", "coordinates_weather.npz"):
        if file_sha256(path.parent / name) != manifest["array_sha256"][name]:
            raise ValueError(f"派生文件哈希不符 {name}")
    temperature = np.load(path.parent / "reference_deg_c.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path.parent / "coordinates_weather.npz", allow_pickle=False) as f:
        arrays = dict(f)
    depth = arrays["depth_m"]
    if (
        temperature.shape != (n, nodes)
        or temperature.dtype.kind != "f"
        or depth.shape != (nodes,)
        or not np.array_equal(arrays["time_h"], np.arange(n))
        or not np.array_equal(arrays["weather_time_index"], np.r_[1, np.arange(1, n)])
        or not np.allclose(depth, np.linspace(0, 3.74, nodes), rtol=0, atol=1e-8)
    ):
        raise ValueError("温度轴、网格或气象编号不符")
    for key, expected in layer_labels(depth).items():
        if not np.array_equal(arrays[key], expected) or arrays[key].dtype.kind != expected.dtype.kind:
            raise ValueError(f"层位或掩码不符 {key}")
    for key, unit in zip(WEATHER_NAMES, ("degC", "m/s", "W/m^2"), strict=True):
        a = arrays[key]
        if (
            manifest["weather"][key]["unit"] != unit
            or a.shape != (n,)
            or a.dtype.kind != "f"
            or a[0] != a[1]
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"气象单位、时间或数值不符 {key}")
    for i in range(0, n, 4096):
        if not np.isfinite(temperature[i : i + 4096]).all():
            raise ValueError("温度非有限")
    arrays.update(temperature=temperature, time=arrays["time_h"], depth=depth)
    for a in arrays.values():
        a.setflags(write=False)
    return FieldData(arrays, path, file_sha256(path), manifest)


def open_field(spec: dict) -> FieldData:
    """按数据声明验收，返回温度 (时间, 深度) degC、气象 (时间,) 与深度 m。"""
    path = Path(spec["path"])
    if file_sha256(path) != spec["sha256"]:
        raise ValueError("数据集哈希变化")
    if path.suffix == ".json":
        return _mapped(path, spec["time_nodes"], spec["nodes"])
    if path.suffix == ".npz":
        return load_field_data(
            path,
            expected_times=spec["time_nodes"],
            expected_depths=spec["nodes"],
            migration_config="experiments/migration/migration_20261217.json",
        )
    raise ValueError("只支持已验收的 NPZ 或内存映射清单")


def make_bundle(field: FieldData, spec: dict, norm: Normalizer | None = None) -> DataBundle:
    """按目标小时连续划分。仅首次训练用 0…train_hours 拟合，其他阶段核对冻结参数。"""
    a = field.arrays
    n = len(a["time"])
    train, val = spec["train_hours"], spec["validation_hours"]
    splits = split_target_indices(n, train, val, n - 1 - train - val)
    if norm is None:
        norm = fit_normalizer(
            a["temperature"], {k: a[k] for k in WEATHER_NAMES}, splits["train"], field.sha256
        )
    if norm.dataset_sha256 != field.sha256 or norm.fit_time_indices != tuple(range(train + 1)):
        raise ValueError("标准化与数据集或训练划分不符")
    datasets = {k: TemperatureStepDataset(field, norm, ids, k) for k, ids in splits.items()}
    generator = torch.Generator().manual_seed(spec["seed"])
    loaders = {
        k: DataLoader(
            d,
            batch_size=spec["batch_size"],
            shuffle=k == "train",
            generator=generator if k == "train" else None,
        )
        for k, d in datasets.items()
    }
    return DataBundle(field, norm, datasets, loaders)
