"""训练节点上的全局Z-score与固定深度缩放；不拟合验证/测试统计量。

公式由本阶段数据映射要求给出：x_hat=(x-mu)/sigma，x=x_hat*sigma+mu；
mu=sum(x)/M，sigma=sqrt(sum((x-mu)^2)/M)，使用总体标准差ddof=0。
温度的M为去重训练时间节点数×深度数；气象的M为去重训练时间节点数。
z_hat=z/(3.74 m)，所有归一化输出无量纲。零标准差显式报错，不静默加epsilon。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


VARIABLE_UNITS = {"temperature": "degC", "air_temperature": "degC",
                  "wind_speed": "m/s", "solar_radiation": "W/m^2"}
DEPTH_SCALE_M = 3.74


@dataclass(frozen=True)
class ZScoreStats:
    """单变量训练统计量；mean单位为unit，温度std数值单位等价于K。"""

    mean: float
    std: float
    count: int
    unit: str

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std <= 0:
            raise ValueError("均值/标准差必须有限且标准差大于0；禁止静默填补或修改标准差")
        if not isinstance(self.count, int) or isinstance(self.count, bool) or self.count < 2:
            raise ValueError("统计量样本数必须是至少为2的整数")


@dataclass(frozen=True)
class Normalizer:
    """四个变量的训练统计量、去重拟合节点及数据来源；变换接收NumPy数值。"""

    statistics: dict[str, ZScoreStats]
    fit_time_indices: tuple[int, ...]
    dataset_sha256: str
    depth_scale_m: float = DEPTH_SCALE_M

    def __post_init__(self) -> None:
        if set(self.statistics) != set(VARIABLE_UNITS):
            raise ValueError("必须包含温度、气温、风速和太阳辐射四组统计量")
        if any(self.statistics[k].unit != unit for k, unit in VARIABLE_UNITS.items()):
            raise ValueError("归一化统计量单位不匹配，不允许静默单位转换")
        if not self.fit_time_indices or tuple(sorted(set(self.fit_time_indices))) != self.fit_time_indices or any(
            not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in self.fit_time_indices
        ):
            raise ValueError("拟合时间节点必须是非负、去重且升序的整数索引")
        if self.depth_scale_m != DEPTH_SCALE_M:
            raise ValueError("当前物理结构的深度缩放尺度必须为3.74 m")
        if len(self.dataset_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.dataset_sha256):
            raise ValueError("必须记录有效的数据集SHA-256")

    def normalize(self, name: str, values: ArrayLike) -> NDArray:
        """按训练统计量正向Z-score；输入单位由name对应统计量定义。"""
        stats = self.statistics[name]
        array = np.asarray(values)
        if not np.isfinite(array).all():
            raise ValueError("归一化输入包含非有限数")
        return (array - stats.mean) / stats.std

    def inverse(self, name: str, values: ArrayLike) -> NDArray:
        """无量纲值反变换至原物理单位，不重新拟合任何统计量。"""
        stats = self.statistics[name]
        array = np.asarray(values)
        if not np.isfinite(array).all():
            raise ValueError("反归一化输入包含非有限数")
        return array * stats.std + stats.mean

    def normalize_depth(self, depth_m: ArrayLike) -> NDArray:
        """深度(m)除以固定3.74 m，返回无量纲坐标，不裁剪。"""
        array = np.asarray(depth_m)
        if not np.isfinite(array).all():
            raise ValueError("深度包含非有限数")
        return array / self.depth_scale_m

    def inverse_depth(self, scaled_depth: ArrayLike) -> NDArray:
        """无量纲深度乘以3.74 m，恢复物理深度。"""
        array = np.asarray(scaled_depth)
        if not np.isfinite(array).all():
            raise ValueError("深度包含非有限数")
        return array * self.depth_scale_m

    def to_dict(self) -> dict[str, Any]:
        """序列化统计量及训练节点来源，不包含验证或测试拟合结果。"""
        return {"schema_version": 1, "method": "global_zscore_unique_training_nodes",
                "ddof": 0, "statistics": {k: asdict(v) for k, v in self.statistics.items()},
                "fit_time_indices": list(self.fit_time_indices), "dataset_sha256": self.dataset_sha256,
                "depth_scale_m": self.depth_scale_m, "depth_scale_source": "用户给定路面总深度3.74 m",
                "normalized_unit": "1", "manual_acceptance": "pending"}

    def save(self, path: str | Path, *, overwrite: bool = False) -> None:
        """保存JSON参数；默认拒绝覆盖，禁止写入原始目录和链接文件。"""
        path = Path(path)
        check_parameter_output(path, overwrite=overwrite)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
            json.dump(self.to_dict(), stream, ensure_ascii=False, indent=2, allow_nan=False)

    @classmethod
    def load(cls, path: str | Path) -> Normalizer:
        """读取既有参数，不根据当前数据重新计算均值/标准差。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema_version") != 1 or data.get("ddof") != 0 or data.get("method") != "global_zscore_unique_training_nodes":
            raise ValueError("归一化参数版本或标准差约定不匹配")
        return cls(statistics={k: ZScoreStats(**v) for k, v in data["statistics"].items()},
                   fit_time_indices=tuple(data["fit_time_indices"]), dataset_sha256=data["dataset_sha256"],
                   depth_scale_m=data["depth_scale_m"])


def check_parameter_output(path: Path, *, overwrite: bool) -> None:
    """检查新JSON输出路径，不触碰原始数据或其他文件。"""
    if path.suffix.lower() != ".json" or "raw" in {p.lower() for p in path.resolve().parts}:
        raise ValueError("参数/报告必须为JSON且不能写入raw目录")
    if path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
        raise ValueError("禁止写入符号链接或硬链接文件")
    if path.exists() and not path.is_file():
        raise IsADirectoryError(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"目标文件已存在：{path}；请显式指定 --overwrite")


def training_time_nodes(target_indices: ArrayLike, n_times: int) -> NDArray[np.int64]:
    """由训练样本的当前/目标索引求去重并集，禁止包含越界或重复目标。"""
    targets = np.asarray(target_indices)
    if targets.ndim != 1 or targets.dtype.kind not in "iu" or len(targets) == 0 or len(np.unique(targets)) != len(targets):
        raise ValueError("训练目标索引必须是非空、唯一的一维整数数组")
    if np.any(targets < 1) or np.any(targets >= n_times):
        raise ValueError("训练目标索引超出相邻时间推进范围")
    return np.union1d(targets - 1, targets).astype(np.int64)


def fit_normalizer(temperature_deg_c: NDArray, weather: dict[str, NDArray],
                    training_targets: ArrayLike, dataset_sha256: str) -> Normalizer:
    """仅在训练样本实际使用的去重时间节点拟合全局总体Z-score。

    temperature输入(time,depth)，气象各为(time,)，目标索引为零基时间索引。
    温度对节点×深度等权统计；气象按时间节点等权，不重复计算广播的深度。
    """
    if temperature_deg_c.ndim != 2 or temperature_deg_c.shape[1] < 1:
        raise ValueError("温度数组必须为(time,depth)")
    nodes = training_time_nodes(training_targets, len(temperature_deg_c))
    if set(weather) != set(VARIABLE_UNITS) - {"temperature"}:
        raise ValueError("气象变量不完整")
    variables = {"temperature": temperature_deg_c, **weather}
    statistics = {}
    for name, array in variables.items():
        if name != "temperature" and np.asarray(array).shape != (len(temperature_deg_c),):
            raise ValueError(f"气象变量{name}必须为(time,)")
        selected = np.asarray(array[nodes], dtype=np.float64)
        if not np.isfinite(selected).all():
            raise ValueError(f"训练变量{name}含NaN或Inf")
        # 总体标准差ddof=0；无epsilon或静默替换常量变量。
        statistics[name] = ZScoreStats(float(selected.mean()), float(selected.std(ddof=0)),
                                       int(selected.size), VARIABLE_UNITS[name])
    return Normalizer(statistics, tuple(int(i) for i in nodes), dataset_sha256)
