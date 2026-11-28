"""统一数据集测试，仅使用小型合成温度和气象数据。"""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from src.align_data import ADDED_FIELDS, build_datasets, main, read_weather_csv
from src.process_weather import CSV_COLUMNS


GRIDS = (3, 4, 5)


@pytest.fixture
def inputs(tmp_path):
    temperature_dir = tmp_path / "temperature"
    temperature_dir.mkdir()
    for n in GRIDS:
        np.savez_compressed(temperature_dir / f"uniform_{n}.npz",
            temperature=np.arange(3 * n, dtype=np.float32).reshape(3, n),
            time=np.array([0., 1., 2.]), depth=np.linspace(0, 3.74, n),
            time_unit=np.array("h"), depth_unit=np.array("m"), temperature_unit=np.array("degC"),
            array_axes=np.array(["time", "depth"]),
            metadata_json=np.array('{"synthetic": true, "untouched": "original JSON text"}'),
            layer_id=np.zeros(n, dtype=np.int32), is_interface=np.arange(n) == 0,
            custom_field=np.array(["preserve", "unknown field"]))
    weather = tmp_path / "weather.csv"
    weather.write_text(",".join(CSV_COLUMNS) + "\n1,5.0400,0.800,78.09777778\n"
                       "2,6.29,0.809567786,225.9377778\n3,10.76,1.0,0\n", encoding="utf-8")
    return weather, temperature_dir, tmp_path / "datasets"


def build(inputs, **kwargs):
    return build_datasets(*inputs, grid_sizes=GRIDS, confirmed_one_to_one=True, **kwargs)


def rewrite(path, **changes):
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    arrays.update(changes)
    np.savez_compressed(path, **arrays)


def source_hashes(inputs):
    weather, temperature_dir, _ = inputs
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in [weather, *temperature_dir.glob("*.npz")]}


def test_unconfirmed_mapping_cannot_create_files(inputs):
    with pytest.raises(ValueError, match="尚未显式确认"):
        build_datasets(*inputs, grid_sizes=GRIDS)
    assert not inputs[2].exists()


def test_preserve_all_source_fields_and_pair_original_axes(inputs):
    before = source_hashes(inputs)
    report = build(inputs)
    assert len(report["outputs"]) == 3
    for n in GRIDS:
        with np.load(inputs[1] / f"uniform_{n}.npz", allow_pickle=False) as source, np.load(
            inputs[2] / f"dataset_{n}.npz", allow_pickle=False
        ) as result:
            assert set(result.files) == set(source.files) | ADDED_FIELDS
            for name in source.files:
                assert result[name].dtype == source[name].dtype
                np.testing.assert_array_equal(result[name], source[name])
            assert result["temperature"].shape == (3, n)
            assert result["air_temperature"].shape == (3,)
            np.testing.assert_array_equal(result["weather_time_index"], [1, 2, 3])
            np.testing.assert_array_equal(result["time"], [0, 1, 2])
            np.testing.assert_array_equal(result["air_temperature"], [5.04, 6.29, 10.76])
            metadata = json.loads(result["alignment_metadata_json"].item())
            assert not metadata["interpolation"]["applied"]
            assert not metadata["extrapolation"]["applied"]
            assert not metadata["time_mapping"]["time_axis_modified"]
            assert metadata["time_mapping"]["confirmed"]
            assert not result["weather_units_confirmed"].item()
            assert result["air_temperature_unit"].item() == "degC"
            assert metadata["sources"]["weather_csv"]["sha256"] == before[inputs[0]]
    assert source_hashes(inputs) == before


def test_overwrite_is_opt_in_and_preserves_other_files(inputs):
    out = inputs[2]
    out.mkdir()
    note = out / "notes.txt"
    note.write_bytes(b"keep user notes")
    build(inputs)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError, match="--overwrite"):
        build(inputs)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    for n in GRIDS:
        (out / f"dataset_{n}.npz").write_bytes(b"old dataset")
    build(inputs, overwrite=True)
    assert note.read_bytes() == b"keep user notes"
    with np.load(out / "dataset_3.npz", allow_pickle=False) as d:
        assert d["temperature"].shape == (3, 3)


def test_late_collision_prevents_partial_generation(inputs):
    out = inputs[2]
    out.mkdir()
    (out / "dataset_5.npz").write_bytes(b"existing result")
    with pytest.raises(FileExistsError, match="dataset_5.npz"):
        build(inputs)
    assert sorted(p.name for p in out.iterdir()) == ["dataset_5.npz"]


@pytest.mark.parametrize("rows", [
    "1,1,2,3\n2,2,3,4\n",  # 行数不同
    "1,1,2,3\n1,2,3,4\n3,3,4,5\n",  # 重复编号
    "1,1,2,3\n3,2,3,4\n2,3,4,5\n",  # 乱序
    "1,1,2,3\n2,,3,4\n3,3,4,5\n",  # 缺失
    "1,1,2,3\n2,NaN,3,4\n3,3,4,5\n",
    "1,1,2,3\n2,1,Inf,4\n3,3,4,5\n",
])
def test_bad_weather_rejected_without_outputs(inputs, rows):
    inputs[0].write_text(",".join(CSV_COLUMNS) + "\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError):
        build(inputs)
    assert not inputs[2].exists()


@pytest.mark.parametrize("changes", [
    {"time": np.array([0., 0., 2.])},
    {"time": np.array([0., 1., np.nan])},
    {"time": np.array([0., 1., 3.])},  # 不同网格时间不一致
    {"time_unit": np.array("s")},
    {"temperature": np.ones((3, 3))},  # 第三个网格应为5点
    {"temperature": np.full((3, 5), np.inf)},
    {"array_axes": np.array(["depth", "time"])},
    {"air_temperature": np.ones(3)},  # 禁止覆盖源NPZ字段
])
def test_bad_temperature_last_grid_rejected_before_any_write(inputs, changes):
    rewrite(inputs[1] / "uniform_5.npz", **changes)
    with pytest.raises(ValueError):
        build(inputs)
    assert not inputs[2].exists()


def test_original_inputs_and_raw_directory_are_protected(inputs, tmp_path):
    raw_output = tmp_path / "raw" / "datasets"
    with pytest.raises(ValueError, match="raw"):
        build_datasets(inputs[0], inputs[1], raw_output, grid_sizes=GRIDS,
                       confirmed_one_to_one=True, overwrite=True)
    inputs[2].mkdir()
    original = inputs[1] / "uniform_3.npz"
    before = original.read_bytes()
    os.link(original, inputs[2] / "dataset_3.npz")
    with pytest.raises(ValueError, match="同一文件"):
        build(inputs, overwrite=True)
    assert original.read_bytes() == before


def test_csv_column_order_and_invalid_number_rejected(inputs):
    inputs[0].write_text("air_temperature,time_index,wind_speed,solar_radiation\n1,1,2,3", encoding="utf-8")
    with pytest.raises(ValueError, match="列名及顺序"):
        read_weather_csv(inputs[0])


def test_cli_passes_confirmation_and_overwrite(monkeypatch, capsys):
    received = {}
    def fake(*args, **kwargs):
        received.update(kwargs)
        return {"synthetic": True}
    monkeypatch.setattr("src.align_data.build_datasets", fake)
    monkeypatch.setattr(sys, "argv", ["align", "--confirm-one-to-one", "--overwrite"])
    main()
    assert received["confirmed_one_to_one"] is True
    assert received["overwrite"] is True
