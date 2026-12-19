"""统一数据集测试，仅使用小型合成温度和气象数据。"""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from src.align_data import ADDED_FIELDS, WEATHER_NAMES, align_weather_by_time, build_datasets, main, read_weather_csv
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
    raw = tmp_path / "raw"
    raw.mkdir()
    for j, filename in enumerate(("Air-Temperature.txt", "Wind-Speed.txt", "Solar-Radiation.txt"), start=1):
        rows = list(csv.reader(weather.read_text(encoding="utf-8").splitlines()))[1:]
        (raw / filename).write_text("".join(f"{row[0]}\t{row[j]}\n" for row in rows), encoding="utf-8")
    return weather, temperature_dir, tmp_path / "datasets"


def build(inputs, **kwargs):
    return build_datasets(*inputs, grid_sizes=GRIDS, confirmed_comsol_mapping=True,
                          raw_weather_dir=inputs[0].parent / "raw", **kwargs)


def rewrite(path, **changes):
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    arrays.update(changes)
    np.savez_compressed(path, **arrays)


def source_hashes(inputs):
    weather, temperature_dir, _ = inputs
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in [weather, *temperature_dir.glob("*.npz"),
            *(weather.parent / "raw").glob("*.txt")]}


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
            np.testing.assert_array_equal(result["weather_time_index"], [1, 1, 2])
            np.testing.assert_array_equal(result["time"], [0, 1, 2])
            np.testing.assert_array_equal(result["air_temperature"], [5.04, 5.04, 6.29])
            metadata = json.loads(result["alignment_metadata_json"].item())
            assert not metadata["interpolation"]["applied"]
            assert metadata["extrapolation"]["applied"]
            assert metadata["extrapolation"]["time_h"] == [0]
            assert not metadata["interpolation"]["confirmed"]
            assert not metadata["time_mapping"]["time_axis_modified"]
            assert metadata["time_mapping"]["confirmed"]
            assert result["weather_units_confirmed"].item()
            assert result["air_temperature_unit"].item() == "degC"
            assert metadata["sources"]["weather_csv"]["sha256"] == before[inputs[0]]
            for raw_source in metadata["sources"]["raw_weather_files"].values():
                assert raw_source["sha256"] == before[Path(raw_source["path"])]
            assert metadata["quality"]["aligned_weather_duplicate_index_count"] == 1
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
    "1,1,2,3\n",  # 源记录不足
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
                       confirmed_comsol_mapping=True, overwrite=True)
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
    monkeypatch.setattr(sys, "argv", ["align", "--confirm-comsol-mapping", "--overwrite"])
    main()
    assert received["confirmed_comsol_mapping"] is True
    assert received["overwrite"] is True


def test_mapping_uses_time_and_identifier_instead_of_position():
    # 源行故意乱序，编号字典必须仍按物理时间找到正确气象值。
    indices = np.array([3, 1, 2])
    weather = {name: indices.astype(float) * (j + 1) for j, name in enumerate(WEATHER_NAMES)}
    used, aligned = align_weather_by_time(np.array([0., 1., 2., 3.]), indices, weather)
    np.testing.assert_array_equal(used, [1, 1, 2, 3])
    for j, name in enumerate(WEATHER_NAMES):
        np.testing.assert_array_equal(aligned[name], np.array([1, 1, 2, 3]) * (j + 1))
    with pytest.raises(ValueError, match="缺少"):
        align_weather_by_time(np.arange(5), indices, weather)


@pytest.mark.parametrize("time", [[0., .5, 1.], [0., 1., 1.], [0., 2., 3.], [-1., 0., 1.], [0., 1., np.nan]])
def test_unverified_or_discontinuous_physical_times_rejected(time):
    with pytest.raises(ValueError, match="整数小时"):
        align_weather_by_time(np.array(time), np.array([1, 2, 3]), {name: np.ones(3) for name in WEATHER_NAMES})


def test_mapping_does_not_extend_beyond_confirmed_year():
    with pytest.raises(ValueError, match="已确认映射仅覆盖"):
        align_weather_by_time(np.arange(8763), np.arange(1, 8763),
                              {name: np.ones(8762) for name in WEATHER_NAMES})


def test_full_year_boundary_mapping_and_cross_grid_consistency(inputs):
    weather, temperature_dir, output_dir = inputs
    rows = [[str(i), str(i), str(i * 2), str(i * 3)] for i in range(1, 8763)]
    # 最后一个源记录使用显著哨兵值，确保它没有被错误使用。
    rows[-1][1:] = ["999999"] * 3
    with weather.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    for j, filename in enumerate(("Air-Temperature.txt", "Wind-Speed.txt", "Solar-Radiation.txt"), start=1):
        (weather.parent / "raw" / filename).write_text("".join(f"{row[0]}\t{row[j]}\n" for row in rows), encoding="utf-8")
    for n in GRIDS:
        rewrite(temperature_dir / f"uniform_{n}.npz", time=np.arange(8762, dtype=float),
                temperature=np.arange(8762 * n, dtype=np.float32).reshape(8762, n))
    before = source_hashes(inputs)
    build(inputs)
    expected = np.maximum(np.arange(8762), 1)
    previous = None
    for n in GRIDS:
        with np.load(output_dir / f"dataset_{n}.npz", allow_pickle=False) as d, np.load(
            temperature_dir / f"uniform_{n}.npz", allow_pickle=False
        ) as s:
            np.testing.assert_array_equal(d["weather_time_index"], expected)
            np.testing.assert_array_equal(d["temperature"], s["temperature"])
            np.testing.assert_array_equal(d["time"], np.arange(8762))
            assert len(np.unique(d["time"])) == 8762
            current = {name: d[name] for name in (*WEATHER_NAMES, "time")}
            if previous is not None:
                for name in current:
                    np.testing.assert_array_equal(current[name], previous[name])
            previous = current
            for j, name in enumerate(WEATHER_NAMES, start=1):
                np.testing.assert_array_equal(d[name], expected * j)
                assert d[name][0] == d[name][1]
                assert d[name][2] == 2 * j
                assert d[name][-1] == 8761 * j
                assert not np.any(d[name] == 999999)
            for name in d.files:
                if d[name].dtype.kind in "fc":
                    assert np.isfinite(d[name]).all()
            meta = json.loads(d["alignment_metadata_json"].item())
            assert meta["time_mapping"]["unused_weather_indices"] == [8762]
            assert not meta["time_mapping"]["weather_record_8762_used"]
    assert source_hashes(inputs) == before


def test_mapped_rebuild_guards(tmp_path, monkeypatch):
    """合成元数据只触发写入前检查，不分配多年数据。"""
    from src.align_data import rebuild_mapped

    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / "manifest.json"
    evidence = {
        "effective_time_h": [0, 175200],
        "time_basis": "user_confirmed_COMSOL_range(0,1,175200)_hours",
        "user_confirmations_date": "2026-12-19",
        "mapping": "0->1; t>=1 ->same index; no temporal interpolation",
        "source_files": {},
    }
    manifest.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="data/processed"):
        rebuild_mapped(manifest, Path("data/raw"), Path("coordinates"))
    output = Path("data/processed/example")
    output.mkdir(parents=True)
    existing = output / "reference_deg_c.npy"
    existing.write_bytes(b"synthetic")
    with pytest.raises(FileExistsError):
        rebuild_mapped(manifest, output, Path("coordinates"))
    assert existing.read_bytes() == b"synthetic"
    evidence["effective_time_h"] = [0, 8761]
    manifest.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="时间"):
        rebuild_mapped(manifest, output, Path("coordinates"))
