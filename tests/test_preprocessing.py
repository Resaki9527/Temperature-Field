"""小型合成数据测试，不依赖真实 COMSOL 文件。"""

import json
import os
import sys

import numpy as np
import pytest

from src.process import (
    TemperatureExport, group_nodes, interpolate_uniform, lateral_statistics,
    layer_labels, quality_report, read_temperature_txt, save_temperature_npz,
    run_preprocessing,
    main,
)


def synthetic_export() -> TemperatureExport:
    """六个界面深度、三个横向节点、两个小时的显式线性温度场。"""
    depth = np.array([0., .04, .18, .54, .74, 3.74])
    x = np.array([0., .001, .002])
    xy = np.array([(xi, .18 - z) for z in depth for xi in x])
    time = np.array([0., 1.])
    temp = 10 + 2 * (.18 - xy[:, 1, None]) + 100 * xy[:, 0, None] + time
    order = np.random.default_rng(42).permutation(len(xy))
    return TemperatureExport(xy[order], time, temp[order], [], {"time_unit": "h"})


def write_export(path, *, header_times="T (degC) @ t=0 T (degC) @ t=1",
                 rows="0 .18 10 11\n.001 .18 12 13\n"):
    path.write_text("% Dimension: 2\n% Nodes: 2\n% Expressions: 2\n"
                    "% Length unit: m\n% X Y " + header_times + "\n" + rows, encoding="utf-8")


def test_reader_preserves_times_and_headers(tmp_path):
    path = tmp_path / "synthetic.txt"
    write_export(path, header_times="T (degC) @ t=0 T (degC) @ t=8761")
    data = read_temperature_txt(path, time_unit="h")
    np.testing.assert_array_equal(data.time, [0, 8761])
    assert data.temperature_deg_c.shape == (2, 2)
    assert data.metadata["time_unit"] == "h"
    assert data.headers[0] == "% Dimension: 2"


@pytest.mark.parametrize("header", ["T (degC) @ t=1 T (degC) @ t=1",
    "T (degC) @ t=1 T (degC) @ t=0", "T (K) @ t=0 T (K) @ t=1",
    "T (degC) @ t=0 extra T (degC) @ t=1"])
def test_reader_rejects_ambiguous_headers(tmp_path, header):
    path = tmp_path / "synthetic.txt"
    write_export(path, header_times=header)
    with pytest.raises(ValueError):
        read_temperature_txt(path)


def test_reader_rejects_column_and_node_mismatch(tmp_path):
    path = tmp_path / "synthetic.txt"
    write_export(path, rows="0 .18 10 11 12\n.001 .18 12 13 14\n")
    with pytest.raises(ValueError, match="列数"):
        read_temperature_txt(path)
    write_export(path, rows="0 .18 10 11\n")
    with pytest.raises(ValueError, match="Nodes"):
        read_temperature_txt(path)


def test_shuffled_nodes_and_small_coordinate_noise():
    data = synthetic_export()
    depth, indices = group_nodes(data.coordinates_m, expected_depths=6, expected_lateral=3)
    np.testing.assert_allclose(depth, [0, .04, .18, .54, .74, 3.74])
    np.testing.assert_allclose(data.coordinates_m[indices, 0], np.tile([0, .001, .002], (6, 1)))
    noisy = data.coordinates_m.copy()
    noisy[:, 1] += np.random.default_rng(7).uniform(-1e-10, 1e-10, len(noisy))
    noisy_depth, _ = group_nodes(noisy, expected_depths=6, expected_lateral=3)
    np.testing.assert_allclose(noisy_depth, depth, atol=1e-8, rtol=0)


def test_quality_rejects_duplicates_and_nonfinite_values():
    data = synthetic_export()
    data.coordinates_m[1] = data.coordinates_m[0]
    data.temperature_deg_c[0, 0] = np.nan
    data.temperature_deg_c[1, 1] = np.inf
    report = quality_report(data)
    assert not report["valid"]
    assert report["duplicate_coordinate_pair_count"] == 1
    assert report["temperature_nan_count"] == 1
    assert report["temperature_inf_count"] == 1
    with pytest.raises(ValueError, match="重复"):
        group_nodes(data.coordinates_m, expected_depths=6, expected_lateral=3)


def test_missing_nodes_rejected_and_depth_dependent_x_grid_preserved():
    data = synthetic_export()
    with pytest.raises(ValueError, match="实际深度数"):
        group_nodes(data.coordinates_m[:-1], expected_depths=6, expected_lateral=3)
    depth, indices = group_nodes(data.coordinates_m, expected_depths=6, expected_lateral=3)
    data.coordinates_m[indices[1, 1], 0] += 1e-5
    _, updated = group_nodes(data.coordinates_m, expected_depths=6, expected_lateral=3)
    np.testing.assert_array_equal(updated, indices)


def test_lateral_statistics_detect_nonuniformity():
    data = synthetic_export()
    depth, indices = group_nodes(data.coordinates_m, expected_depths=6, expected_lateral=3)
    arrays, report = lateral_statistics(data, indices, depth)
    np.testing.assert_allclose(arrays["lateral_spread"], .2)
    np.testing.assert_allclose(arrays["left_minus_mean"], -.1, atol=1e-12)
    np.testing.assert_allclose(arrays["right_minus_mean"], .1, atol=1e-12)
    np.testing.assert_allclose(arrays["temperature_p95"] - arrays["temperature_mean"], .09, atol=1e-12)
    assert report["asphalt"]["depth_count"] == 3
    assert not report["passes_provisional_screen"]


def test_layer_and_interface_conventions():
    labels = layer_labels(np.array([0., .02, .04, .18, .54, .74, 3.74]))
    assert labels["layer_name"].tolist() == ["SMA", "SMA", "AC", "base", "subbase", "subgrade", "subgrade"]
    assert labels["interface_id"].tolist() == [0, -1, 1, 2, 3, 4, 5]
    assert labels["asphalt_mask"].tolist() == [True, True, True, True, False, False, False]
    with pytest.raises(ValueError):
        layer_labels(np.array([-0.1]))


@pytest.mark.parametrize("n", [256, 512, 1024])
def test_linear_interpolation_exact_and_boundary_preserved(n):
    depth = np.array([0., .04, .18, .54, .74, 3.74])
    temp = np.array([10 + 2 * depth, 20 - 3 * depth])
    grid, result, report = interpolate_uniform(depth, temp, n)
    assert result.shape == (2, n)
    np.testing.assert_allclose(result, [10 + 2 * grid, 20 - 3 * grid], rtol=1e-12, atol=1e-12)
    assert grid[0] == 0 and grid[-1] == 3.74
    assert report["surface_error_K"] == 0
    assert report["bottom_error_K"] == 0
    assert report["roundtrip_absolute_error_K"]["max"] < 1e-12


def test_nonlinear_interpolation_diagnostics_are_not_trivially_zero():
    depth = np.array([0., .04, .18, .54, .74, 3.74])
    _, _, report = interpolate_uniform(depth, depth[None, :] ** 2, 256)
    assert report["roundtrip_absolute_error_K"]["max"] > 0
    assert report["interior_leave_one_depth_out_absolute_error_K"]["max"] > 0
    with pytest.raises(ValueError):
        interpolate_uniform(depth[::-1], depth[None, :], 256)
    with pytest.raises(ValueError):
        interpolate_uniform(depth, np.ones((6, 2)), 256)


def test_npz_axes_units_metadata_and_no_overwrite(tmp_path):
    path = tmp_path / "synthetic.npz"
    depth = np.array([0., .18, 3.74])
    time = np.array([0., 1.])
    temperature = np.ones((2, 3))
    save_temperature_npz(path, depth, time, temperature, {"time_unit": "h", "synthetic": True})
    with np.load(path, allow_pickle=False) as saved:
        assert saved["temperature"].shape == (2, 3)
        assert saved["array_axes"].tolist() == ["time", "depth"]
        assert saved["temperature_unit"].item() == "degC"
        assert saved["time_unit"].item() == "h"
        assert json.loads(saved["metadata_json"].item())["synthetic"]
    with pytest.raises(FileExistsError):
        save_temperature_npz(path, depth, time, temperature, {"time_unit": "h"})
    save_temperature_npz(path, depth, time, temperature * 2, {"time_unit": "h"}, overwrite=True)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["temperature"], temperature * 2)


@pytest.mark.parametrize("existing_directory", [False, True])
def test_pipeline_reports_before_reduction_and_preserves_source(tmp_path, monkeypatch, existing_directory):
    """验证自动建目录、非空目录复用、覆盖开关及源文件和其他文件保护。"""
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    data = synthetic_export()
    source = tmp_path / "synthetic.txt"
    with source.open("w", encoding="utf-8") as stream:
        stream.write("% Dimension: 2\n% Nodes: 18\n% Expressions: 2\n% Length unit: m\n"
                     "% X Y T (degC) @ t=0 T (degC) @ t=1\n")
        np.savetxt(stream, np.column_stack([data.coordinates_m, data.temperature_deg_c]))
    before = source.read_bytes()
    output = tmp_path / "output"
    if existing_directory:
        output.mkdir()
        (output / "notes.txt").write_bytes(b"keep user notes")
        (output / "other").mkdir()
        (output / "other" / "keep.bin").write_bytes(b"keep nested content")
        (output / "uniform_999.npz").write_bytes(b"not a target in this run")
    report = run_preprocessing(source, output, time_unit="h", grid_sizes=(8,),
                               expected_depths=6, expected_lateral=3)
    assert source.read_bytes() == before
    assert (output / "lateral_report_before_reduction.json").exists()
    assert not report["lateral"]["passes_provisional_screen"]
    assert len(list(output.glob("*.png"))) == 4
    with np.load(output / "uniform_8.npz", allow_pickle=False) as saved:
        assert saved["temperature"].shape == (2, 8)
        assert not json.loads(saved["metadata_json"].item())["lateral_screen_passed"]
    snapshot = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_preprocessing(source, output, time_unit="h", grid_sizes=(8,),
                          expected_depths=6, expected_lateral=3)
    assert snapshot == {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    # 确认各类目标均可被显式替换，且其他文件不被删除或改写。
    for name in report["output_files"]:
        (output / name).write_bytes(b"old result")
    updated = run_preprocessing(source, output, time_unit="h", grid_sizes=(8,),
                                expected_depths=6, expected_lateral=3, overwrite=True)
    assert source.read_bytes() == before
    assert json.loads((output / "report.json").read_text(encoding="utf-8"))["quality"]["valid"]
    for name in ("quality_report.json", "lateral_report_before_reduction.json"):
        json.loads((output / name).read_text(encoding="utf-8"))
    for path in output.glob("*.png"):
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for name in ("original_depth_mean.npz", "uniform_8.npz", "lateral_diagnostics.npz"):
        with np.load(output / name, allow_pickle=False) as saved:
            assert len(saved.files) > 0
    if existing_directory:
        for name in ("notes.txt", "other/keep.bin", "uniform_999.npz"):
            assert (output / name).read_bytes() == snapshot[type(output)(name)]
            assert name not in updated["output_files"]


def test_late_output_collision_rejected_before_any_write(tmp_path):
    source = tmp_path / "synthetic.txt"
    write_export(source)
    output = tmp_path / "existing"
    output.mkdir()
    target = output / "uniform_512.npz"
    target.write_bytes(b"original result")
    with pytest.raises(FileExistsError, match="uniform_512.npz.*--overwrite"):
        run_preprocessing(source, output)
    assert list(output.iterdir()) == [target]
    assert target.read_bytes() == b"original result"


@pytest.mark.parametrize("overwrite", [False, True])
def test_input_cannot_be_an_output_target(tmp_path, overwrite):
    source = tmp_path / "quality_report.json"
    write_export(source)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="同一文件"):
        run_preprocessing(source, tmp_path, overwrite=overwrite)
    assert source.read_bytes() == before


def test_overwrite_rejects_hardlink_to_raw_data(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    source = raw / "synthetic.txt"
    write_export(source)
    other = raw / "other-simulation.txt"
    other.write_bytes(b"another original simulation")
    output = tmp_path / "output"
    output.mkdir()
    os.link(other, output / "nodes.png")
    with pytest.raises(ValueError, match="硬链接"):
        run_preprocessing(source, output, overwrite=True)
    assert other.read_bytes() == b"another original simulation"
    assert not (output / "quality_report.json").exists()


@pytest.mark.parametrize("flag", [[], ["--overwrite"]])
def test_cli_overwrite_is_opt_in(monkeypatch, tmp_path, flag):
    received = {}
    monkeypatch.setattr("src.process.run_preprocessing", lambda *args, **kwargs: received.update(kwargs))
    monkeypatch.setattr(sys, "argv", ["process", "synthetic.txt", "--output", str(tmp_path), *flag])
    main()
    assert received["overwrite"] is bool(flag)


def test_failed_quality_report_and_raw_output_guard(tmp_path):
    source = tmp_path / "synthetic.txt"
    write_export(source, rows="0 .18 NaN 11\n.001 .18 12 Inf\n")
    output = tmp_path / "failure"
    with pytest.raises(ValueError, match="数据质量检查失败"):
        run_preprocessing(source, output)
    assert (output / "quality_report.json").exists()
    assert not list(output.glob("*.npz"))
    for overwrite in (False, True):
        with pytest.raises(ValueError, match="raw"):
            run_preprocessing(source, tmp_path / "raw" / "output", overwrite=overwrite)
