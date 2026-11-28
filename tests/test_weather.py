"""气象预处理测试；所有输入均为小型合成数据。"""

import csv
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

from src.process_weather import (
    CSV_COLUMNS, WEATHER_FILES, main, read_weather_txt,
    run_weather_preprocessing, weather_statistics,
)


@pytest.fixture(autouse=True)
def isolated_working_directory(tmp_path, monkeypatch):
    """默认metrics报告只写入每个测试的临时工作目录。"""
    monkeypatch.chdir(tmp_path)


def make_sources(directory: Path, *, encoding: str = "gbk") -> None:
    directory.mkdir(parents=True)
    values = {
        "air_temperature": ["5.0400", "6.2900000000000000000001", "-1.00", "20"],
        "wind_speed": ["0.800", "8.09567786E-1", "0", "2"],
        "solar_radiation": ["78.09777778", "225.9377778", "0.000", "100"],
    }
    for name, filename in WEATHER_FILES.items():
        lines = [f"{i}\t{value}\t气象平台说明\t\n" for i, value in enumerate(values[name], start=1)]
        (directory / filename).write_text("".join(lines), encoding=encoding)


@pytest.mark.parametrize("encoding", ["gbk", "utf-8-sig"])
def test_reader_encoding_extra_text_precision_and_full_counts(tmp_path, encoding):
    make_sources(tmp_path / "input", encoding=encoding)
    series = read_weather_txt(tmp_path / "input" / "Air-Temperature.txt", 3)
    assert series.time_index == [1, 2, 3]
    assert series.value_text == ["5.0400", "6.2900000000000000000001", "-1.00"]
    assert series.metadata["encoding"] == encoding
    assert series.metadata["full_file"]["valid_records"] == 4
    assert series.metadata["full_file"]["records_with_nonempty_extra_columns"] == 4
    assert series.metadata["selected_shape"] == [3, 2]


@pytest.mark.parametrize("bad_row", ["2\t\n", "\t6\n", "2\n", "2\tNaN\n",
    "2\tInf\n", "2\t-Infinity\n", "2\tbad\n", "x\t3\n"])
def test_reader_rejects_bad_prefix_without_silent_skipping(tmp_path, bad_row):
    source = tmp_path / "bad.txt"
    source.write_text("1\t5\n" + bad_row + "3\t7\n4\t8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="无效记录"):
        read_weather_txt(source, 3)


def test_blank_lines_tail_problems_and_insufficient_records(tmp_path):
    source = tmp_path / "synthetic.txt"
    source.write_text("\n1\t1\n \n2\t2\tmetadata\n3\tNaN\n4\t\n", encoding="utf-8")
    series = read_weather_txt(source, 2)
    assert series.metadata["full_file"]["blank_lines"] == 2
    assert series.metadata["full_file"]["valid_records"] == 2
    assert series.metadata["full_file"]["nan_records"] == 1
    assert series.metadata["full_file"]["missing_records"] == 1
    source.write_text("1\t1\n\n2\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="有效数据不足"):
        read_weather_txt(source, 3)


def test_duplicate_time_and_invalid_count(tmp_path):
    source = tmp_path / "synthetic.txt"
    source.write_text("1\t1\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复时间编号"):
        read_weather_txt(source, 2)
    for count in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="正整数"):
            read_weather_txt(source, count)


def test_statistics_use_decimal_and_keep_units_unconverted():
    stats = weather_statistics(["0.100000000000000000001", "0.2", "0.3"])
    assert Decimal(stats["min"]) == Decimal("0.100000000000000000001")
    assert Decimal(stats["max"]) == Decimal("0.3")
    assert Decimal(stats["mean"]) > Decimal("0.2")
    assert stats["missing_count"] == 0


@pytest.mark.parametrize("existing", [False, True])
def test_pipeline_csv_contract_preservation_and_explicit_overwrite(tmp_path, existing):
    inputs = tmp_path / "raw" / "city"
    make_sources(inputs)
    originals = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs.iterdir()}
    output = tmp_path / "processed" / "city" / "weather.csv"
    if existing:
        output.parent.mkdir(parents=True)
        (output.parent / "notes.txt").write_bytes(b"user notes")
        (output.parent / "temperature.npz").write_bytes(b"existing temperature results")
    report = run_weather_preprocessing(inputs, output, 3)
    report_path = Path(report["report_path"])
    summary_path = Path(report["summary_path"])
    assert report_path == tmp_path / "results/metrics/city_weather_preprocessing.json"
    summary = summary_path.read_text(encoding="utf-8")
    assert summary.startswith("# city气象条件预处理结果")
    assert "## 气象变量统计" in summary and "## 数据产物" in summary
    assert report["shape"] == [3, 4]
    assert report["time_index"]["identical_across_files"]
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == list(CSV_COLUMNS)
    assert rows[1] == ["1", "5.0400", "0.800", "78.09777778"]
    assert rows[2] == ["2", "6.2900000000000000000001", "8.09567786E-1", "225.9377778"]
    assert len(rows) == 4
    before = {p.name: p.read_bytes() for p in output.parent.iterdir()}
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_weather_preprocessing(inputs, output, 3)
    assert {p.name: p.read_bytes() for p in output.parent.iterdir()} == before
    output.write_bytes(b"old CSV")
    report_path.write_bytes(b"old report")
    summary_path.write_bytes(b"old summary")
    run_weather_preprocessing(inputs, output, 3, overwrite=True)
    assert output.read_text(encoding="utf-8").startswith(",".join(CSV_COLUMNS))
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert "## 气象变量统计" in summary_path.read_text(encoding="utf-8")
    assert saved["assumed_units"]["air_temperature"] == "degC"
    assert all(not flag for flag in saved["transformations"].values())
    assert originals == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs.iterdir()}
    if existing:
        for name in ("notes.txt", "temperature.npz"):
            assert (output.parent / name).read_bytes() == before[name]


@pytest.mark.parametrize("suffix", ["json", "md"])
def test_report_collision_prevents_csv_write(tmp_path, suffix):
    inputs = tmp_path / "input"
    make_sources(inputs)
    report = tmp_path / "results" / "metrics" / f"input_weather_preprocessing.{suffix}"
    report.parent.mkdir(parents=True)
    report.write_bytes(b"existing report")
    with pytest.raises(FileExistsError, match="input_weather_preprocessing"):
        run_weather_preprocessing(inputs, tmp_path / "weather.csv", 3)
    assert not (tmp_path / "weather.csv").exists()
    assert report.read_bytes() == b"existing report"


@pytest.mark.parametrize("indices", [[1, 3, 2], [2, 3, 4]])
def test_mismatched_or_shifted_time_indices_rejected(tmp_path, indices):
    inputs = tmp_path / "input"
    make_sources(inputs, encoding="utf-8-sig")
    names = ["Wind-Speed.txt"] if indices[0] == 1 else list(WEATHER_FILES.values())
    for name in names:
        (inputs / name).write_text("".join(f"{i}\t1\n" for i in indices), encoding="utf-8")
    with pytest.raises(ValueError, match="时间编号"):
        run_weather_preprocessing(inputs, tmp_path / "weather.csv", 3)
    assert not (tmp_path / "weather.csv").exists()


def test_raw_input_and_hardlink_protection(tmp_path):
    inputs = tmp_path / "input"
    make_sources(inputs)
    for output in (inputs / "weather.csv", tmp_path / "raw" / "weather.csv"):
        with pytest.raises(ValueError, match="原始数据目录"):
            run_weather_preprocessing(inputs, output, 3, overwrite=True)
    output = tmp_path / "weather.csv"
    original = inputs / "Air-Temperature.txt"
    before = original.read_bytes()
    os.link(original, output)
    with pytest.raises(ValueError, match="同一文件"):
        run_weather_preprocessing(inputs, output, 3, overwrite=True)
    assert original.read_bytes() == before


@pytest.mark.parametrize("flag", [[], ["--overwrite"]])
def test_cli_options_and_defaults(tmp_path, monkeypatch, flag):
    captured = {}
    def fake_run(input_dir, output, count, *, overwrite, report_dir):
        captured.update(input_dir=input_dir, output=output, count=count, overwrite=overwrite, report_dir=report_dir)
        return {"synthetic": True}
    monkeypatch.setattr("src.process_weather.run_weather_preprocessing", fake_run)
    monkeypatch.setattr(sys, "argv", ["weather", *flag])
    main()
    assert captured == {"input_dir": Path("data/raw/weihai"),
                        "output": Path("data/processed/weihai/weather.csv"),
                        "count": 8762, "overwrite": bool(flag), "report_dir": Path("results/metrics")}
    monkeypatch.setattr(sys, "argv", ["weather", "--input-dir", str(tmp_path / "another-city"),
        "--output", str(tmp_path / "city.csv"), "--count", "2", "--report-dir", str(tmp_path / "analysis"), *flag])
    main()
    assert captured["count"] == 2
    assert captured["output"] == tmp_path / "city.csv"
    assert captured["report_dir"] == tmp_path / "analysis"


def test_custom_report_directory_and_raw_report_guard(tmp_path):
    inputs = tmp_path / "another_city"
    make_sources(inputs)
    output = tmp_path / "processed" / "weather.csv"
    report_dir = tmp_path / "analysis"
    report = run_weather_preprocessing(inputs, output, 3, report_dir=report_dir)
    assert Path(report["report_path"]) == report_dir / "another_city_weather_preprocessing.json"
    assert Path(report["summary_path"]).is_file()
    with pytest.raises(ValueError, match="原始数据目录"):
        run_weather_preprocessing(inputs, tmp_path / "new.csv", 3, report_dir=inputs)


def test_default_count_includes_record_8762_without_offset(tmp_path):
    """合成8763条记录，验证读取及流程默认只保留前8762条且数值文本不变。"""
    inputs = tmp_path / "synthetic_city"
    inputs.mkdir()
    content = "".join(f"{i}\t{i}.00100\textra\n" for i in range(1, 8764))
    for filename in WEATHER_FILES.values():
        (inputs / filename).write_text(content, encoding="utf-8")
    series = read_weather_txt(inputs / "Air-Temperature.txt")
    assert len(series.time_index) == 8762
    assert series.time_index == list(range(1, 8763))
    report = run_weather_preprocessing(inputs, tmp_path / "weather.csv")
    assert report["requested_records"] == 8762
    assert report["shape"] == [8762, 4]
    assert report["time_index"]["identical_across_files"]
    assert report["time_index"]["end"] == 8762
    with (tmp_path / "weather.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert len(rows) == 8763
    assert rows[1] == ["1", "1.00100", "1.00100", "1.00100"]
    assert rows[-1] == ["8762", "8762.00100", "8762.00100", "8762.00100"]
