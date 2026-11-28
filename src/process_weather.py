"""独立整理气象时间序列；保留时间编号和数值文本，不转换单位或对齐温度场。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import json
from pathlib import Path
import re
from typing import Any


WEATHER_FILES = {
    "air_temperature": "Air-Temperature.txt",
    "wind_speed": "Wind-Speed.txt",
    "solar_radiation": "Solar-Radiation.txt",
}
ASSUMED_UNITS = {"air_temperature": "degC", "wind_speed": "m/s", "solar_radiation": "W/m^2"}
CSV_COLUMNS = ("time_index", *WEATHER_FILES)


@dataclass
class WeatherSeries:
    """截取的 (record,) 时间编号和原始数值文本，以及全文件检查信息。

    time_index 无已确认的时间单位；气象变量单位只在报告中作待确认假设。
    """

    time_index: list[int]
    time_text: list[str]
    value_text: list[str]
    metadata: dict[str, Any]


def read_weather_txt(path: str | Path, count: int = 8762) -> WeatherSeries:
    """读取无表头Tab文件，忽略第三列起的内容，保留前count条有效记录。

    自动严格尝试UTF-8（含BOM）及GBK。空白行忽略并计数；截取完成前
    出现缺列、缺失、非法编号、非数值、NaN或Inf时拒绝，避免跳行错位。
    扫描全文件以报告总行数、有效数和问题数；截取范围外的问题仅记录。
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("截取记录数必须是正整数")
    path = Path(path)
    content = path.read_bytes()
    for encoding in ("utf-8-sig", "gbk"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"{path} 无法使用UTF-8或GBK严格解码，请核实原始编码")

    indices: list[int] = []
    time_text: list[str] = []
    value_text: list[str] = []
    counters = {"total_lines": 0, "blank_lines": 0, "nonblank_lines": 0,
                "valid_records": 0, "invalid_records": 0,
                "missing_records": 0, "nan_records": 0, "inf_records": 0,
                "invalid_time_records": 0, "nonnumeric_value_records": 0,
                "records_with_nonempty_extra_columns": 0,
                "duplicate_time_records_full_file": 0}
    invalid_examples = []
    prefix_errors = []
    seen: set[int] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        counters["total_lines"] += 1
        if not line.strip():
            counters["blank_lines"] += 1
            continue
        counters["nonblank_lines"] += 1
        fields = line.split("\t")
        if any(field.strip() for field in fields[2:]):
            counters["records_with_nonempty_extra_columns"] += 1
        issue = None
        if len(fields) < 2 or not fields[0].strip() or not fields[1].strip():
            issue = "missing_records"
        elif not re.fullmatch(r"[0-9]+", fields[0].strip()):
            issue = "invalid_time_records"
        else:
            try:
                value = Decimal(fields[1].strip())
            except InvalidOperation:
                issue = "nonnumeric_value_records"
            else:
                if value.is_nan():
                    issue = "nan_records"
                elif value.is_infinite():
                    issue = "inf_records"
        if issue:
            counters[issue] += 1
            counters["invalid_records"] += 1
            detail = {"line": line_number, "issue": issue}
            if len(invalid_examples) < 10:
                invalid_examples.append(detail)
            if len(indices) < count and len(prefix_errors) < 10:
                prefix_errors.append(detail)
            continue
        index = int(fields[0].strip())
        if index in seen:
            counters["duplicate_time_records_full_file"] += 1
        seen.add(index)
        counters["valid_records"] += 1
        if len(indices) < count:
            indices.append(index)
            time_text.append(fields[0].strip())
            value_text.append(fields[1].strip())
    if prefix_errors:
        raise ValueError(f"{path} 截取范围内存在无效记录，不允许静默跳过：{prefix_errors}")
    if len(indices) != count:
        raise ValueError(f"{path} 有效数据不足：需要{count}条，实际{len(indices)}条")
    duplicate_count = len(indices) - len(set(indices))
    if duplicate_count:
        raise ValueError(f"{path} 截取数据存在{duplicate_count}条重复时间编号")
    return WeatherSeries(indices, time_text, value_text,
        {"source": str(path.resolve()), "source_sha256": hashlib.sha256(content).hexdigest(),
         "source_size_bytes": len(content), "encoding": encoding,
         "full_file": counters, "invalid_examples_first_10": invalid_examples,
         "selected_shape": [count, 2], "selected_missing_count": 0,
         "selected_nan_count": 0, "selected_inf_count": 0,
         "selected_duplicate_time_count": duplicate_count})


def weather_statistics(values: list[str]) -> dict[str, Any]:
    """对原始十进制值统计；极值为精确十进制，均值至少保留50位有效数字。

    数值及统计的单位由报告的待确认单位字段定义，不执行转换。
    JSON以字符串保存统计数值，避免二进制浮点导致的小数精度损失。
    """
    decimals = [Decimal(value) for value in values]
    if not decimals or any(not value.is_finite() for value in decimals):
        raise ValueError("统计输入不能为空或含非有限数")
    min_exponent = min(value.as_tuple().exponent for value in decimals)
    max_adjusted = max(value.adjusted() for value in decimals)
    with localcontext() as context:
        context.prec = max(50, max_adjusted - min_exponent + len(str(len(values))) + 10)
        mean = sum(decimals, Decimal(0)) / Decimal(len(decimals))
    return {"count": len(values), "shape": [len(values)],
            "min": str(min(decimals)), "max": str(max(decimals)), "mean": str(mean),
            "missing_count": 0, "nan_count": 0, "inf_count": 0}


def render_weather_summary(report: dict[str, Any]) -> str:
    """按温度场报告风格生成中文Markdown摘要；完整精度仍保留在JSON中。"""
    city = "威海" if report["city"] == "weihai" else report["city"]
    time = report["time_index"]
    rows = [f"# {city}气象条件预处理结果", "",
            f"数据文件：`{report['output']}`。原始文件只读，未修改已有温度场结果。", "",
            "## 质量与时间编号", "",
            "| 原始文件 | 全文件有效记录数 | 编码 | 截取形状 |", "|---|---:|---|---|"]
    for name, source in report["sources"].items():
        rows.append(f"| {WEATHER_FILES[name]} | {source['full_file']['valid_records']} | "
                    f"{source['encoding']} | ({source['selected_shape'][0]}, 2) |")
    rows += ["", f"- 合并数据形状为({report['shape'][0]}, {report['shape'][1]})，不含CSV表头。",
             f"- 三个文件的截取时间编号完全一致，连续为{time['start']}…{time['end']}，未减1或改变时间单位。",
             "- 截取数据缺失值、重复时间编号、NaN和Inf均为0。",
             "- 第三列起的附加文字信息被忽略，前两列有效的记录仍保留。", "",
             "## 气象变量统计", "", "单位均为暂定理解，须经原始数据来源及COMSOL设置确认，未进行单位转换。", "",
             "| 变量 | 暂定单位 | 最小值 | 最大值 | 平均值（展示至小数点后8位） | 缺失值数 |",
             "|---|---|---:|---:|---:|---:|"]
    for name, stats in report["statistics"].items():
        rows.append(f"| {name} | {report['assumed_units'][name]} | {stats['min']} | {stats['max']} | "
                    f"{Decimal(stats['mean']):.8f} | {stats['missing_count']} |")
    rows += ["", "## 处理约定", "",
             "- CSV保留原始时间编号和气象数值文本精度，仅去除字段外围空白。",
             "- 不插值、不归一化、不标准化、不转换单位，不与温度场合并。",
             "- time_index为原始编号；其单位、日期和与COMSOL时间轴的关系仍需核实。", "",
             "## 数据产物", "",
             f"- `{report['output']}`：列顺序为time_index、air_temperature、wind_speed、solar_radiation。",
             f"- `{report['report_path']}`：完整精度统计、源文件SHA-256、编码和质量检查信息。",
             f"- `{report['summary_path']}`：本中文结果摘要。", "",
             "程序与使用说明分别见`src/process_weather.py`和`docs/weather_preprocessing.md`。", ""]
    return "\n".join(rows)


def _check_targets(targets: list[Path], sources: list[Path], input_dir: Path,
                   overwrite: bool) -> None:
    """写入前检查全部目标，始终保护原始输入、raw目录及链接文件。"""
    for target in targets:
        resolved = target.resolve()
        if "raw" in {part.lower() for part in resolved.parts} or resolved.is_relative_to(input_dir.resolve()):
            raise ValueError(f"禁止向原始数据目录写入：{target}")
        for source in sources:
            if resolved == source.resolve() or (target.exists() and target.samefile(source)):
                raise ValueError(f"输出目标与原始输入为同一文件：{target}")
        if target.is_symlink():
            raise ValueError(f"不允许写入符号链接：{target}")
        if target.exists():
            if not target.is_file():
                raise IsADirectoryError(f"输出路径不是普通文件：{target}")
            if not overwrite:
                raise FileExistsError(f"目标输出文件已存在：{target}；默认拒绝覆盖，需要显式指定 --overwrite")
            if target.stat().st_nlink > 1:
                raise ValueError(f"不允许覆盖硬链接文件：{target}")


def run_weather_preprocessing(input_dir: str | Path = "data/raw/weihai",
                               output: str | Path = "data/processed/weihai/weather.csv",
                               count: int = 8762, *, overwrite: bool = False,
                               report_dir: str | Path = "results/metrics") -> dict[str, Any]:
    """合并为(record,4) CSV，在report_dir保存JSON及中文Markdown报告。

    保留时间编号与值的文本精度；单位不转换。输出目录可存在且无需为空，
    仅显式overwrite=True可覆盖本次CSV、JSON及Markdown，不删除其他文件。
    """
    input_dir, output = Path(input_dir), Path(output)
    if output.suffix.lower() != ".csv":
        raise ValueError("输出文件必须使用.csv扩展名")
    report_dir = Path(report_dir)
    stem = f"{input_dir.name}_{output.stem}_preprocessing"
    report_path = report_dir / f"{stem}.json"
    summary_path = report_dir / f"{stem}.md"
    targets = [output, report_path, summary_path]
    sources = [input_dir / name for name in WEATHER_FILES.values()]
    _check_targets(targets, sources, input_dir, overwrite)
    series = {name: read_weather_txt(input_dir / filename, count) for name, filename in WEATHER_FILES.items()}
    reference = series["air_temperature"].time_index
    if any(item.time_index != reference for item in series.values()):
        raise ValueError("三个气象文件截取后的时间编号不完全一致，禁止按行强行合并")
    if reference != list(range(1, count + 1)):
        raise ValueError(f"时间编号应连续为1到{count}，不允许重排、补齐或偏移")
    report: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output": str(output.resolve()), "report_path": str(report_path.resolve()),
        "summary_path": str(summary_path.resolve()), "city": input_dir.name,
        "columns": list(CSV_COLUMNS), "shape": [count, 4], "requested_records": count,
        "time_index": {"start": reference[0], "end": reference[-1], "identical_across_files": True,
                       "continuous": True, "duplicate_count": 0, "missing_count": 0,
                       "unit": "unconfirmed_index", "offset_applied": False},
        "assumed_units": ASSUMED_UNITS,
        "units_status": "待原始数据来源及COMSOL设置确认；本次不执行单位转换",
        "numeric_storage": "CSV保留原始前两列数值文本（仅去除字段外围空白）；统计数值为十进制字符串",
        "transformations": {"interpolation": False, "normalization": False,
                            "standardization": False, "unit_conversion": False, "temperature_alignment": False},
        "sources": {name: item.metadata for name, item in series.items()},
        "statistics": {name: weather_statistics(item.value_text) for name, item in series.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    # 校验结束后再写文件；默认排他创建，避免检查后出现同名文件时静默覆盖。
    _check_targets(targets, sources, input_dir, overwrite)
    mode = "w" if overwrite else "x"
    with output.open(mode, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(zip(series["air_temperature"].time_text,
                             *(series[name].value_text for name in WEATHER_FILES), strict=True))
    with report_path.open(mode, encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with summary_path.open(mode, encoding="utf-8") as stream:
        stream.write(render_weather_summary(report))
    return report


def main() -> None:
    """命令行入口；时间编号保持原值，单位不转换，不对齐温度场。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw/weihai"), help="三个原始气象TXT所在目录")
    parser.add_argument("--output", type=Path, default=Path("data/processed/weihai/weather.csv"), help="目标CSV")
    parser.add_argument("--report-dir", type=Path, default=Path("results/metrics"), help="JSON及中文Markdown报告目录，默认results/metrics")
    parser.add_argument("--count", type=int, default=8762, help="每个文件截取的有效记录数，默认8762")
    parser.add_argument("--overwrite", action="store_true", help="显式允许覆盖目标CSV和统计报告，原始数据始终只读")
    args = parser.parse_args()
    try:
        report = run_weather_preprocessing(args.input_dir, args.output, args.count,
                                          overwrite=args.overwrite, report_dir=args.report_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
