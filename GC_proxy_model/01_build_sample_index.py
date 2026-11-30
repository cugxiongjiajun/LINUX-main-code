#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_build_sample_index.py

为按天保存的 GEOS-Chem 逐小时机器学习文件建立 t -> t+1 样本索引。

本脚本不会复制或重新写入任何大型四维数组，只读取每个 NetCDF 文件的
time 坐标和少量全局属性，生成一个很小的 CSV 索引。后续 PyTorch Dataset
可以根据索引动态读取：

    X(t), M(t), E(t)  ->  X(t+1)
    或
    target = X(t+1) - X(t)

默认输入文件名：
    GEOSChem.MLHourly.YYYYMMDD.nc4

默认数据划分（适用于当前已完成的 2018-01 至 2018-10 数据）：
    train: 2018-01-01 至 2018-08-31
    val:   2018-09-01 至 2018-09-30
    test:  2018-10-01 至 2018-10-31

重要设计：
1. 通过 NetCDF 的真实 time 坐标配对，不只依赖文件名和小时下标。
2. 自动建立跨日样本，例如：
       2018-01-01 23:00 -> 2018-01-02 00:00
3. 自动建立跨月样本，例如：
       2018-01-31 23:00 -> 2018-02-01 00:00
4. 训练/验证/测试边界两侧的样本会被排除，避免跨数据集泄漏。
5. 默认发现任何时间缺口就停止；可用 --allow-gaps 改为跳过缺口。
6. 同时兼容 build_geoschem_hourly_daily.py 的 HEMCO 模式：
       broadcast: 排放位于每日文件中；
       separate:  排放位于 HEMCO.MLSelected.YYYYMM.nc4；
       omit:      当前索引不提供排放文件。

依赖：
    Python >= 3.9
    netCDF4
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import netCDF4 as nc
import numpy as np


DAILY_FILE_RE = re.compile(
    r"^GEOSChem\.MLHourly\.(?P<date>\d{8})\.(?P<ext>nc|nc4)$"
)

DEFAULT_DATA_DIR = Path("/data2/jjxiong/GC/ML_hourly_daily")
DEFAULT_START = date(2018, 1, 1)
DEFAULT_END = date(2018, 10, 31)
DEFAULT_TRAIN_END = date(2018, 8, 31)
DEFAULT_VAL_END = date(2018, 9, 30)


@dataclass(frozen=True)
class TimeRecord:
    """一个 NetCDF 时间记录在磁盘中的位置。"""

    timestamp: datetime
    file_path: Path
    time_index: int
    file_date: date
    hemco_mode: str
    hemco_file_path: Optional[Path]
    hemco_time_index: Optional[int]


@dataclass(frozen=True)
class SampleRow:
    """CSV 中的一行，即一个逐小时 t -> t+1 样本。"""

    sample_id: str
    split: str
    input_time_utc: str
    target_time_utc: str
    lead_hours: int

    input_file: str
    input_time_index: int
    target_file: str
    target_time_index: int

    hemco_mode: str
    hemco_file: str
    hemco_time_index: str

    input_date: str
    input_hour: int
    target_date: str
    target_hour: int
    input_month_key: str

    is_cross_day: int
    is_cross_month: int


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"日期必须写成 YYYY-MM-DD，收到：{value!r}"
        ) from exc


def iter_dates(start: date, end: date) -> Iterable[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def discover_daily_files(
    data_dir: Path,
    start: date,
    end: date,
) -> Dict[date, Path]:
    """
    查找时间范围内的每日 MLHourly 文件。

    同一天如果同时出现 .nc 和 .nc4，程序会报错，避免使用错误版本。
    """
    if not data_dir.is_dir():
        raise NotADirectoryError(f"数据目录不存在：{data_dir}")

    found: Dict[date, Path] = {}

    for path in sorted(data_dir.iterdir()):
        if not path.is_file():
            continue

        match = DAILY_FILE_RE.match(path.name)
        if match is None:
            continue

        file_day = datetime.strptime(match.group("date"), "%Y%m%d").date()
        if not (start <= file_day <= end):
            continue

        if file_day in found:
            raise FileExistsError(
                f"同一天找到多个每日文件：{found[file_day]} 和 {path}"
            )
        found[file_day] = path

    missing_days = [day for day in iter_dates(start, end) if day not in found]
    if missing_days:
        preview = ", ".join(day.isoformat() for day in missing_days[:10])
        suffix = " ..." if len(missing_days) > 10 else ""
        logging.warning(
            "时间范围内缺少 %d 个日文件：%s%s",
            len(missing_days),
            preview,
            suffix,
        )

    return found


def decode_netcdf_times(ds: nc.Dataset, path: Path) -> List[datetime]:
    """把 NetCDF time 坐标解码为 Python datetime。"""
    if "time" not in ds.variables:
        raise KeyError(f"{path.name} 中没有 time 变量")

    time_var = ds.variables["time"]
    units = getattr(time_var, "units", None)
    if not units:
        raise ValueError(f"{path.name} 的 time 变量没有 units 属性")

    calendar = getattr(time_var, "calendar", "standard")
    decoded = nc.num2date(
        time_var[:],
        units=units,
        calendar=calendar,
    )

    result: List[datetime] = []
    for item in np.atleast_1d(decoded):
        # 通过字段重建标准 datetime，避免把 cftime 对象直接写入 CSV。
        try:
            dt = datetime(
                int(item.year),
                int(item.month),
                int(item.day),
                int(item.hour),
                int(item.minute),
                int(item.second),
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                f"无法解码 {path.name} 中的时间值：{item!r}"
            ) from exc
        result.append(dt)

    return result


def resolve_hemco_reference(
    ds: nc.Dataset,
    daily_path: Path,
    timestamp: datetime,
    time_index: int,
    require_hemco: bool,
) -> Tuple[str, Optional[Path], Optional[int]]:
    """
    根据每日文件的全局属性确定该样本的 HEMCO 数据位置。

    broadcast:
        HEMCO 变量已经复制到同一个每日文件中，时间下标与输入小时相同。
    separate:
        HEMCO 位于每月伴随文件中，时间下标为 0。
    omit:
        不提供 HEMCO。
    """
    mode = str(getattr(ds, "hemco_mode", "")).strip().lower()

    if not mode:
        # 对较早生成但没有 hemco_mode 属性的文件做保守推断。
        if hasattr(ds, "hemco_companion_file"):
            mode = "separate"
        elif "EmisSO2_Total" in ds.variables:
            mode = "broadcast"
        else:
            mode = "omit"

    if mode == "broadcast":
        return mode, daily_path, time_index

    if mode == "separate":
        companion_name = str(
            getattr(
                ds,
                "hemco_companion_file",
                f"HEMCO.MLSelected.{timestamp:%Y%m}.nc4",
            )
        )
        companion_path = daily_path.parent / companion_name
        if require_hemco and not companion_path.is_file():
            raise FileNotFoundError(
                f"{daily_path.name} 指向的 HEMCO 伴随文件不存在："
                f"{companion_path}"
            )
        return mode, companion_path, 0

    if mode == "omit":
        if require_hemco:
            raise ValueError(
                f"{daily_path.name} 的 hemco_mode=omit，"
                "但当前命令要求必须存在 HEMCO 输入"
            )
        return mode, None, None

    raise ValueError(
        f"{daily_path.name} 的 hemco_mode={mode!r} 无法识别；"
        "预期 broadcast、separate 或 omit"
    )


def read_time_records(
    daily_files: Dict[date, Path],
    start: date,
    end: date,
    require_hemco: bool,
) -> List[TimeRecord]:
    """读取所有每日文件的时间元数据，不读取大型四维变量。"""
    start_dt = datetime.combine(start, datetime.min.time())
    end_exclusive = datetime.combine(end + timedelta(days=1), datetime.min.time())

    records: List[TimeRecord] = []

    first_grid_signature: Optional[Tuple[int, int, int]] = None
    first_grid_file: Optional[Path] = None

    for file_day, path in sorted(daily_files.items()):
        logging.info("读取时间索引：%s", path.name)

        with nc.Dataset(path, "r") as ds:
            decoded_times = decode_netcdf_times(ds, path)

            if len(decoded_times) != len(ds.dimensions["time"]):
                raise ValueError(
                    f"{path.name}: time 坐标长度与 time 维长度不一致"
                )

            if len(decoded_times) != 24:
                logging.warning(
                    "%s 包含 %d 个时间记录，而不是通常的 24 个",
                    path.name,
                    len(decoded_times),
                )

            # 顺便验证所有日文件的网格形状一致，但不读取整个坐标数组。
            for required_dim in ("lev", "lat", "lon"):
                if required_dim not in ds.dimensions:
                    raise KeyError(f"{path.name} 缺少维度 {required_dim}")

            grid_signature = (
                len(ds.dimensions["lev"]),
                len(ds.dimensions["lat"]),
                len(ds.dimensions["lon"]),
            )
            if first_grid_signature is None:
                first_grid_signature = grid_signature
                first_grid_file = path
            elif grid_signature != first_grid_signature:
                raise ValueError(
                    f"网格维度不一致：{first_grid_file.name}={first_grid_signature}，"
                    f"{path.name}={grid_signature}"
                )

            for time_index, timestamp in enumerate(decoded_times):
                if not (start_dt <= timestamp < end_exclusive):
                    logging.debug(
                        "时间记录超出请求范围，忽略：%s[%d]=%s",
                        path.name,
                        time_index,
                        timestamp,
                    )
                    continue

                hemco_mode, hemco_path, hemco_index = resolve_hemco_reference(
                    ds=ds,
                    daily_path=path,
                    timestamp=timestamp,
                    time_index=time_index,
                    require_hemco=require_hemco,
                )

                records.append(
                    TimeRecord(
                        timestamp=timestamp,
                        file_path=path,
                        time_index=time_index,
                        file_date=file_day,
                        hemco_mode=hemco_mode,
                        hemco_file_path=hemco_path,
                        hemco_time_index=hemco_index,
                    )
                )

    records.sort(key=lambda item: item.timestamp)

    # 严格禁止重复时间戳，否则同一个时刻对应多个文件位置。
    duplicate_counter = Counter(record.timestamp for record in records)
    duplicates = [ts for ts, count in duplicate_counter.items() if count > 1]
    if duplicates:
        preview = ", ".join(ts.isoformat() for ts in duplicates[:10])
        raise ValueError(
            f"发现 {len(duplicates)} 个重复时间戳，例如：{preview}"
        )

    return records


def make_split_boundaries(
    start: date,
    end: date,
    train_end: date,
    val_end: date,
    no_split: bool,
) -> List[Tuple[str, datetime, datetime]]:
    """生成左闭右开的连续时间划分。"""
    start_dt = datetime.combine(start, datetime.min.time())
    end_exclusive = datetime.combine(end + timedelta(days=1), datetime.min.time())

    if no_split:
        return [("all", start_dt, end_exclusive)]

    if not (start <= train_end < val_end < end):
        raise ValueError(
            "数据划分必须满足：start <= train_end < val_end < end；"
            f"当前为 start={start}, train_end={train_end}, "
            f"val_end={val_end}, end={end}"
        )

    train_end_exclusive = datetime.combine(
        train_end + timedelta(days=1), datetime.min.time()
    )
    val_end_exclusive = datetime.combine(
        val_end + timedelta(days=1), datetime.min.time()
    )

    return [
        ("train", start_dt, train_end_exclusive),
        ("val", train_end_exclusive, val_end_exclusive),
        ("test", val_end_exclusive, end_exclusive),
    ]


def locate_split(
    timestamp: datetime,
    boundaries: Sequence[Tuple[str, datetime, datetime]],
) -> Optional[str]:
    for split_name, split_start, split_end in boundaries:
        if split_start <= timestamp < split_end:
            return split_name
    return None


def path_for_csv(
    path: Optional[Path],
    data_dir: Path,
    absolute_paths: bool,
) -> str:
    if path is None:
        return ""

    resolved = path.resolve()
    if absolute_paths:
        return str(resolved)

    try:
        return str(resolved.relative_to(data_dir.resolve()))
    except ValueError:
        # 理论上伴随 HEMCO 与日文件在同一目录；若不在，则保留绝对路径。
        return str(resolved)


def build_sample_rows(
    records: Sequence[TimeRecord],
    boundaries: Sequence[Tuple[str, datetime, datetime]],
    data_dir: Path,
    absolute_paths: bool,
    allow_gaps: bool,
) -> Tuple[List[SampleRow], Dict[str, object]]:
    """
    从连续时间记录建立逐小时样本。

    只有输入和标签都属于同一个 split 的样本才会被保留。
    """
    expected_delta = timedelta(hours=1)
    rows: List[SampleRow] = []

    gap_details: List[Dict[str, object]] = []
    boundary_excluded = 0
    outside_split_excluded = 0

    for left, right in zip(records[:-1], records[1:]):
        delta = right.timestamp - left.timestamp

        if delta != expected_delta:
            gap_details.append(
                {
                    "left_time": left.timestamp.isoformat(sep=" "),
                    "right_time": right.timestamp.isoformat(sep=" "),
                    "delta_hours": delta.total_seconds() / 3600.0,
                    "left_file": left.file_path.name,
                    "right_file": right.file_path.name,
                }
            )
            continue

        input_split = locate_split(left.timestamp, boundaries)
        target_split = locate_split(right.timestamp, boundaries)

        if input_split is None or target_split is None:
            outside_split_excluded += 1
            continue

        if input_split != target_split:
            # 例如 2018-08-31 23 -> 2018-09-01 00。
            # 排除该样本，确保验证/测试不借用训练区间中的输入状态。
            boundary_excluded += 1
            continue

        row_number = len(rows)
        rows.append(
            SampleRow(
                sample_id=f"{input_split}_{row_number:08d}",
                split=input_split,
                input_time_utc=left.timestamp.strftime("%Y-%m-%dT%H:%M:%S"),
                target_time_utc=right.timestamp.strftime("%Y-%m-%dT%H:%M:%S"),
                lead_hours=1,

                input_file=path_for_csv(
                    left.file_path, data_dir, absolute_paths
                ),
                input_time_index=left.time_index,
                target_file=path_for_csv(
                    right.file_path, data_dir, absolute_paths
                ),
                target_time_index=right.time_index,

                hemco_mode=left.hemco_mode,
                hemco_file=path_for_csv(
                    left.hemco_file_path, data_dir, absolute_paths
                ),
                hemco_time_index=(
                    "" if left.hemco_time_index is None
                    else str(left.hemco_time_index)
                ),

                input_date=left.timestamp.strftime("%Y-%m-%d"),
                input_hour=left.timestamp.hour,
                target_date=right.timestamp.strftime("%Y-%m-%d"),
                target_hour=right.timestamp.hour,
                input_month_key=left.timestamp.strftime("%Y%m"),

                is_cross_day=int(left.timestamp.date() != right.timestamp.date()),
                is_cross_month=int(
                    (left.timestamp.year, left.timestamp.month)
                    != (right.timestamp.year, right.timestamp.month)
                ),
            )
        )

    if gap_details and not allow_gaps:
        first = gap_details[0]
        raise RuntimeError(
            "发现非连续逐小时时间记录，样本索引未写出。"
            f"第一个缺口：{first['left_time']} -> {first['right_time']}，"
            f"间隔 {first['delta_hours']} 小时。"
            "请检查缺失日文件/时间记录；确认允许跳过后可加 --allow-gaps。"
        )

    split_counts = Counter(row.split for row in rows)
    summary: Dict[str, object] = {
        "number_of_time_records": len(records),
        "number_of_samples": len(rows),
        "samples_by_split": dict(sorted(split_counts.items())),
        "number_of_time_gaps": len(gap_details),
        "time_gaps": gap_details,
        "boundary_samples_excluded": boundary_excluded,
        "outside_split_samples_excluded": outside_split_excluded,
        "first_timestamp": (
            records[0].timestamp.isoformat(sep=" ") if records else None
        ),
        "last_timestamp": (
            records[-1].timestamp.isoformat(sep=" ") if records else None
        ),
        "cross_day_samples": sum(row.is_cross_day for row in rows),
        "cross_month_samples": sum(row.is_cross_month for row in rows),
        "hemco_modes": dict(
            sorted(Counter(record.hemco_mode for record in records).items())
        ),
    }
    return rows, summary


def write_csv_atomic(
    output_path: Path,
    rows: Sequence[SampleRow],
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"输出已存在：{output_path}；覆盖请加 --overwrite"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    fieldnames = list(SampleRow.__dataclass_fields__.keys())
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    tmp_path.replace(output_path)


def write_json_atomic(
    output_path: Path,
    payload: Dict[str, object],
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"输出已存在：{output_path}；覆盖请加 --overwrite"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    tmp_path.replace(output_path)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "为 GEOSChem.MLHourly.YYYYMMDD.nc4 建立逐小时 t->t+1 "
            "机器学习样本索引。"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="每日 MLHourly NetCDF 文件所在目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "主索引 CSV 路径；省略时写入 "
            "<data-dir>/sample_index_20180101_20181031.csv"
        ),
    )
    parser.add_argument(
        "--start",
        type=parse_date,
        default=DEFAULT_START,
        help="索引开始日期（含）",
    )
    parser.add_argument(
        "--end",
        type=parse_date,
        default=DEFAULT_END,
        help="索引结束日期（含）",
    )
    parser.add_argument(
        "--train-end",
        type=parse_date,
        default=DEFAULT_TRAIN_END,
        help="训练集最后一天（含）",
    )
    parser.add_argument(
        "--val-end",
        type=parse_date,
        default=DEFAULT_VAL_END,
        help="验证集最后一天（含）；之后至 end 为测试集",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="不划分 train/val/test，所有样本标记为 all",
    )
    parser.add_argument(
        "--allow-gaps",
        action="store_true",
        help="发现缺失小时后跳过相应样本，而不是停止",
    )
    parser.add_argument(
        "--allow-missing-daily-files",
        action="store_true",
        help=(
            "允许日期范围内缺失整个日文件；仍会按 --allow-gaps "
            "决定是否接受由此形成的时间缺口"
        ),
    )
    parser.add_argument(
        "--allow-missing-hemco",
        action="store_true",
        help="separate 模式下允许伴随 HEMCO 月文件不存在",
    )
    parser.add_argument(
        "--absolute-paths",
        action="store_true",
        help="在 CSV 中保存绝对路径；默认保存相对 data-dir 的路径",
    )
    parser.add_argument(
        "--no-split-files",
        action="store_true",
        help="只写主索引，不另外写 train/val/test 子索引",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有 CSV/JSON 输出",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="输出更详细日志",
    )

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    if args.end < args.start:
        raise ValueError(
            f"end={args.end} 早于 start={args.start}"
        )

    output_path = args.output
    if output_path is None:
        output_path = args.data_dir / (
            f"sample_index_{args.start:%Y%m%d}_{args.end:%Y%m%d}.csv"
        )
    output_path = output_path.resolve()

    daily_files = discover_daily_files(
        data_dir=args.data_dir,
        start=args.start,
        end=args.end,
    )

    expected_days = (args.end - args.start).days + 1
    if len(daily_files) != expected_days and not args.allow_missing_daily_files:
        raise FileNotFoundError(
            f"请求 {expected_days} 天，但只找到 {len(daily_files)} 个日文件。"
            "先补齐数据，或确认允许后加 --allow-missing-daily-files "
            "和 --allow-gaps。"
        )

    if not daily_files:
        raise FileNotFoundError(
            f"{args.data_dir} 中没有找到请求时间范围的 "
            "GEOSChem.MLHourly.YYYYMMDD.nc4"
        )

    records = read_time_records(
        daily_files=daily_files,
        start=args.start,
        end=args.end,
        require_hemco=not args.allow_missing_hemco,
    )

    if len(records) < 2:
        raise RuntimeError(
            f"只读取到 {len(records)} 个时间记录，无法建立 t->t+1 样本"
        )

    boundaries = make_split_boundaries(
        start=args.start,
        end=args.end,
        train_end=args.train_end,
        val_end=args.val_end,
        no_split=args.no_split,
    )

    rows, summary = build_sample_rows(
        records=records,
        boundaries=boundaries,
        data_dir=args.data_dir,
        absolute_paths=args.absolute_paths,
        allow_gaps=args.allow_gaps,
    )

    if not rows:
        raise RuntimeError("没有生成任何有效样本，请检查日期范围和划分参数")

    split_ranges = {
        split_name: {
            "start_inclusive": split_start.isoformat(sep=" "),
            "end_exclusive": split_end.isoformat(sep=" "),
        }
        for split_name, split_start, split_end in boundaries
    }

    summary.update(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "script": Path(__file__).name,
            "data_dir": str(args.data_dir.resolve()),
            "main_index_file": str(output_path),
            "requested_start_date": args.start.isoformat(),
            "requested_end_date": args.end.isoformat(),
            "number_of_daily_files": len(daily_files),
            "split_ranges": split_ranges,
            "path_mode": "absolute" if args.absolute_paths else "relative_to_data_dir",
            "target_definition": "one-hour-ahead record; target state can be read from target_file/target_time_index",
            "recommended_learning_target": "delta_X = X(t+1) - X(t)",
        }
    )

    write_csv_atomic(
        output_path=output_path,
        rows=rows,
        overwrite=args.overwrite,
    )
    logging.info("主样本索引写出：%s", output_path)

    if not args.no_split_files:
        split_names = sorted(set(row.split for row in rows))
        for split_name in split_names:
            split_rows = [row for row in rows if row.split == split_name]
            split_path = output_path.with_name(
                f"{output_path.stem}_{split_name}{output_path.suffix}"
            )
            write_csv_atomic(
                output_path=split_path,
                rows=split_rows,
                overwrite=args.overwrite,
            )
            logging.info(
                "%s 子索引写出：%s（%d 个样本）",
                split_name,
                split_path,
                len(split_rows),
            )

    summary_path = output_path.with_suffix(".summary.json")
    write_json_atomic(
        output_path=summary_path,
        payload=summary,
        overwrite=args.overwrite,
    )
    logging.info("索引摘要写出：%s", summary_path)

    print("\n========== 样本索引完成 ==========")
    print(f"日文件数        : {summary['number_of_daily_files']}")
    print(f"时间记录数      : {summary['number_of_time_records']}")
    print(f"有效逐小时样本数: {summary['number_of_samples']}")
    print(f"各数据集样本数  : {summary['samples_by_split']}")
    print(f"跨日样本数      : {summary['cross_day_samples']}")
    print(f"跨月样本数      : {summary['cross_month_samples']}")
    print(f"划分边界排除数  : {summary['boundary_samples_excluded']}")
    print(f"时间缺口数      : {summary['number_of_time_gaps']}")
    print(f"主索引          : {output_path}")
    print(f"摘要            : {summary_path}")
    print("==================================")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        logging.error("用户中断")
        raise SystemExit(130)
    except Exception as exc:
        logging.exception("样本索引构建失败：%s", exc)
        raise SystemExit(1)
