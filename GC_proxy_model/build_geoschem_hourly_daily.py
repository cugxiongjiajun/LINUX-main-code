#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
整理 GEOS-Chem 逐小时机器学习数据，并按天写入新的 NetCDF4 文件。

输入文件（默认位于 /data3/jjxiong/GEOS-OUTPUT）：
    GEOSChem.Aerosols.YYYYMMDD_0000z.nc4
    GEOSChem.SpeciesConc.YYYYMMDD_0000z.nc4
    GEOSChem.StateMet.YYYYMMDD_0000z.nc4
    GEOSChem.AerosolMass.YYYYMMDD_0000z.nc4
    HEMCO_diagnostics.YYYYMM010000.nc   # 每月一个、time=1

默认输出时间范围：2018-01-01 至 2018-11-30（含首尾日期）。
默认保留原生 2°×2.5° 水平网格和 47 个 GEOS-Chem 层，不做不守恒的
固定高度分箱。可通过命令行裁剪经纬度范围。

重要：HEMCO 月文件只有一个时间记录。如果 --hemco-mode=broadcast，脚本会
把该月记录复制到当月每个日文件的 24 个小时，并在变量属性中明确标记。
这只是时间对齐，不会创造真实逐小时排放变化。
"""

from __future__ import annotations

import argparse
import logging
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import netCDF4 as nc
import numpy as np


# =============================================================================
# 1. 变量清单：这里是最常需要修改的地方
# =============================================================================

# 当前化学/气溶胶状态。全部是 4-D: (time, lev, lat, lon)
SPECIESCONC_VARS: List[str] = [
    # 二次无机气溶胶
    "SpeciesConcVV_SO4",
    "SpeciesConcVV_NIT",
    "SpeciesConcVV_NH4",
    # 碳质气溶胶（亲水/疏水）
    "SpeciesConcVV_BCPI",
    "SpeciesConcVV_BCPO",
    "SpeciesConcVV_OCPI",
    "SpeciesConcVV_OCPO",
    # 沙尘粒径段
    "SpeciesConcVV_DST1",
    "SpeciesConcVV_DST2",
    "SpeciesConcVV_DST3",
    "SpeciesConcVV_DST4",
    # 海盐模态
    "SpeciesConcVV_SALA",
    "SpeciesConcVV_SALC",
    # 关键前体物
    "SpeciesConcVV_SO2",
    "SpeciesConcVV_NH3",
    "SpeciesConcVV_HNO3",
    "SpeciesConcVV_NO",
    "SpeciesConcVV_NO2",
]

# 质量浓度和空气质量诊断。全部是 4-D。
AEROSOLMASS_VARS: List[str] = [
    "AerMassSO4",
    "AerMassNIT",
    "AerMassNH4",
    "AerMassBC",
    "TotalOA",
    "AerMassSAL",
    "PM25",
    "PM10",
]

# 532 nm 分层光学厚度。全部是 4-D；后面可据此派生 AEC 和柱 AOD。
AEROSOLS_VARS: List[str] = [
    "AODHyg532nm_SO4",
    "AODHyg532nm_SALA",
    "AODHyg532nm_SALC",
    "AODHyg532nm_OCPI",
    "AODHyg532nm_BCPI",
    "AODSOAfromAqIsoprene532nm",
    "AODDust532nm_bin1",
    "AODDust532nm_bin2",
    "AODDust532nm_bin3",
    "AODDust532nm_bin4",
    "AODDust532nm_bin5",
    "AODDust532nm_bin6",
    "AODDust532nm_bin7",
]

# 气象强迫：3-D + 2-D。变量在 StateMet 中已经与 GEOS-Chem 网格/时间一致。
STATEMET_VARS: List[str] = [
    # 三维动力、热力、云和垂直坐标
    "Met_U",
    "Met_V",
    "Met_OMEGA",
    "Met_T",
    "Met_SPHU",
    "Met_PMID",
    "Met_QL",
    "Met_QI",
    "Met_CLDF",
    "Met_BXHEIGHT",
    "Met_DELPDRY",
    # 二维边界层、地表、辐射和降水
    "Met_PBLH",
    "Met_PHIS",
    "Met_TS",
    "Met_SUNCOS",
    "Met_PRECTOT",
    "Met_FRLAND",
    "Met_FROCEAN",
]

# HEMCO 有效排放。源文件中既有 4-D (time,lev,lat,lon)，也有
# 3-D (time,lat,lon)。脚本按变量自身维度处理，不会统一垂直求和。
HEMCO_VARS: List[str] = [
    # 主要人为/总排放（多为 4-D）
    "EmisSO2_Total",
    "EmisNO_Total",
    "EmisNH3_Total",
    "EmisSO4_Total",
    "EmisBCPI_Total",
    "EmisBCPO_Total",
    "EmisOCPI_Total",
    "EmisOCPO_Total",
    "EmisSOAP_Total",
    # 自然源（多为 3-D）
    "EmisDST1_Total",
    "EmisDST2_Natural",
    "EmisDST3_Natural",
    "EmisDST4_Natural",
    "EmisSALA_Natural",
    "EmisSALC_Natural",
    "EmisDMS_Ocean",
    # 火灾排放：便于后续事件/分布外分析
    "EmisSO2_BioBurn",
    "EmisNO_BioBurn",
    "EmisNH3_BioBurn",
    "EmisBCPI_BioBurn",
    "EmisBCPO_BioBurn",
    "EmisOCPI_BioBurn",
    "EmisOCPO_BioBurn",
]

COLLECTION_VARS: Mapping[str, Sequence[str]] = {
    "Aerosols": AEROSOLS_VARS,
    "SpeciesConc": SPECIESCONC_VARS,
    "StateMet": STATEMET_VARS,
    "AerosolMass": AEROSOLMASS_VARS,
}

COORD_VARS = (
    "time",
    "lev",
    "ilev",
    "lat",
    "lon",
    "lat_bnds",
    "lon_bnds",
    "hyam",
    "hybm",
    "hyai",
    "hybi",
    "P0",
    "AREA",
)

DAILY_COLLECTIONS = ("Aerosols", "SpeciesConc", "StateMet", "AerosolMass")


# =============================================================================
# 2. 数据结构与基础函数
# =============================================================================


@dataclass(frozen=True)
class SpatialSelection:
    lat_indices: np.ndarray
    lon_indices: np.ndarray
    lat_values: np.ndarray
    lon_values: np.ndarray


@dataclass
class HemcoVariable:
    data_without_time: np.ma.MaskedArray
    dimensions_without_time: Tuple[str, ...]
    attrs: Dict[str, object]
    source_dtype: np.dtype


@dataclass
class HemcoMonth:
    year: int
    month: int
    source_path: Path
    variables: Dict[str, HemcoVariable]
    time_value: np.ndarray
    time_attrs: Dict[str, object]


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"日期必须是 YYYY-MM-DD，收到：{value!r}"
        ) from exc


def iter_dates(start: date, end: date) -> Iterable[date]:
    if end < start:
        raise ValueError(f"结束日期 {end} 早于开始日期 {start}")
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def daily_file(input_dir: Path, collection: str, day: date) -> Path:
    return input_dir / f"GEOSChem.{collection}.{day:%Y%m%d}_0000z.nc4"


def find_hemco_file(input_dir: Path, year: int, month: int) -> Path:
    stem = f"HEMCO_diagnostics.{year:04d}{month:02d}010000"
    candidates = [
        input_dir / f"{stem}.nc",
        input_dir / f"{stem}.nc4",
        input_dir / stem,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = sorted(p for p in input_dir.glob(f"{stem}*") if p.is_file())
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileExistsError(
            f"找到多个 HEMCO 月文件，无法自动判断：{', '.join(map(str, matches))}"
        )
    raise FileNotFoundError(f"未找到 HEMCO 月文件：{stem}[.nc|.nc4]")


def attrs_to_dict(var: nc.Variable, excluded: Sequence[str] = ()) -> Dict[str, object]:
    excluded_set = set(excluded)
    return {name: var.getncattr(name) for name in var.ncattrs() if name not in excluded_set}


def safe_set_attrs(var: nc.Variable, attrs: Mapping[str, object]) -> None:
    for name, value in attrs.items():
        try:
            var.setncattr(name, value)
        except (TypeError, ValueError):
            logging.warning("无法复制属性 %s=%r 到变量 %s", name, value, var.name)


def normalized_lon_bounds(
    lon_values: np.ndarray, lon_min: float, lon_max: float
) -> Tuple[float, float]:
    """把用户给定经度转换到源坐标的经度约定。"""
    source_uses_360 = float(np.nanmax(lon_values)) > 180.0
    if source_uses_360:
        return lon_min % 360.0, lon_max % 360.0
    normalize = lambda x: ((x + 180.0) % 360.0) - 180.0
    return normalize(lon_min), normalize(lon_max)


def build_spatial_selection(
    lat_values: np.ndarray,
    lon_values: np.ndarray,
    lat_min: Optional[float],
    lat_max: Optional[float],
    lon_min: Optional[float],
    lon_max: Optional[float],
) -> SpatialSelection:
    lat_values = np.asarray(lat_values)
    lon_values = np.asarray(lon_values)

    if (lat_min is None) != (lat_max is None):
        raise ValueError("lat-min 和 lat-max 必须同时给出或同时省略")
    if (lon_min is None) != (lon_max is None):
        raise ValueError("lon-min 和 lon-max 必须同时给出或同时省略")

    if lat_min is None:
        lat_indices = np.arange(lat_values.size, dtype=int)
    else:
        if lat_max < lat_min:
            raise ValueError("lat-max 不能小于 lat-min")
        lat_indices = np.where((lat_values >= lat_min) & (lat_values <= lat_max))[0]

    if lon_min is None:
        lon_indices = np.arange(lon_values.size, dtype=int)
    else:
        lon_min_n, lon_max_n = normalized_lon_bounds(lon_values, lon_min, lon_max)
        if lon_max_n < lon_min_n:
            raise ValueError(
                "当前脚本不支持跨越日期变更线的经度裁剪；请拆成两个区域或使用全球范围"
            )
        lon_indices = np.where(
            (lon_values >= lon_min_n) & (lon_values <= lon_max_n)
        )[0]

    if lat_indices.size == 0 or lon_indices.size == 0:
        raise ValueError(
            f"裁剪范围没有网格点：lat=({lat_min},{lat_max}), "
            f"lon=({lon_min},{lon_max})"
        )

    return SpatialSelection(
        lat_indices=lat_indices,
        lon_indices=lon_indices,
        lat_values=lat_values[lat_indices],
        lon_values=lon_values[lon_indices],
    )


def coordinate_equal(a: np.ndarray, b: np.ndarray, atol: float = 1e-8) -> bool:
    return a.shape == b.shape and np.allclose(a, b, rtol=0.0, atol=atol, equal_nan=True)


def decoded_time_keys(ds: nc.Dataset) -> List[Tuple[int, int, int, int, int, int]]:
    if "time" not in ds.variables:
        raise KeyError(f"{ds.filepath()} 中没有 time 变量")
    tvar = ds.variables["time"]
    units = getattr(tvar, "units", None)
    if units is None:
        raise ValueError(f"{ds.filepath()} 的 time 变量没有 units")
    calendar_name = getattr(tvar, "calendar", "standard")
    decoded = nc.num2date(tvar[:], units=units, calendar=calendar_name)
    return [
        (t.year, t.month, t.day, t.hour, t.minute, int(t.second))
        for t in np.atleast_1d(decoded)
    ]


def validate_daily_inputs(datasets: Mapping[str, nc.Dataset], day: date) -> None:
    """检查四类日文件的时间和原生网格是否完全一致。"""
    reference = datasets["StateMet"]
    for coord in ("lat", "lon", "lev"):
        if coord not in reference.variables:
            raise KeyError(f"StateMet 缺少坐标变量 {coord}")
        ref_values = np.asarray(reference.variables[coord][:])
        for collection, ds in datasets.items():
            if coord not in ds.variables:
                raise KeyError(f"{collection} 缺少坐标变量 {coord}")
            values = np.asarray(ds.variables[coord][:])
            if not coordinate_equal(ref_values, values):
                raise ValueError(
                    f"{day}: {collection} 的 {coord} 与 StateMet 不一致"
                )

    ref_time = decoded_time_keys(reference)
    if len(ref_time) != 24:
        raise ValueError(
            f"{day}: StateMet 的时间记录数为 {len(ref_time)}，预期为 24"
        )
    for collection, ds in datasets.items():
        time_keys = decoded_time_keys(ds)
        if time_keys != ref_time:
            raise ValueError(f"{day}: {collection} 与 StateMet 的时间戳不一致")

    # 检查是否恰好覆盖该日的 24 个逐小时时刻。
    expected_day = {(day.year, day.month, day.day)}
    actual_days = {(y, m, d) for y, m, d, *_ in ref_time}
    if actual_days != expected_day:
        logging.warning(
            "%s: time 坐标对应日期为 %s，而文件名日期为 %s；脚本保留源 time 坐标",
            day,
            sorted(actual_days),
            day,
        )


def subset_variable(
    var: nc.Variable,
    selection: SpatialSelection,
    time_selector: object = slice(None),
    drop_time: bool = False,
) -> np.ma.MaskedArray:
    """按变量自身维度读取 time/lat/lon 子集，保留原维度顺序。"""
    indexers: List[object] = []
    for dim in var.dimensions:
        if dim == "time":
            indexers.append(time_selector)
        elif dim == "lat":
            indexers.append(selection.lat_indices)
        elif dim == "lon":
            indexers.append(selection.lon_indices)
        else:
            indexers.append(slice(None))

    data = np.ma.asarray(var[tuple(indexers)])
    if drop_time and "time" in var.dimensions:
        time_axis = var.dimensions.index("time")
        if data.shape[time_axis] != 1:
            raise ValueError(
                f"变量 {var.name} 的选定 time 长度不是 1：shape={data.shape}"
            )
        data = np.ma.take(data, indices=0, axis=time_axis)
    return data


def output_chunksizes(
    dimensions: Sequence[str],
    dim_sizes: Mapping[str, int],
    time_chunk: int,
) -> Optional[Tuple[int, ...]]:
    sizes: List[int] = []
    for dim in dimensions:
        size = dim_sizes[dim]
        if dim == "time":
            sizes.append(min(time_chunk, size))
        elif dim == "lev":
            sizes.append(min(12, size))
        elif dim == "ilev":
            sizes.append(min(12, size))
        elif dim == "lat":
            sizes.append(min(24, size))
        elif dim == "lon":
            sizes.append(min(36, size))
        else:
            sizes.append(size)
    return tuple(sizes) if dimensions else None


def create_data_variable(
    dst: nc.Dataset,
    name: str,
    dimensions: Sequence[str],
    source_var: Optional[nc.Variable],
    dim_sizes: Mapping[str, int],
    compression_level: int,
    time_chunk: int,
    attrs: Optional[Mapping[str, object]] = None,
) -> nc.Variable:
    # 所有训练数据统一写 float32，坐标变量在其他函数中保留 float64。
    fill_value = np.float32(-1.0e30)
    chunks = output_chunksizes(dimensions, dim_sizes, time_chunk)
    out = dst.createVariable(
        name,
        "f4",
        tuple(dimensions),
        zlib=True,
        complevel=compression_level,
        shuffle=True,
        fill_value=fill_value,
        chunksizes=chunks,
    )

    copied_attrs: Dict[str, object] = {}
    if source_var is not None:
        # 读取源变量后数据已经自动解包，因此不要复制 scale_factor/add_offset。
        copied_attrs.update(
            attrs_to_dict(
                source_var,
                excluded=("_FillValue", "missing_value", "scale_factor", "add_offset"),
            )
        )
    if attrs:
        copied_attrs.update(attrs)
    safe_set_attrs(out, copied_attrs)
    return out


def copy_coordinate_variable(
    src: nc.Dataset,
    dst: nc.Dataset,
    name: str,
    selection: SpatialSelection,
) -> None:
    if name not in src.variables:
        return
    src_var = src.variables[name]

    if name == "lat":
        data = selection.lat_values
    elif name == "lon":
        data = selection.lon_values
    elif name in ("lat_bnds", "AREA"):
        indexers = []
        for dim in src_var.dimensions:
            if dim == "lat":
                indexers.append(selection.lat_indices)
            elif dim == "lon":
                indexers.append(selection.lon_indices)
            else:
                indexers.append(slice(None))
        data = src_var[tuple(indexers)]
    elif name == "lon_bnds":
        indexers = []
        for dim in src_var.dimensions:
            if dim == "lon":
                indexers.append(selection.lon_indices)
            else:
                indexers.append(slice(None))
        data = src_var[tuple(indexers)]
    else:
        data = src_var[:]

    fill_value = getattr(src_var, "_FillValue", None)
    create_kwargs = {}
    if fill_value is not None:
        create_kwargs["fill_value"] = fill_value
    out = dst.createVariable(name, src_var.dtype, src_var.dimensions, **create_kwargs)
    safe_set_attrs(out, attrs_to_dict(src_var, excluded=("_FillValue",)))
    out[:] = data


def initialize_output_file(
    dst: nc.Dataset,
    state_met: nc.Dataset,
    selection: SpatialSelection,
    day: date,
    source_paths: Mapping[str, Path],
    hemco_source_path: Optional[Path],
    hemco_mode: str,
) -> Dict[str, int]:
    """创建维度、坐标和全局属性。"""
    dimensions = {
        "time": len(state_met.dimensions["time"]),
        "lev": len(state_met.dimensions["lev"]),
        "ilev": len(state_met.dimensions["ilev"]),
        "lat": selection.lat_values.size,
        "lon": selection.lon_values.size,
        "nb": len(state_met.dimensions["nb"]) if "nb" in state_met.dimensions else 2,
    }
    for name, size in dimensions.items():
        dst.createDimension(name, size)

    for coord_name in COORD_VARS:
        copy_coordinate_variable(state_met, dst, coord_name, selection)

    dst.title = "GEOS-Chem hourly data prepared for machine-learning surrogate modelling"
    dst.Conventions = "CF-1.8"
    dst.history = f"Created {datetime.now():%Y-%m-%d %H:%M:%S} by {Path(__file__).name}"
    dst.processing_date = f"{day:%Y-%m-%d}"
    dst.temporal_resolution = "hourly"
    dst.vertical_grid = "native GEOS-Chem 47-layer hybrid grid; no vertical rebinning"
    dst.spatial_processing = "native grid or coordinate subset; no horizontal interpolation"
    dst.source_files = "; ".join(
        f"{collection}={path.name}" for collection, path in source_paths.items()
    )
    dst.hemco_mode = hemco_mode
    if hemco_source_path is not None:
        dst.hemco_source_file = hemco_source_path.name
    if hemco_mode == "broadcast":
        dst.hemco_temporal_treatment = (
            "The single record in the monthly HEMCO diagnostics file was repeated "
            "over all 24 output hours. This aligns dimensions but does not create "
            "true hourly emission variability."
        )
    return dimensions


def ensure_variables_exist(
    ds: nc.Dataset,
    collection: str,
    variable_names: Sequence[str],
    skip_missing_vars: bool,
) -> List[str]:
    available: List[str] = []
    missing: List[str] = []
    for name in variable_names:
        if name in ds.variables:
            available.append(name)
        else:
            missing.append(name)
    if missing:
        message = f"{Path(ds.filepath()).name} 缺少 {collection} 变量：{', '.join(missing)}"
        if skip_missing_vars:
            logging.warning(message)
        else:
            raise KeyError(message)
    return available


def write_daily_collection(
    collection: str,
    src: nc.Dataset,
    dst: nc.Dataset,
    variable_names: Sequence[str],
    selection: SpatialSelection,
    dim_sizes: Mapping[str, int],
    compression_level: int,
    time_chunk: int,
    skip_missing_vars: bool,
) -> List[str]:
    available = ensure_variables_exist(src, collection, variable_names, skip_missing_vars)
    ntime = dim_sizes["time"]

    for name in available:
        src_var = src.variables[name]
        if "time" not in src_var.dimensions:
            raise ValueError(f"选定变量 {name} 不含 time 维，当前脚本未将其视为日变量")
        out_var = create_data_variable(
            dst,
            name,
            src_var.dimensions,
            src_var,
            dim_sizes,
            compression_level,
            time_chunk,
            attrs={"source_collection": collection, "source_variable": name},
        )

        time_axis = src_var.dimensions.index("time")
        if time_axis != 0:
            raise ValueError(f"变量 {name} 的 time 维不在第 0 维：{src_var.dimensions}")

        for start in range(0, ntime, time_chunk):
            stop = min(start + time_chunk, ntime)
            data = subset_variable(
                src_var,
                selection,
                time_selector=slice(start, stop),
                drop_time=False,
            )
            out_var[start:stop, ...] = data.astype(np.float32)

    return available


def load_hemco_month(
    path: Path,
    selection: SpatialSelection,
    reference_ds: nc.Dataset,
    skip_missing_vars: bool,
) -> HemcoMonth:
    logging.info("读取 HEMCO 月文件：%s", path)
    with nc.Dataset(path, "r") as ds:
        for coord in ("lat", "lon", "lev"):
            if coord not in ds.variables:
                raise KeyError(f"HEMCO 文件缺少坐标变量 {coord}: {path}")
            if not coordinate_equal(
                np.asarray(ds.variables[coord][:]),
                np.asarray(reference_ds.variables[coord][:]),
                atol=1e-7,
            ):
                raise ValueError(f"HEMCO 的 {coord} 与 StateMet 不一致：{path}")

        if "time" not in ds.dimensions:
            raise KeyError(f"HEMCO 文件没有 time 维：{path}")
        if len(ds.dimensions["time"]) != 1:
            raise ValueError(
                f"HEMCO 月文件预期只有 1 个 time 记录，实际为 {len(ds.dimensions['time'])}: {path}"
            )

        available = ensure_variables_exist(ds, "HEMCO", HEMCO_VARS, skip_missing_vars)
        variables: Dict[str, HemcoVariable] = {}
        for name in available:
            src_var = ds.variables[name]
            if "time" not in src_var.dimensions:
                raise ValueError(f"HEMCO 变量 {name} 没有 time 维")
            data = subset_variable(
                src_var,
                selection,
                time_selector=slice(0, 1),
                drop_time=True,
            )
            dims = tuple(dim for dim in src_var.dimensions if dim != "time")
            variables[name] = HemcoVariable(
                data_without_time=np.ma.array(data, copy=True),
                dimensions_without_time=dims,
                attrs=attrs_to_dict(
                    src_var,
                    excluded=("_FillValue", "missing_value", "scale_factor", "add_offset"),
                ),
                source_dtype=np.dtype(src_var.dtype),
            )

        time_var = ds.variables["time"]
        time_value = np.asarray(time_var[:]).copy()
        time_attrs = attrs_to_dict(time_var, excluded=("_FillValue",))

    # 从文件名提取年月。
    stem_parts = path.name.split(".")
    date_token = next((part[:8] for part in stem_parts if len(part) >= 8 and part[:8].isdigit()), None)
    if date_token is None:
        raise ValueError(f"无法从 HEMCO 文件名提取年月：{path.name}")
    return HemcoMonth(
        year=int(date_token[:4]),
        month=int(date_token[4:6]),
        source_path=path,
        variables=variables,
        time_value=time_value,
        time_attrs=time_attrs,
    )


def write_hemco_broadcast(
    hemco: HemcoMonth,
    dst: nc.Dataset,
    dim_sizes: Mapping[str, int],
    compression_level: int,
    time_chunk: int,
) -> None:
    ntime = dim_sizes["time"]
    for name, item in hemco.variables.items():
        dims = ("time",) + item.dimensions_without_time
        out_var = create_data_variable(
            dst,
            name,
            dims,
            source_var=None,
            dim_sizes=dim_sizes,
            compression_level=compression_level,
            time_chunk=time_chunk,
            attrs={
                **item.attrs,
                "source_collection": "HEMCO_diagnostics",
                "source_variable": name,
                "source_month_file": hemco.source_path.name,
                "temporal_treatment": (
                    "Single monthly HEMCO record repeated over each hourly output record"
                ),
            },
        )
        base = item.data_without_time.astype(np.float32)
        for start in range(0, ntime, time_chunk):
            stop = min(start + time_chunk, ntime)
            repeated = np.ma.repeat(base[np.newaxis, ...], stop - start, axis=0)
            out_var[start:stop, ...] = repeated


def write_hemco_separate_file(
    hemco: HemcoMonth,
    output_path: Path,
    reference_ds: nc.Dataset,
    selection: SpatialSelection,
    compression_level: int,
    overwrite: bool,
) -> None:
    """把选定 HEMCO 变量另存为每月一个、time=1 的精简文件。"""
    if output_path.exists() and not overwrite:
        logging.info("HEMCO 精简文件已存在，跳过：%s", output_path)
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()

    dim_sizes = {
        "time": 1,
        "lev": len(reference_ds.dimensions["lev"]),
        "lat": selection.lat_values.size,
        "lon": selection.lon_values.size,
    }

    with nc.Dataset(tmp, "w", format="NETCDF4") as dst:
        for dim, size in dim_sizes.items():
            dst.createDimension(dim, size)

        # 时间坐标使用 HEMCO 自身的单一月记录。
        tvar = dst.createVariable("time", "f8", ("time",))
        safe_set_attrs(tvar, hemco.time_attrs)
        tvar[:] = hemco.time_value

        # HEMCO 与 StateMet 的 lev/lat/lon 已在 load_hemco_month 中验证一致。
        for coord_name, data in (
            ("lev", np.asarray(reference_ds.variables["lev"][:])),
            ("lat", selection.lat_values),
            ("lon", selection.lon_values),
        ):
            src_var = reference_ds.variables[coord_name]
            out = dst.createVariable(coord_name, src_var.dtype, (coord_name,))
            safe_set_attrs(out, attrs_to_dict(src_var, excluded=("_FillValue",)))
            out[:] = data

        dst.title = "Selected monthly HEMCO diagnostics for machine-learning inputs"
        dst.Conventions = "CF-1.8"
        dst.history = f"Created {datetime.now():%Y-%m-%d %H:%M:%S} by {Path(__file__).name}"
        dst.source_file = hemco.source_path.name
        dst.temporal_resolution = "single record from monthly HEMCO diagnostics"
        dst.note = (
            "No hourly variability was created. Join this monthly file to each day "
            "of the corresponding month in the training-data loader."
        )

        for name, item in hemco.variables.items():
            dims = ("time",) + item.dimensions_without_time
            out_var = create_data_variable(
                dst,
                name,
                dims,
                source_var=None,
                dim_sizes=dim_sizes,
                compression_level=compression_level,
                time_chunk=1,
                attrs={
                    **item.attrs,
                    "source_collection": "HEMCO_diagnostics",
                    "source_variable": name,
                },
            )
            out_var[0, ...] = item.data_without_time.astype(np.float32)

    tmp.replace(output_path)
    logging.info("写出 HEMCO 月伴随文件：%s", output_path)

def write_time_features(dst: nc.Dataset, source_ds: nc.Dataset) -> None:
    """根据源 time 坐标生成周期编码，而不是假定记录一定落在整点。"""
    time_keys = decoded_time_keys(source_ds)
    ntime = len(time_keys)
    fractional_hours = np.asarray(
        [hour + minute / 60.0 + second / 3600.0 for *_, hour, minute, second in time_keys],
        dtype=np.float64,
    )
    hour_angle = 2.0 * np.pi * fractional_hours / 24.0

    doy_values: List[float] = []
    for year, month, day, *_ in time_keys:
        current = date(year, month, day)
        doy = current.timetuple().tm_yday
        days_in_year = (
            366.0
            if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
            else 365.0
        )
        doy_values.append(2.0 * np.pi * (doy - 1.0) / days_in_year)
    doy_angle = np.asarray(doy_values, dtype=np.float64)

    for name, values, long_name in (
        ("hour_utc_sin", np.sin(hour_angle), "Sine of UTC hour"),
        ("hour_utc_cos", np.cos(hour_angle), "Cosine of UTC hour"),
        ("day_of_year_sin", np.sin(doy_angle), "Sine of day of year"),
        ("day_of_year_cos", np.cos(doy_angle), "Cosine of day of year"),
    ):
        var = dst.createVariable(name, "f4", ("time",))
        var.long_name = long_name
        var.units = "1"
        var[:] = np.asarray(values, dtype=np.float32)


def derive_optical_products(
    aerosols_ds: nc.Dataset,
    state_met_ds: nc.Dataset,
    dst: nc.Dataset,
    available_aerosol_vars: Sequence[str],
    selection: SpatialSelection,
    dim_sizes: Mapping[str, int],
    compression_level: int,
    time_chunk: int,
) -> None:
    components = [name for name in AEROSOLS_VARS if name in available_aerosol_vars]
    if not components:
        logging.warning("没有可用的 532 nm AOD 分量，跳过派生 AEC/AOD")
        return
    if "Met_BXHEIGHT" not in state_met_ds.variables:
        logging.warning("StateMet 缺少 Met_BXHEIGHT，跳过派生 AEC/AOD")
        return

    layer_dims = ("time", "lev", "lat", "lon")
    layer_aod_var = create_data_variable(
        dst,
        "AOD532_selected_layer",
        layer_dims,
        None,
        dim_sizes,
        compression_level,
        time_chunk,
        attrs={
            "long_name": "Layer 532 nm AOD summed from selected Aerosols components",
            "units": "1",
            "components": ",".join(components),
            "note": "This is the sum of selected available components, not an independently archived total-AOD diagnostic.",
        },
    )
    aec_var = create_data_variable(
        dst,
        "AEC532_selected",
        layer_dims,
        None,
        dim_sizes,
        compression_level,
        time_chunk,
        attrs={
            "long_name": "532 nm aerosol extinction coefficient derived from selected layer AOD",
            "units": "km-1",
            "formula": "AOD532_selected_layer / (Met_BXHEIGHT / 1000)",
        },
    )
    column_aod_var = create_data_variable(
        dst,
        "AOD532_selected_column",
        ("time", "lat", "lon"),
        None,
        dim_sizes,
        compression_level,
        time_chunk,
        attrs={
            "long_name": "Column 532 nm AOD summed vertically from selected components",
            "units": "1",
            "formula": "sum(AOD532_selected_layer over lev)",
        },
    )

    ntime = dim_sizes["time"]
    for start in range(0, ntime, time_chunk):
        stop = min(start + time_chunk, ntime)
        total: Optional[np.ma.MaskedArray] = None
        for name in components:
            arr = subset_variable(
                aerosols_ds.variables[name],
                selection,
                time_selector=slice(start, stop),
            ).astype(np.float64)
            total = arr.copy() if total is None else total + arr
        assert total is not None

        bxheight_m = subset_variable(
            state_met_ds.variables["Met_BXHEIGHT"],
            selection,
            time_selector=slice(start, stop),
        ).astype(np.float64)
        invalid_height = np.ma.getmaskarray(bxheight_m) | (np.ma.filled(bxheight_m, 0.0) <= 0.0)
        bxheight_km = np.ma.array(bxheight_m / 1000.0, mask=invalid_height)
        aec = np.ma.divide(total, bxheight_km)
        column = np.ma.sum(total, axis=1)

        layer_aod_var[start:stop, ...] = total.astype(np.float32)
        aec_var[start:stop, ...] = aec.astype(np.float32)
        column_aod_var[start:stop, ...] = column.astype(np.float32)


def process_one_day(
    day: date,
    input_dir: Path,
    output_dir: Path,
    hemco: Optional[HemcoMonth],
    hemco_mode: str,
    lat_min: Optional[float],
    lat_max: Optional[float],
    lon_min: Optional[float],
    lon_max: Optional[float],
    compression_level: int,
    time_chunk: int,
    overwrite: bool,
    skip_missing_vars: bool,
    derive_optics: bool,
) -> Path:
    paths = {collection: daily_file(input_dir, collection, day) for collection in DAILY_COLLECTIONS}
    missing_files = [path for path in paths.values() if not path.is_file()]
    if missing_files:
        raise FileNotFoundError("缺少日文件：" + ", ".join(map(str, missing_files)))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"GEOSChem.MLHourly.{day:%Y%m%d}.nc4"
    if output_path.exists() and not overwrite:
        logging.info("输出已存在，跳过：%s", output_path)
        return output_path

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    with ExitStack() as stack:
        datasets = {
            collection: stack.enter_context(nc.Dataset(path, "r"))
            for collection, path in paths.items()
        }
        validate_daily_inputs(datasets, day)
        state_met = datasets["StateMet"]
        selection = build_spatial_selection(
            np.asarray(state_met.variables["lat"][:]),
            np.asarray(state_met.variables["lon"][:]),
            lat_min,
            lat_max,
            lon_min,
            lon_max,
        )

        with nc.Dataset(tmp_path, "w", format="NETCDF4") as dst:
            dim_sizes = initialize_output_file(
                dst,
                state_met,
                selection,
                day,
                paths,
                hemco.source_path if hemco is not None else None,
                hemco_mode,
            )

            available_by_collection: Dict[str, List[str]] = {}
            for collection in DAILY_COLLECTIONS:
                logging.info("%s: 写入 %s", day, collection)
                available_by_collection[collection] = write_daily_collection(
                    collection,
                    datasets[collection],
                    dst,
                    COLLECTION_VARS[collection],
                    selection,
                    dim_sizes,
                    compression_level,
                    time_chunk,
                    skip_missing_vars,
                )

            if hemco_mode == "broadcast":
                if hemco is None:
                    raise ValueError("hemco_mode=broadcast 但没有 HEMCO 数据")
                logging.info("%s: 写入并逐小时复制 HEMCO 月记录", day)
                write_hemco_broadcast(
                    hemco,
                    dst,
                    dim_sizes,
                    compression_level,
                    time_chunk,
                )
            elif hemco_mode == "separate" and hemco is not None:
                dst.hemco_companion_file = f"HEMCO.MLSelected.{day:%Y%m}.nc4"

            write_time_features(dst, datasets["StateMet"])

            if derive_optics:
                logging.info("%s: 派生 selected AOD/AEC", day)
                derive_optical_products(
                    datasets["Aerosols"],
                    datasets["StateMet"],
                    dst,
                    available_by_collection["Aerosols"],
                    selection,
                    dim_sizes,
                    compression_level,
                    time_chunk,
                )

    tmp_path.replace(output_path)
    logging.info("完成：%s", output_path)
    return output_path


def inspect_first_day(
    input_dir: Path,
    day: date,
    lat_min: Optional[float],
    lat_max: Optional[float],
    lon_min: Optional[float],
    lon_max: Optional[float],
) -> None:
    paths = {collection: daily_file(input_dir, collection, day) for collection in DAILY_COLLECTIONS}
    for collection, path in paths.items():
        print(f"{collection:12s}: {path}  {'OK' if path.is_file() else 'MISSING'}")
    hemco_path = find_hemco_file(input_dir, day.year, day.month)
    print(f"{'HEMCO':12s}: {hemco_path}  OK")

    with ExitStack() as stack:
        datasets = {
            collection: stack.enter_context(nc.Dataset(path, "r"))
            for collection, path in paths.items()
        }
        validate_daily_inputs(datasets, day)
        state_met = datasets["StateMet"]
        selection = build_spatial_selection(
            np.asarray(state_met.variables["lat"][:]),
            np.asarray(state_met.variables["lon"][:]),
            lat_min,
            lat_max,
            lon_min,
            lon_max,
        )
        print(
            f"输出网格: time=24, lev={len(state_met.dimensions['lev'])}, "
            f"lat={selection.lat_values.size}, lon={selection.lon_values.size}"
        )
        for collection in DAILY_COLLECTIONS:
            available = [v for v in COLLECTION_VARS[collection] if v in datasets[collection].variables]
            missing = [v for v in COLLECTION_VARS[collection] if v not in datasets[collection].variables]
            print(f"\n[{collection}] available={len(available)}, missing={len(missing)}")
            print("  " + "\n  ".join(available))
            if missing:
                print("  MISSING: " + ", ".join(missing))

        hemco = load_hemco_month(hemco_path, selection, state_met, skip_missing_vars=True)
        print(f"\n[HEMCO] available={len(hemco.variables)}")
        for name, item in hemco.variables.items():
            print(f"  {name}: source dims=('time', {', '.join(item.dimensions_without_time)})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="提取 GEOS-Chem 逐小时变量，按天保存为机器学习 NetCDF 文件。"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/data3/jjxiong/GEOS-OUTPUT"),
        help="GEOS-Chem 输出目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data2/jjxiong/GC/ML_hourly_daily"),
        help="新 NetCDF 输出目录",
    )
    parser.add_argument("--start", type=parse_date, default=date(2018, 1, 1))
    parser.add_argument("--end", type=parse_date, default=date(2018, 11, 30))
    parser.add_argument("--lat-min", type=float, default=None)
    parser.add_argument("--lat-max", type=float, default=None)
    parser.add_argument("--lon-min", type=float, default=None)
    parser.add_argument("--lon-max", type=float, default=None)
    parser.add_argument(
        "--hemco-mode",
        choices=("broadcast", "separate", "omit"),
        default="broadcast",
        help=(
            "broadcast=月记录复制到每天24小时；separate=月排放另存伴随文件；"
            "omit=不输出 HEMCO"
        ),
    )
    parser.add_argument("--compression-level", type=int, default=4, choices=range(0, 10))
    parser.add_argument("--time-chunk", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-missing-days",
        action="store_true",
        help="缺少某天的任一输入文件时跳过该天，而不是终止",
    )
    parser.add_argument(
        "--skip-missing-vars",
        action="store_true",
        help="缺少清单中的某个变量时警告并跳过，而不是终止",
    )
    parser.add_argument(
        "--no-derived-optics",
        action="store_true",
        help="不派生 AOD532_selected_layer、AEC532_selected 和柱 AOD",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="只检查开始日期的文件、网格和变量，不写输出",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if args.time_chunk <= 0:
        raise ValueError("time-chunk 必须大于 0")

    if args.inspect:
        inspect_first_day(
            args.input_dir,
            args.start,
            args.lat_min,
            args.lat_max,
            args.lon_min,
            args.lon_max,
        )
        return 0

    current_hemco_key: Optional[Tuple[int, int]] = None
    current_hemco: Optional[HemcoMonth] = None
    current_selection: Optional[SpatialSelection] = None

    succeeded = 0
    skipped = 0
    failed = 0

    for day in iter_dates(args.start, args.end):
        try:
            # 月份改变时加载一次 HEMCO。空间选择需从该月第一天实际 StateMet 网格构建。
            if args.hemco_mode != "omit" and current_hemco_key != (day.year, day.month):
                reference_path = daily_file(args.input_dir, "StateMet", day)
                if not reference_path.is_file():
                    raise FileNotFoundError(f"缺少 StateMet 文件：{reference_path}")
                with nc.Dataset(reference_path, "r") as ref_ds:
                    current_selection = build_spatial_selection(
                        np.asarray(ref_ds.variables["lat"][:]),
                        np.asarray(ref_ds.variables["lon"][:]),
                        args.lat_min,
                        args.lat_max,
                        args.lon_min,
                        args.lon_max,
                    )
                    hemco_path = find_hemco_file(args.input_dir, day.year, day.month)
                    current_hemco = load_hemco_month(
                        hemco_path,
                        current_selection,
                        ref_ds,
                        args.skip_missing_vars,
                    )
                    if args.hemco_mode == "separate":
                        companion = args.output_dir / f"HEMCO.MLSelected.{day:%Y%m}.nc4"
                        write_hemco_separate_file(
                            current_hemco,
                            companion,
                            ref_ds,
                            current_selection,
                            args.compression_level,
                            args.overwrite,
                        )
                current_hemco_key = (day.year, day.month)

            process_one_day(
                day=day,
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                hemco=current_hemco,
                hemco_mode=args.hemco_mode,
                lat_min=args.lat_min,
                lat_max=args.lat_max,
                lon_min=args.lon_min,
                lon_max=args.lon_max,
                compression_level=args.compression_level,
                time_chunk=args.time_chunk,
                overwrite=args.overwrite,
                skip_missing_vars=args.skip_missing_vars,
                derive_optics=not args.no_derived_optics,
            )
            succeeded += 1
        except FileNotFoundError as exc:
            if args.skip_missing_days:
                logging.error("%s，跳过 %s", exc, day)
                skipped += 1
                continue
            logging.exception("处理 %s 失败", day)
            failed += 1
            break
        except Exception:
            logging.exception("处理 %s 失败", day)
            failed += 1
            break

    logging.info("结束：成功=%d，跳过=%d，失败=%d", succeeded, skipped, failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
