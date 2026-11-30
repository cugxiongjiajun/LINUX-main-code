# -*- coding: utf-8 -*-
"""
GEMS NO2 填补前后论文图件：完整更新版

直接在 VSCode 中运行，无需命令行参数。

输入：
1. diagnostic_v3_hourly.csv
2. diagnostic_v3_reference.nc
3. diagnostic_v3_time_records.csv
4. time_records.csv 指向的原始和填补后 NetCDF
5. 留出样本预测 CSV

输出：
1. 四季空间分布图
2. 全部已保存白天小时的区域日均时间序列
3. 全部已保存白天小时的分季节日变化
4. 有效覆盖率图：三行一列，无顶部标题
5. 11–14 时共同日期的区域日均时间序列
6. 11–14 时共同日期的分季节日变化
7. 留出样本验证图

说明：
- 时间统一使用上一版缓存中的本地时间。
- 暂时排除本地日期 2022-07-29 的产品统计。
- 留出验证 CSV 不按上述本地日期排除。
- 季节空间地图使用全部实际保存的时次。
- 邻域填补仅处理填补后季节地图，不修改逐小时产品。
"""

from pathlib import Path
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
import re
import warnings

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import (
    ListedColormap,
    LinearSegmentedColormap,
    LogNorm,
    Normalize,
)
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

from scipy.ndimage import binary_fill_holes


# ============================================================
# 配置：直接运行时主要检查这里
# ============================================================

YEAR = 2022

OUTPUT_DIR = Path("/home/jjxiong/figure/GEMS_NO2/figure")

VALIDATION_DIR = Path(
    "/home/jjxiong/figure/GEMS_NO2/data/filled_data"
)

BORDER_FILE = Path("/home/yjma/code/data/CN-border-La.dat")

V3_PREFIX = f"GEMS_NO2_{YEAR}_diagnostic_v3"

HOURLY_CACHE = OUTPUT_DIR / f"{V3_PREFIX}_hourly.csv"
REFERENCE_CACHE = OUTPUT_DIR / f"{V3_PREFIX}_reference.nc"
PROVENANCE_CACHE = OUTPUT_DIR / f"{V3_PREFIX}_time_records.csv"

# 保留 v5 文件名前缀，运行后更新同名图件。
STEM = f"GEMS_NO2_{YEAR}_comparison_v5"

# 新建季节统计缓存，避免误用旧地图的邻域处理结果。
SEASONAL_CACHE = OUTPUT_DIR / f"{STEM}_seasonal_native_updated.nc"

USE_SEASONAL_CACHE = True

EXCLUDE_LOCAL_DATES = {"2022-07-29"}

CORE_HOURS = [11, 12, 13, 14]

# 以下阈值用于分析支持度及敏感性分析，不是卫星官方质量标准。
MIN_OBS_DATES = 20
MIN_COMMON_DATES = 20
MIN_ORIGINAL_COVERAGE = 20.0
MIN_FILLED_COVERAGE = 20.0

VALUE_SCALE = 1.0e15

DPI = 600
CSV_CHUNK_SIZE = 200_000
BOX_SAMPLE_SIZE = 200_000
RANDOM_SEED = 42

RUN_MAPS = True
RUN_TIME_FIGURES = True
RUN_VALIDATION = True

MAP_EXTENT = [73, 137, 17, 54]
INSET_EXTENT = [105, 125, 3, 25]

REGIONS = ["BTH", "YRD", "PRD"]
SEASONS = ["MAM", "JJA", "SON", "DJF"]

SEASON_NAMES = {
    "MAM": "Spring",
    "JJA": "Summer",
    "SON": "Autumn",
    "DJF": "Winter",
}

PRODUCTS = ["original", "filled"]

COLORS = {
    "original": "#276FBF",
    "filled": "#D1495B",
}

NO2_LABEL = (
    r"NO$_2$ column "
    r"($10^{15}$ molecules cm$^{-2}$)"
)

# 验证散点密度图统一坐标范围
VALIDATION_MAX = 70
VALIDATION_BINS = 140


# ============================================================
# 基本工具
# ============================================================

def configure_plotting():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def write_json(path, data):
    Path(path).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def save_figure(fig, suffix):
    for ext in ("png", "pdf"):
        path = OUTPUT_DIR / f"{STEM}_{suffix}.{ext}"
        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white",
        )
        print(f"已保存：{path}")
    plt.close(fig)


def save_table(data, suffix):
    path = OUTPUT_DIR / f"{STEM}_{suffix}.csv"
    data.to_csv(path, index=False)
    return path


def open_nc(path):
    # 显式使用 netCDF4，避免触发无关的 cfgrib 插件。
    return xr.open_dataset(
        path,
        engine="netcdf4",
        decode_times=False,
    )


def season_from_month(month):
    month = int(month)
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def bool_mask(values):
    values = np.asarray(values)
    return np.isfinite(values) & (values > 0)


def frame(ax, letter=None):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)

    ax.tick_params(axis="both", pad=3)

    if letter is not None:
        ax.text(
            0.015, 0.96,
            f"({letter})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="normal",
            zorder=20,
        )


def integer_top(values, step=4):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not values.size:
        return step

    maximum = max(float(values.max()), 0.0)
    return max(step, int(math.ceil(maximum * 1.06 / step) * step))


def format_dates(ax):
    ticks = pd.date_range(
        f"{YEAR}-01-01",
        periods=12,
        freq="MS",
    )
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(
        pd.Timestamp(YEAR, 1, 1),
        pd.Timestamp(YEAR, 12, 31),
    )


def local_timestamp(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
    return ts


def time_key(value):
    """用于比较原始与填补文件同一索引的时间值。"""
    a = np.asarray(value)
    if np.issubdtype(a.dtype, np.datetime64):
        return int(a.astype("datetime64[ns]").astype(np.int64))
    return float(a)


# ============================================================
# 读取已有统计缓存
# ============================================================

def load_inputs():
    for path in (
        HOURLY_CACHE,
        REFERENCE_CACHE,
        PROVENANCE_CACHE,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"缺少上一版统计文件：\n{path}\n"
                "请确认 OUTPUT_DIR 指向原 diagnostic_v3 输出目录。"
            )

    hourly = pd.read_csv(HOURLY_CACHE)

    required = {
        "region", "date", "hour",
        "original_mean", "filled_mean",
        "original_coverage", "filled_coverage",
    }
    missing = required - set(hourly.columns)

    if missing:
        raise ValueError(
            f"逐小时缓存缺少字段：{sorted(missing)}"
        )

    hourly["date"] = hourly["date"].map(
        lambda value: local_timestamp(value).normalize()
    )
    hourly["hour"] = pd.to_numeric(
        hourly["hour"], errors="raise"
    ).astype(int)

    for name in (
        "original_mean",
        "filled_mean",
        "original_coverage",
        "filled_coverage",
    ):
        hourly[name] = pd.to_numeric(
            hourly[name], errors="coerce"
        )

    hourly = hourly[
        hourly["date"].dt.year.eq(YEAR)
        & hourly["region"].isin(REGIONS)
    ].copy()

    hourly = hourly[
        ~hourly["date"].dt.strftime("%Y-%m-%d").isin(
            EXCLUDE_LOCAL_DATES
        )
    ].copy()

    # 每个区域、日期、小时形成一条记录。
    # 这里不处理原始文件中的重复时次；
    # 原始时次去重沿用 diagnostic_v3 的审计结果。
    hourly = hourly.groupby(
        ["region", "date", "hour"],
        as_index=False,
        sort=True,
    )[
        [
            "original_mean",
            "filled_mean",
            "original_coverage",
            "filled_coverage",
        ]
    ].mean()

    hourly["season"] = hourly["date"].dt.month.map(
        season_from_month
    )

    ref = xr.load_dataset(
        REFERENCE_CACHE,
        engine="netcdf4",
    )

    for name in (
        "latitude",
        "longitude",
        "china_mask",
    ):
        if name not in ref:
            raise ValueError(
                f"参考文件中找不到 {name}。"
            )

    provenance = pd.read_csv(PROVENANCE_CACHE)

    required = {
        "timestamp_local",
        "raw_file",
        "filled_file",
        "time_index",
        "action",
    }
    missing = required - set(provenance.columns)

    if missing:
        raise ValueError(
            f"时间索引缓存缺少字段：{sorted(missing)}"
        )

    provenance = provenance[
        provenance["action"].eq("keep")
    ].copy()

    provenance["timestamp_local"] = provenance[
        "timestamp_local"
    ].map(local_timestamp)

    provenance["date"] = provenance[
        "timestamp_local"
    ].dt.normalize()

    provenance = provenance[
        provenance["date"].dt.year.eq(YEAR)
        & ~provenance["date"].dt.strftime(
            "%Y-%m-%d"
        ).isin(EXCLUDE_LOCAL_DATES)
    ].copy()

    if provenance["timestamp_local"].duplicated().any():
        raise ValueError(
            "保留时次中存在重复时间戳，请先检查 diagnostic_v3 时间审计。"
        )

    provenance["time_index"] = pd.to_numeric(
        provenance["time_index"], errors="raise"
    ).astype(int)

    if hourly.empty or provenance.empty:
        raise ValueError("过滤后的输入记录为空。")

    print(f"区域逐小时记录：{len(hourly):,}")
    print(f"用于季节地图的唯一时次：{len(provenance):,}")

    return hourly, ref, provenance


# ============================================================
# 全时段和共同日期统计
# ============================================================

def calculate_time_statistics(hourly):
    daily_rows = []
    all_diurnal_rows = []
    core_daily_rows = []
    core_diurnal_rows = []
    core_count_rows = []
    core_date_rows = []

    for (region, date), group in hourly.groupby(
        ["region", "date"], sort=True
    ):
        row = {
            "region": region,
            "date": date,
            "n_input_hours": int(group["hour"].nunique()),
        }

        for product in PRODUCTS:
            mean = group[f"{product}_mean"]
            row[f"{product}_mean"] = mean.mean()
            row[f"{product}_n_valid_hours"] = int(
                mean.notna().sum()
            )
            row[f"{product}_coverage"] = group[
                f"{product}_coverage"
            ].mean()

        daily_rows.append(row)

        core = group[
            group["hour"].isin(CORE_HOURS)
        ].set_index("hour").reindex(CORE_HOURS)

        accepted = (
            core["original_mean"].notna().all()
            and core["filled_mean"].notna().all()
            and core["original_coverage"].ge(
                MIN_ORIGINAL_COVERAGE
            ).all()
            and core["filled_coverage"].ge(
                MIN_FILLED_COVERAGE
            ).all()
        )

        core_daily_rows.append({
            "region": region,
            "date": date,
            "accepted": bool(accepted),
            "original_mean": (
                core["original_mean"].mean()
                if accepted else np.nan
            ),
            "filled_mean": (
                core["filled_mean"].mean()
                if accepted else np.nan
            ),
        })

    daily = pd.DataFrame(daily_rows)
    core_daily = pd.DataFrame(core_daily_rows)

    for (region, season, hour), group in hourly.groupby(
        ["region", "season", "hour"], sort=True
    ):
        row = {
            "region": region,
            "season": season,
            "hour": int(hour),
            "n_input_dates": int(group["date"].nunique()),
        }

        for product in PRODUCTS:
            row[f"{product}_mean"] = group[
                f"{product}_mean"
            ].mean()
            row[f"{product}_n_dates"] = int(
                group.loc[
                    group[f"{product}_mean"].notna(),
                    "date",
                ].nunique()
            )
            row[f"{product}_coverage"] = group[
                f"{product}_coverage"
            ].mean()

        row["observational_support"] = bool(
            row["original_n_dates"] >= MIN_OBS_DATES
            and row["original_coverage"]
            >= MIN_ORIGINAL_COVERAGE
        )

        all_diurnal_rows.append(row)

    all_diurnal = pd.DataFrame(all_diurnal_rows)

    for region in REGIONS:
        for season in SEASONS:
            subset = hourly[
                hourly["region"].eq(region)
                & hourly["season"].eq(season)
                & hourly["hour"].isin(CORE_HOURS)
            ].copy()

            date_sets = []

            for hour in CORE_HOURS:
                group = subset[
                    subset["hour"].eq(hour)
                ]
                valid = (
                    group["original_mean"].notna()
                    & group["filled_mean"].notna()
                    & group["original_coverage"].ge(
                        MIN_ORIGINAL_COVERAGE
                    )
                    & group["filled_coverage"].ge(
                        MIN_FILLED_COVERAGE
                    )
                )
                date_sets.append(
                    set(group.loc[valid, "date"])
                )

            common_dates = (
                set.intersection(*date_sets)
                if date_sets else set()
            )
            count = len(common_dates)
            enough = count >= MIN_COMMON_DATES

            core_count_rows.append({
                "region": region,
                "season": season,
                "n_common_dates": count,
                "sufficient_dates": enough,
            })

            for date in sorted(common_dates):
                core_date_rows.append({
                    "region": region,
                    "season": season,
                    "date": date,
                })

            common = subset[
                subset["date"].isin(common_dates)
            ]

            for hour in CORE_HOURS:
                group = common[
                    common["hour"].eq(hour)
                ]
                core_diurnal_rows.append({
                    "region": region,
                    "season": season,
                    "hour": hour,
                    "n_common_dates": count,
                    "original_mean": (
                        group["original_mean"].mean()
                        if enough else np.nan
                    ),
                    "filled_mean": (
                        group["filled_mean"].mean()
                        if enough else np.nan
                    ),
                })

    core_diurnal = pd.DataFrame(core_diurnal_rows)
    core_counts = pd.DataFrame(core_count_rows)
    core_dates = pd.DataFrame(
        core_date_rows,
        columns=["region", "season", "date"],
    )

    save_table(daily, "daily_all")
    save_table(all_diurnal, "hourly_all")
    save_table(core_daily, "daily_core_paired")
    save_table(core_diurnal, "diurnal_core")
    save_table(core_counts, "core_counts")
    save_table(core_dates, "core_dates")

    return (
        daily,
        all_diurnal,
        core_daily,
        core_diurnal,
        core_counts,
    )


# ============================================================
# 季节原生统计：不应用地图邻域填补
# ============================================================

def source_cache_key(ref, provenance):
    files = sorted(
        set(provenance["raw_file"].astype(str))
        | set(provenance["filled_file"].astype(str))
    )

    inventory = []

    for filename in files:
        path = Path(filename)

        if not path.exists():
            raise FileNotFoundError(
                f"时间索引指向的文件不存在：\n{path}"
            )

        stat = path.stat()
        inventory.append(
            [str(path), stat.st_size, stat.st_mtime_ns]
        )

    reference_stat = REFERENCE_CACHE.stat()

    payload = {
        "year": YEAR,
        "excluded_dates": sorted(EXCLUDE_LOCAL_DATES),
        "scale": VALUE_SCALE,
        "files": inventory,
        "reference_size": reference_stat.st_size,
        "reference_mtime_ns": reference_stat.st_mtime_ns,
        "records": provenance[
            [
                "timestamp_local",
                "raw_file",
                "filled_file",
                "time_index",
            ]
        ].astype(str).to_dict("records"),
    }

    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()


def read_field(ds, name, index, reference):
    if name not in ds:
        raise KeyError(f"输入文件缺少变量：{name}")

    data = ds[name]

    if "time" in data.dims:
        data = data.isel(time=int(index))

    if set(data.dims) != {"latitude", "longitude"}:
        raise ValueError(
            f"{name} 的空间维度不符合预期：{data.dims}"
        )

    # 按参考网格选择，兼容源文件网格范围更大的情况。
    data = data.sel(
        latitude=xr.DataArray(
            reference["latitude"].values,
            dims="latitude",
        ),
        longitude=xr.DataArray(
            reference["longitude"].values,
            dims="longitude",
        ),
        method="nearest",
        tolerance=0.001,
    ).transpose("latitude", "longitude")

    return np.asarray(data.values, dtype=np.float64)


def calculate_seasonal_statistics(ref, provenance):
    cache_key = source_cache_key(ref, provenance)

    if USE_SEASONAL_CACHE and SEASONAL_CACHE.exists():
        cached = xr.load_dataset(
            SEASONAL_CACHE,
            engine="netcdf4",
        )
        if cached.attrs.get("cache_key") == cache_key:
            print("复用更新版季节原生统计缓存。")
            return cached
        cached.close()

    shape = (
        len(SEASONS),
        len(PRODUCTS),
        ref.sizes["latitude"],
        ref.sizes["longitude"],
    )

    sums = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.uint32)

    # 原生统计沿用上一版研究区，地图填补范围另行定义。
    domain = bool_mask(
        ref["analysis_domain"].values
        if "analysis_domain" in ref
        else ref["china_mask"].values
    )

    groups = list(
        provenance.groupby(
            ["raw_file", "filled_file"],
            sort=False,
        )
    )

    print("重新计算季节空间统计……")

    for number, ((raw_path, filled_path), group) in enumerate(
        groups, start=1
    ):
        with ExitStack() as stack:
            raw = stack.enter_context(open_nc(raw_path))
            filled = stack.enter_context(open_nc(filled_path))

            for record in group.itertuples(index=False):
                index = int(record.time_index)

                if "time" in raw and "time" in filled:
                    if (
                        index >= raw.sizes["time"]
                        or index >= filled.sizes["time"]
                    ):
                        raise IndexError(
                            f"时间索引越界：{filled_path}, {index}"
                        )

                    if time_key(raw["time"].values[index]) != time_key(
                        filled["time"].values[index]
                    ):
                        raise ValueError(
                            "原始与填补文件时间索引不一致："
                            f"\n{raw_path}\n{filled_path}\n"
                            f"time_index={index}"
                        )

                season = season_from_month(
                    record.timestamp_local.month
                )
                s = SEASONS.index(season)

                fields = [
                    read_field(
                        raw, "GEMS_NO2", index, ref
                    ),
                    read_field(
                        filled, "GEMS_NO2_filled", index, ref
                    ),
                ]

                for p, values in enumerate(fields):
                    valid = (
                        domain
                        & np.isfinite(values)
                        & (values >= 0)
                    )

                    scaled = values / VALUE_SCALE

                    sums[s, p] += np.where(
                        valid, scaled, 0.0
                    )
                    counts[s, p] += valid.astype(
                        np.uint32
                    )

        if number % 20 == 0 or number == len(groups):
            print(
                f"  已处理 {number}/{len(groups)} 组日文件"
            )

    means = np.full(shape, np.nan, dtype=np.float64)

    np.divide(
        sums,
        counts,
        out=means,
        where=counts > 0,
    )

    dataset = xr.Dataset(
        {
            "mean_column": (
                (
                    "season",
                    "product",
                    "latitude",
                    "longitude",
                ),
                means,
            ),
            "valid_count": (
                (
                    "season",
                    "product",
                    "latitude",
                    "longitude",
                ),
                counts,
            ),
        },
        coords={
            "season": SEASONS,
            "product": PRODUCTS,
            "latitude": ref["latitude"].values,
            "longitude": ref["longitude"].values,
        },
        attrs={
            "cache_key": cache_key,
            "units": "10^15 molecules cm^-2",
            "time_basis": "All retained saved hours",
            "excluded_local_dates": ",".join(
                sorted(EXCLUDE_LOCAL_DATES)
            ),
        },
    )

    dataset.to_netcdf(
        SEASONAL_CACHE,
        engine="netcdf4",
    )

    return dataset


# ============================================================
# 地图八邻域填补
# ============================================================

def neighbor_mean_fill(values, target):
    """
    同步迭代八邻域有效值均值。

    不要求八个邻居全部有效。
    每轮至少有一个有效邻居即可填补。
    每轮仅使用上一轮结果，避免遍历顺序影响结果。
    """
    result = np.asarray(
        values, dtype=np.float64
    ).copy()
    target = np.asarray(target, dtype=bool)

    if result.ndim != 2 or result.shape != target.shape:
        raise ValueError(
            "地图数据和目标掩膜必须是形状相同的二维数组。"
        )

    result[
        ~np.isfinite(result) | (result < 0)
    ] = np.nan
    result[~target] = np.nan

    iterations = np.zeros(
        result.shape, dtype=np.int32
    )

    nlat, nlon = result.shape
    initial_missing = int(
        np.count_nonzero(
            target & ~np.isfinite(result)
        )
    )

    iteration = 0

    while True:
        missing = target & ~np.isfinite(result)

        if not missing.any():
            break

        padded = np.pad(
            result,
            1,
            mode="constant",
            constant_values=np.nan,
        )

        neighbor_sum = np.zeros_like(result)
        neighbor_count = np.zeros(
            result.shape,
            dtype=np.int16,
        )

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue

                neighbor = padded[
                    1 + dy:1 + dy + nlat,
                    1 + dx:1 + dx + nlon,
                ]

                valid = np.isfinite(neighbor)

                neighbor_sum += np.where(
                    valid, neighbor, 0.0
                )
                neighbor_count += valid.astype(
                    np.int16
                )

        can_fill = missing & (neighbor_count > 0)

        if not can_fill.any():
            break

        iteration += 1

        result[can_fill] = (
            neighbor_sum[can_fill]
            / neighbor_count[can_fill]
        )
        iterations[can_fill] = iteration

    remaining = int(
        np.count_nonzero(
            target & ~np.isfinite(result)
        )
    )

    print(
        f"  初始缺测 {initial_missing:,}，"
        f"填补 {initial_missing - remaining:,}，"
        f"剩余 {remaining:,}，"
        f"迭代 {iteration} 轮"
    )

    return result, iterations, {
        "initial_missing": initial_missing,
        "neighbor_filled": initial_missing - remaining,
        "remaining_missing": remaining,
        "iterations": iteration,
    }


def prepare_map_values(native, ref):
    # 先修复参考掩膜中被无效网格造成的封闭内部孔洞。
    # 这一步不扩张掩膜的外边界。
    base_mask = bool_mask(
        ref["china_mask"].values
    )
    target = binary_fill_holes(base_mask).astype(bool)

    # 注意：此处不再与 analysis_domain 取交集。
    # 否则旧模型输入掩膜会重新屏蔽需要填补的内部空洞。
    values = native["mean_column"].transpose(
        "season",
        "product",
        "latitude",
        "longitude",
    ).values.copy()

    values[:, :, ~target] = np.nan

    fill_iterations = np.zeros(
        (
            len(SEASONS),
            target.shape[0],
            target.shape[1],
        ),
        dtype=np.int32,
    )

    audit_rows = []

    for s, season in enumerate(SEASONS):
        print(f"{SEASON_NAMES[season]} 地图八邻域填补：")

        filled, iterations, audit = neighbor_mean_fill(
            values[s, 1],
            target,
        )

        values[s, 1] = filled
        fill_iterations[s] = iterations

        audit_rows.append({
            "season": season,
            **audit,
        })

    result = xr.Dataset(
        {
            "map_mean_column": (
                (
                    "season",
                    "product",
                    "latitude",
                    "longitude",
                ),
                values,
            ),
            "target_mask": (
                ("latitude", "longitude"),
                target.astype(np.int8),
            ),
            "neighbor_fill_iteration": (
                (
                    "season",
                    "latitude",
                    "longitude",
                ),
                fill_iterations,
            ),
        },
        coords={
            "season": SEASONS,
            "product": PRODUCTS,
            "latitude": ref["latitude"].values,
            "longitude": ref["longitude"].values,
        },
        attrs={
            "units": "10^15 molecules cm^-2",
            "processing": (
                "Eight-neighbor means applied only to missing "
                "filled-product seasonal map cells."
            ),
            "mask_processing": (
                "Enclosed holes in the reference china_mask "
                "were filled; outer boundary unchanged."
            ),
        },
    )

    result.to_netcdf(
        OUTPUT_DIR / f"{STEM}_seasonal_map_values.nc",
        engine="netcdf4",
    )

    save_table(
        pd.DataFrame(audit_rows),
        "map_neighbor_audit",
    )

    if any(
        row["remaining_missing"] > 0
        for row in audit_rows
    ):
        warnings.warn(
            "部分目标区域与有效网格完全不连通，"
            "无法仅通过八邻域均值填补；"
            "请查看 map_neighbor_audit.csv。"
        )

    return result


# ============================================================
# 地图绘制
# ============================================================

def load_border_lines():
    if not BORDER_FILE.exists():
        warnings.warn(
            f"边界文件不存在：{BORDER_FILE}"
        )
        return []

    lines = []

    for block in BORDER_FILE.read_text(
        encoding="utf-8",
        errors="ignore",
    ).split(">"):
        numbers = np.fromstring(
            block, sep=" "
        )

        if numbers.size >= 4 and numbers.size % 2 == 0:
            line = numbers.reshape(-1, 2)
            lines.append(line)

    return lines


def plot_seasonal_maps(dataset):
    longitude = dataset["longitude"].values
    latitude = dataset["latitude"].values
    target = bool_mask(
        dataset["target_mask"].values
    )
    values = dataset["map_mean_column"].values

    finite = values[np.isfinite(values)]

    if not finite.size:
        raise ValueError("季节空间地图没有有效数据。")

    # 相同色标用于全部地图；最高刻度为等间隔整数。
    upper = max(
        2,
        int(
            math.ceil(
                np.percentile(finite, 99) / 2.0
            ) * 2
        ),
    )
    ticks = np.arange(0, upper + 1, 2)

    cmap = plt.get_cmap("RdYlBu_r").copy()
    cmap.set_bad((0, 0, 0, 0))

    background_cmap = ListedColormap([
        "#E6E6E6",
        "#FFFFFF",
    ])

    border_lines = load_border_lines()

    def draw(ax, field, inset=False):
        ax.set_facecolor("#E6E6E6")

        ax.pcolormesh(
            longitude,
            latitude,
            target.astype(float),
            cmap=background_cmap,
            vmin=0,
            vmax=1,
            shading="auto",
            rasterized=True,
        )

        # 仅使用最终地图 target，不再次使用 analysis_domain。
        field = np.where(target, field, np.nan)

        image = ax.pcolormesh(
            longitude,
            latitude,
            np.ma.masked_invalid(field),
            cmap=cmap,
            norm=Normalize(0, upper),
            shading="auto",
            rasterized=True,
        )

        for line in border_lines:
            ax.plot(
                line[:, 0],
                line[:, 1],
                color="#555555",
                linewidth=0.35 if not inset else 0.3,
                zorder=10,
            )

        extent = (
            INSET_EXTENT if inset else MAP_EXTENT
        )

        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")

        if inset:
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.set_xticks(
                np.arange(80, 131, 10)
            )
            ax.set_yticks(
                np.arange(20, 51, 10)
            )
            ax.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda x, pos: f"{x:g}°E"
                )
            )
            ax.yaxis.set_major_formatter(
                FuncFormatter(
                    lambda y, pos: f"{y:g}°N"
                )
            )

        frame(ax)
        return image

    fig, axes = plt.subplots(
        4, 2,
        figsize=(10.4, 12.7),
    )

    fig.subplots_adjust(
        left=0.065,
        right=0.985,
        top=0.99,
        bottom=0.075,
        wspace=0.035,
        hspace=0.045,
    )

    image = None

    for s, season in enumerate(SEASONS):
        for p, product in enumerate(PRODUCTS):
            ax = axes[s, p]
            image = draw(ax, values[s, p])

            frame(
                ax,
                chr(97 + 2 * s + p),
            )

            ax.text(
                0.985, 0.96,
                SEASON_NAMES[season],
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                zorder=20,
            )

            if p == 1:
                ax.tick_params(
                    axis="y",
                    labelleft=False,
                )

            if s < len(SEASONS) - 1:
                ax.tick_params(
                    axis="x",
                    labelbottom=False,
                )

            inset = ax.inset_axes([
                0.815, 0.025, 0.17, 0.31
            ])
            draw(
                inset,
                values[s, p],
                inset=True,
            )

    fig.canvas.draw()

    left_box = axes[-1, 0].get_position()
    right_box = axes[-1, 1].get_position()

    cax = fig.add_axes([
        left_box.x0,
        left_box.y0 - 0.036,
        right_box.x1 - left_box.x0,
        0.014,
    ])

    colorbar = fig.colorbar(
        image,
        cax=cax,
        orientation="horizontal",
        ticks=ticks,
        extend="max",
        extendrect=True,
    )
    colorbar.set_label(
        NO2_LABEL,
        labelpad=4,
    )

    save_figure(fig, "seasonal_maps")


# ============================================================
# 日均时间序列
# ============================================================

def plot_daily_series(data, suffix):
    dates = pd.date_range(
        f"{YEAR}-01-01",
        f"{YEAR}-12-31",
        freq="D",
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10.4, 6.8),
        sharex=True,
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        top=0.98,
        bottom=0.10,
        hspace=0.13,
    )

    for i, (ax, region) in enumerate(
        zip(axes, REGIONS)
    ):
        group = data[
            data["region"].eq(region)
        ].copy()

        group = group.set_index(
            "date"
        ).reindex(dates)

        for product in PRODUCTS:
            ax.plot(
                dates,
                group[f"{product}_mean"],
                color=COLORS[product],
                linewidth=1.15,
                label=(
                    "Original"
                    if product == "original"
                    else "Gap-filled"
                ),
            )

        top = integer_top(
            group[
                ["original_mean", "filled_mean"]
            ].values,
            step=4,
        )

        ax.set_ylim(0, top)
        ax.set_yticks(
            np.arange(0, top + 1, 4)
        )
        ax.set_ylabel(
            NO2_LABEL if i == 1 else "",
            labelpad=4,
            fontsize=10,
        )

        frame(ax, chr(97 + i))

        ax.text(
            0.985, 0.94,
            region,
            transform=ax.transAxes,
            ha="right",
            va="top",
        )

        ax.grid(
            axis="y",
            color="#D9D9D9",
            linewidth=0.5,
            alpha=0.65,
        )
        ax.set_axisbelow(True)
        format_dates(ax)

    axes[0].legend(
        loc="lower right",
        frameon=False,
        ncol=2,
        fontsize=9,
    )

    axes[-1].set_xlabel(
        f"Month ({YEAR})",
        labelpad=4,
    )

    save_figure(fig, suffix)


# ============================================================
# 有效覆盖率：只保留原图左列
# ============================================================

def plot_daily_availability(daily):
    dates = pd.date_range(
        f"{YEAR}-01-01",
        f"{YEAR}-12-31",
        freq="D",
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10.0, 6.6),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.10,
        top=0.98,
        hspace=0.13,
    )

    for i, (ax, region) in enumerate(
        zip(axes, REGIONS)
    ):
        group = daily[
            daily["region"].eq(region)
        ].copy()

        group = group.set_index(
            "date"
        ).reindex(dates)

        for product in PRODUCTS:
            ax.plot(
                dates,
                group[f"{product}_coverage"],
                color=COLORS[product],
                linewidth=1.15,
                label=(
                    "Original"
                    if product == "original"
                    else "Gap-filled"
                ),
            )

        ax.set_ylim(0, 100)
        ax.set_yticks(
            np.arange(0, 101, 20)
        )

        frame(ax, chr(97 + i))

        ax.text(
            0.985, 0.94,
            region,
            transform=ax.transAxes,
            ha="right",
            va="top",
        )

        ax.grid(
            axis="y",
            color="#D9D9D9",
            linewidth=0.5,
            alpha=0.65,
        )
        ax.set_axisbelow(True)

        format_dates(ax)

    axes[0].legend(
        loc="lower right",
        frameon=False,
        ncol=2,
        fontsize=9,
    )

    # 不设置顶部标题。
    fig.text(
        0.018, 0.54,
        "Mean valid-data coverage (%)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
    )

    axes[-1].set_xlabel(
        f"Month ({YEAR})",
        labelpad=4,
    )

    save_figure(
        fig,
        "daytime_availability",
    )


# ============================================================
# 分季节日变化
# ============================================================

def plot_diurnal(
    data,
    suffix,
    all_hours=True,
    core_counts=None,
):
    if all_hours:
        hours = np.arange(
            int(data["hour"].min()),
            int(data["hour"].max()) + 1,
        )
    else:
        hours = np.asarray(
            CORE_HOURS,
            dtype=int,
        )

    top = integer_top(
        data[
            ["original_mean", "filled_mean"]
        ].values,
        step=4,
    )

    fig, axes = plt.subplots(
        3, 4,
        figsize=(11.6, 7.2),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=0.065,
        right=0.985,
        top=0.96,
        bottom=0.09,
        wspace=0.10,
        hspace=0.12,
    )

    for r, region in enumerate(REGIONS):
        for s, season in enumerate(SEASONS):
            ax = axes[r, s]

            group = data[
                data["region"].eq(region)
                & data["season"].eq(season)
            ].set_index("hour").reindex(hours)

            x = np.asarray(hours, dtype=float)
            original = group[
                "original_mean"
            ].to_numpy(dtype=float)
            filled = group[
                "filled_mean"
            ].to_numpy(dtype=float)

            if all_hours:
                support = group[
                    "observational_support"
                ].fillna(False).to_numpy(dtype=bool)

                # 原始产品仅在支持度充分的位置连线。
                ax.plot(
                    x,
                    np.where(
                        support,
                        original,
                        np.nan,
                    ),
                    color=COLORS["original"],
                    marker="o",
                    markersize=3,
                    linewidth=1.2,
                    zorder=4,
                )

                # 填补产品保留全部可用小时。
                # 原始观测支持度较弱的区间用虚线表示。
                segments = []
                styles = []

                for j in range(len(x) - 1):
                    if (
                        np.isfinite(filled[j])
                        and np.isfinite(filled[j + 1])
                    ):
                        segments.append([
                            [x[j], filled[j]],
                            [x[j + 1], filled[j + 1]],
                        ])
                        styles.append(
                            "solid"
                            if (
                                support[j]
                                and support[j + 1]
                            )
                            else "dashed"
                        )

                if segments:
                    collection = LineCollection(
                        segments,
                        colors=COLORS["filled"],
                        linewidths=1.2,
                        linestyles=styles,
                        zorder=3,
                    )
                    ax.add_collection(collection)

                valid = np.isfinite(filled)

                ax.scatter(
                    x[valid & support],
                    filled[valid & support],
                    s=13,
                    color=COLORS["filled"],
                    zorder=5,
                )
                ax.scatter(
                    x[valid & ~support],
                    filled[valid & ~support],
                    s=15,
                    facecolors="white",
                    edgecolors=COLORS["filled"],
                    linewidths=0.9,
                    zorder=5,
                )

            else:
                for product in PRODUCTS:
                    ax.plot(
                        x,
                        group[
                            f"{product}_mean"
                        ].to_numpy(dtype=float),
                        color=COLORS[product],
                        linewidth=1.2,
                        marker="o",
                        markersize=3,
                    )

                count_row = core_counts[
                    core_counts["region"].eq(region)
                    & core_counts["season"].eq(season)
                ]

                count = (
                    int(
                        count_row[
                            "n_common_dates"
                        ].iloc[0]
                    )
                    if not count_row.empty
                    else 0
                )

                ax.text(
                    0.97, 0.05,
                    f"N = {count}",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8,
                )

                if count < MIN_COMMON_DATES:
                    ax.text(
                        0.5, 0.45,
                        "Insufficient common dates",
                        transform=ax.transAxes,
                        ha="center",
                        fontsize=8,
                    )

            ax.set_xlim(
                hours.min() - 0.5,
                hours.max() + 0.5,
            )
            ax.set_xticks(hours)

            ax.set_ylim(0, top)
            ax.set_yticks(
                np.arange(0, top + 1, 4)
            )

            ax.tick_params(
                labelsize=8,
            )

            frame(
                ax,
                chr(97 + r * 4 + s),
            )

            if r == 0:
                ax.set_title(
                    SEASON_NAMES[season],
                    fontsize=10,
                    pad=5,
                )

            if s == 3:
                ax.text(
                    0.97, 0.93,
                    region,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9,
                )

            ax.grid(
                axis="y",
                color="#D9D9D9",
                linewidth=0.45,
                alpha=0.6,
            )
            ax.set_axisbelow(True)

    handles = [
        Line2D(
            [0], [0],
            color=COLORS["original"],
            marker="o",
            markersize=3,
            linewidth=1.2,
            label="Original",
        ),
        Line2D(
            [0], [0],
            color=COLORS["filled"],
            marker="o",
            markersize=3,
            linewidth=1.2,
            label="Gap-filled",
        ),
    ]

    if all_hours:
        handles.append(
            Line2D(
                [0], [0],
                color=COLORS["filled"],
                linestyle="--",
                marker="o",
                markerfacecolor="white",
                markersize=3,
                linewidth=1.2,
                label="Limited original support",
            )
        )

    axes[0, 0].legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        fontsize=6.2,
        handlelength=1.8,
        labelspacing=0.25,
        borderaxespad=0.5,
    )

    fig.text(
        0.012, 0.52,
        NO2_LABEL,
        rotation=90,
        va="center",
        ha="center",
        fontsize=11,
    )

    fig.text(
        0.52, 0.025,
        "Hour (local time)",
        ha="center",
        fontsize=11,
    )

    save_figure(fig, suffix)


# ============================================================
# 留出验证
# ============================================================

def empty_accumulator():
    return {
        "n": 0,
        "sum_y": 0.0,
        "sum_y2": 0.0,
        "sum_error": 0.0,
        "sum_abs_error": 0.0,
        "sum_sq_error": 0.0,
    }


def update_accumulator(acc, truth, predicted):
    error = predicted - truth

    acc["n"] += len(truth)
    acc["sum_y"] += float(
        truth.sum(dtype=np.float64)
    )
    acc["sum_y2"] += float(
        np.square(truth).sum(dtype=np.float64)
    )
    acc["sum_error"] += float(
        error.sum(dtype=np.float64)
    )
    acc["sum_abs_error"] += float(
        np.abs(error).sum(dtype=np.float64)
    )
    acc["sum_sq_error"] += float(
        np.square(error).sum(dtype=np.float64)
    )


def calculate_metrics(acc):
    n = acc["n"]

    if n == 0:
        return {
            "N": 0,
            "R2": np.nan,
            "RMSE": np.nan,
            "MAE": np.nan,
            "Bias": np.nan,
        }

    sst = (
        acc["sum_y2"]
        - acc["sum_y"] ** 2 / n
    )

    return {
        "N": n,
        "R2": (
            1.0 - acc["sum_sq_error"] / sst
            if sst > 0 else np.nan
        ),
        "RMSE": math.sqrt(
            acc["sum_sq_error"] / n
        ),
        "MAE": acc["sum_abs_error"] / n,
        "Bias": acc["sum_error"] / n,
    }


def update_reservoir(
    current_values,
    current_keys,
    new_values,
    rng,
):
    keys = rng.random(len(new_values))

    values = np.concatenate([
        current_values,
        new_values,
    ])
    keys = np.concatenate([
        current_keys,
        keys,
    ])

    if len(values) > BOX_SAMPLE_SIZE:
        keep = np.argpartition(
            keys,
            BOX_SAMPLE_SIZE - 1,
        )[:BOX_SAMPLE_SIZE]

        values = values[keep]
        keys = keys[keep]

    return values, keys


def validation_files():
    if not VALIDATION_DIR.exists():
        raise FileNotFoundError(
            f"留出验证目录不存在：{VALIDATION_DIR}"
        )

    matches = []

    for path in sorted(
        VALIDATION_DIR.rglob("*.csv")
    ):
        try:
            columns = pd.read_csv(
                path,
                nrows=0,
            ).columns
        except (
            pd.errors.EmptyDataError,
            UnicodeDecodeError,
            pd.errors.ParserError,
        ):
            continue

        if {
            "true_value",
            "predicted_value",
        }.issubset(columns):
            matches.append(path)

    if not matches:
        raise FileNotFoundError(
            "未找到同时包含 true_value 和 "
            "predicted_value 的留出预测 CSV。"
        )

    return matches


def infer_file_date(path):
    match = re.search(
        r"(?<!\d)(20\d{6})(?!\d)",
        path.name,
    )

    if match:
        return pd.to_datetime(
            match.group(1),
            format="%Y%m%d",
        )

    return pd.NaT


def plot_validation():
    files = validation_files()

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    accumulators = {
        key: empty_accumulator()
        for key in ["All"] + SEASONS
    }

    box_values = {
        s: np.empty(0, dtype=float)
        for s in SEASONS
    }
    box_keys = {
        s: np.empty(0, dtype=float)
        for s in SEASONS
    }

    edges = np.linspace(
        0,
        VALIDATION_MAX,
        VALIDATION_BINS + 1,
    )

    histogram = np.zeros(
        (
            VALIDATION_BINS,
            VALIDATION_BINS,
        ),
        dtype=np.float64,
    )

    outside_count = 0
    negative_prediction_count = 0
    inventory = []

    for i, path in enumerate(
        files, start=1
    ):
        file_date = infer_file_date(path)
        file_count = 0

        for chunk in pd.read_csv(
            path,
            chunksize=CSV_CHUNK_SIZE,
        ):
            truth = pd.to_numeric(
                chunk["true_value"],
                errors="coerce",
            ).to_numpy(dtype=float)

            predicted = pd.to_numeric(
                chunk["predicted_value"],
                errors="coerce",
            ).to_numpy(dtype=float)

            if "date" in chunk.columns:
                dates = pd.to_datetime(
                    chunk["date"].astype(str),
                    errors="coerce",
                    format="mixed",
                )
            else:
                if pd.isna(file_date):
                    raise ValueError(
                        "验证 CSV 无 date 列，且文件名不能识别日期："
                        f"{path}"
                    )
                dates = pd.Series(
                    file_date,
                    index=chunk.index,
                )

            valid = (
                np.isfinite(truth)
                & (truth >= 0)
                & np.isfinite(predicted)
                & dates.dt.year.eq(YEAR).to_numpy()
            )

            y = truth[valid] / VALUE_SCALE
            p = predicted[valid] / VALUE_SCALE
            months = dates.loc[
                valid
            ].dt.month.to_numpy()

            if not len(y):
                continue

            file_count += len(y)

            update_accumulator(
                accumulators["All"],
                y, p,
            )

            histogram += np.histogram2d(
                y,
                p,
                bins=(edges, edges),
            )[0]

            within = (
                (y >= 0)
                & (y <= VALIDATION_MAX)
                & (p >= 0)
                & (p <= VALIDATION_MAX)
            )

            outside_count += int(
                np.count_nonzero(~within)
            )
            negative_prediction_count += int(
                np.count_nonzero(p < 0)
            )

            seasons = np.array([
                season_from_month(month)
                for month in months
            ])

            for season in SEASONS:
                mask = seasons == season

                if not mask.any():
                    continue

                update_accumulator(
                    accumulators[season],
                    y[mask],
                    p[mask],
                )

                values, keys = update_reservoir(
                    box_values[season],
                    box_keys[season],
                    p[mask] - y[mask],
                    rng,
                )

                box_values[season] = values
                box_keys[season] = keys

        inventory.append({
            "file": str(path),
            "valid_samples": file_count,
        })

        if i % 20 == 0 or i == len(files):
            print(
                f"验证 CSV：{i}/{len(files)}"
            )

    metrics_rows = []

    for group, acc in accumulators.items():
        metrics_rows.append({
            "group": group,
            **calculate_metrics(acc),
        })

    metrics = pd.DataFrame(
        metrics_rows
    )
    save_table(
        metrics,
        "validation_metrics",
    )
    save_table(
        pd.DataFrame(inventory),
        "validation_inventory",
    )

    total = calculate_metrics(
        accumulators["All"]
    )

    if total["N"] == 0:
        raise ValueError(
            "留出验证没有有效样本。"
        )

    density_cmap = LinearSegmentedColormap.from_list(
        "validation_density",
        [
            "#632CA6",
            "#3155C6",
            "#258BD2",
            "#27C7D4",
            "#3DC58B",
            "#BBDD43",
            "#F5D53D",
            "#F39A35",
            "#D94335",
        ],
        N=256,
    )

    max_count = max(
        1.0,
        float(histogram.max()),
    )
    max_power = max(
        1,
        int(math.ceil(math.log10(max_count))),
    )
    density_top = 10 ** max_power
    density_ticks = [
        10 ** power
        for power in range(max_power + 1)
    ]

    fig = plt.figure(
        figsize=(10.8, 4.8)
    )
    grid = fig.add_gridspec(
        1, 2,
        left=0.075,
        right=0.98,
        bottom=0.17,
        top=0.97,
        wspace=0.48,
        width_ratios=[1, 1],
    )

    ax = fig.add_subplot(grid[0, 0])
    box_fig = plt.figure(figsize=fig.get_size_inches())
    box_ax = box_fig.add_axes(grid[0, 1].get_position(fig))

    image = ax.pcolormesh(
        edges,
        edges,
        np.ma.masked_less(
            histogram.T, 1
        ),
        cmap=density_cmap,
        norm=LogNorm(
            vmin=1,
            vmax=density_top,
        ),
        shading="auto",
        rasterized=True,
    )

    ax.plot(
        [0, VALIDATION_MAX],
        [0, VALIDATION_MAX],
        color="#444444",
        linestyle="--",
        linewidth=0.9,
    )

    ticks = np.arange(
        0,
        VALIDATION_MAX + 1,
        10,
    )

    ax.set_xlim(0, VALIDATION_MAX)
    ax.set_ylim(0, VALIDATION_MAX)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(
        r"Observed NO$_2$ "
        r"($10^{15}$ molecules cm$^{-2}$)",
        labelpad=4,
    )
    ax.set_ylabel(
        r"Predicted NO$_2$ "
        r"($10^{15}$ molecules cm$^{-2}$)",
        labelpad=4,
    )

    frame(ax,)

    ax.text(
        0.96, 0.05,
        (
            f"N = {total['N']:,}\n"
            f"$R^2$ = {total['R2']:.3f}\n"
            f"RMSE = {total['RMSE']:.3f}\n"
            f"MAE = {total['MAE']:.3f}\n"
            f"Bias = {total['Bias']:.3f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        linespacing=1.35,
    )

    seasonal_arrays = [
        box_values[s]
        if len(box_values[s])
        else np.array([np.nan])
        for s in SEASONS
    ]

    boxes = box_ax.boxplot(
        seasonal_arrays,
        positions=np.arange(1, 5),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={
            "color": "#333333",
            "linewidth": 1.2,
        },
        boxprops={
            "linewidth": 0.8,
        },
        whiskerprops={
            "linewidth": 0.8,
        },
        capprops={
            "linewidth": 0.8,
        },
    )

    for patch, color in zip(
        boxes["boxes"],
        [
            "#91B8D4",
            "#9BC9AF",
            "#E4C48B",
            "#B6AFD3",
        ],
    ):
        patch.set_facecolor(color)

    box_ax.axhline(
        0,
        color="#555555",
        linestyle="--",
        linewidth=0.8,
    )

    box_ax.set_xticks(
        np.arange(1, 5)
    )
    box_ax.set_xticklabels([
        SEASON_NAMES[s]
        for s in SEASONS
    ])

    box_ax.set_ylabel(
        r"Prediction error "
        r"($10^{15}$ molecules cm$^{-2}$)",
        labelpad=4,
    )

    frame(box_ax)

    fig.canvas.draw()
    position = ax.get_position()

    cax = fig.add_axes([
        position.x1 + 0.012,
        position.y0,
        0.015,
        position.height,
    ])

    colorbar = fig.colorbar(
        image,
        cax=cax,
        ticks=density_ticks,
    )
    colorbar.set_label(
        "Sample count",
        labelpad=4,
    )
    colorbar.ax.set_yticklabels([
        rf"$10^{power}$"
        for power in range(max_power + 1)
    ])

    write_json(
        OUTPUT_DIR / f"{STEM}_validation_audit.json",
        {
            "valid_samples": total["N"],
            "outside_display_range": outside_count,
            "negative_predictions": negative_prediction_count,
            "display_range": [0, VALIDATION_MAX],
            "metrics_use_all_valid_samples": True,
            "boxplot_sampling": (
                "Uniform random priority reservoir by season"
            ),
            "maximum_box_samples_per_season": BOX_SAMPLE_SIZE,
            "product_excluded_dates_not_applied_to_validation": True,
        },
    )

    save_figure(fig, "heldout_validation_density")
    save_figure(box_fig, "heldout_validation_seasonal_boxplot")


# ============================================================
# 主程序
# ============================================================

def main():
    configure_plotting()

    print("=" * 66)
    print("GEMS NO2 填补前后论文图件：完整更新版")
    print(f"年份：{YEAR}")
    print(f"输出目录：{OUTPUT_DIR}")
    print(
        "产品统计暂时排除本地日期："
        + ", ".join(sorted(EXCLUDE_LOCAL_DATES))
    )
    print("=" * 66)

    hourly, reference, provenance = load_inputs()

    if RUN_TIME_FIGURES:
        (
            daily,
            all_diurnal,
            core_daily,
            core_diurnal,
            core_counts,
        ) = calculate_time_statistics(hourly)

        plot_daily_series(
            daily,
            "daily_all_hours",
        )

        plot_diurnal(
            all_diurnal,
            "diurnal_all_hours",
            all_hours=True,
        )

        plot_daily_availability(daily)

        plot_daily_series(
            core_daily,
            "daily_core_paired",
        )

        plot_diurnal(
            core_diurnal,
            "diurnal_core_common_dates",
            all_hours=False,
            core_counts=core_counts,
        )

    if RUN_MAPS:
        native = calculate_seasonal_statistics(
            reference,
            provenance,
        )

        # 每次重新执行地图邻域处理，
        # 不读取旧的 seasonal_map_values.nc。
        map_values = prepare_map_values(
            native,
            reference,
        )

        plot_seasonal_maps(map_values)

    if RUN_VALIDATION:
        plot_validation()

    write_json(
        OUTPUT_DIR / f"{STEM}_analysis_record.json",
        {
            "year": YEAR,
            "excluded_local_dates": sorted(
                EXCLUDE_LOCAL_DATES
            ),
            "exclusion_status": (
                "Provisional product-statistics exclusion "
                "pending investigation"
            ),
            "main_time_analysis": (
                "All actual saved hours retained in "
                "diagnostic_v3 hourly statistics"
            ),
            "daily_mean_definition": (
                "Equal-weight mean of available hourly "
                "regional means; not a 24-hour mean"
            ),
            "core_hours": CORE_HOURS,
            "core_comparison": (
                "Same accepted dates and all four hours "
                "for both products"
            ),
            "minimum_original_coverage": (
                MIN_ORIGINAL_COVERAGE
            ),
            "minimum_filled_coverage": (
                MIN_FILLED_COVERAGE
            ),
            "minimum_common_dates": (
                MIN_COMMON_DATES
            ),
            "minimum_original_dates_for_diurnal_support": (
                MIN_OBS_DATES
            ),
            "map_mask": (
                "Reference china_mask with enclosed holes "
                "filled; no intersection with analysis_domain "
                "after map interpolation"
            ),
            "map_interpolation": (
                "Synchronous iterative eight-neighbor mean "
                "using finite neighbors"
            ),
            "map_interpolation_scope": (
                "Filled-product seasonal maps only"
            ),
            "availability_figure": (
                "Coverage only, three rows and one column, "
                "no top title"
            ),
            "validation": (
                "Held-out CSV predictions, pooled metrics; "
                "not independent validation of every real gap"
            ),
        },
    )

    reference.close()

    print("=" * 66)
    print("全部任务完成。")
    print(
        "覆盖率图："
        f"{STEM}_daytime_availability.png"
    )
    print(
        "空间地图："
        f"{STEM}_seasonal_maps.png"
    )
    print("=" * 66)


if __name__ == "__main__":
    main()