# -*- coding: utf-8 -*-
from pathlib import Path
from contextlib import ExitStack
import json
import math
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator


# ============================================================
# 1. 配置
# ============================================================

YEAR = 2022
OUT = Path("/home/jjxiong/figure/GEMS_NO2/figure")

# 范围顺序：西、东、南、北。
MAIN_EXTENT = (73.0, 137.0, 17.0, 54.0)
INSET_EXTENT = (105.0, 125.0, 3.0, 25.0)
# 计算范围同时覆盖全国主图和南海插图。
DATA_EXTENT = (73.0, 137.0, 3.0, 54.0)

BORDER_CANDIDATES = (
    Path("/home/jjxiong/CN-border-La.dat"),
    Path("/home/yjma/code/data/CN-border-La.dat"),
)

# CPU：GEMS 时次审计与原始、填补后柱浓度数据。
DIAGNOSTIC_DIR = Path(os.environ.get("GEMS_DIAGNOSTIC_DIR", str(OUT)))
DIAGNOSTIC_STEM = f"GEMS_NO2_{YEAR}_diagnostic_v3"
GEMS_TIME_CSV = DIAGNOSTIC_DIR / f"{DIAGNOSTIC_STEM}_time_records.csv"
GEMS_REFERENCE_NC = DIAGNOSTIC_DIR / f"{DIAGNOSTIC_STEM}_reference.nc"

# 优先使用时次 CSV 记录的路径。文件迁移后可设置备用目录。
RAW_DIR_OVERRIDE = os.environ.get("GEMS_RAW_DIR")
FILLED_DIR_OVERRIDE = os.environ.get(
    "GEMS_FILLED_DIR", "/home/jjxiong/figure/GEMS_NO2/data/filled_data"
)

GEMS_RAW_VAR = "GEMS_NO2"
GEMS_FILLED_VAR = "GEMS_NO2_filled"
GEMS_EXCLUDE_LOCAL_DATES = {"2022-07-29"}
GEMS_MIN_VALID = 0.0
GEMS_SCALE = 1.0e15

# GPU：RAU-Net 已保存的全年预测与时间、网格缓存。
ROOT = Path("/home/jjxiong/gems_no2_ch5_handoff")
CACHE = ROOT / "formal_cache_v2/formal_cache_v2_20260909T103540Z_1881d133"
RAU_PRED = ROOT / "final_refit_runs/ABC_trainval_s42_v1/year_C/predictions.npy"

DISPLAY_TZ = "Asia/Shanghai"
RAU_NAIVE_TZ = "UTC"

# None：按全国有效值的 P99 确定上限，再向上取整。
# 若要与旧图直接比较，可填旧图的色棒上限，例如 SURFACE_VMAX = 35。
COLUMN_VMAX = None
SURFACE_VMAX = None

DPI = 600
FORMATS = ("png",)  # 如需同时输出 PDF，改为 ("png", "pdf")

COLUMN_LABEL = r"GEMS NO$_2$ column ($10^{15}$ molecules cm$^{-2}$)"
SURFACE_LABEL = r"RAU-Net surface NO$_2$ ($\mathrm{\mu g\,m^{-3}}$)"

SURFACE_COLORS = [
    "#FFFFFF", "#D4ECF0", "#ABDAE3", "#ACE4B5",
    "#AEF08C", "#D0E579", "#F1DA69", "#EDA864",
    "#EA7961", "#C54D3A", "#851D0C",
]


# ============================================================
# 2. 边界和网格
# ============================================================

def read_boundaries():
    path = next((p for p in BORDER_CANDIDATES if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "找不到 CN-border-La.dat，请修改 BORDER_CANDIDATES。"
        )

    segments = []
    current = []

    def finish_segment():
        if len(current) >= 2:
            segments.append(np.asarray(current, dtype=float))
        current.clear()

    for number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            finish_segment()
            continue

        values = [float(item) for item in line.split()]
        if len(values) % 2 or not np.isfinite(values).all():
            raise ValueError(f"边界文件第 {number} 行的经纬度无效。")
        current.extend(zip(values[::2], values[1::2]))

    finish_segment()

    polygons = []
    taiwan = []
    for segment in segments:
        if len(segment) < 4 or not np.allclose(
            segment[0], segment[-1], atol=1e-5, rtol=0
        ):
            continue

        ring = segment.copy()
        ring[-1] = ring[0]
        if len(np.unique(ring[:-1], axis=0)) < 3:
            continue
        polygons.append(ring)

        xmin, ymin = ring.min(axis=0)
        xmax, ymax = ring.max(axis=0)
        if (
            119 <= xmin < xmax <= 124
            and 21 <= ymin < ymax <= 27
            and MplPath(ring).contains_point((121.0, 23.7))
        ):
            taiwan.append(ring)

    if not polygons or not taiwan:
        raise ValueError(f"未从边界文件识别出闭合陆地或台湾主岛轮廓：{path}")

    print(f"Map boundary: {path}", flush=True)
    return segments, polygons, taiwan


def crop_axis(values, lower, upper):
    """返回原始索引、升序中心坐标和绘图边界。"""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("经纬度坐标须为一维有限数组。")

    order = np.argsort(values)
    centers = values[order]
    delta = np.diff(centers)
    if np.any(delta <= 0):
        raise ValueError("网格经纬度存在重复值。")

    edges = np.empty(len(centers) + 1, dtype=float)
    edges[1:-1] = (centers[:-1] + centers[1:]) / 2
    edges[0] = centers[0] - delta[0] / 2
    edges[-1] = centers[-1] + delta[-1] / 2

    keep = np.flatnonzero((edges[:-1] < upper) & (edges[1:] > lower))
    if len(keep) < 2:
        raise ValueError("输入网格在指定范围内的可用坐标不足。")

    return order[keep], centers[keep], edges[keep[0]:keep[-1] + 2]


def inside_polygons(lon, lat, rings):
    xx, yy = np.meshgrid(lon, lat)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    result = np.zeros(len(points), dtype=bool)
    eps = 1e-5

    for ring in rings:
        xmin, ymin = ring.min(axis=0)
        xmax, ymax = ring.max(axis=0)
        nearby = (
            (points[:, 0] >= xmin - eps) & (points[:, 0] <= xmax + eps)
            & (points[:, 1] >= ymin - eps) & (points[:, 1] <= ymax + eps)
        )
        idx = np.flatnonzero(nearby)
        if len(idx):
            path = MplPath(ring)
            result[idx] |= (
                path.contains_points(points[idx], radius=eps)
                | path.contains_points(points[idx], radius=-eps)
            )

    return result.reshape(xx.shape)


def prepare_grid(lat, lon, polygons, taiwan):
    west, east, south, north = DATA_EXTENT
    rows, y, ye = crop_axis(lat, south, north)
    cols, x, xe = crop_axis(lon, west, east)
    land = inside_polygons(x, y, polygons)
    land &= ~inside_polygons(x, y, taiwan)

    if not land.any():
        raise ValueError("全国范围内没有匹配到可绘制的陆地格点。")
    return rows, cols, y, x, ye, xe, land


def to_mean(total, count):
    result = np.full(total.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=result, where=count > 0)
    return result


# ============================================================
# 3. CPU：两套 GEMS 柱浓度年均值
# ============================================================

def locate_source(value, override):
    path = Path(str(value)).expanduser()
    if path.is_file():
        return path

    if override:
        candidate = Path(override).expanduser() / path.name
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"找不到 GEMS 源文件：{path}\n"
        "若文件已迁移，可设置 GEMS_RAW_DIR 或 GEMS_FILLED_DIR。"
    )


def read_gems_records():
    table = pd.read_csv(GEMS_TIME_CSV)
    required = {"timestamp_local", "raw_file", "filled_file", "time_index", "action"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"GEMS 时次 CSV 缺少字段：{sorted(missing)}")

    records = table.loc[table["action"].eq("keep")].copy()
    columns = ["timestamp_local", "raw_file", "filled_file", "time_index"]
    if records[columns].isna().any().any():
        raise ValueError("保留的 GEMS 记录中有空的时间、文件路径或索引。")

    def parse_local(value):
        stamp = pd.Timestamp(str(value))
        if pd.isna(stamp):
            raise ValueError(f"GEMS 本地时间无效：{value!r}")
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert(DISPLAY_TZ).tz_localize(None)
        return stamp

    # timestamp_local 的无时区值已经是北京时间。
    records["timestamp_local"] = records["timestamp_local"].map(parse_local)
    times = records["timestamp_local"]
    records = records.loc[
        times.dt.year.eq(YEAR)
        & ~times.dt.strftime("%Y-%m-%d").isin(GEMS_EXCLUDE_LOCAL_DATES)
    ].copy()

    if records.empty or records["timestamp_local"].duplicated().any():
        raise ValueError("GEMS 年度保留记录为空或含重复时间戳。")

    index = np.asarray(pd.to_numeric(records["time_index"], errors="raise"), float)
    if not np.isfinite(index).all() or np.any(index < 0) or np.any(index % 1 != 0):
        raise ValueError("GEMS time_index 必须为非负整数。")
    records["time_index"] = index.astype(np.int64)

    print(
        f"GEMS retained fields: {len(records):,}; "
        f"local dates: {records['timestamp_local'].dt.normalize().nunique():,}",
        flush=True,
    )
    return records


def read_gems_block(ds, variable, indices, lat, lon):
    if variable not in ds:
        raise KeyError(f"NetCDF 缺少变量：{variable}")

    data = ds[variable]
    if set(data.dims) != {"time", "latitude", "longitude"}:
        raise ValueError(f"{variable} 维度不符合预期：{data.dims}")
    if indices[-1] >= data.sizes["time"]:
        raise IndexError(f"{variable} 的 time_index 越界：{indices[-1]}")

    try:
        block = (
            data.isel(time=indices)
            .sel(latitude=lat, longitude=lon, method="nearest", tolerance=0.001)
            .transpose("time", "latitude", "longitude")
        )
    except KeyError as exc:
        raise ValueError(
            f"{variable} 的全国网格与参考 NetCDF 无法对齐。"
        ) from exc

    return np.asarray(block.values, dtype=np.float64)


def calculate_gems(polygons, taiwan):
    # GEMS 模式才需要 xarray 和 netCDF4。
    import xarray as xr

    for path in (GEMS_REFERENCE_NC, GEMS_TIME_CSV):
        if not path.is_file():
            raise FileNotFoundError(
                f"缺少 CPU 上的 GEMS 诊断文件：{path}\n"
                "请把 GEMS_DIAGNOSTIC_DIR 指向这两个诊断文件所在的目录。"
            )

    with xr.open_dataset(GEMS_REFERENCE_NC, engine="netcdf4", decode_times=False) as ref:
        ref_lat = ref["latitude"].values.copy()
        ref_lon = ref["longitude"].values.copy()

    _, _, lat, lon, ye, xe, land = prepare_grid(
        ref_lat, ref_lon, polygons, taiwan
    )

    records = read_gems_records()
    total = np.zeros((2,) + land.shape, dtype=np.float64)
    count = np.zeros((2,) + land.shape, dtype=np.int64)

    jobs = []
    for (raw_name, filled_name), group in records.groupby(
        ["raw_file", "filled_file"], sort=False
    ):
        raw_path = locate_source(raw_name, RAW_DIR_OVERRIDE)
        filled_path = locate_source(filled_name, FILLED_DIR_OVERRIDE)
        indices = np.sort(np.asarray(group["time_index"], dtype=np.int64))
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"同一组 GEMS 日文件包含重复时间索引：{raw_path}")
        jobs.append((raw_path, filled_path, indices))

    for number, (raw_path, filled_path, indices) in enumerate(jobs, start=1):
        # 兼容 CPU 上的旧 Python 多文件上下文写法。
        with ExitStack() as stack:
            raw = stack.enter_context(
                xr.open_dataset(raw_path, engine="netcdf4", decode_times=False)
            )
            filled = stack.enter_context(
                xr.open_dataset(filled_path, engine="netcdf4", decode_times=False)
            )

            if "time" in raw.coords and "time" in filled.coords:
                t_raw = raw["time"].isel(time=indices)
                t_filled = filled["time"].isel(time=indices)
                if (
                    not np.array_equal(t_raw.values, t_filled.values)
                    or t_raw.attrs.get("units") != t_filled.attrs.get("units")
                    or t_raw.attrs.get("calendar", "standard")
                    != t_filled.attrs.get("calendar", "standard")
                ):
                    raise ValueError(
                        f"填补前后时间坐标不一致：\n{raw_path}\n{filled_path}"
                    )

            for product, (ds, variable) in enumerate(
                ((raw, GEMS_RAW_VAR), (filled, GEMS_FILLED_VAR))
            ):
                block = read_gems_block(ds, variable, indices, lat, lon)
                valid = np.isfinite(block) & land[None, :, :]
                if GEMS_MIN_VALID is not None:
                    valid &= block >= GEMS_MIN_VALID

                total[product] += np.where(valid, block, 0.0).sum(axis=0)
                count[product] += valid.sum(axis=0)

        if number % 20 == 0 or number == len(jobs):
            print(f"GEMS day-file pairs: {number}/{len(jobs)}", flush=True)

    print(f"Original annual grids: {np.count_nonzero(count[0]):,}", flush=True)
    print(f"Filled annual grids:   {np.count_nonzero(count[1]):,}", flush=True)
    return to_mean(total, count) / GEMS_SCALE, xe, ye


# ============================================================
# 4. GPU：RAU-Net 近地面浓度年均值
# ============================================================

def calculate_rau(polygons, taiwan):
    meta = json.loads((CACHE / "metadata.json").read_text(encoding="utf-8"))
    lat = np.load(CACHE / "latitude.npy", allow_pickle=False)
    lon = np.load(CACHE / "longitude.npy", allow_pickle=False)
    if (len(lat), len(lon)) != tuple(meta["grid_shape"]):
        raise ValueError("RAU-Net 缓存坐标与 grid_shape 不一致。")

    times = []
    for value in meta["timestamps"]:
        stamp = pd.Timestamp(str(value))
        if pd.isna(stamp):
            raise ValueError(f"RAU-Net 时间戳无效：{value!r}")
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(RAU_NAIVE_TZ)
        times.append(stamp.tz_convert(DISPLAY_TZ))

    times = pd.DatetimeIndex(times)
    if times.has_duplicates:
        raise ValueError("RAU-Net 缓存中存在重复时间戳。")

    cube = np.load(RAU_PRED, mmap_mode="r", allow_pickle=False)
    expected = (len(times), len(lat), len(lon))
    if cube.shape != expected:
        raise ValueError(f"RAU-Net 预测数组为 {cube.shape}，预期为 {expected}。")

    fields = np.flatnonzero(times.year == YEAR)
    if not len(fields):
        raise ValueError(f"RAU-Net 缓存没有 {YEAR} 年预测。")

    rows, cols, _, _, ye, xe, land = prepare_grid(lat, lon, polygons, taiwan)
    selection = np.ix_(rows, cols)
    total = np.zeros(land.shape, dtype=np.float64)
    count = np.zeros(land.shape, dtype=np.int64)

    for number, field in enumerate(fields, start=1):
        layer = cube[field][selection]
        valid = land & np.isfinite(layer)
        total[valid] += layer[valid]
        count[valid] += 1

        if number % 300 == 0 or number == len(fields):
            print(f"RAU-Net fields: {number}/{len(fields)}", flush=True)

    print(
        f"RAU-Net local dates: {times[fields].normalize().nunique():,}; "
        f"valid annual grids: {np.count_nonzero(count):,}",
        flush=True,
    )
    return to_mean(total, count), xe, ye


# ============================================================
# 5. 全国单幅地图及南海插图
# ============================================================

def make_scale(fields, fixed_max, step):
    samples = [field[np.isfinite(field)] for field in fields]
    if any(sample.size == 0 for sample in samples):
        raise ValueError("至少一个年均场没有有效格点。")

    values = np.concatenate(samples)
    if fixed_max is None:
        vmax = max(step, step * math.ceil(np.percentile(values, 99) / step))
    else:
        vmax = float(fixed_max)
        if not np.isfinite(vmax) or vmax <= 0:
            raise ValueError("固定色标上限必须是正数。")

    below = values.min() < 0
    above = values.max() > vmax
    if below and above:
        extend = "both"
    elif below:
        extend = "min"
    elif above:
        extend = "max"
    else:
        extend = "neither"

    return Normalize(vmin=0, vmax=vmax), extend


def draw_layer(ax, field, xe, ye, segments, polygons, cmap, norm, extent):
    west, east, south, north = extent
    ax.set_facecolor("#F2F3F4")
    ax.add_collection(PolyCollection(
        polygons, facecolors="white", edgecolors="none", zorder=0
    ))

    mesh = ax.pcolormesh(
        xe, ye, np.ma.masked_invalid(field),
        cmap=cmap, norm=norm, shading="flat",
        edgecolors="none", linewidth=0, rasterized=True, zorder=1,
    )

    ax.add_collection(LineCollection(
        segments, colors="#62676B", linewidths=0.36, zorder=2
    ))
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect("equal", adjustable="box")
    return mesh


def draw_china_map(field, xe, ye, segments, polygons, cmap, scale, label, name):
    norm, extend = scale
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.18, top=0.985)

    mesh = draw_layer(
        ax, field, xe, ye, segments, polygons, cmap, norm, MAIN_EXTENT
    )

    xticks = np.arange(80, 131, 10)
    yticks = np.arange(20, 51, 10)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{x}°E" for x in xticks])
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y}°N" for y in yticks])
    ax.tick_params(top=False, right=False, pad=4)

    inset = ax.inset_axes([0.805, 0.026, 0.178, 0.36])
    draw_layer(
        inset, field, xe, ye, segments, polygons, cmap, norm, INSET_EXTENT
    )
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_linewidth(0.75)

    # 按实际地图边框对齐底部色棒。
    fig.canvas.draw()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, pos.y0 - 0.078, pos.width, 0.021])
    cbar = fig.colorbar(
        mesh, cax=cax, orientation="horizontal", extend=extend
    )
    cbar.locator = MaxNLocator(nbins=7, integer=True)
    cbar.update_ticks()
    cbar.ax.minorticks_off()
    cbar.set_label(label, labelpad=5)

    for ext in FORMATS:
        output = OUT / f"{name}.{ext}"
        fig.savefig(output, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
        print(f"Saved: {output}", flush=True)
    plt.close(fig)


def main():
    task = os.environ.get("NO2_MAP_TASK", "").strip().lower()
    if task not in {"gems", "rau"}:
        raise SystemExit(
            "请显式指定模式：CPU 使用 NO2_MAP_TASK=gems，"
            "GPU 使用 NO2_MAP_TASK=rau。"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.linewidth": 0.9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
    })

    segments, polygons, taiwan = read_boundaries()

    if task == "gems":
        columns, xe, ye = calculate_gems(polygons, taiwan)
        scale = make_scale(columns, COLUMN_VMAX, step=2)
        cmap = plt.get_cmap("RdYlBu_r").copy()
        cmap.set_bad((0, 0, 0, 0))

        for field, product in zip(columns, ("original", "filled")):
            draw_china_map(
                field, xe, ye, segments, polygons, cmap, scale, COLUMN_LABEL,
                f"GEMS_NO2_{YEAR}_annual_column_{product}_China",
            )
    else:
        surface, xe, ye = calculate_rau(polygons, taiwan)
        scale = make_scale([surface], SURFACE_VMAX, step=5)
        cmap = LinearSegmentedColormap.from_list(
            "surface_no2", SURFACE_COLORS, N=256
        )
        cmap.set_bad((0, 0, 0, 0))

        draw_china_map(
            surface, xe, ye, segments, polygons, cmap, scale, SURFACE_LABEL,
            f"GEMS_NO2_{YEAR}_annual_surface_RAU_Net_China",
        )


if __name__ == "__main__":
    print("运行输入这个:NO2_MAP_TASK=gems GEMS_DIAGNOSTIC_DIR=/home/jjxiong/figure/GEMS_NO2/figure python -u ./plot_GEMS_NO2_annual_china.py")
    main()
'''
运行输入这个
NO2_MAP_TASK=gems GEMS_DIAGNOSTIC_DIR=/home/jjxiong/figure/GEMS_NO2/figure python -u ./plot_GEMS_NO2_annual_china.py
'''