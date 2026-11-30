from pathlib import Path
from collections import Counter, defaultdict, OrderedDict
import hashlib
import json
import re

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter


# ============================================================
# 1. 配置区
# ============================================================

YEAR = 2022

OUTPUT_DIR = Path(
    "/home/jjxiong/figure/GEMS_NO2/figure"
)

# 已完成质量控制、尚未填补的网格数据。
RAW_DIR = Path(
    "/home/yjma/code/Section2/GEMS_Original_CatBoost/"
    "merged_0.1_for_catboost_reprocessed"
)

RAW_PATTERN = "merged_0.1_*_all_features_required.nc"

# 注意：GEMS_NO2 是卫星柱浓度，NO2 是地面浓度。
NO2_VAR = "GEMS_NO2"
NLT_VAR = "NLT"

LON_VAR = "longitude"
LAT_VAR = "latitude"
TIME_VAR = "time"

TIMEZONE = "Asia/Shanghai"

# 已提供的数据：time 为 Unix 秒，部分文件没有 units 属性。
NUMERIC_TIME_UNIT = "s"

# 沿用此前缺测分析的固定 NLT 有效区域。
# 这里 NLT=0 也有效，只排除非有限值。
USE_NLT_MASK = True

# 保持与此前缺测统计一致。
ANALYSIS_EXTENT = (73.0, 136.0, 17.0, 54.0)

# 根据之前提供的 0.1_data_match.py：
# 数据通过 floor 分箱，存储坐标 70.0、10.0 等对应左/下边界。
# 若以后输入文件已改为真实格点中心，请改成 "center"。
COORDINATE_ROLE = "lower_edge"

STATION_FILE = Path(
    "/home/yjma/code/data/Air_Quality/_站点列表/"
    "站点列表-2022.02.13起.csv"
)

GROUND_DIR = Path(
    "/home/yjma/code/data/Air_Quality/站点_20220101-20221231"
)

BORDER_FILE = Path(
    "/home/yjma/code/data/CN-border-La.dat"
)

# 优先复用上一版已经筛选好的站点。
REUSE_STATIONS = True

STATION_RESULT = OUTPUT_DIR / (
    f"GEMS_NO2_{YEAR}_ground_station_distribution"
    "_stations_plotted.csv"
)

# 如需进一步限定最终参与模型的站点，可填写编号表路径。
# 文件需含 station_id 或 监测点编码 列。
USED_STATION_FILE = None

# 仅在重新扫描地面日文件时生效。
MIN_VALID_DAYS = 1

MAIN_EXTENT = (73.0, 137.0, 16.0, 54.0)
INSET_EXTENT = (105.0, 125.0, 3.0, 25.0)

STATION_COLOR = "#D55E00"
STATION_SIZE = 10

PNG_DPI = 600
FIGSIZE = (10, 7.6)

STEM = f"GEMS_NO2_{YEAR}_sites_and_postQC_valid_coverage"

CACHE_FILE = OUTPUT_DIR / f"{STEM}_cache.npz"

# True：忽略已有统计，重新读取质控后日文件计算。
FORCE_RECOMPUTE = False

# 优先复用此前已经生成并核对的年度缺测统计。
REUSE_PREVIOUS_MAP = True

PREVIOUS_MAP = OUTPUT_DIR / (
    f"GEMS_NO2_spatiotemporal_missingness_{YEAR}_maps.nc"
)

PREVIOUS_AUDIT = OUTPUT_DIR / (
    f"GEMS_NO2_spatiotemporal_missingness_{YEAR}_audit.json"
)


# ============================================================
# 2. 基础函数与绘图风格
# ============================================================

def read_csv(path):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            d = pd.read_csv(
                path,
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
            )

            d.columns = [
                str(c).strip().lstrip("\ufeff")
                for c in d.columns
            ]

            return d

        except UnicodeDecodeError:
            continue

    raise ValueError(f"不能识别编码：{path}")


def setup_style():
    ttf = Path.home() / ".local/share/fonts/times.ttf"

    if ttf.is_file():
        font_manager.fontManager.addfont(str(ttf))

    available = {
        f.name for f in font_manager.fontManager.ttflist
    }

    family = next(
        (
            name
            for name in [
                "Times New Roman",
                "Liberation Serif",
                "DejaVu Serif",
            ]
            if name in available
        ),
        "DejaVu Serif",
    )

    plt.rcParams.update({
        "font.family": family,
        "font.size": 10.5,
        "axes.linewidth": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
    })


# ============================================================
# 3. 读取或重新筛选地面站点
# ============================================================

def load_sites():
    if REUSE_STATIONS and STATION_RESULT.is_file():
        d = read_csv(STATION_RESULT)

        print(
            f"复用上一版站点结果：{STATION_RESULT}",
            flush=True,
        )

    else:
        d = read_csv(STATION_FILE).rename(columns={
            "监测点编码": "station_id",
            "监测点名称": "station_name",
            "城市": "city",
            "经度": "longitude",
            "纬度": "latitude",
            "对照点": "reference_site",
        })

        required = {
            "station_id",
            "longitude",
            "latitude",
        }

        if not required.issubset(d.columns):
            raise ValueError(
                f"站点表缺少字段：{required - set(d.columns)}"
            )

        d["station_id"] = (
            d.station_id.str.strip().str.upper()
        )

        counts = Counter()
        days = Counter()
        observed = set()
        found = {}

        for p in sorted(
            GROUND_DIR.rglob("china_sites_*.csv")
        ):
            match = re.fullmatch(
                r"china_sites_(\d{8})\.csv",
                p.name,
                re.I,
            )

            if (
                match
                and match[1].startswith(str(YEAR))
            ):
                if match[1] in found:
                    raise ValueError(
                        "重复日期文件：\n"
                        f"{found[match[1]]}\n{p}"
                    )

                found[match[1]] = p

        if not found:
            raise FileNotFoundError(
                f"没有地面日文件：{GROUND_DIR}"
            )

        expected = set(
            pd.date_range(
                f"{YEAR}-01-01",
                f"{YEAR}-12-31",
            ).strftime("%Y%m%d")
        )

        pd.DataFrame({
            "date": sorted(expected - set(found))
        }).to_csv(
            OUTPUT_DIR / f"{STEM}_ground_missing_dates.csv",
            index=False,
        )

        for i, (date, p) in enumerate(
            sorted(found.items()), 1
        ):
            q = read_csv(p)

            lookup = {
                c.lower(): c
                for c in q.columns
            }

            if (
                "type" not in lookup
                or "hour" not in lookup
            ):
                raise ValueError(
                    f"{p.name} 需要 type、hour 和站点编号列。\n"
                    f"实际列：{q.columns[:12].tolist()}"
                )

            # 不混入 NO2_24h。
            q = q[
                q[lookup["type"]]
                .str.strip()
                .str.upper()
                .eq("NO2")
            ]

            if q.empty:
                continue

            hours = pd.to_numeric(
                q[lookup["hour"]],
                errors="coerce",
            )

            if (
                hours.isna().any()
                or (~hours.between(0, 23)).any()
                or hours.mod(1).ne(0).any()
                or hours.duplicated().any()
            ):
                raise ValueError(
                    f"{p.name} 的 NO2 小时无效或重复。"
                )

            if "date" in lookup:
                dates = (
                    q[lookup["date"]]
                    .str.strip()
                    .str.replace(r"\.0$", "", regex=True)
                    .str.replace("-", "", regex=False)
                    .str.replace("/", "", regex=False)
                )

                if not dates.eq(date).all():
                    raise ValueError(
                        f"{p.name} 的观测日期与文件名不一致。"
                    )

            cols = [
                c
                for c in q
                if re.fullmatch(r"\d+[A-Za-z]", c)
            ]

            if not cols:
                raise ValueError(
                    f"{p.name} 没有识别到站点列。"
                )

            ids = [c.upper() for c in cols]

            if len(ids) != len(set(ids)):
                raise ValueError(
                    f"{p.name} 存在重复站点列。"
                )

            a = (
                q[cols]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(float)
            )

            # 地面观测保留真实零值。
            n = (
                np.isfinite(a) & (a >= 0)
            ).sum(axis=0)

            for sid, number in zip(ids, n):
                if number:
                    counts[sid] += int(number)
                    days[sid] += 1
                    observed.add(sid)

            if (
                i == 1
                or i % 30 == 0
                or i == len(found)
            ):
                print(
                    f"地面文件 {i}/{len(found)}；"
                    f"已有观测站点 {len(observed)}",
                    flush=True,
                )

        pd.DataFrame({
            "station_id": sorted(
                observed - set(d.station_id)
            )
        }).to_csv(
            OUTPUT_DIR / f"{STEM}_unmatched_ground_ids.csv",
            index=False,
        )

        d["valid_hours"] = (
            d.station_id
            .map(counts)
            .fillna(0)
            .astype(int)
        )

        d["valid_days"] = (
            d.station_id
            .map(days)
            .fillna(0)
            .astype(int)
        )

        d = d[
            d.valid_days >= MIN_VALID_DAYS
        ].copy()

    required = {
        "station_id",
        "longitude",
        "latitude",
    }

    if not required.issubset(d.columns):
        raise ValueError(
            f"站点结果缺少字段：{required - set(d.columns)}"
        )

    d["station_id"] = (
        d.station_id.str.strip().str.upper()
    )

    if (
        d.station_id.eq("").any()
        or d.station_id.duplicated().any()
    ):
        raise ValueError(
            "站点编号为空或重复。"
        )

    for c in ["longitude", "latitude"]:
        d[c] = pd.to_numeric(
            d[c],
            errors="coerce",
        )

    good = (
        d.longitude.between(-180, 180)
        & d.latitude.between(-90, 90)
    )

    d.loc[~good].to_csv(
        OUTPUT_DIR / f"{STEM}_invalid_coordinates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    d = d.loc[good].copy()

    if USED_STATION_FILE is not None:
        u = read_csv(Path(USED_STATION_FILE))

        col = next(
            (
                c
                for c in ["station_id", "监测点编码"]
                if c in u
            ),
            None,
        )

        if col is None:
            raise ValueError(
                "站点编号清单需含 station_id 或 监测点编码 列。"
            )

        ids = set(
            u[col].str.strip().str.upper()
        ) - {""}

        if not ids:
            raise ValueError(
                "站点编号清单为空。"
            )

        pd.DataFrame({
            "station_id": sorted(
                ids - set(d.station_id)
            )
        }).to_csv(
            OUTPUT_DIR / f"{STEM}_requested_ids_not_available.csv",
            index=False,
        )

        d = d[
            d.station_id.isin(ids)
        ].copy()

    visible = np.zeros(
        len(d),
        dtype=bool,
    )

    for x0, x1, y0, y1 in [
        MAIN_EXTENT,
        INSET_EXTENT,
    ]:
        visible |= (
            d.longitude.between(x0, x1)
            & d.latitude.between(y0, y1)
        ).to_numpy()

    d.loc[~visible].to_csv(
        OUTPUT_DIR / f"{STEM}_sites_outside_map.csv",
        index=False,
        encoding="utf-8-sig",
    )

    d = d.loc[visible].copy()

    if d.empty:
        raise ValueError(
            "没有能定位且位于地图范围内的站点。"
        )

    d.to_csv(
        OUTPUT_DIR / f"{STEM}_stations.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"本图站点数：{len(d)}",
        flush=True,
    )

    return d


# ============================================================
# 4. 地图边界与中国区域显示掩膜
# ============================================================

def load_borders():
    if not BORDER_FILE.is_file():
        raise FileNotFoundError(
            f"边界文件不存在：{BORDER_FILE}"
        )

    lines = []
    part = []

    def finish():
        if len(part) >= 2:
            lines.append(
                np.array(part, dtype=float)
            )
        part.clear()

    text = BORDER_FILE.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )

    for line in text.splitlines():
        s = line.strip()

        if not s or s.startswith("#"):
            continue

        if s.startswith(">"):
            finish()
            continue

        try:
            a = np.array([
                float(v)
                for v in s.replace(",", " ").split()
            ])
        except ValueError:
            continue

        if len(a) % 2:
            continue

        for x, y in a.reshape(-1, 2):
            if (
                np.isfinite(x + y)
                and -180 <= x <= 180
                and -90 <= y <= 90
            ):
                part.append((x, y))
            else:
                finish()

    finish()

    closed = [
        a
        for a in lines
        if (
            len(a) >= 4
            and np.allclose(
                a[0], a[-1],
                atol=1e-5,
                rtol=0,
            )
        )
    ]

    if not closed:
        raise ValueError(
            "边界文件没有闭合多边形，无法可靠限制中国区域。\n"
            "请使用此前成功绘图的同一边界文件。"
        )

    return lines, closed


def china_mask(xe, ye, closed):
    x = (xe[:-1] + xe[1:]) / 2
    y = (ye[:-1] + ye[1:]) / 2

    result = np.zeros(
        (len(y), len(x)),
        dtype=bool,
    )

    for polygon in closed:
        ix = np.flatnonzero(
            (x >= polygon[:, 0].min())
            & (x <= polygon[:, 0].max())
        )

        iy = np.flatnonzero(
            (y >= polygon[:, 1].min())
            & (y <= polygon[:, 1].max())
        )

        if not len(ix) or not len(iy):
            continue

        xx, yy = np.meshgrid(
            x[ix],
            y[iy],
        )

        inside = (
            MplPath(polygon)
            .contains_points(
                np.c_[xx.ravel(), yy.ravel()]
            )
            .reshape(xx.shape)
        )

        result[np.ix_(iy, ix)] |= inside

    if not result.any():
        raise ValueError(
            "中国区域掩膜为空，请核对边界坐标顺序。"
        )

    return result


# ============================================================
# 5. 指北针和比例尺
# ============================================================

def add_north_arrow(ax):
    x, y = 0.957, 0.905
    width, height = 0.010, 0.055

    left = [
        [x, y + height],
        [x - width, y],
        [x, y + 0.014],
    ]

    right = [
        [x, y + height],
        [x + width, y],
        [x, y + 0.014],
    ]

    for vertices, color in [
        (left, "#222222"),
        (right, "white"),
    ]:
        ax.add_patch(
            Polygon(
                vertices,
                transform=ax.transAxes,
                facecolor=color,
                edgecolor="#222222",
                linewidth=0.65,
                zorder=20,
            )
        )

    ax.text(
        x,
        y + height + 0.008,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10.5,
        zorder=21,
    )


def add_scale_bar(ax):
    # WGS84 椭球在 20°N 纬线上的弧长。
    latitude = 20.0
    longitude = 77.0
    segment_km = 500.0

    a = 6378137.0
    inverse_f = 298.257223563

    f = 1 / inverse_f
    e2 = f * (2 - f)
    phi = np.deg2rad(latitude)

    meters_per_degree = (
        np.pi / 180
        * a
        * np.cos(phi)
        / np.sqrt(
            1 - e2 * np.sin(phi) ** 2
        )
    )

    width = (
        segment_km * 1000
        / meters_per_degree
    )

    for k, color in enumerate([
        "#222222",
        "white",
    ]):
        ax.add_patch(
            Rectangle(
                (
                    longitude + k * width,
                    latitude,
                ),
                width,
                0.32,
                facecolor=color,
                edgecolor="#222222",
                linewidth=0.75,
                zorder=20,
            )
        )

    for k in range(3):
        ax.text(
            longitude + k * width,
            latitude + 0.56,
            f"{k * segment_km:g}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            zorder=21,
        )

    ax.text(
        longitude + 2 * width + 0.65,
        latitude + 0.15,
        "km",
        ha="left",
        va="center",
        fontsize=9.5,
        zorder=21,
    )

    ax.text(
        longitude + width,
        latitude - 0.42,
        "Scale at 20°N",
        ha="center",
        va="top",
        fontsize=9,
        zorder=21,
    )


# ============================================================
# 6. 质控后网格文件清单
# ============================================================

def inventory():
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(
            f"质控后数据目录不存在：{RAW_DIR}"
        )

    files = []
    records = []

    for p in sorted(
        RAW_DIR.glob(RAW_PATTERN)
    ):
        match = re.fullmatch(
            r"merged_0\.1_(\d{8})_all_features_required\.nc",
            p.name,
        )

        if (
            match
            and match[1].startswith(str(YEAR))
        ):
            stat = p.stat()

            files.append(p)

            records.append({
                "file": str(p),
                "date": match[1],
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })

    if not files:
        raise FileNotFoundError(
            f"没有找到 {YEAR} 年网格文件：{RAW_DIR}"
        )

    expected = set(
        pd.date_range(
            f"{YEAR}-01-01",
            f"{YEAR}-12-31",
        ).strftime("%Y%m%d")
    )

    missing = sorted(
        expected - {
            r["date"] for r in records
        }
    )

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / f"{STEM}_input_files.csv",
        index=False,
    )

    pd.DataFrame({
        "date": missing
    }).to_csv(
        OUTPUT_DIR / f"{STEM}_missing_dates.csv",
        index=False,
    )

    config = {
        "files": records,
        "year": YEAR,
        "timezone": TIMEZONE,
        "time_unit": NUMERIC_TIME_UNIT,
        "no2_var": NO2_VAR,
        "nlt_mask": USE_NLT_MASK,
        "nlt_var": NLT_VAR,
        "extent": ANALYSIS_EXTENT,
        "coordinate_role": COORDINATE_ROLE,
        "method": (
            "postqc_finite_nonnegative_"
            "identical_duplicates_only_v1"
        ),
    }

    signature = hashlib.sha256(
        json.dumps(
            config,
            sort_keys=True,
        ).encode()
    ).hexdigest()

    print(
        f"质控后日文件：{len(files)}；"
        f"缺少日期：{missing}",
        flush=True,
    )

    return files, signature


# ============================================================
# 7. NetCDF 网格、变量与时间读取
# ============================================================

def read_grid(ds):
    lon = np.ma.asarray(
        ds.variables[LON_VAR][:],
        dtype=float,
    ).filled(np.nan)

    lat = np.ma.asarray(
        ds.variables[LAT_VAR][:],
        dtype=float,
    ).filled(np.nan)

    if (
        lon.ndim != 1
        or lat.ndim != 1
        or min(len(lon), len(lat)) < 2
    ):
        raise ValueError(
            "需要一维经纬度网格。"
        )

    for a in [lon, lat]:
        delta = np.diff(a)

        if (
            not np.isfinite(a).all()
            or not (
                np.all(delta > 0)
                or np.all(delta < 0)
            )
            or not np.allclose(
                delta,
                delta[0],
                rtol=1e-4,
                atol=1e-6,
            )
        ):
            raise ValueError(
                "经纬度应为规则且严格单调的网格。"
            )

    ix = np.argsort(lon)
    iy = np.argsort(lat)

    return (
        lon[ix],
        lat[iy],
        ds.variables[LON_VAR].dimensions[0],
        ds.variables[LAT_VAR].dimensions[0],
        ix,
        iy,
    )


def read_field(ds, name, j, time_dim, grid):
    _, _, xd, yd, ix, iy = grid

    variable = ds.variables[name]

    selectors = []
    retained = []

    for dim in variable.dimensions:
        if dim == time_dim:
            selectors.append(j)

        elif dim in [yd, xd]:
            selectors.append(slice(None))
            retained.append(dim)

        elif len(ds.dimensions[dim]) == 1:
            selectors.append(0)

        else:
            raise ValueError(
                f"{name} 有未预期的维度："
                f"{variable.dimensions}"
            )

    a = np.ma.asarray(
        variable[tuple(selectors)],
        dtype=np.float64,
    ).filled(np.nan)

    if retained == [xd, yd]:
        a = a.T

    elif retained != [yd, xd]:
        raise ValueError(
            f"{name} 的空间维度不能识别："
            f"{retained}"
        )

    return a[np.ix_(iy, ix)]


def read_times(ds):
    variable = ds.variables[TIME_VAR]

    raw = np.ma.asarray(variable[:])
    values = np.asarray(raw)

    units = getattr(
        variable,
        "units",
        "",
    )

    if (
        values.ndim != 1
        or np.ma.getmaskarray(raw).any()
    ):
        raise ValueError(
            "时间坐标应为一维且不能缺失。"
        )

    if np.issubdtype(
        values.dtype,
        np.number,
    ):
        if "since" in units:
            from netCDF4 import num2date

            dates = num2date(
                values,
                units,
                calendar=getattr(
                    variable,
                    "calendar",
                    "standard",
                ),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )

            times = pd.DatetimeIndex(
                pd.to_datetime(
                    list(dates),
                    utc=True,
                )
            )

        else:
            times = pd.DatetimeIndex(
                pd.to_datetime(
                    values,
                    unit=NUMERIC_TIME_UNIT,
                    utc=True,
                )
            )

    else:
        times = pd.DatetimeIndex(
            pd.to_datetime(
                values,
                utc=True,
            )
        )

    if times.hasnans:
        raise ValueError(
            "时间坐标有无效值。"
        )

    return (
        times,
        variable.dimensions[0],
    )


# ============================================================
# 8. 缓存保存
# ============================================================

def save_cache(result, signature):
    temporary = CACHE_FILE.with_suffix(
        ".tmp.npz"
    )

    with temporary.open("wb") as f:
        np.savez_compressed(
            f,
            signature=signature,
            longitude=result["lon"],
            latitude=result["lat"],
            counts=result["counts"],
            domain=result["domain"],
            n_times=result["n_times"],
            info_json=json.dumps(
                result["info"],
                ensure_ascii=False,
            ),
        )

    temporary.replace(CACHE_FILE)


# ============================================================
# 9. 优先复用此前已核对的年度缺测统计
# ============================================================

def reuse_previous(files):
    if (
        not REUSE_PREVIOUS_MAP
        or not USE_NLT_MASK
        or not PREVIOUS_MAP.is_file()
        or not PREVIOUS_AUDIT.is_file()
    ):
        return None

    try:
        audit = json.loads(
            PREVIOUS_AUDIT.read_text(
                encoding="utf-8"
            )
        )

        acceptable = (
            "post-qc"
            in audit.get("scope", "").lower()

            and audit.get("denominator_mode")
            == "existing_records"

            and audit.get("n_input_files")
            == len(files)

            and np.allclose(
                audit.get("extent", []),
                ANALYSIS_EXTENT,
            )

            and Path(
                audit.get(
                    "nlt_mask_reference_file",
                    "",
                )
            ).parent.resolve()
            == RAW_DIR.resolve()

            and max(
                p.stat().st_mtime_ns
                for p in files
            )
            <= PREVIOUS_MAP.stat().st_mtime_ns
        )

        if not acceptable:
            return None

        diagnostics = audit.get(
            "time_diagnostics",
            {},
        )

        if (
            diagnostics.get(
                "n_conflicting_duplicate_groups", 0
            )
            or diagnostics.get(
                "audit_only", False
            )
        ):
            return None

        from netCDF4 import Dataset

        with Dataset(PREVIOUS_MAP) as ds:
            grid = read_grid(ds)
            lon, lat = grid[:2]

            numerator = read_field(
                ds,
                "valid_count",
                0,
                None,
                grid,
            )

            denominator = read_field(
                ds,
                "denominator_count",
                0,
                None,
                grid,
            )

            domain = (
                read_field(
                    ds,
                    "analysis_domain",
                    0,
                    None,
                    grid,
                ) == 1
            )

        n = np.unique(
            denominator[domain]
        )

        if (
            len(n) != 1
            or not np.isfinite(n[0])
            or n[0] <= 0
            or n[0] != round(n[0])
        ):
            return None

        count = numerator[domain]

        if (
            not np.isfinite(count).all()
            or (count < 0).any()
            or (count > n[0]).any()
            or not np.allclose(
                count,
                np.round(count),
                rtol=0,
                atol=1e-6,
            )
        ):
            return None

        print(
            "复用此前已核对的质控后覆盖统计，"
            f"分母 {int(n[0])} 时次。",
            flush=True,
        )

        return {
            "lon": lon,
            "lat": lat,

            "counts": np.where(
                domain,
                numerator,
                0,
            ).astype(np.uint32),

            "domain": domain,
            "n_times": int(n[0]),

            "info": {
                "source": "previous_audited_map",
                "map_file": str(PREVIOUS_MAP),
                "previous_audit": audit,
            },
        }

    except Exception as exc:
        print(
            "已有统计不能直接复用，"
            "将从网格文件重算："
            f"{exc}",
            flush=True,
        )

        return None


# ============================================================
# 10. 从质控后的日网格文件重新统计
# ============================================================

def calculate_postqc(files):
    from netCDF4 import Dataset

    groups = defaultdict(list)

    file_errors = []
    time_rows = []

    reference = None
    domain = None
    counts = None
    nlt_reference_file = None
    qc_description = ""

    # ---------- 第一步：检查文件头和时间 ----------
    for i, path in enumerate(files, 1):
        try:
            with Dataset(path) as ds:
                grid = read_grid(ds)
                times, td = read_times(ds)

                if (
                    NO2_VAR not in ds.variables
                    or (
                        USE_NLT_MASK
                        and NLT_VAR not in ds.variables
                    )
                ):
                    raise ValueError(
                        "缺少 GEMS_NO2 或需要的 NLT 变量。"
                    )

                selected = np.flatnonzero(
                    times.tz_convert(TIMEZONE).year
                    == YEAR
                )

                if not len(selected):
                    continue

                if reference is None:
                    lon, lat = grid[:2]

                    xx, yy = np.meshgrid(
                        lon,
                        lat,
                    )

                    x0, x1, y0, y1 = (
                        ANALYSIS_EXTENT
                    )

                    domain = (
                        (xx >= x0)
                        & (xx <= x1)
                        & (yy >= y0)
                        & (yy <= y1)
                    )

                    if USE_NLT_MASK:
                        nlt = read_field(
                            ds,
                            NLT_VAR,
                            int(selected[0]),
                            td,
                            grid,
                        )

                        domain &= np.isfinite(nlt)

                    if not domain.any():
                        raise ValueError(
                            "研究区掩膜为空。"
                        )

                    reference = (lon, lat)

                    counts = np.zeros(
                        domain.shape,
                        dtype=np.uint32,
                    )

                    nlt_reference_file = str(path)

                    qc_description = getattr(
                        ds,
                        "gems_qc_criteria",
                        (
                            "Inherited QC from the supplied "
                            "GEMS_NO2 grid product."
                        ),
                    )

                else:
                    same_grid = (
                        len(grid[0])
                        == len(reference[0])

                        and len(grid[1])
                        == len(reference[1])

                        and np.allclose(
                            grid[0],
                            reference[0],
                            rtol=0,
                            atol=1e-5,
                        )

                        and np.allclose(
                            grid[1],
                            reference[1],
                            rtol=0,
                            atol=1e-5,
                        )
                    )

                    if not same_grid:
                        raise ValueError(
                            "与参考网格不一致。"
                        )

                date = re.search(
                    r"_(\d{8})_",
                    path.name,
                )[1]

                for j in selected:
                    timestamp = times[j]

                    plausible = date in [
                        timestamp.strftime("%Y%m%d"),
                        timestamp.tz_convert(
                            TIMEZONE
                        ).strftime("%Y%m%d"),
                    ]

                    groups[timestamp].append(
                        (
                            path,
                            int(j),
                            td,
                            plausible,
                        )
                    )

        except Exception as exc:
            file_errors.append({
                "file": str(path),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

            print(
                f"[跳过日文件] {path.name}：{exc}",
                flush=True,
            )

        if (
            i == 1
            or i % 50 == 0
            or i == len(files)
        ):
            print(
                f"已检查文件头 {i}/{len(files)}",
                flush=True,
            )

    pd.DataFrame(
        file_errors,
        columns=[
            "file",
            "error_type",
            "error",
        ],
    ).to_csv(
        OUTPUT_DIR / f"{STEM}_skipped_files.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if not groups or reference is None:
        raise ValueError(
            "没有可统计的质控后记录，"
            "请查看 skipped_files.csv。"
        )

    # 有限数量的文件句柄，减少反复打开日文件。
    pool = OrderedDict()

    def opened(path):
        if path in pool:
            pool.move_to_end(path)
            return pool[path]

        if len(pool) >= 4:
            pool.popitem(
                last=False
            )[1].close()

        pool[path] = Dataset(path)

        return pool[path]

    successful = 0
    duplicate_copies = 0
    skipped_times = 0

    # ---------- 第二步：按唯一观测时次统计 ----------
    try:
        for number, (timestamp, refs) in enumerate(
            sorted(groups.items()), 1
        ):
            first = None
            problems = []

            for path, j, td, plausible in refs:
                try:
                    if not plausible:
                        raise ValueError(
                            "文件日期与 UTC/本地观测日期"
                            "均不匹配。"
                        )

                    ds = opened(path)
                    grid = read_grid(ds)

                    fields = [
                        read_field(
                            ds,
                            NO2_VAR,
                            j,
                            td,
                            grid,
                        )
                    ]

                    if USE_NLT_MASK:
                        fields.append(
                            read_field(
                                ds,
                                NLT_VAR,
                                j,
                                td,
                                grid,
                            )
                        )

                    if first is None:
                        first = fields

                    elif not all(
                        np.array_equal(
                            a,
                            b,
                            equal_nan=True,
                        )
                        for a, b in zip(
                            first,
                            fields,
                        )
                    ):
                        raise ValueError(
                            "同一时次的 GEMS_NO2 "
                            "或 NLT 副本不一致。"
                        )

                except Exception as exc:
                    problems.append(
                        f"{path.name}[{j}]: "
                        f"{type(exc).__name__}: {exc}"
                    )

            valid_cells = None

            if problems:
                skipped_times += 1
                status = "skipped"

                print(
                    f"[跳过时次] {timestamp}；"
                    + " | ".join(problems),
                    flush=True,
                )

            else:
                # 已质控 GEMS_NO2 的非缺测记录。
                # 与此前缺测统计一致，真实零值保留。
                valid = (
                    np.isfinite(first[0])
                    & (first[0] >= 0)
                    & domain
                )

                counts += valid

                # 即使该时次整幅 NO2 都缺测，
                # 只要记录读取成功，也应计入分母。
                successful += 1

                duplicate_copies += (
                    len(refs) - 1
                )

                valid_cells = int(
                    valid.sum()
                )

                status = (
                    "identical_duplicates_merged"
                    if len(refs) > 1
                    else "accepted"
                )

            time_rows.append({
                "timestamp_utc":
                    timestamp.isoformat(),

                "timestamp_local":
                    timestamp.tz_convert(
                        TIMEZONE
                    ).isoformat(),

                "copies": len(refs),
                "status": status,
                "valid_cells": valid_cells,

                "files": json.dumps(
                    [
                        str(ref[0])
                        for ref in refs
                    ],
                    ensure_ascii=False,
                ),

                "error": " | ".join(problems),
            })

            if (
                number % 100 == 0
                or problems
                or number == len(groups)
            ):
                pd.DataFrame(time_rows).to_csv(
                    OUTPUT_DIR / f"{STEM}_time_records.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

            if (
                number == 1
                or number % 100 == 0
                or number == len(groups)
            ):
                print(
                    f"质控后时次 {number}/{len(groups)}；"
                    f"成功 {successful}；"
                    f"跳过 {skipped_times}",
                    flush=True,
                )

    finally:
        for ds in pool.values():
            ds.close()

    pd.DataFrame(
        [
            row
            for row in time_rows
            if row["status"] == "skipped"
        ],
        columns=[
            "timestamp_utc",
            "timestamp_local",
            "copies",
            "status",
            "valid_cells",
            "files",
            "error",
        ],
    ).to_csv(
        OUTPUT_DIR / f"{STEM}_skipped_times.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if successful == 0:
        raise ValueError(
            "全部时次被排除，不能计算覆盖率。"
        )

    return {
        "lon": reference[0],
        "lat": reference[1],
        "counts": counts,
        "domain": domain,
        "n_times": successful,

        "info": {
            "source": "postqc_daily_grids",
            "candidate_unique_times": len(groups),
            "accepted_times": successful,
            "skipped_times": skipped_times,

            "identical_duplicate_copies_merged":
                duplicate_copies,

            "skipped_files": file_errors,

            "nlt_reference_file":
                nlt_reference_file,

            "quality_control":
                qc_description,
        },
    }


# ============================================================
# 11. 获取统计结果
# ============================================================

def get_statistics():
    files, signature = inventory()

    if (
        CACHE_FILE.is_file()
        and not FORCE_RECOMPUTE
    ):
        with np.load(
            CACHE_FILE,
            allow_pickle=False,
        ) as z:
            if (
                str(z["signature"].item())
                == signature
            ):
                print(
                    "读取本图质控后统计缓存。",
                    flush=True,
                )

                return {
                    "lon": z["longitude"].copy(),
                    "lat": z["latitude"].copy(),
                    "counts": z["counts"].copy(),
                    "domain": z["domain"].astype(bool),

                    "n_times": int(
                        z["n_times"].item()
                    ),

                    "info": json.loads(
                        str(
                            z["info_json"].item()
                        )
                    ),
                }

    result = (
        None
        if FORCE_RECOMPUTE
        else reuse_previous(files)
    )

    if result is None:
        result = calculate_postqc(files)

    save_cache(
        result,
        signature,
    )

    return result


# ============================================================
# 12. 将存储坐标转换为绘图网格边界
# ============================================================

def grid_edges(a):
    step = float(
        np.median(np.diff(a))
    )

    if COORDINATE_ROLE == "lower_edge":
        return np.r_[
            a,
            a[-1] + step,
        ]

    if COORDINATE_ROLE == "center":
        return np.r_[
            a - step / 2,
            a[-1] + step / 2,
        ]

    raise ValueError(
        "COORDINATE_ROLE 只能为 lower_edge 或 center。"
    )


# ============================================================
# 13. 绘图
# ============================================================

def plot_map(
    sites,
    lines,
    closed,
    result,
):
    plt.rcParams[
        "mathtext.fontset"
    ] = "stix"

    xe = grid_edges(
        result["lon"]
    )

    ye = grid_edges(
        result["lat"]
    )

    mask = (
        result["domain"]
        & china_mask(
            xe,
            ye,
            closed,
        )
    )

    if not mask.any():
        raise ValueError(
            "统计域与中国区域没有交集。"
        )

    denominator = result["n_times"]
    counts = result["counts"]

    if (
        denominator <= 0
        or counts.shape != mask.shape
        or (counts[mask] > denominator).any()
    ):
        raise ValueError(
            "覆盖率计数或分母异常。"
        )

    coverage = (
        counts.astype(float)
        * 100
        / denominator
    )

    print(
        f"分母：{denominator} "
        "个成功评估的唯一观测时次；"
        "显示区域范围："
        f"{coverage[mask].min():.3f}%–"
        f"{coverage[mask].max():.3f}%；"
        "100% 格点数："
        f"{np.count_nonzero(mask & (counts == denominator))}",
        flush=True,
    )

    shown = np.ma.masked_where(
        ~mask,
        coverage,
    )

    colors = plt.get_cmap("Blues")(
        np.linspace(
            0.04,
            0.86,
            256,
        )
    )

    # 0% 为白色；有效比例越高，蓝色越深。
    colors[0] = [1, 1, 1, 1]

    cmap = (
        LinearSegmentedColormap.from_list(
            "postqc_blues",
            colors,
        )
    )

    # 区域外透明，显示灰色背景。
    cmap.set_bad((0, 0, 0, 0))

    fig = plt.figure(
        figsize=FIGSIZE
    )

    ax = fig.add_axes([
        0.075,
        0.17,
        0.90,
        0.80,
    ])

    def draw(
        axis,
        extent,
        inset=False,
    ):
        axis.set_facecolor("#EEF0F2")

        for polygon in closed:
            axis.add_patch(
                Polygon(
                    polygon,
                    closed=True,
                    facecolor="white",
                    edgecolor="none",
                    zorder=1,
                )
            )

        mesh = axis.pcolormesh(
            xe,
            ye,
            shown,
            cmap=cmap,
            vmin=0,
            vmax=100,
            shading="flat",
            rasterized=True,
            zorder=2,
        )

        for line in lines:
            axis.plot(
                line[:, 0],
                line[:, 1],
                lw=0.32 if inset else 0.4,
                color="#66717B",
                zorder=3,
            )

        axis.scatter(
            sites.longitude,
            sites.latitude,
            s=4 if inset else STATION_SIZE,
            color=STATION_COLOR,
            edgecolors="white",
            linewidths=(
                0.15 if inset else 0.25
            ),
            alpha=0.95,
            zorder=6,
        )

        x0, x1, y0, y1 = extent

        axis.set_xlim(x0, x1)
        axis.set_ylim(y0, y1)

        axis.set_aspect(
            1 / np.cos(
                np.deg2rad(
                    (y0 + y1) / 2
                )
            )
        )

        axis.tick_params(
            direction="in",
            length=4,
            width=0.8,
            pad=6,
            top=False,
            right=False,
        )

        axis.grid(False)

        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.85)

        return mesh

    mesh = draw(
        ax,
        MAIN_EXTENT,
    )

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

    handle = Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        color=STATION_COLOR,
        markeredgecolor="white",
        markersize=5.3,
        label=(
            "Ground monitoring sites "
            f"(n = {len(sites):,})"
        ),
    )

    ax.legend(
        handles=[handle],
        loc="upper left",
        bbox_to_anchor=(0.012, 0.992),
        frameon=False,
        handletextpad=0.45,
        fontsize=10.5,
    )

    add_north_arrow(ax)
    add_scale_bar(ax)

    inset = ax.inset_axes(
        [0.805, 0.025, 0.18, 0.31],
        zorder=10,
    )

    draw(
        inset,
        INSET_EXTENT,
        inset=True,
    )

    inset.set_xticks([])
    inset.set_yticks([])

    fig.canvas.draw()

    position = ax.get_position()

    cax = fig.add_axes([
        position.x0,
        position.y0 - 0.062,
        position.width,
        0.019,
    ])

    colorbar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        ticks=np.arange(0, 101, 20),
    )

    colorbar.set_label(
        r"GEMS $\mathrm{NO_2}$ valid-data fraction (%)",
        labelpad=6,
    )

    colorbar.ax.tick_params(
        direction="out",
        length=3,
        width=0.75,
        pad=3,
    )

    colorbar.outline.set_linewidth(0.8)

    for suffix in ["png", "pdf"]:
        target = (
            OUTPUT_DIR / f"{STEM}.{suffix}"
        )

        fig.savefig(
            target,
            dpi=PNG_DPI,
            bbox_inches="tight",
            pad_inches=0.06,
        )

        print(
            f"已保存：{target}",
            flush=True,
        )

    plt.close(fig)

    return coverage, mask


# ============================================================
# 14. 主程序
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    setup_style()

    sites = load_sites()

    lines, closed = load_borders()

    result = get_statistics()

    coverage, displayed = plot_map(
        sites,
        lines,
        closed,
        result,
    )

    np.savez_compressed(
        OUTPUT_DIR / f"{STEM}_statistics.npz",

        longitude=result["lon"],
        latitude=result["lat"],

        valid_count=result["counts"],
        denominator=result["n_times"],

        analysis_domain=result["domain"],
        displayed_domain=displayed,

        valid_fraction_percent=np.where(
            displayed,
            coverage,
            np.nan,
        ),
    )

    report = {
        "year": YEAR,
        "study_timezone": TIMEZONE,
        "input_dir": str(RAW_DIR),
        "satellite_variable": NO2_VAR,

        "validity": (
            "Finite GEMS_NO2 >= 0 in the original "
            "post-QC gridded product; zero retained."
        ),

        "denominator": result["n_times"],

        "denominator_mode": (
            "successfully_evaluated_existing_"
            "unique_timestamps"
        ),

        "absent_dates": (
            "Reported separately, not invented "
            "as 24-hour missing records."
        ),

        "coordinate_role": COORDINATE_ROLE,
        "fixed_nlt_mask": USE_NLT_MASK,
        "station_count": len(sites),

        "details": result["info"],
    }

    (
        OUTPUT_DIR / f"{STEM}_audit.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n完成：蓝色表示质控后卫星有效覆盖率，"
        "橙色表示地面站点。"
    )


if __name__ == "__main__":
    main()