"""2022 daytime surface NO2 profiles for ten urban footprints and 10 km buffers."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

PROJECT = Path("/home/jjxiong/figure/GEMS_NO2")
OUT = PROJECT / "figure"
CITY_SHP = PROJECT / "city" / "市.shp"
URBAN_TIF = PROJECT / "city" / "2020.tif"

# Set these only if automatic field detection needs an override.
CITY_NAME_FIELD = None
CITY_CODE_FIELD = None

URBAN_VALUE = 1
BUFFER_KM = 10

ROOT = Path("/home/jjxiong/gems_no2_ch5_handoff")
CACHE = ROOT / "formal_cache_v2/formal_cache_v2_20260909T103540Z_1881d133"
TEST = (
    ROOT / "final_refit_runs/ABC_trainval_s42_v1"
    / "historical_test/paired_samples.npz"
)

YEAR = 2022
HOURS = tuple(range(8, 17))
MIN_DAYS_PER_GRID_HOUR = 1
DPI = 600

STEM = f"GEMS_NO2_{YEAR}_10city_urban_buffer{BUFFER_KM}km_test"
FOOTPRINT_NAME = f"GEMS_NO2_10city_urban_buffer{BUFFER_KM}km.geojson"

VALUES = ["observed", "cb_filled", "rau_net"]
STYLES = [
    ("Observation", "#292929", "o"),
    ("CB-Filled", "#216699", "s"),
    ("RAU-Net", "#CE793A", "^"),
]


@dataclass(frozen=True)
class City:
    name: str
    name_cn: str
    code_prefix: str
    color: str


CITIES = (
    City("Shanghai", "上海", "31", "#B62045"),
    City("Beijing", "北京", "11", "#7F3C8D"),
    City("Shenzhen", "深圳", "4403", "#D79E00"),
    City("Chongqing", "重庆", "50", "#7C5936"),
    City("Guangzhou", "广州", "4401", "#006C58"),
    City("Suzhou", "苏州", "3205", "#BF571C"),
    City("Chengdu", "成都", "5101", "#A84E87"),
    City("Wuhan", "武汉", "4201", "#805900"),
    City("Hangzhou", "杭州", "3301", "#36348A"),
    City("Nanjing", "南京", "3201", "#008597"),
)


# ============================================================
# Municipal boundaries and urban footprints
# ============================================================

def normalized_names(series):
    return (
        series.astype(str)
        .str.strip()
        .str.casefold()
        .str.replace(r"[\s\-·]+", "", regex=True)
        .str.replace(
            r"(特别行政区|直辖市|市|municipality|city)$",
            "",
            regex=True,
        )
    )


def city_rows(gdf):
    fields = [name for name in gdf.columns if name != gdf.geometry.name]

    for field in (CITY_NAME_FIELD, CITY_CODE_FIELD):
        if field is not None and field not in fields:
            raise ValueError(
                f"Field {field!r} not found. Available fields: {fields}"
            )

    name_fields = [CITY_NAME_FIELD] if CITY_NAME_FIELD else fields.copy()
    names = {field: normalized_names(gdf[field]) for field in name_fields}

    def name_matches(series, city):
        return series.isin((city.name_cn, city.name.casefold()))

    def name_score(field):
        return sum(name_matches(names[field], city).any() for city in CITIES)

    name_fields.sort(key=name_score, reverse=True)

    code_fields = [CITY_CODE_FIELD] if CITY_CODE_FIELD else fields
    codes = {
        field: (
            gdf[field].astype(str).str.strip()
            .str.replace(r"\.0+$", "", regex=True)
        )
        for field in code_fields
    }

    def code_matches(series, city):
        digits = 6 - len(city.code_prefix)
        return series.str.fullmatch(city.code_prefix + rf"\d{{{digits}}}")

    def code_score(field):
        return sum(code_matches(codes[field], city).any() for city in CITIES)

    best_code = max(code_fields, key=code_score, default=None)
    if best_code is not None and CITY_CODE_FIELD is None:
        if code_score(best_code) < 3:
            best_code = None

    selected = {}
    for city in CITIES:
        if best_code is not None and CITY_NAME_FIELD is None:
            rows = code_matches(codes[best_code], city)
            if rows.any():
                selected[city.name] = rows
                continue

        for field in name_fields:
            rows = name_matches(names[field], city)
            if rows.any():
                selected[city.name] = rows
                break

    if len(selected) != len(CITIES):
        missing = [
            city.name_cn for city in CITIES if city.name not in selected
        ]
        raise ValueError(
            f"Could not identify {missing}. Shapefile fields: {fields}. "
            "Set CITY_NAME_FIELD or CITY_CODE_FIELD."
        )
    return selected


def load_city_boundaries():
    import geopandas as gpd

    errors = []
    for encoding in (None, "GB18030", "UTF-8"):
        try:
            options = {} if encoding is None else {"encoding": encoding}
            cities = gpd.read_file(CITY_SHP, **options)
            rows = city_rows(cities)
            if cities.crs is None:
                raise ValueError(
                    f"Missing CRS. Check the .prj beside {CITY_SHP}."
                )
            return cities.to_crs("EPSG:4326"), rows
        except (OSError, RuntimeError, UnicodeError, ValueError) as exc:
            errors.append(f"{encoding or 'default'}: {exc}")

    raise RuntimeError(
        f"Could not read/select cities in {CITY_SHP}:\n"
        + "\n".join(errors)
    )


def repair_geometry(geometry):
    """Repair invalid geometry with the Shapely API available at runtime."""
    if geometry.is_empty or geometry.is_valid:
        return geometry

    try:
        from shapely.validation import make_valid
    except ImportError:
        return geometry.buffer(0)

    return make_valid(geometry)


def build_footprints():
    """Clip urban pixels to each municipality, then buffer by 10 km."""
    import rasterio
    from pyproj import CRS, Transformer
    from rasterio.features import shapes
    from rasterio.mask import mask
    from shapely.geometry import mapping, shape
    from shapely.ops import transform, unary_union

    for path in (CITY_SHP, URBAN_TIF):
        if not path.is_file():
            raise FileNotFoundError(path)

    def reproject(geometry, source, target):
        converter = Transformer.from_crs(source, target, always_xy=True)
        return transform(converter.transform, geometry)

    cities, selected = load_city_boundaries()
    footprints = {}

    with rasterio.open(URBAN_TIF) as src:
        if src.crs is None:
            raise ValueError(f"Missing raster CRS: {URBAN_TIF}")

        for city in CITIES:
            boundaries = cities.loc[
                selected[city.name], cities.geometry.name
            ].dropna()
            municipality = unary_union(
                [repair_geometry(geometry) for geometry in boundaries]
            )
            if municipality.is_empty:
                raise ValueError(f"Empty city geometry: {city.name}")

            native = repair_geometry(
                reproject(municipality, "EPSG:4326", src.crs)
            )
            band, affine = mask(
                src,
                [mapping(native)],
                indexes=1,
                crop=True,
                filled=False,
                all_touched=True,
            )
            urban = (band == URBAN_VALUE).filled(False)
            if not urban.any():
                raise ValueError(
                    f"No raster pixels with value {URBAN_VALUE}: {city.name}"
                )

            urban_geometry = unary_union([
                shape(geometry)
                for geometry, _ in shapes(
                    urban.astype("uint8"),
                    mask=urban,
                    transform=affine,
                )
            ]).intersection(native)

            if urban_geometry.is_empty or urban_geometry.area <= 0:
                raise ValueError(
                    f"No urban area inside municipality: {city.name}"
                )

            anchor = municipality.representative_point()
            metric = CRS.from_dict({
                "proj": "aeqd",
                "lat_0": anchor.y,
                "lon_0": anchor.x,
                "datum": "WGS84",
                "units": "m",
            })
            urban_m = reproject(urban_geometry, src.crs, metric)
            buffered = urban_m.buffer(BUFFER_KM * 1000)
            footprint = repair_geometry(
                reproject(buffered, metric, "EPSG:4326")
            )
            footprints[city.name] = footprint

            print(
                f"{city.name:10s}  urban {urban_m.area / 1e6:8.1f} km²"
                f"  with buffer {buffered.area / 1e6:8.1f} km²",
                flush=True,
            )

    return footprints


def export_footprints(footprints, path):
    from shapely.geometry import mapping

    features = [
        {
            "type": "Feature",
            "properties": {
                "city": city.name,
                "city_cn": city.name_cn,
                "buffer_km": BUFFER_KM,
                "urban_source": URBAN_TIF.name,
            },
            "geometry": mapping(footprints[city.name]),
        }
        for city in CITIES
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".geojson.tmp")
    temporary.write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": features},
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)
    print("Saved:", path)


def read_footprints(path):
    from shapely.geometry import shape

    data = json.loads(path.read_text(encoding="utf-8"))
    footprints = {}

    for feature in data["features"]:
        props = feature["properties"]
        if (
            props["buffer_km"] != BUFFER_KM
            or props["urban_source"] != URBAN_TIF.name
        ):
            raise ValueError(f"Unexpected source or buffer distance in {path}")

        name = props["city"]
        if name in footprints:
            raise ValueError(f"Duplicate city {name} in {path}")

        footprints[name] = shape(feature["geometry"])

    if set(footprints) != {city.name for city in CITIES}:
        raise ValueError(
            f"City list in {path} does not match the requested ten cities."
        )

    if any(
        geometry.is_empty or not geometry.is_valid or geometry.area <= 0
        for geometry in footprints.values()
    ):
        raise ValueError(f"Empty or invalid urban footprint in {path}")

    return footprints


# ============================================================
# Paired historical test records
# ============================================================

def load_test_records():
    metadata = json.loads((CACHE / "metadata.json").read_text(encoding="utf-8"))
    timestamps = np.asarray(metadata["timestamps"])
    splits = np.asarray(metadata["splits"])
    nlat, nlon = map(int, metadata["grid_shape"])
    lat = np.load(CACHE / "latitude.npy", allow_pickle=False)
    lon = np.load(CACHE / "longitude.npy", allow_pickle=False)

    if (
        lat.shape != (nlat,)
        or lon.shape != (nlon,)
        or timestamps.ndim != 1
        or timestamps.shape != splits.shape
    ):
        raise ValueError("Inconsistent time or grid metadata.")

    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Grid coordinates contain non-finite values.")

    with np.load(TEST, allow_pickle=False) as source:
        keys = source["keys"]
        values = [source[name] for name in ("truth", "pred_B", "pred_C")]

    if (
        keys.ndim != 2
        or keys.shape[1] != 3
        or not np.issubdtype(keys.dtype, np.integer)
        or any(value.shape != (len(keys),) for value in values)
    ):
        raise ValueError(
            "Expected keys (field, row, col) and three 1-D concentration arrays."
        )

    if (keys < 0).any() or (keys >= [len(timestamps), nlat, nlon]).any():
        raise ValueError("Paired sample keys contain out-of-bounds indices.")

    field, row, col = keys.astype(np.int64, copy=False).T
    fields, record_to_field = np.unique(field, return_inverse=True)

    if not np.all(splits[fields] == "historical_test"):
        raise ValueError("The paired cache contains records outside historical_test.")

    if pd.Index((field * nlat + row) * nlon + col).has_duplicates:
        raise ValueError("The paired cache contains duplicate field–grid records.")

    # Timestamps without an explicit timezone are UTC in this cache.
    dates_utc = pd.DatetimeIndex(pd.to_datetime(
        [pd.Timestamp(str(timestamps[index])) for index in fields],
        utc=True,
    ))
    if dates_utc.hasnans or dates_utc.has_duplicates:
        raise ValueError("Missing or duplicate timestamps in the test fields.")

    local = dates_utc.tz_convert("Asia/Shanghai").take(record_to_field)
    finite = np.logical_and.reduce([np.isfinite(array) for array in values])
    keep = finite & (local.year == YEAR) & np.isin(local.hour, HOURS)

    if not keep.any():
        raise ValueError(
            "No finite three-way paired observations in the selected year and hours."
        )

    day = local[keep].normalize().tz_localize(None)
    records = pd.DataFrame({
        "grid": row[keep] * nlon + col[keep],
        "date": day,
        "hour": local[keep].hour,
        **{name: array[keep] for name, array in zip(VALUES, values)},
    })

    # Multiple records in the same grid, local date and hour count once.
    paired = (
        records.groupby(["grid", "date", "hour"], as_index=False)[VALUES]
        .mean()
    )
    print(f"{YEAR}: {len(paired):,} paired grid-date-hours over {day.nunique()} dates")
    return paired, lat, lon


def calculate_profiles(paired, lat, lon, footprints):
    from shapely.geometry import Point
    from shapely.prepared import prep

    grid_ids = paired["grid"].unique()
    rows, cols = np.divmod(grid_ids, lon.size)
    x, y = lon[cols], lat[rows]

    summaries = []
    unavailable = []

    for city in CITIES:
        footprint = footprints[city.name]
        west, south, east, north = footprint.bounds

        nearby = np.flatnonzero(
            (x >= west) & (x <= east) & (y >= south) & (y <= north)
        )
        prepared = prep(footprint)
        inside = np.fromiter(
            (prepared.intersects(Point(x[i], y[i])) for i in nearby),
            dtype=bool,
            count=len(nearby),
        )
        city_grids = grid_ids[nearby[inside]]
        city_records = paired.loc[paired["grid"].isin(city_grids)]

        support = (
            city_records.groupby(["grid", "hour"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=HOURS, fill_value=0)
        )
        sufficient = support.ge(MIN_DAYS_PER_GRID_HOUR)
        retained = support.index[sufficient.all(axis=1)]

        if retained.empty:
            unavailable.append(
                (city.name, sufficient.sum(axis=0).to_dict())
            )
            continue

        chosen = city_records.loc[city_records["grid"].isin(retained)]
        grid_hour = chosen.groupby(["grid", "hour"], as_index=False)[VALUES].mean()
        profile = grid_hour.groupby("hour")[VALUES].mean().reindex(HOURS)

        profile["city"] = city.name
        profile["n_grids"] = len(retained)
        profile["n_dates"] = chosen.groupby("hour")["date"].nunique()
        profile["n_grid_days"] = chosen.groupby("hour").size()
        profile["min_dates_per_grid"] = support.loc[retained].min(axis=0)
        summaries.append(profile.reset_index())

        print(
            f"{city.name:10s}  {len(retained):3d} fixed grids, "
            f"{profile.n_dates.min():2d}–{profile.n_dates.max():2d} dates/hour"
        )

    if unavailable:
        details = "\n".join(f"{name}: {counts}" for name, counts in unavailable)
        raise ValueError(
            "No fixed grid for every requested hour in these cities. "
            f"Eligible grids by Beijing hour:\n{details}"
        )

    by_city = pd.concat(summaries, ignore_index=True)
    hourly_groups = by_city.groupby("hour")

    overall = hourly_groups[VALUES].mean().reindex(HOURS).reset_index()
    overall["city"] = "Ten-city mean"
    overall["n_cities"] = hourly_groups.size().reindex(HOURS).to_numpy()

    return by_city, overall


# ============================================================
# Plotting
# ============================================================

def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.linewidth": 0.9,
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "text.color": "black",
        "pdf.fonttype": 42,
    })


def y_ticks(frame, single=False):
    values = frame[VALUES].to_numpy()
    low, high = float(values.min()), float(values.max())
    span = max(high - low, 3)

    low -= 0.06 * span
    high += (0.40 if single else 0.34) * span

    target = (high - low) / 5
    magnitude = 10 ** max(0, math.floor(math.log10(target)))
    step = next(
        int(number * magnitude)
        for number in (1, 2, 4, 5, 10)
        if number * magnitude >= target
    )
    return np.arange(
        math.floor(low / step) * step,
        math.ceil(high / step) * step + step,
        step,
    )


def draw_profile(ax, frame, ticks, single=False):
    for key, (label, color, marker) in zip(VALUES, STYLES):
        ax.plot(
            frame["hour"],
            frame[key],
            label=label,
            color=color,
            marker=marker,
            lw=1.8 if single else 1.3,
            ms=5.0 if single else 3.4,
            zorder=4 if key == "observed" else 3,
        )

    ax.set(
        xlim=(HOURS[0] - 0.35, HOURS[-1] + 0.35),
        ylim=(ticks[0], ticks[-1]),
        yticks=ticks,
    )
    ax.set_xticks(HOURS, labels=[f"{hour:02d}" for hour in HOURS])
    ax.tick_params(
        direction="out",
        width=0.8,
        length=3,
        pad=2.5,
        labelsize=11 if single else 8,
    )
    ax.grid(axis="y", color="#E3E3E3", lw=0.6)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(True)


def save_figure(fig, out, suffix):
    for ext in ("png", "pdf"):
        path = out / f"{STEM}_{suffix}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", path)
    plt.close(fig)


def plot_profiles(by_city, overall, out):
    setup_style()
    xlabel = "Hour of day (Beijing time, UTC+8)"
    ylabel = r"Surface NO$_2$ ($\mu$g m$^{-3}$)"

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.14, top=0.98)

    draw_profile(ax, overall, y_ticks(overall, single=True), single=True)
    ax.text(
        0.025, 0.96, "Ten-city mean",
        transform=ax.transAxes, va="top", fontsize=13,
    )
    ax.text(
        0.025, 0.88, "Urban footprint + 10 km buffer",
        transform=ax.transAxes, va="top", fontsize=10.5,
    )
    ax.legend(loc="upper right", frameon=False, fontsize=10.5, borderaxespad=0.7)
    ax.set_xlabel(xlabel, labelpad=4)
    ax.set_ylabel(ylabel, labelpad=4)

    save_figure(fig, out, "daytime_diurnal_mean")

    fig, axes = plt.subplots(
        2, 5, figsize=(15, 6.1), sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.057, right=0.991, bottom=0.105, top=0.985,
        wspace=0.12, hspace=0.13,
    )

    ticks = y_ticks(by_city)
    for i, (city, ax) in enumerate(zip(CITIES, axes.flat)):
        profile = by_city.loc[by_city["city"] == city.name]
        draw_profile(ax, profile, ticks)
        ax.tick_params(labelbottom=i >= 5, labelleft=i % 5 == 0)

        ax.text(
            0.045, 0.962, f"({chr(97 + i)}) {city.name}",
            transform=ax.transAxes, va="top", fontsize=11.5,
        )

        n = profile.n_grids.iloc[0]
        lo, hi = profile.n_dates.min(), profile.n_dates.max()
        days = f"{lo}" if lo == hi else f"{lo}–{hi}"

        ax.text(
            0.045, 0.869, f"{n} {'grid' if n == 1 else 'grids'}, {days} days/hour",
            transform=ax.transAxes, va="top", fontsize=8.6,
        )

        if i == 0:
            ax.legend(
                loc="upper right",
                bbox_to_anchor=(0.983, 0.82),
                frameon=False,
                fontsize=7.4,
                borderaxespad=0,
                handlelength=1.5,
                handletextpad=0.5,
                labelspacing=0.25,
            )

    fig.supxlabel(xlabel, y=0.028)
    fig.supylabel(ylabel, x=0.012)

    save_figure(fig, out, "daytime_diurnal_panels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footprints-only", action="store_true")
    parser.add_argument(
        "--footprints",
        type=Path,
        help="Reuse a GeoJSON produced by this script.",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    if args.footprints:
        footprints = read_footprints(args.footprints)
    else:
        footprints = build_footprints()
        export_footprints(footprints, OUT / FOOTPRINT_NAME)

    if args.footprints_only:
        return

    paired, lat, lon = load_test_records()
    by_city, overall = calculate_profiles(paired, lat, lon, footprints)

    table = OUT / f"{STEM}_daytime_diurnal.csv"
    pd.concat([by_city, overall], ignore_index=True).to_csv(
        table, index=False, float_format="%.6f"
    )
    print("Saved:", table)

    plot_profiles(by_city, overall, OUT)


if __name__ == "__main__":
    main()