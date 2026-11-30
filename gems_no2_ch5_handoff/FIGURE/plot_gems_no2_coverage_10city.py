"""Add the ten urban footprints and 10 km buffers to the existing GEMS coverage map."""
from pathlib import Path
import argparse
import os
import re
import runpy
import sys
from unittest.mock import patch

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Polygon, Rectangle
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd

from plot_gems_no2_city_diurnal import (
    CITIES, FOOTPRINT_NAME, OUT, build_footprints, export_footprints, read_footprints,
)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

# Optional overrides for VS Code. Keep None to use automatic discovery.
BASE_MAP_SCRIPT = None
STATISTICS_FILE = None
OUTPUT_SUFFIX = "_10city_urban_buffer10km"
MAIN_EXTENT = (73, 137, 16, 54)
INSET_EXTENT = (105, 125, 3, 25)
REGION_BOXES = {
    "BTH": (113, 120, 36, 43),
    "YRD": (119, 123, 30, 33),
    "PRD": (113, 114, 22, 24),
}
BORDER_FILES = (
    Path("/home/yjma/code/data/CN-border-La.dat"),
    Path("/home/jjxiong/CN-border-La.dat"),
)


def map_axes(fig):
    """Identify the national map, excluding its inset and colorbar."""
    for ax in fig.axes:
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        if x0 < 85 < 125 < x1 and y0 < 22 < 43 < y1 and (ax.collections or ax.images):
            return ax
    return None


def polygon_parts(geom):
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            yield from polygon_parts(part)


def add_footprint(ax, geometry, color, inset=False):
    from matplotlib.colors import to_rgba
    from shapely.geometry.polygon import orient

    for polygon in polygon_parts(geometry):
        polygon = orient(polygon, sign=1.0)
        rings = []

        for ring in (polygon.exterior, *polygon.interiors):
            vertices = np.asarray(ring.coords)
            codes = np.full(len(vertices), MplPath.LINETO, dtype=np.uint8)
            codes[0] = MplPath.MOVETO
            codes[-1] = MplPath.CLOSEPOLY
            rings.append(MplPath(vertices, codes))

        ax.add_patch(PathPatch(
            MplPath.make_compound_path(*rings),
            facecolor=to_rgba(color, 0.22),
            edgecolor=to_rgba(color, 0.95),
            linewidth=0.35 if inset else 0.55,
            joinstyle="round",
            zorder=5,
        ))

def add_city_layer(fig, main_ax, footprints):
    from shapely.geometry import box

    # Cover the main map and any existing geographic South China Sea inset.
    others = [ax for ax in fig.axes if ax is not main_ax] + list(main_ax.child_axes)
    targets = [main_ax]
    for ax in dict.fromkeys(others):
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        if 95 <= x0 < x1 <= 140 and 0 <= y0 < y1 <= 35 and y1 - y0 > 6:
            targets.append(ax)
    for ax in targets:
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        extent = box(x0, y0, x1, y1)
        for city in CITIES:
            geom = footprints[city.name]
            if geom.intersects(extent):
                add_footprint(ax, geom, city.color, inset=ax is not main_ax)

    handles = [
        Line2D([], [], color=city.color, lw=1.8, label=city.name) for city in CITIES
    ]
    # Place the new legend below the existing horizontal colorbar and its label.
    fig.canvas.draw()
    bounds = main_ax.get_position()
    colorbar_bottom = min([
        ax.get_position().y0 for ax in fig.axes
        if ax not in targets
        and ax.get_position().y1 < bounds.y0
        and ax.get_position().width > 3 * ax.get_position().height
    ], default=bounds.y0 - 0.055)
    fig.legend(
        handles=handles, ncol=5, loc="upper center", frameon=False,
        bbox_to_anchor=(bounds.x0 + bounds.width / 2, colorbar_bottom - 0.072),
        borderaxespad=0, handlelength=1.25, handletextpad=0.4,
        columnspacing=1.25, fontsize=9.4,
        title="Urban footprints + 10 km buffers", title_fontsize=9.4,
    )


def run_base_map(base_script, footprints):
    original_savefig = Figure.savefig
    decorated = set()
    outputs = set()

    def savefig(fig, filename, *args, **kwargs):
        if not isinstance(filename, (str, os.PathLike)):
            return original_savefig(fig, filename, *args, **kwargs)
        path = Path(filename)
        ax = map_axes(fig)
        if ax is None or path.suffix.lower() not in {".png", ".pdf"}:
            return original_savefig(fig, filename, *args, **kwargs)
        if fig not in decorated:
            add_city_layer(fig, ax, footprints)
            decorated.add(fig)
        target = path.with_name(f"{path.stem}{OUTPUT_SUFFIX}{path.suffix}")
        kwargs["bbox_inches"] = "tight"
        result = original_savefig(fig, target, *args, **kwargs)
        outputs.add(target)
        return result

    previous_argv = sys.argv
    previous_path = sys.path[:]
    try:
        sys.argv = [str(base_script)]
        sys.path.insert(0, str(base_script.parent))
        with patch.object(Figure, "savefig", savefig):
            runpy.run_path(str(base_script), run_name="__main__")
    finally:
        sys.argv = previous_argv
        sys.path[:] = previous_path

    if not outputs:
        raise RuntimeError("No national coverage map was saved by the selected base script.")
    for target in sorted(outputs):
        print("Saved city overlay:", target)


def discover_base_script():
    directory = Path(__file__).resolve().parent
    preferred = directory / "gems_coverage_regions_base.py"
    if preferred.is_file():
        return preferred
    candidates = []
    for path in sorted(directory.glob("*.py")):
        if path.resolve() == Path(__file__).resolve():
            continue
        try:
            code = path.read_text(encoding="utf-8-sig").lower()
        except (OSError, UnicodeError):
            continue
        if ("pcolormesh" in code and "station" in code and "coverage" in code
                and "rectangle" in code
                and all(re.search(pattern, code) for pattern in (
                    r"\bbth\b|beijing.{0,4}tianjin|京津冀",
                    r"\byrd\b|yangtze river delta|长三角",
                    r"\bprd\b|pearl river delta|珠三角",
                ))):
            candidates.append(path)
    return candidates[0] if len(candidates) == 1 else None


def discover_statistics():
    candidates = sorted(
        path for path in OUT.glob("*2022*_statistics.npz")
        if re.search(r"bjt[_-]?07[_-]16", path.name, re.I)
    )
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        found = "\n".join(str(path) for path in candidates)
        raise ValueError(
            f"Found multiple 07–16 BJT coverage caches:\n{found}\n"
            "Use --statistics to select the cache used by the previous map."
        )
    raise FileNotFoundError(
        f"No previous map script or 2022 BJT07_16 statistics found in {OUT}. "
        "Use --base with the previous map script, or --statistics with its NPZ."
    )


def load_statistics(path):
    with np.load(path, allow_pickle=False) as data:
        if "denominator_hours" not in data or np.asarray(data["denominator_hours"]).size != 1:
            raise ValueError(f"{path}: missing fixed-hour denominator. Fields: {data.files}")
        denominator = np.asarray(data["denominator_hours"]).item()
        if denominator != 3650:
            raise ValueError(f"{path}: expected 3650 calendar hours for 2022 BJT 07–16.")
        if ("clock_hours_local" in data
                and not np.array_equal(data["clock_hours_local"], np.arange(7, 17))):
            raise ValueError(f"{path}: clock_hours_local is not BJT 07–16.")

        required = {"latitude", "longitude", "china_display_mask"}
        if not required.issubset(data.files):
            raise ValueError(f"{path}: missing {sorted(required - set(data.files))}.")
        lat, lon = data["latitude"], data["longitude"]
        mask = data["china_display_mask"].astype(bool)

        def edges(axis, values):
            key = f"{axis}_edges"
            if values.ndim != 1 or len(values) < 2:
                raise ValueError(f"{path}: invalid {axis} grid.")
            gaps = np.diff(values)
            if not (np.all(gaps > 0) or np.all(gaps < 0)):
                raise ValueError(f"{path}: non-monotonic {axis} grid.")
            if key in data:
                result = data[key]
            else:
                result = np.r_[values[0] - gaps[0] / 2,
                               values[:-1] + gaps / 2, values[-1] + gaps[-1] / 2]
            if result.shape != (len(values) + 1,) or not np.isfinite(result).all():
                raise ValueError(f"{path}: invalid {key}.")
            return result

        xe, ye = edges("longitude", lon), edges("latitude", lat)
        if "availability_percent" in data:
            coverage = data["availability_percent"]
        elif "coverage_percent" in data:
            coverage = data["coverage_percent"]
        elif "observed_hour_count" in data:
            coverage = data["observed_hour_count"].astype(float) * 100 / denominator
        else:
            raise ValueError(f"{path}: no coverage field. Fields: {data.files}")
    if coverage.shape != (len(lat), len(lon)) or mask.shape != coverage.shape:
        raise ValueError(f"{path}: coverage, coordinates and display mask are inconsistent.")
    if not mask.any() or np.any(~np.isfinite(coverage[mask])) or np.any(
        (coverage[mask] < 0) | (coverage[mask] > 100)
    ):
        raise ValueError(f"{path}: coverage within the display mask must be 0–100%.")
    return xe, ye, np.ma.array(coverage, mask=~mask)


def load_border_lines(path):
    lines, part = [], []

    def finish():
        if len(part) >= 2:
            lines.append(np.asarray(part))
        part.clear()

    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        if line.startswith(">"):
            finish()
            continue
        if not line or line.startswith("#"):
            continue
        try:
            values = [float(token) for token in line.replace(",", " ").split()]
        except ValueError:
            continue
        if len(values) % 2:
            continue
        for lon, lat in np.asarray(values).reshape(-1, 2):
            if -180 <= lon <= 180 and -90 <= lat <= 90:
                part.append((lon, lat))
            else:
                finish()
    finish()
    closed = [line for line in lines if len(line) >= 4
              and np.allclose(line[0], line[-1], atol=1e-5, rtol=0)]
    if not closed:
        raise ValueError(f"{path}: no closed border polygons.")
    return lines, closed


def draw_navigation(ax):
    x, y, width, height = 0.957, 0.905, 0.010, 0.055
    for sign, color in ((-1, "#222222"), (1, "white")):
        ax.add_patch(Polygon(
            [(x, y + height), (x + sign * width, y), (x, y + 0.014)],
            transform=ax.transAxes, facecolor=color, edgecolor="#222222",
            linewidth=0.65, zorder=20,
        ))
    ax.text(x, y + height + 0.008, "N", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=10.5, zorder=21)

    from pyproj import Geod

    lat, lon = 20.0, 77.0
    geod = Geod(ellps="WGS84")
    metres_per_degree = geod.inv(lon, lat, lon + 0.01, lat)[2] / 0.01
    width = 500_000 / metres_per_degree
    for i, color in enumerate(("#222222", "white")):
        ax.add_patch(Rectangle((lon + i * width, lat), width, 0.32,
                               facecolor=color, edgecolor="#222222",
                               linewidth=0.75, zorder=20))
    for i in range(3):
        ax.text(lon + i * width, lat + 0.56, str(i * 500),
                ha="center", fontsize=9.5, zorder=21)
    ax.text(lon + 2 * width + 0.65, lat + 0.15, "km", va="center", fontsize=9.5)
    ax.text(lon + width, lat - 0.42, "Scale at 20°N", ha="center", va="top", fontsize=9)


def plot_from_statistics(path, station_file, border_file, footprints):
    stem = path.stem.removesuffix("_statistics")
    if station_file is None:
        station_file = path.with_name(f"{stem}_stations.csv")
        if not station_file.is_file():
            station_file = OUT / "GEMS_NO2_2022_ground_station_distribution_stations_plotted.csv"
    if not station_file.is_file():
        raise FileNotFoundError(f"Stations CSV not found: {station_file}. Use --stations.")
    if border_file is None:
        border_file = next((file for file in BORDER_FILES if file.is_file()), BORDER_FILES[0])
    if not border_file.is_file():
        raise FileNotFoundError(f"Border file not found: {border_file}. Use --border.")
    xe, ye, coverage = load_statistics(path)
    lines, closed = load_border_lines(border_file)
    sites = pd.read_csv(station_file, encoding="utf-8-sig")
    if not {"longitude", "latitude"}.issubset(sites.columns):
        raise ValueError(f"{station_file}: expected longitude and latitude columns.")
    sites = sites[["longitude", "latitude"]].apply(pd.to_numeric, errors="coerce")
    if sites.empty or not np.isfinite(sites.to_numpy()).all():
        raise ValueError(f"{station_file}: empty or invalid station coordinates.")
    print(f"Coverage cache: {path}\nStations: {station_file}\nBorder: {border_file}")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 11, "pdf.fonttype": 42,
    })
    colors = plt.get_cmap("Blues")(np.linspace(0.04, 0.86, 256))
    colors[0] = [1, 1, 1, 1]
    cmap = LinearSegmentedColormap.from_list("gems_blues", colors)
    cmap.set_bad((0, 0, 0, 0))
    station_color = "#D55E00"
    fig = plt.figure(figsize=(10, 7.6))
    ax = fig.add_axes([0.075, 0.17, 0.90, 0.80])

    def draw(axis, extent, inset=False):
        axis.set_facecolor("#EEF0F2")
        for polygon in closed:
            axis.add_patch(Polygon(polygon, facecolor="white", edgecolor="none", zorder=1))
        mesh = axis.pcolormesh(
            xe, ye, coverage, cmap=cmap, vmin=0, vmax=100,
            shading="flat", rasterized=True, zorder=2,
        )
        for line in lines:
            axis.plot(line[:, 0], line[:, 1], color="#66717B",
                      linewidth=0.32 if inset else 0.4, zorder=3)
        axis.scatter(sites.longitude, sites.latitude, s=4 if inset else 10,
                     color=station_color, edgecolors="white",
                     linewidths=0.15 if inset else 0.25, alpha=0.95, zorder=6)
        for west, east, south, north in REGION_BOXES.values():
            axis.add_patch(Rectangle((west, south), east - west, north - south,
                                     facecolor="none", edgecolor="#303030",
                                     linestyle="--", linewidth=0.8, zorder=7))
        west, east, south, north = extent
        axis.set(xlim=(west, east), ylim=(south, north),
                 aspect=1 / np.cos(np.deg2rad((south + north) / 2)))
        axis.tick_params(direction="in", length=4, width=0.8, pad=6)
        return mesh

    mesh = draw(ax, MAIN_EXTENT)
    ax.set_xticks(np.arange(80, 131, 10))
    ax.set_yticks(np.arange(20, 51, 10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}°E"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}°N"))
    ax.legend(handles=[Line2D(
        [], [], marker="o", linestyle="none", color=station_color,
        markeredgecolor="white", markersize=5.3,
        label=f"Ground monitoring sites (n = {len(sites):,})",
    )], loc="upper left", frameon=False, fontsize=10.5)
    draw_navigation(ax)
    inset = ax.inset_axes([0.805, 0.025, 0.18, 0.31], zorder=10)
    draw(inset, INSET_EXTENT, inset=True)
    inset.set(xticks=[], yticks=[])
    fig.canvas.draw()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, pos.y0 - 0.062, pos.width, 0.019])
    colorbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=np.arange(0, 101, 20))
    colorbar.set_label(r"GEMS $\mathrm{NO_2}$ hourly data availability (%)", labelpad=6)
    colorbar.ax.tick_params(direction="out", length=3, width=0.75, pad=3)
    add_city_layer(fig, ax, footprints)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        target = OUT / f"{stem}{OUTPUT_SUFFIX}{suffix}"
        fig.savefig(target, dpi=600, bbox_inches="tight", pad_inches=0.06)
        print("Saved city overlay:", target)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base", type=Path, help="Reuse the previous map script exactly.")
    mode.add_argument("--statistics", type=Path, help="Redraw from the previous map's NPZ.")
    parser.add_argument("--footprints", type=Path, help="Reuse a city footprint GeoJSON.")
    parser.add_argument("--stations", type=Path, help="Override the station CSV for NPZ mode.")
    parser.add_argument("--border", type=Path, help="Override CN-border-La.dat for NPZ mode.")
    args = parser.parse_args()
    base, statistics = args.base, args.statistics
    if base is None and statistics is None:
        base, statistics = BASE_MAP_SCRIPT, STATISTICS_FILE
    if base is None and statistics is None and args.stations is None and args.border is None:
        base = discover_base_script()
    if base is not None:
        base = Path(base).expanduser().resolve()
        if not base.is_file():
            raise FileNotFoundError(f"Previous map script not found: {base}")
        if base == Path(__file__).resolve():
            raise ValueError("The base must be the previous coverage-map script.")
        if args.stations is not None or args.border is not None:
            parser.error("--stations and --border apply only when reading an NPZ.")
    else:
        statistics = Path(statistics).expanduser() if statistics else discover_statistics()
        if not statistics.is_file():
            raise FileNotFoundError(f"Coverage statistics not found: {statistics}")
    footprint_path = args.footprints or (OUT / FOOTPRINT_NAME)
    if args.footprints or footprint_path.is_file():
        footprints = read_footprints(footprint_path)
    else:
        footprints = build_footprints()
        export_footprints(footprints, footprint_path)
    if base is not None:
        print(f"Previous map script: {base}")
        run_base_map(base, footprints)
    else:
        plot_from_statistics(statistics, args.stations, args.border, footprints)


if __name__ == "__main__":
    main()
