# -*- coding: utf-8 -*-
"""
GEMS 固定白天小时数据可用率、地面站点和六个案例城市。

矩形范围：
BTH：113–120°E，36–43°N
YRD：119–123°E，30–33°N
PRD：113–114°E，22–24°N

直接运行，无需命令行参数。

读取原地图程序已经输出的最终统计与最终站点表，
仅重新绘图，不重新扫描全年卫星文件。
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

# ============================================================
# 1. 配置
# ============================================================
YEAR = 2022

START_HOUR = 7
END_HOUR = 16

OUTPUT_DIR = Path(
    "/home/jjxiong/figure/GEMS_NO2/figure"
)

STEM = (
    f"GEMS_NO2_{YEAR}_sites_hourly_availability_"
    f"BJT{START_HOUR:02d}_{END_HOUR:02d}"
)

STATISTICS_FILE = (
    OUTPUT_DIR / f"{STEM}_statistics.npz"
)

STATION_FILE = (
    OUTPUT_DIR / f"{STEM}_stations.csv"
)

BORDER_FILE = Path(
    "/home/yjma/code/data/CN-border-La.dat"
)

MAIN_EXTENT = (
    73.0, 137.0, 16.0, 54.0
)

INSET_EXTENT = (
    105.0, 125.0, 3.0, 25.0
)

# 与第一段代码完全一致。
# 顺序：最小经度、最大经度、最小纬度、最大纬度。
REGION_BOUNDS = {
    "BTH": (113.0, 120.0, 36.0, 43.0),
    "YRD": (119.0, 123.0, 30.0, 33.0),
    "PRD": (113.0, 114.0, 22.0, 24.0),
}

REGION_EDGE_COLOR = "#333333"
REGION_EDGE_WIDTH = 1.1

STATION_COLOR = "#D55E00"
STATION_SIZE = 10

# 市中心经纬度与标注偏移（points）。GeoNames / UNGEGN。
CASE_CITIES = (
    ("Beijing", 116.397, 39.907, (-12, 7)),
    ("Guangzhou", 113.250, 23.117, (-11, -8)),
    ("Chengdu", 104.067, 30.667, (-11, -9)),
    ("Wuhan", 114.267, 30.583, (10, -10)),
    ("Nanjing", 118.778, 32.062, (12, -1)),
    ("Fuxin", 121.659, 42.016, (10, 8)),
)
CITY_COLOR = "#222222"
CITY_MARKER_SIZE = 4.2

FIGSIZE = (10, 7.6)
PNG_DPI = 600

# ============================================================
# 2. 字体与样式
# ============================================================
def setup_style():
    font_file = (
        Path.home()
        / ".local/share/fonts/times.ttf"
    )

    if font_file.is_file():
        font_manager.fontManager.addfont(
            str(font_file)
        )

    available = {
        font.name
        for font in font_manager.fontManager.ttflist
    }

    family = next(
        (
            name
            for name in (
                "Times New Roman",
                "Liberation Serif",
                "DejaVu Serif",
            )
            if name in available
        ),
        "DejaVu Serif",
    )

    plt.rcParams.update({
        "font.family": family,
        "font.size": 10.5,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.85,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })

# ============================================================
# 3. 读取最终站点表
# ============================================================
def load_sites():
    if not STATION_FILE.is_file():
        raise FileNotFoundError(
            "缺少原地图输出的最终站点表：\n"
            f"{STATION_FILE}\n"
            "请确认原地图程序已经运行完成，"
            "或者修改 STATION_FILE。"
        )

    for encoding in ("utf-8-sig", "gb18030"):
        try:
            sites = pd.read_csv(
                STATION_FILE,
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
            )
            break

        except UnicodeDecodeError:
            continue

    else:
        raise ValueError(
            f"无法识别站点表编码：{STATION_FILE}"
        )

    sites.columns = [
        str(column).strip().lstrip("\ufeff")
        for column in sites.columns
    ]

    sites = sites.rename(columns={
        "经度": "longitude",
        "纬度": "latitude",
    })

    required = {"longitude", "latitude"}

    if not required.issubset(sites.columns):
        raise ValueError(
            "站点表需要 longitude、latitude，"
            "或者“经度”“纬度”两列。"
        )

    for name in ("longitude", "latitude"):
        sites[name] = pd.to_numeric(
            sites[name],
            errors="raise",
        )

    valid = (
        np.isfinite(sites["longitude"])
        & np.isfinite(sites["latitude"])
    )

    if sites.empty or not valid.all():
        raise ValueError(
            "最终站点表为空，或含无效经纬度。"
        )

    print(
        f"复用最终站点表：{STATION_FILE}",
        flush=True,
    )

    print(
        f"站点数：{len(sites):,}",
        flush=True,
    )

    return sites

# ============================================================
# 4. 读取已有覆盖率统计
# ============================================================
def load_statistics():
    if not STATISTICS_FILE.is_file():
        raise FileNotFoundError(
            "缺少原地图输出的最终覆盖率统计：\n"
            f"{STATISTICS_FILE}\n"
            "请确认原统计已经完成，"
            "或者修改 STATISTICS_FILE。"
        )

    required = {
        "longitude_edges",
        "latitude_edges",
        "availability_percent",
        "china_display_mask",
        "denominator_hours",
        "clock_hours_local",
    }

    with np.load(
        STATISTICS_FILE,
        allow_pickle=False,
    ) as data:
        missing = required - set(data.files)

        if missing:
            raise ValueError(
                "覆盖率统计缺少字段："
                f"{sorted(missing)}"
            )

        xe = data["longitude_edges"].copy()
        ye = data["latitude_edges"].copy()

        coverage = data[
            "availability_percent"
        ].astype(float)

        mask_values = data[
            "china_display_mask"
        ]

        mask = (
            np.isfinite(mask_values)
            & (mask_values > 0)
        )

        denominator = int(
            data["denominator_hours"].item()
        )

        clock_hours = data[
            "clock_hours_local"
        ].astype(int)

    expected_hours = np.arange(
        START_HOUR,
        END_HOUR + 1,
    )

    if not np.array_equal(
        clock_hours,
        expected_hours,
    ):
        raise ValueError(
            "统计文件中的小时范围与当前配置不一致。\n"
            f"文件小时：{clock_hours.tolist()}\n"
            f"配置小时：{expected_hours.tolist()}"
        )

    days = len(
        pd.date_range(
            f"{YEAR}-01-01",
            f"{YEAR}-12-31",
            freq="D",
        )
    )

    expected_denominator = (
        days * len(expected_hours)
    )

    if denominator != expected_denominator:
        raise ValueError(
            "统计文件分母与配置年份的"
            "完整目标小时数不一致。\n"
            f"文件分母：{denominator}\n"
            f"预期分母：{expected_denominator}"
        )

    expected_shape = (
        len(ye) - 1,
        len(xe) - 1,
    )

    if coverage.shape != expected_shape:
        raise ValueError(
            "覆盖率与经纬度网格维度不一致："
            f"{coverage.shape}，"
            f"预期为 {expected_shape}"
        )

    if mask.shape != coverage.shape:
        raise ValueError(
            "显示掩膜与覆盖率维度不一致。"
        )

    if not mask.any():
        raise ValueError("显示掩膜为空。")

    selected = coverage[mask]

    if not np.isfinite(selected).all():
        raise ValueError(
            "显示区域内存在非有限覆盖率。"
        )

    if (
        (selected < 0).any()
        or (selected > 100).any()
    ):
        raise ValueError(
            "覆盖率超出 0–100% 范围。"
        )

    print(
        f"复用覆盖率统计：{STATISTICS_FILE}",
        flush=True,
    )

    print(
        f"固定分母：{denominator:,} 小时",
        flush=True,
    )

    return xe, ye, coverage, mask

# ============================================================
# 5. 读取省界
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
                np.asarray(part, dtype=float)
            )

        part.clear()

    text = BORDER_FILE.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )

    for line in text.splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        if line.startswith(">"):
            finish()
            continue

        try:
            values = [
                float(value)
                for value in line.replace(
                    ",", " "
                ).split()
            ]

        except ValueError:
            continue

        if len(values) % 2:
            continue

        for x, y in np.asarray(values).reshape(-1, 2):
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
        line
        for line in lines
        if (
            len(line) >= 4
            and np.allclose(
                line[0],
                line[-1],
                atol=1e-5,
                rtol=0,
            )
        )
    ]

    if not closed:
        raise ValueError(
            "边界文件没有闭合多边形，"
            "请使用原地图成功运行时的边界文件。"
        )

    return lines, closed

# ============================================================
# 6. 指北针
# ============================================================
def add_north_arrow(ax):
    x, y = 0.957, 0.905
    width, height = 0.010, 0.055

    components = (
        (
            [
                (x, y + height),
                (x - width, y),
                (x, y + 0.014),
            ],
            "#222222",
        ),
        (
            [
                (x, y + height),
                (x + width, y),
                (x, y + 0.014),
            ],
            "white",
        ),
    )

    for vertices, color in components:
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

# ============================================================
# 7. 比例尺
# ============================================================
def add_scale_bar(ax):
    lat, lon = 20.0, 77.0

    a = 6378137.0
    f = 1 / 298.257223563
    e2 = f * (2 - f)

    phi = np.deg2rad(lat)

    meters_per_degree = (
        np.pi / 180
        * a
        * np.cos(phi)
        / np.sqrt(
            1 - e2 * np.sin(phi) ** 2
        )
    )

    # 每段 500 km，共两段。
    width = 500000 / meters_per_degree

    for index, color in enumerate(
        ("#222222", "white")
    ):
        ax.add_patch(
            Rectangle(
                (lon + index * width, lat),
                width,
                0.32,
                facecolor=color,
                edgecolor="#222222",
                linewidth=0.75,
                zorder=20,
            )
        )

    for index in range(3):
        ax.text(
            lon + index * width,
            lat + 0.56,
            str(index * 500),
            ha="center",
            va="bottom",
            fontsize=9.5,
            zorder=21,
        )

    ax.text(
        lon + 2 * width + 0.65,
        lat + 0.15,
        "km",
        ha="left",
        va="center",
        fontsize=9.5,
        zorder=21,
    )

    ax.text(
        lon + width,
        lat - 0.42,
        "Scale at 20°N",
        ha="center",
        va="top",
        fontsize=9,
        zorder=21,
    )

# ============================================================
# 8. 区域矩形框
# ============================================================
def add_region_boxes(ax):
    for region, bounds in REGION_BOUNDS.items():
        x0, x1, y0, y1 = bounds

        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor="none",
                edgecolor=REGION_EDGE_COLOR,
                linewidth=REGION_EDGE_WIDTH,
                linestyle=(0, (4, 2)),
                zorder=8,
            )
        )

        ax.text(
            x1 + 0.45,
            y1 - 0.35,
            region,
            ha="left",
            va="top",
            fontsize=10.5,
            color="black",
            fontweight="normal",
            zorder=9,
        )

# ============================================================
# 9. 绘图
# ============================================================
def add_case_cities(ax):
    # 细引线连接市中心与偏移后的文字，白描边提高可读性。
    for name, lon, lat, (dx, dy) in CASE_CITIES:
        ax.plot(
            lon, lat, marker="D", linestyle="none",
            markersize=CITY_MARKER_SIZE, markerfacecolor="none",
            markeredgecolor=CITY_COLOR, markeredgewidth=0.85,
            zorder=8,
            path_effects=[patheffects.withStroke(linewidth=1.85, foreground="white")],
        )
        ax.annotate(
            name, xy=(lon, lat), xytext=(dx, dy), textcoords="offset points",
            ha="left" if dx > 0 else "right", va="center",
            fontsize=8.5, color=CITY_COLOR, zorder=9,
            arrowprops={
                "arrowstyle": "-", "color": CITY_COLOR, "lw": 0.55,
                "shrinkA": 2, "shrinkB": 3.3,
            },
            path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")],
        )


def plot_map(
    sites,
    lines,
    closed,
    xe,
    ye,
    coverage,
    mask,
):
    shown = np.ma.masked_where(
        ~mask,
        coverage,
    )

    colors = plt.get_cmap("Blues")(
        np.linspace(0.04, 0.86, 256)
    )

    colors[0] = [1, 1, 1, 1]

    cmap = LinearSegmentedColormap.from_list(
        "gems_blues",
        colors,
    )

    cmap.set_bad((0, 0, 0, 0))

    fig = plt.figure(figsize=FIGSIZE)

    ax = fig.add_axes([
        0.075, 0.17, 0.90, 0.80
    ])

    def draw(axis, extent, inset=False):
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
                color="#66717B",
                linewidth=(
                    0.32 if inset else 0.4
                ),
                zorder=3,
            )

        axis.scatter(
            sites["longitude"],
            sites["latitude"],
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

        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.85)

        return mesh

    mesh = draw(ax, MAIN_EXTENT)

    ax.set_xticks(
        np.arange(80, 131, 10)
    )

    ax.set_yticks(
        np.arange(20, 51, 10)
    )

    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda value, pos: f"{value:g}°E"
        )
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, pos: f"{value:g}°N"
        )
    )

    # add_region_boxes(ax)
    add_case_cities(ax)

    station_handle = Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        color=STATION_COLOR,
        markeredgecolor="white",
        markersize=5.3,
        label=(
            "Ground monitoring sites "
            f"(n = {len(sites)})"
        ),
    )

    city_handle = Line2D(
        [], [], marker="D", linestyle="none", markerfacecolor="none",
        markeredgecolor=CITY_COLOR, markeredgewidth=0.85,
        markersize=CITY_MARKER_SIZE, label="Selected cities",
    )

    ax.legend(
        handles=[station_handle, city_handle],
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
        r"GEMS $\mathrm{NO_2}$ column hourly data availability (%)",
        labelpad=6,
    )

    colorbar.ax.tick_params(
        direction="out",
        length=3,
        width=0.75,
        pad=3,
    )

    colorbar.outline.set_linewidth(0.8)

    for extension in ("png", "pdf"):
        target = (
            OUTPUT_DIR / f"{STEM}_six_cities.{extension}"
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

    print(
        "中国显示区域内实际最大可用率："
        f"{coverage[mask].max():.2f}%"
    )

# ============================================================
# 10. 主程序
# ============================================================
def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    setup_style()

    print("=" * 65)
    print("GEMS 数据可用率 + 地面站点 + 更新后的区域框")
    print("复用最终统计，不重新扫描卫星文件。")

    for region, bounds in REGION_BOUNDS.items():
        x0, x1, y0, y1 = bounds

        print(
            f"{region}: "
            f"{x0:g}–{x1:g}°E, "
            f"{y0:g}–{y1:g}°N"
        )

    print("=" * 65)

    sites = load_sites()

    xe, ye, coverage, mask = load_statistics()

    lines, closed = load_borders()

    plot_map(
        sites,
        lines,
        closed,
        xe,
        ye,
        coverage,
        mask,
    )

    print("完成。")

if __name__ == "__main__":
    main()