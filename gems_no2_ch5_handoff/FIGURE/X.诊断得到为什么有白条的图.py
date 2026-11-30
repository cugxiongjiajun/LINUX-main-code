# -*- coding: utf-8 -*-
"""
GEMS NO2 条带归因诊断：算法质量条件与云量条件

直接在 VSCode 中运行，无需命令行参数。

输入：
    上次 source_stripe_diagnostics 中的 source_audit.csv
    以及其中记录的原始 GEMS 文件。

输出：
    1. 六种筛选方案的空间覆盖对比图
    2. 移除单项条件后的网格恢复比例图
    3. 每个源文件的四种主要筛选方案对比图
    4. 各方案逐文件统计 CSV
    5. AlgorithmQualityFlags / FinalAlgorithmFlags 值分布 CSV
    6. 云量分布 CSV
    7. 源变量属性 JSON
    8. 抽样文件的覆盖统计 NetCDF

不修改原始文件、已匹配数据、模型或正式质控阈值。

注意：
    “恢复网格”表示移除某项条件后重新有像元通过；
    不代表这些像元的科学质量已经满足正式使用要求。
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from netCDF4 import Dataset
import xarray as xr

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 配置
# ============================================================

YEAR = 2022

FIGURE_DIR = Path(
    "/home/jjxiong/figure/GEMS_NO2/figure"
)

PREVIOUS_DIR = (
    FIGURE_DIR / "source_stripe_diagnostics"
)

SOURCE_AUDIT = PREVIOUS_DIR / (
    f"GEMS_NO2_{YEAR}_source_audit.csv"
)

OUTPUT_DIR = (
    FIGURE_DIR / "qc_stripe_attribution"
)

# 正常情况下保持为空，自动读取上次审计清单。
# 若需要指定文件，可填写完整源文件路径。
MANUAL_FILES = []

# 当上次审计 CSV 不存在时，使用已确认的八个源文件。
FALLBACK_FILES = [
    "/data/yjma/GEMS_NO2/202201/15/"
    "GK2_GEMS_L2_20220115_0345_NO2_FW_DPRO_ORI.nc",

    "/data/yjma/GEMS_NO2/202202/15/"
    "GK2_GEMS_L2_20220215_0345_NO2_FW_DPRO_ORI.nc",

    "/data/yjma/GEMS_NO2/202204/15/"
    "GK2_GEMS_L2_20220415_0345_NO2_FW_DPRO_ORI.nc",

    "/data/yjma/GEMS_NO2/202205/15/"
    "GK2_GEMS_L2_20220515_0345_NO2_FW_DPRO_ORI.nc",

    "/data/yjma/GEMS_NO2/202207/15/"
    "GK2_GEMS_L2_20220715_0345_NO2_FW_DPRO_ORI.nc",

    "/data/yjma/GEMS_NO2/202208/15/"
    "GK2_GEMS_L2_20220815_0345_NO2_FW_DPRO_ORI.nc",

    "/data/yjma/GEMS_NO2/202210/15/"
    "GK2_GEMS_L2_20221015_0345_NO2_FW_DPRO_ORI.nc",

    "/data/yjma/GEMS_NO2/202211/15/"
    "GK2_GEMS_L2_20221115_0345_NO2_FW_DPRO_ORI.nc",
]

RESOLUTION = 0.1

LON_RANGE = (70.0, 140.0)
LAT_RANGE = (10.0, 55.0)

# 主要诊断范围：北部斜带与东北横带。
PLOT_EXTENT = (75.0, 133.0, 35.0, 47.0)

QC = {
    "algorithm": 112,
    "final": 1,
    "sza": 70.0,
    "vza": 70.0,
    "cloud": 0.3,
}

VARIABLE_PATHS = {
    "lon": "Geolocation Fields/Longitude",
    "lat": "Geolocation Fields/Latitude",
    "no2": "Data Fields/ColumnAmountNO2Trop",
    "algorithm": "Data Fields/AlgorithmQualityFlags",
    "final": "Data Fields/FinalAlgorithmFlags",
    "sza": "Geolocation Fields/SolarZenithAngle",
    "vza": "Geolocation Fields/ViewingZenithAngle",
    "cloud": "Data Fields/CloudFraction",
}

SCENARIOS = [
    "target_valid",
    "algorithm_only",
    "cloud_only",
    "all_qc",
    "without_algorithm",
    "without_cloud",
]

TITLES = {
    "target_valid": "Valid target before QC",
    "algorithm_only": "Algorithm condition only",
    "cloud_only": "Cloud condition only",
    "all_qc": "All QC conditions",
    "without_algorithm": "All QC except algorithm",
    "without_cloud": "All QC except cloud",
}

SAVE_SINGLE_FILE_FIGURES = True
DPI = 450

STEM = f"GEMS_NO2_{YEAR}_qc_attribution"


# ============================================================
# 通用工具
# ============================================================

def setup():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "DejaVu Serif",
        ],
        "font.size": 10,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def json_compatible(value):
    if isinstance(value, np.ndarray):
        return [
            json_compatible(v)
            for v in value.tolist()
        ]

    if isinstance(value, np.generic):
        return json_compatible(
            value.item()
        )

    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="replace",
        )

    if isinstance(value, dict):
        return {
            str(key): json_compatible(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            json_compatible(v)
            for v in value
        ]

    return value


def save_json(path, data):
    Path(path).write_text(
        json.dumps(
            json_compatible(data),
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def save_table(table, suffix):
    path = OUTPUT_DIR / (
        f"{STEM}_{suffix}.csv"
    )

    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"已保存：{path}")


def save_figure(fig, suffix):
    for extension in ("png", "pdf"):
        path = OUTPUT_DIR / (
            f"{STEM}_{suffix}.{extension}"
        )

        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white",
        )

        print(f"已保存：{path}")

    plt.close(fig)


def get_files():
    if MANUAL_FILES:
        files = [
            Path(value)
            for value in MANUAL_FILES
        ]

    elif SOURCE_AUDIT.exists():
        table = pd.read_csv(
            SOURCE_AUDIT
        )

        if "source_file" not in table:
            raise ValueError(
                "上次审计 CSV 缺少 source_file 字段。"
            )

        files = [
            Path(value)
            for value in table[
                "source_file"
            ].dropna()
        ]

    else:
        print(
            "未找到上次审计 CSV，"
            "使用已确认的八个源文件路径。"
        )

        files = [
            Path(value)
            for value in FALLBACK_FILES
        ]

    # 仅按文件路径去重，不按观测数值去重。
    files = list(
        dict.fromkeys(files)
    )

    if not files:
        raise ValueError(
            "没有待诊断的原始文件。"
        )

    for path in files:
        if not path.exists():
            raise FileNotFoundError(
                f"源文件不存在：\n{path}\n"
                "请在能够访问原始 GEMS 数据的服务器上运行。"
            )

    return files


# ============================================================
# 读取源文件
# ============================================================

def read_source(path):
    arrays = {}
    metadata = {}

    with Dataset(
        path, "r"
    ) as nc:
        metadata["global_attributes"] = {
            name: nc.getncattr(name)
            for name in nc.ncattrs()
        }

        metadata["variables"] = {}

        for name, variable_path in VARIABLE_PATHS.items():
            parts = variable_path.split("/")
            group = nc

            for part in parts[:-1]:
                group = group.groups[
                    part
                ]

            variable = group.variables[
                parts[-1]
            ]

            masked = np.ma.asarray(
                variable[:]
            )

            # 先转换为浮点数，再显式处理源掩膜。
            values = np.asarray(
                np.ma.getdata(masked),
                dtype=np.float64,
            ).copy()

            values[
                np.ma.getmaskarray(masked)
            ] = np.nan

            arrays[name] = (
                values.squeeze().reshape(-1)
            )

            metadata["variables"][name] = {
                "path": variable_path,
                "dimensions": variable.dimensions,
                "shape": variable.shape,
                "stored_dtype": str(
                    variable.dtype
                ),
                "attributes": {
                    attribute: variable.getncattr(
                        attribute
                    )
                    for attribute in variable.ncattrs()
                },
            }

    sizes = {
        len(values)
        for values in arrays.values()
    }

    if len(sizes) != 1:
        raise ValueError(
            f"变量像元数量不一致：\n{path}"
        )

    return arrays, metadata


# ============================================================
# 网格与筛选方案
# ============================================================

def make_grid():
    nlon = int(round(
        (
            LON_RANGE[1]
            - LON_RANGE[0]
        ) / RESOLUTION
    ))

    nlat = int(round(
        (
            LAT_RANGE[1]
            - LAT_RANGE[0]
        ) / RESOLUTION
    ))

    longitude = (
        LON_RANGE[0]
        + (
            np.arange(nlon)
            + 0.5
        ) * RESOLUTION
    )

    latitude = (
        LAT_RANGE[0]
        + (
            np.arange(nlat)
            + 0.5
        ) * RESOLUTION
    )

    return (
        longitude,
        latitude,
        nlat,
        nlon,
    )


def make_masks(data):
    lon = data["lon"]
    lat = data["lat"]
    no2 = data["no2"]

    geometry = (
        np.isfinite(lon)
        & np.isfinite(lat)
        & (lon >= LON_RANGE[0])
        & (lon < LON_RANGE[1])
        & (lat >= LAT_RANGE[0])
        & (lat < LAT_RANGE[1])
    )

    target = (
        geometry
        & np.isfinite(no2)
        & (no2 > 0)
        & (no2 < 1.0e20)
    )

    conditions = {
        "algorithm": (
            np.isfinite(
                data["algorithm"]
            )
            & (
                data["algorithm"]
                <= QC["algorithm"]
            )
        ),
        "final": (
            np.isfinite(
                data["final"]
            )
            & (
                data["final"]
                <= QC["final"]
            )
        ),
        "sza": (
            np.isfinite(
                data["sza"]
            )
            & (
                data["sza"]
                < QC["sza"]
            )
        ),
        "vza": (
            np.isfinite(
                data["vza"]
            )
            & (
                data["vza"]
                < QC["vza"]
            )
        ),
        "cloud": (
            np.isfinite(
                data["cloud"]
            )
            & (
                data["cloud"]
                < QC["cloud"]
            )
        ),
    }

    other = (
        conditions["final"]
        & conditions["sza"]
        & conditions["vza"]
    )

    masks = {
        "target_valid": target,
        "algorithm_only": (
            target
            & conditions["algorithm"]
        ),
        "cloud_only": (
            target
            & conditions["cloud"]
        ),
        "all_qc": (
            target
            & other
            & conditions["algorithm"]
            & conditions["cloud"]
        ),
        "without_algorithm": (
            target
            & other
            & conditions["cloud"]
        ),
        "without_cloud": (
            target
            & other
            & conditions["algorithm"]
        ),
    }

    return (
        geometry,
        target,
        conditions,
        masks,
    )


def bin_count(
    data,
    selected,
    nlat,
    nlon,
):
    lon = data["lon"][
        selected
    ]
    lat = data["lat"][
        selected
    ]

    # 所有方案使用完全相同的双精度分箱计算。
    # 不做边界吸附，不增加容差。
    ix = np.floor(
        (
            lon - LON_RANGE[0]
        ) / RESOLUTION
    ).astype(np.int64)

    iy = np.floor(
        (
            lat - LAT_RANGE[0]
        ) / RESOLUTION
    ).astype(np.int64)

    inside = (
        (ix >= 0)
        & (ix < nlon)
        & (iy >= 0)
        & (iy < nlat)
    )

    flat = (
        iy[inside] * nlon
        + ix[inside]
    )

    return np.bincount(
        flat,
        minlength=nlat * nlon,
    ).reshape(
        nlat, nlon
    )


# ============================================================
# 质量标识及云量分布
# ============================================================

def flag_distribution(
    data,
    selected,
    source_file,
    scope,
):
    rows = []

    for name in (
        "algorithm",
        "final",
    ):
        values = data[name][
            selected
        ]

        finite = values[
            np.isfinite(values)
        ]

        unique, counts = np.unique(
            finite,
            return_counts=True,
        )

        threshold = QC[name]

        for value, count in zip(
            unique, counts
        ):
            is_integer = bool(
                float(value).is_integer()
            )

            rows.append({
                "source_file": str(
                    source_file
                ),
                "scope": scope,
                "variable": name,
                "value": float(value),
                # 二进制仅辅助核对，不在此解释各位含义。
                "binary_if_nonnegative_integer": (
                    format(
                        int(value), "b"
                    )
                    if (
                        is_integer
                        and value >= 0
                    )
                    else ""
                ),
                "N": int(count),
                "passes_current_numeric_threshold": (
                    bool(
                        value <= threshold
                    )
                ),
            })

        invalid_count = int(
            np.count_nonzero(
                ~np.isfinite(values)
            )
        )

        if invalid_count:
            rows.append({
                "source_file": str(
                    source_file
                ),
                "scope": scope,
                "variable": name,
                "value": np.nan,
                "binary_if_nonnegative_integer": "",
                "N": invalid_count,
                "passes_current_numeric_threshold": False,
            })

    return rows


def cloud_distribution(
    data,
    selected,
    source_file,
):
    values = data["cloud"][
        selected
    ]

    # 单独保留负值、>=1 和非有限值，
    # 不静默删除异常范围。
    edges = np.linspace(
        0.0, 1.0, 21
    )

    finite = values[
        np.isfinite(values)
    ]

    middle = finite[
        (finite >= 0)
        & (finite < 1)
    ]

    counts, _ = np.histogram(
        middle,
        bins=edges,
    )

    rows = []

    for i, count in enumerate(counts):
        rows.append({
            "source_file": str(
                source_file
            ),
            "cloud_group": (
                f"[{edges[i]:.2f}, "
                f"{edges[i + 1]:.2f})"
            ),
            "N": int(count),
        })

    rows.extend([
        {
            "source_file": str(source_file),
            "cloud_group": "<0",
            "N": int(
                np.count_nonzero(
                    finite < 0
                )
            ),
        },
        {
            "source_file": str(source_file),
            "cloud_group": ">=1",
            "N": int(
                np.count_nonzero(
                    finite >= 1
                )
            ),
        },
        {
            "source_file": str(source_file),
            "cloud_group": "nonfinite",
            "N": int(
                np.count_nonzero(
                    ~np.isfinite(values)
                )
            ),
        },
    ])

    return rows


# ============================================================
# 画图
# ============================================================

def draw_panel(
    ax,
    values,
    letter,
    title,
    vmax=100,
):
    image = ax.imshow(
        values,
        origin="lower",
        extent=[
            LON_RANGE[0],
            LON_RANGE[1],
            LAT_RANGE[0],
            LAT_RANGE[1],
        ],
        interpolation="nearest",
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=vmax,
        rasterized=True,
    )

    ax.set_xlim(
        PLOT_EXTENT[:2]
    )
    ax.set_ylim(
        PLOT_EXTENT[2:]
    )

    ax.set_xticks(
        np.arange(
            80, 131, 10
        )
    )
    ax.set_yticks(
        np.arange(
            36, 47, 2
        )
    )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)

    ax.text(
        0.012, 0.95,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        fontweight="normal",
    )

    ax.text(
        0.985, 0.95,
        title,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
    )

    ax.tick_params(
        labelsize=9
    )

    return image


def plot_scenarios(
    occupancy,
    nfiles,
):
    fig, axes = plt.subplots(
        3, 2,
        figsize=(12.4, 7.7),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.92,
        bottom=0.10,
        top=0.98,
        hspace=0.14,
        wspace=0.08,
    )

    image = None

    for i, scenario in enumerate(
        SCENARIOS
    ):
        row, column = divmod(
            i, 2
        )
        ax = axes[
            row, column
        ]

        values = (
            100.0
            * occupancy[scenario]
            / nfiles
        )

        image = draw_panel(
            ax,
            values,
            chr(97 + i),
            TITLES[scenario],
        )

        if row == 2:
            ax.set_xlabel(
                "Longitude (°E)",
                labelpad=3,
            )

        if column == 0:
            ax.set_ylabel(
                "Latitude (°N)",
                labelpad=3,
            )

    fig.canvas.draw()

    bottom = axes[-1, -1].get_position()
    top = axes[0, -1].get_position()

    cax = fig.add_axes([
        0.94,
        bottom.y0,
        0.014,
        top.y1 - bottom.y0,
    ])

    colorbar = fig.colorbar(
        image,
        cax=cax,
        ticks=np.arange(
            0, 101, 20
        ),
    )

    colorbar.set_label(
        "Occupied source files (%)"
    )

    save_figure(
        fig,
        "scenario_comparison",
    )


def plot_restored(
    restored,
    nfiles,
):
    fig, axes = plt.subplots(
        2, 1,
        figsize=(10.8, 5.7),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.90,
        bottom=0.12,
        top=0.98,
        hspace=0.14,
    )

    definitions = [
        (
            "algorithm",
            "Restored after removing algorithm condition",
        ),
        (
            "cloud",
            "Restored after removing cloud condition",
        ),
    ]

    image = None

    for i, (name, title) in enumerate(
        definitions
    ):
        image = draw_panel(
            axes[i],
            (
                100.0
                * restored[name]
                / nfiles
            ),
            chr(97 + i),
            title,
        )

        axes[i].set_ylabel(
            "Latitude (°N)",
            labelpad=3,
        )

    axes[-1].set_xlabel(
        "Longitude (°E)",
        labelpad=3,
    )

    fig.canvas.draw()

    bottom = axes[-1].get_position()
    top = axes[0].get_position()

    cax = fig.add_axes([
        0.925,
        bottom.y0,
        0.015,
        top.y1 - bottom.y0,
    ])

    colorbar = fig.colorbar(
        image,
        cax=cax,
        ticks=np.arange(
            0, 101, 20
        ),
    )

    colorbar.set_label(
        "Source files with restored occupancy (%)"
    )

    save_figure(
        fig,
        "restored_occupancy",
    )


def plot_single_file(
    counts,
    index,
):
    scenarios = [
        "target_valid",
        "algorithm_only",
        "cloud_only",
        "all_qc",
    ]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(10.8, 8.8),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.90,
        bottom=0.08,
        top=0.98,
        hspace=0.12,
    )

    image = None

    for i, scenario in enumerate(
        scenarios
    ):
        values = (
            counts[scenario] > 0
        ).astype(float)

        image = draw_panel(
            axes[i],
            values,
            chr(97 + i),
            TITLES[scenario],
            vmax=1,
        )

        axes[i].set_ylabel(
            "Latitude (°N)",
            labelpad=3,
        )

    axes[-1].set_xlabel(
        "Longitude (°E)",
        labelpad=3,
    )

    fig.canvas.draw()

    bottom = axes[-1].get_position()
    top = axes[0].get_position()

    cax = fig.add_axes([
        0.925,
        bottom.y0,
        0.015,
        top.y1 - bottom.y0,
    ])

    colorbar = fig.colorbar(
        image,
        cax=cax,
        ticks=[0, 1],
    )

    colorbar.ax.set_yticklabels([
        "No", "Yes"
    ])
    colorbar.set_label(
        "At least one accepted pixel center"
    )

    save_figure(
        fig,
        f"source_{index:02d}",
    )


# ============================================================
# 主程序
# ============================================================

def main():
    setup()

    files = get_files()

    (
        longitude,
        latitude,
        nlat,
        nlon,
    ) = make_grid()

    occupancy = {
        scenario: np.zeros(
            (nlat, nlon),
            dtype=np.int32,
        )
        for scenario in SCENARIOS
    }

    restored = {
        "algorithm": np.zeros(
            (nlat, nlon),
            dtype=np.int32,
        ),
        "cloud": np.zeros(
            (nlat, nlon),
            dtype=np.int32,
        ),
    }

    audit_rows = []
    flag_rows = []
    cloud_rows = []
    metadata_records = []

    print("=" * 66)
    print("GEMS 条带归因：算法质量与云量条件")
    print(f"源文件数：{len(files)}")
    print(f"输出目录：{OUTPUT_DIR}")
    print("=" * 66)

    for index, path in enumerate(
        files,
        start=1,
    ):
        print(
            f"\n[{index}/{len(files)}] "
            f"{path.name}"
        )

        data, metadata = (
            read_source(path)
        )

        metadata_records.append({
            "source_file": str(path),
            "metadata": metadata,
        })

        (
            geometry,
            target,
            conditions,
            masks,
        ) = make_masks(data)

        counts = {
            scenario: bin_count(
                data,
                masks[scenario],
                nlat,
                nlon,
            )
            for scenario in SCENARIOS
        }

        occupied = {
            scenario: (
                counts[scenario] > 0
            )
            for scenario in SCENARIOS
        }

        # 不同筛选方案之间应具有子集关系。
        assert np.all(
            ~occupied["all_qc"]
            | occupied["without_algorithm"]
        )
        assert np.all(
            ~occupied["all_qc"]
            | occupied["without_cloud"]
        )

        algorithm_restored = (
            ~occupied["all_qc"]
            & occupied["without_algorithm"]
        )

        cloud_restored = (
            ~occupied["all_qc"]
            & occupied["without_cloud"]
        )

        for scenario in SCENARIOS:
            occupancy[scenario] += (
                occupied[scenario]
            ).astype(np.int32)

        restored["algorithm"] += (
            algorithm_restored
        ).astype(np.int32)

        restored["cloud"] += (
            cloud_restored
        ).astype(np.int32)

        # 源像元诊断范围，与放大图一致。
        roi = (
            geometry
            & (
                data["lon"]
                >= PLOT_EXTENT[0]
            )
            & (
                data["lon"]
                <= PLOT_EXTENT[1]
            )
            & (
                data["lat"]
                >= PLOT_EXTENT[2]
            )
            & (
                data["lat"]
                <= PLOT_EXTENT[3]
            )
        )

        target_roi = (
            target & roi
        )

        # 标识值分布：整个目标范围、北部诊断范围、
        # 以及其他全部条件通过时的算法标识分布。
        scopes = {
            "all_target_valid": target,
            "northern_target_valid": target_roi,
            "northern_other_conditions_pass": (
                masks["without_algorithm"]
                & roi
            ),
        }

        for scope, selected in scopes.items():
            flag_rows.extend(
                flag_distribution(
                    data,
                    selected,
                    path,
                    scope,
                )
            )

        cloud_rows.extend(
            cloud_distribution(
                data,
                target_roi,
                path,
            )
        )

        audit = {
            "source_index": index,
            "source_file": str(path),
            "n_target_pixels": int(
                target.sum()
            ),
            "n_northern_target_pixels": int(
                target_roi.sum()
            ),
            "n_restored_cells_without_algorithm": int(
                algorithm_restored.sum()
            ),
            "n_restored_cells_without_cloud": int(
                cloud_restored.sum()
            ),
        }

        for scenario in SCENARIOS:
            audit[
                f"n_pixels_{scenario}"
            ] = int(
                masks[scenario].sum()
            )

            audit[
                f"n_northern_pixels_{scenario}"
            ] = int(
                (
                    masks[scenario]
                    & roi
                ).sum()
            )

            audit[
                f"n_occupied_cells_{scenario}"
            ] = int(
                occupied[scenario].sum()
            )

        # 两种恢复区域可能重叠：
        # 一个网格中，不同像元可分别受不同条件限制。
        audit[
            "n_cells_restored_in_both_tests"
        ] = int(
            (
                algorithm_restored
                & cloud_restored
            ).sum()
        )

        audit_rows.append(
            audit
        )

        if SAVE_SINGLE_FILE_FIGURES:
            plot_single_file(
                counts,
                index,
            )

        print(
            "移除算法质量条件后恢复网格："
            f"{audit['n_restored_cells_without_algorithm']:,}"
        )
        print(
            "移除云量条件后恢复网格："
            f"{audit['n_restored_cells_without_cloud']:,}"
        )

        # 每处理一个文件保存一次审计和属性。
        save_table(
            pd.DataFrame(audit_rows),
            "file_audit",
        )

        save_json(
            OUTPUT_DIR / (
                f"{STEM}_source_metadata.json"
            ),
            metadata_records,
        )

    # 保存抽样文件顺序，便于对应 source_01 等图。
    save_table(
        pd.DataFrame({
            "source_index": np.arange(
                1, len(files) + 1
            ),
            "source_file": [
                str(path)
                for path in files
            ],
        }),
        "source_inventory",
    )

    flag_table = pd.DataFrame(
        flag_rows
    )

    save_table(
        flag_table,
        "flag_values_by_file",
    )

    # 汇总时仅对计数求和，不对标识值求平均。
    flag_summary = (
        flag_table.groupby(
            [
                "scope",
                "variable",
                "value",
                "binary_if_nonnegative_integer",
                "passes_current_numeric_threshold",
            ],
            dropna=False,
            as_index=False,
        )["N"].sum()
    )

    save_table(
        flag_summary,
        "flag_values_summary",
    )

    save_table(
        pd.DataFrame(cloud_rows),
        "cloud_distribution",
    )

    plot_scenarios(
        occupancy,
        len(files),
    )

    plot_restored(
        restored,
        len(files),
    )

    variables = {
        scenario: (
            (
                "latitude",
                "longitude",
            ),
            (
                100.0
                * occupancy[scenario]
                / len(files)
            ).astype(np.float32),
        )
        for scenario in SCENARIOS
    }

    for name in (
        "algorithm", "cloud"
    ):
        variables[
            f"restored_without_{name}"
        ] = (
            (
                "latitude",
                "longitude",
            ),
            (
                100.0
                * restored[name]
                / len(files)
            ).astype(np.float32),
        )

    dataset = xr.Dataset(
        variables,
        coords={
            "latitude": latitude,
            "longitude": longitude,
        },
        attrs={
            "units": "percent",
            "n_source_files": len(files),
            "description": (
                "Occupancy over sampled source files; "
                "not annual observational coverage"
            ),
            "binning": (
                "Float64 pixel-center binning, "
                "without boundary snapping"
            ),
            "qc_note": (
                "Existing numeric criteria retained. "
                "Diagnostic removal is not a production "
                "quality recommendation."
            ),
            "restored_definition": (
                "All-QC cell empty and corresponding "
                "single-condition-removal cell occupied "
                "in the same source file."
            ),
        },
    )

    dataset.to_netcdf(
        OUTPUT_DIR / (
            f"{STEM}_occupancy.nc"
        ),
        engine="netcdf4",
    )

    save_json(
        OUTPUT_DIR / (
            f"{STEM}_analysis_record.json"
        ),
        {
            "source_files": [
                str(path)
                for path in files
            ],
            "quality_thresholds": QC,
            "scenarios": SCENARIOS,
            "resolution": RESOLUTION,
            "plot_extent": PLOT_EXTENT,
            "flag_interpretation": (
                "No bit meanings inferred; inspect "
                "source attributes and product documentation"
            ),
            "warning": (
                "More restored cells do not establish "
                "better data quality."
            ),
        },
    )

    print("\n" + "=" * 66)
    print("诊断完成。")
    print("优先查看：")
    print(f"{STEM}_scenario_comparison.png")
    print(f"{STEM}_restored_occupancy.png")
    print(f"{STEM}_flag_values_summary.csv")
    print(f"{STEM}_source_metadata.json")
    print("=" * 66)


if __name__ == "__main__":
    main()