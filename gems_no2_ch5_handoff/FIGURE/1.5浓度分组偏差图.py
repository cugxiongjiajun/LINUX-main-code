# -*- coding: utf-8 -*-
"""
GEMS NO2 留出样本：按观测浓度分组的预测偏差

直接在 VSCode 中运行，无需命令行参数。

输入 CSV 必须包含：
    true_value
    predicted_value

日期：
    优先使用 date 列；
    没有 date 列时，从文件名中识别 YYYYMMDD。

输出：
    1. 英文论文图：PNG + PDF
    2. 各浓度组统计 CSV
    3. 文件读取审计 CSV
    4. 总体统计及分析设置 JSON

注意：
    输入浓度单位为 molecules/cm²。
    按真实观测浓度分组，而不是预测浓度。
    不修改、不截断预测值。
    不按前面的产品异常日期排除留出验证样本。
"""

from pathlib import Path
import json
import math
import re

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import (
    FixedLocator,
    LogFormatterMathtext,
)


# ============================================================
# 配置
# ============================================================

YEAR = 2022

# 这里是留出预测 CSV 所在目录，不是填补后 NetCDF 目录。
INPUT_DIR = Path(
    "/home/jjxiong/figure/GEMS_NO2/data/filled_data"
)

OUTPUT_DIR = Path(
    "/home/jjxiong/figure/GEMS_NO2/figure"
)

OUTPUT_STEM = (
    f"GEMS_NO2_{YEAR}_concentration_dependent_bias"
)

# CSV 中的物理浓度除以该数值后参与分组和绘图。
VALUE_SCALE = 1.0e15

# 分组：
# [0,5), [5,10), ... [65,70), [70,+inf)
BIN_WIDTH = 5.0
OVERFLOW_START = 70.0

CHUNK_SIZE = 200_000
DPI = 600

BIAS_COLOR = "#276FBF"
MAE_COLOR = "#D1495B"
BAR_COLOR = "#91B8D4"

# 是否在样本数柱上标注具体数量
ANNOTATE_COUNTS = True

NO2_UNIT = r"$10^{15}$ molecules cm$^{-2}$"


# ============================================================
# 工具函数
# ============================================================

def setup_plotting():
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


def find_prediction_files():
    """
    递归寻找含真实值和预测值的 CSV。
    输入目录应只包含需要评估的同一模型留出结果。
    """
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"输入目录不存在：\n{INPUT_DIR}"
        )

    selected = []
    unreadable = []

    for path in sorted(
        INPUT_DIR.rglob("*.csv")
    ):
        try:
            columns = pd.read_csv(
                path,
                nrows=0,
                encoding="utf-8-sig",
            ).columns
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ) as exc:
            unreadable.append(
                f"{path}: {exc}"
            )
            continue

        if {
            "true_value",
            "predicted_value",
        }.issubset(columns):
            selected.append(path)

    if not selected:
        raise FileNotFoundError(
            "未找到包含 true_value 和 "
            "predicted_value 的 CSV。\n"
            f"搜索目录：{INPUT_DIR}"
        )

    # 防止复制到不同子目录的同名文件被重复累计。
    by_name = {}

    for path in selected:
        by_name.setdefault(
            path.name, []
        ).append(path)

    duplicates = {
        name: paths
        for name, paths in by_name.items()
        if len(paths) > 1
    }

    if duplicates:
        details = "\n".join(
            "\n".join(str(p) for p in paths)
            for paths in duplicates.values()
        )
        raise ValueError(
            "发现同名预测 CSV 位于不同子目录，"
            "请先确认是否是重复副本：\n"
            + details
        )

    if unreadable:
        print(
            f"提示：有 {len(unreadable)} 个 CSV "
            "无法读取表头，未纳入候选。"
        )

    return selected


def filename_date(path):
    match = re.search(
        r"(?<!\d)(20\d{6})(?!\d)",
        path.name,
    )

    if match is None:
        return pd.NaT

    return pd.to_datetime(
        match.group(1),
        format="%Y%m%d",
        errors="coerce",
    )


def read_dates(chunk, path):
    """
    使用 CSV 的 date 列；
    无 date 列时使用文件名日期。
    """
    if "date" in chunk.columns:
        strings = chunk["date"].astype(
            "string"
        ).str.strip()

        # 兼容 20220101.0 形式。
        strings = strings.str.replace(
            r"^(\d{8})\.0$",
            r"\1",
            regex=True,
        )

        return pd.to_datetime(
            strings,
            format="mixed",
            errors="coerce",
        )

    date = filename_date(path)

    if pd.isna(date):
        raise ValueError(
            "CSV 没有 date 列，"
            "且无法从文件名识别 YYYYMMDD：\n"
            f"{path}"
        )

    return pd.Series(
        date,
        index=chunk.index,
    )


def divide_or_nan(numerator, denominator):
    numerator = np.asarray(
        numerator,
        dtype=np.float64,
    )
    denominator = np.asarray(
        denominator,
        dtype=np.float64,
    )

    result = np.full(
        numerator.shape,
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        numerator,
        denominator,
        out=result,
        where=denominator > 0,
    )

    return result


def make_bin_labels(lower_edges):
    labels = []

    for lower in lower_edges[:-1]:
        upper = lower + BIN_WIDTH

        labels.append(
            f"{lower:g}–{upper:g}"
        )

    labels.append(
        f"≥{OVERFLOW_START:g}"
    )

    return labels


def integer_error_ticks(values):
    """
    生成等间隔整数刻度；
    最高和最低边界都明确标注。
    """
    values = np.asarray(
        values,
        dtype=float,
    )
    finite = values[
        np.isfinite(values)
    ]

    if not finite.size:
        return np.array([-1, 0, 1])

    minimum = min(
        float(finite.min()), 0.0
    )
    maximum = max(
        float(finite.max()), 0.0
    )

    span = max(
        maximum - minimum, 1.0
    )
    desired_step = span / 5.0

    candidates = np.array([
        1, 2, 3, 4, 5,
        10, 15, 20, 25,
        50, 100, 200,
        500, 1000,
    ], dtype=float)

    eligible = candidates[
        candidates >= desired_step
    ]

    if eligible.size:
        step = float(eligible[0])
    else:
        step = float(
            math.ceil(
                desired_step / 1000
            ) * 1000
        )

    # 留出适量空间，避免端点标记贴边。
    padding = max(
        span * 0.08,
        step * 0.15,
    )

    lower = (
        math.floor(
            (minimum - padding) / step
        ) * step
        if minimum < 0
        else 0.0
    )

    upper = (
        math.ceil(
            (maximum + padding) / step
        ) * step
    )

    if upper <= lower:
        upper = lower + step

    return np.arange(
        lower,
        upper + step * 0.5,
        step,
    )


def style_axis(ax, letter):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)

    ax.tick_params(
        axis="both",
        pad=3,
    )

    ax.text(
        0.012,
        0.95,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        fontweight="normal",
        zorder=10,
    )


# ============================================================
# 分块读取并统计
# ============================================================

def calculate_statistics(files):
    if VALUE_SCALE <= 0:
        raise ValueError(
            "VALUE_SCALE 必须大于 0。"
        )

    if (
        BIN_WIDTH <= 0
        or OVERFLOW_START <= 0
        or not np.isclose(
            OVERFLOW_START / BIN_WIDTH,
            round(
                OVERFLOW_START / BIN_WIDTH
            ),
        )
    ):
        raise ValueError(
            "OVERFLOW_START 必须是 "
            "BIN_WIDTH 的正整数倍。"
        )

    lower_edges = np.arange(
        0.0,
        OVERFLOW_START
        + BIN_WIDTH * 0.5,
        BIN_WIDTH,
    )

    number_bins = len(lower_edges)

    count = np.zeros(
        number_bins,
        dtype=np.int64,
    )

    sum_observed = np.zeros(
        number_bins,
        dtype=np.float64,
    )
    sum_predicted = np.zeros_like(
        sum_observed
    )
    sum_error = np.zeros_like(
        sum_observed
    )
    sum_absolute_error = np.zeros_like(
        sum_observed
    )
    sum_squared_error = np.zeros_like(
        sum_observed
    )

    # 用于总体 R²。
    total_sum_observed_squared = 0.0

    # 各组包含多少个日期，帮助判断样本集中程度。
    dates_per_bin = [
        set()
        for _ in range(number_bins)
    ]

    file_audit = []

    for file_number, path in enumerate(
        files,
        start=1,
    ):
        audit = {
            "file": str(path),
            "rows_total": 0,
            "rows_year_valid_date": 0,
            "rows_used": 0,
            "rows_invalid_date": 0,
            "rows_other_year": 0,
            "rows_invalid_values_in_year": 0,
            "negative_predictions_used": 0,
        }

        for chunk in pd.read_csv(
            path,
            chunksize=CHUNK_SIZE,
            encoding="utf-8-sig",
        ):
            audit["rows_total"] += len(
                chunk
            )

            dates = read_dates(
                chunk, path
            )

            observed_raw = pd.to_numeric(
                chunk["true_value"],
                errors="coerce",
            ).to_numpy(dtype=np.float64)

            predicted_raw = pd.to_numeric(
                chunk["predicted_value"],
                errors="coerce",
            ).to_numpy(dtype=np.float64)

            date_valid = dates.notna(
            ).to_numpy()

            in_year = (
                dates.dt.year.eq(YEAR)
                .fillna(False)
                .to_numpy(dtype=bool)
            )

            value_valid = (
                np.isfinite(observed_raw)
                & (observed_raw >= 0)
                & np.isfinite(predicted_raw)
            )

            valid = in_year & value_valid

            audit["rows_invalid_date"] += int(
                (~date_valid).sum()
            )
            audit["rows_other_year"] += int(
                (
                    date_valid
                    & ~in_year
                ).sum()
            )
            audit["rows_year_valid_date"] += int(
                in_year.sum()
            )
            audit["rows_invalid_values_in_year"] += int(
                (
                    in_year
                    & ~value_valid
                ).sum()
            )
            audit["rows_used"] += int(
                valid.sum()
            )
            audit["negative_predictions_used"] += int(
                (
                    valid
                    & (predicted_raw < 0)
                ).sum()
            )

            if not valid.any():
                continue

            observed = (
                observed_raw[valid]
                / VALUE_SCALE
            )
            predicted = (
                predicted_raw[valid]
                / VALUE_SCALE
            )

            error = (
                predicted - observed
            )

            # 边界值 5 属于 [5,10)，70 属于 ≥70。
            bin_index = (
                np.searchsorted(
                    lower_edges,
                    observed,
                    side="right",
                ) - 1
            )

            count += np.bincount(
                bin_index,
                minlength=number_bins,
            ).astype(np.int64)

            for accumulator, weights in (
                (
                    sum_observed,
                    observed,
                ),
                (
                    sum_predicted,
                    predicted,
                ),
                (
                    sum_error,
                    error,
                ),
                (
                    sum_absolute_error,
                    np.abs(error),
                ),
                (
                    sum_squared_error,
                    np.square(error),
                ),
            ):
                accumulator += np.bincount(
                    bin_index,
                    weights=weights,
                    minlength=number_bins,
                )

            total_sum_observed_squared += float(
                np.square(
                    observed
                ).sum(dtype=np.float64)
            )

            day_strings = (
                dates.loc[valid]
                .dt.strftime("%Y-%m-%d")
                .to_numpy()
            )

            for b in np.unique(
                bin_index
            ):
                dates_per_bin[b].update(
                    day_strings[
                        bin_index == b
                    ].tolist()
                )

        file_audit.append(audit)

        if (
            file_number % 20 == 0
            or file_number == len(files)
        ):
            print(
                f"已读取 {file_number}/{len(files)} "
                f"个文件；累计有效样本 "
                f"{int(count.sum()):,}"
            )

    total_count = int(count.sum())

    if total_count == 0:
        raise ValueError(
            f"没有找到 {YEAR} 年有效测试样本。"
            "请检查日期格式、输入目录和字段。"
        )

    labels = make_bin_labels(
        lower_edges
    )

    upper_edges = np.concatenate([
        lower_edges[1:],
        [np.inf],
    ])

    table = pd.DataFrame({
        "bin_label": labels,
        "bin_lower": lower_edges,
        "bin_upper": upper_edges,
        "N": count,
        "sample_fraction_percent": (
            count / total_count * 100.0
        ),
        "n_dates": [
            len(values)
            for values in dates_per_bin
        ],
        "mean_observed": divide_or_nan(
            sum_observed,
            count,
        ),
        "mean_predicted": divide_or_nan(
            sum_predicted,
            count,
        ),
        "Bias": divide_or_nan(
            sum_error,
            count,
        ),
        "MAE": divide_or_nan(
            sum_absolute_error,
            count,
        ),
        "RMSE": np.sqrt(
            divide_or_nan(
                sum_squared_error,
                count,
            )
        ),
    })

    total_sse = float(
        sum_squared_error.sum()
    )

    total_sst = (
        total_sum_observed_squared
        - float(
            sum_observed.sum()
        ) ** 2 / total_count
    )

    summary = {
        "year": YEAR,
        "N": total_count,
        "n_prediction_files": len(files),
        "Bias": float(
            sum_error.sum()
            / total_count
        ),
        "MAE": float(
            sum_absolute_error.sum()
            / total_count
        ),
        "RMSE": float(
            math.sqrt(
                total_sse / total_count
            )
        ),
        "R2": (
            float(
                1.0
                - total_sse / total_sst
            )
            if total_sst > 0
            else None
        ),
        "units": (
            "10^15 molecules cm^-2"
        ),
        "input_value_scale": VALUE_SCALE,
        "binning_variable": (
            "Observed NO2 column"
        ),
        "bin_width": BIN_WIDTH,
        "overflow_bin_lower": (
            OVERFLOW_START
        ),
        "bin_intervals": (
            "Left-closed, right-open; "
            "last bin includes all values "
            "at or above overflow threshold"
        ),
        "bias_definition": (
            "Mean(predicted - observed)"
        ),
        "negative_predictions_retained": True,
        "large_errors_retained": True,
        "product_date_exclusions_applied": False,
        "statistics_weighting": (
            "Pooled sample-weighted statistics"
        ),
        "uncertainty_intervals": (
            "Not estimated"
        ),
    }

    return (
        table,
        pd.DataFrame(file_audit),
        summary,
    )


# ============================================================
# 绘图
# ============================================================

def plot_bias_and_counts(
    table,
    summary,
):
    number_bins = len(table)
    x = np.arange(
        number_bins,
        dtype=float,
    )

    counts = table["N"].to_numpy(
        dtype=np.int64
    )

    bias = table["Bias"].to_numpy(
        dtype=float
    )
    mae = table["MAE"].to_numpy(
        dtype=float
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11.0, 6.4),
        sharex=True,
        gridspec_kw={
            "height_ratios": [2.0, 1.0],
            "hspace": 0.09,
        },
    )

    fig.subplots_adjust(
        left=0.095,
        right=0.985,
        bottom=0.19,
        top=0.98,
    )

    ax_error, ax_count = axes

    # ----------------------------
    # (a) Bias 和 MAE
    # ----------------------------

    ax_error.axhline(
        0,
        color="#666666",
        linestyle="--",
        linewidth=0.9,
        zorder=1,
    )

    ax_error.plot(
        x,
        bias,
        color=BIAS_COLOR,
        marker="o",
        markersize=4.5,
        linewidth=1.4,
        label="Bias",
        zorder=4,
    )

    ax_error.plot(
        x,
        mae,
        color=MAE_COLOR,
        marker="s",
        markersize=4.2,
        linewidth=1.4,
        label="MAE",
        zorder=4,
    )

    error_ticks = integer_error_ticks(
        np.concatenate([
            bias,
            mae,
        ])
    )

    ax_error.set_ylim(
        error_ticks[0],
        error_ticks[-1],
    )
    ax_error.set_yticks(
        error_ticks
    )

    ax_error.set_ylabel(
        f"Prediction error ({NO2_UNIT})",
        labelpad=5,
        fontsize=11,
    )

    ax_error.legend(
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=10,
        handlelength=2.3,
        columnspacing=1.5,
    )

    ax_error.text(
        0.985,
        0.055,
        f"Total N = {summary['N']:,}",
        transform=ax_error.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
    )

    ax_error.tick_params(
        axis="x",
        bottom=False,
        labelbottom=False,
    )

    ax_error.grid(
        axis="y",
        color="#D9D9D9",
        linewidth=0.5,
        alpha=0.65,
    )
    ax_error.set_axisbelow(True)

    style_axis(
        ax_error, "a"
    )

    # ----------------------------
    # (b) 样本数
    # ----------------------------

    nonzero = counts > 0

    ax_count.bar(
        x[nonzero],
        counts[nonzero],
        width=0.68,
        color=BAR_COLOR,
        edgecolor="#527995",
        linewidth=0.55,
        zorder=3,
    )

    ax_count.set_yscale(
        "log"
    )

    maximum_count = int(
        counts.max()
    )

    # 给柱上样本数标注留出空间，
    # 最高刻度明确显示为整数次幂。
    maximum_power = max(
        1,
        int(
            math.ceil(
                math.log10(
                    maximum_count * 1.8
                )
            )
        ),
    )

    count_ticks = np.power(
        10.0,
        np.arange(
            0,
            maximum_power + 1,
        ),
    )

    ax_count.set_ylim(
        0.8,
        10.0 ** maximum_power,
    )

    ax_count.yaxis.set_major_locator(
        FixedLocator(
            count_ticks
        )
    )
    ax_count.yaxis.set_major_formatter(
        LogFormatterMathtext(
            base=10
        )
    )

    # 去掉对数轴密集的小刻度。
    ax_count.minorticks_off()

    if ANNOTATE_COUNTS:
        for position, number in zip(
            x,
            counts,
        ):
            if number > 0:
                ax_count.annotate(
                    f"{number:,}",
                    xy=(
                        position,
                        float(number),
                    ),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=0,
                )
            else:
                ax_count.text(
                    position,
                    1.0,
                    "0",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#666666",
                )

    ax_count.set_ylabel(
        "Sample count",
        labelpad=5,
        fontsize=11,
    )

    ax_count.set_xticks(
        x
    )
    ax_count.set_xticklabels(
        table["bin_label"].tolist(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=9,
    )

    # 两端刻度距边框相同。
    ax_count.set_xlim(
        -0.6,
        number_bins - 0.4,
    )

    ax_count.set_xlabel(
        (
            r"Observed NO$_2$ column group "
            f"({NO2_UNIT})"
        ),
        labelpad=5,
        fontsize=11,
    )

    ax_count.grid(
        axis="y",
        color="#D9D9D9",
        linewidth=0.5,
        alpha=0.65,
    )
    ax_count.set_axisbelow(True)

    style_axis(
        ax_count, "b"
    )

    # 图内不放长标题，英文标题可用于论文图注。
    for extension in (
        "png", "pdf"
    ):
        output_path = (
            OUTPUT_DIR
            / f"{OUTPUT_STEM}.{extension}"
        )

        fig.savefig(
            output_path,
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white",
        )

        print(
            f"已保存：{output_path}"
        )

    plt.close(fig)


# ============================================================
# 主程序
# ============================================================

def main():
    setup_plotting()

    print("=" * 66)
    print(
        "GEMS NO2 留出预测："
        "浓度分组 Bias、MAE 与样本数"
    )
    print(f"年份：{YEAR}")
    print(f"输入目录：{INPUT_DIR}")
    print(f"输出目录：{OUTPUT_DIR}")
    print(
        "误差定义：预测值 − 观测值"
    )
    print(
        "统计单位：10^15 molecules cm^-2"
    )
    print("=" * 66)

    files = find_prediction_files()

    print(
        f"找到 {len(files)} 个预测 CSV。"
    )
    print(
        "请确保该目录仅包含需要评估的"
        "同一模型留出预测结果。"
    )

    table, audit, summary = (
        calculate_statistics(files)
    )

    statistics_path = (
        OUTPUT_DIR
        / f"{OUTPUT_STEM}_statistics.csv"
    )

    audit_path = (
        OUTPUT_DIR
        / f"{OUTPUT_STEM}_file_audit.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / f"{OUTPUT_STEM}_summary.json"
    )

    table.to_csv(
        statistics_path,
        index=False,
        encoding="utf-8-sig",
    )

    audit.to_csv(
        audit_path,
        index=False,
        encoding="utf-8-sig",
    )

    write_json(
        summary_path,
        summary,
    )

    plot_bias_and_counts(
        table,
        summary,
    )

    print("\n各浓度组统计：")

    print(
        table[
            [
                "bin_label",
                "N",
                "n_dates",
                "Bias",
                "MAE",
                "RMSE",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print("\n总体统计：")
    print(
        f"N = {summary['N']:,}"
    )
    print(
        f"Bias = {summary['Bias']:.4f}"
    )
    print(
        f"MAE = {summary['MAE']:.4f}"
    )
    print(
        f"RMSE = {summary['RMSE']:.4f}"
    )

    if summary["R2"] is not None:
        print(
            f"R² = {summary['R2']:.4f}"
        )

    print(
        f"\n分组统计：{statistics_path}"
    )
    print(
        f"读取审计：{audit_path}"
    )
    print(
        f"分析记录：{summary_path}"
    )
    print("=" * 66)


if __name__ == "__main__":
    main()