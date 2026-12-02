#!/usr/bin/env python
"""Make paper figures from current data and experiment CSVs."""

from __future__ import annotations

import os
import string
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-doppelgen")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.paper_style import ARIAL_STYLE, BLUE, METHOD_COLORS, RED

PAPER_FIG_DIR = REPO_ROOT / "outputs" / "figures"
EXPERIMENT_DIR = REPO_ROOT / "results" / "reference"
METHOD_ORDER = [
    "IPF",
    "GCopula",
    "Vine",
    "BayesianNet",
    "CTGAN",
    "Transformer",
]
PREPROCESSING_ORDER = ["log", "physical"]
PREPROCESSING_COLORS = {
    "log": BLUE,
    "physical": RED,
}
REAL_DATASET_ORDER = ["harrow", "hospitality", "shop", "warehouse"]
REAL_DATASET_LABELS = {
    "harrow": "Harrow",
    "hospitality": "Hospitality",
    "shop": "Shops",
    "warehouse": "Warehouses",
}
CONTROLLED_METRICS = [
    ("mean_ks", "mean KS"),
    ("E_spearman", "Spearman error"),
    ("E_tail_plus", "E_tail_plus"),
]




def _ordered_methods(methods: pd.Series | list[str]) -> list[str]:
    available = list(
        dict.fromkeys(str(method) for method in methods if pd.notna(method))
    )
    ordered = [method for method in METHOD_ORDER if method in available]
    ordered.extend(sorted(method for method in available if method not in ordered))
    return ordered


def _nice_signed_log_cap(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return 1.0
    raw = float(np.nanmax(np.abs(finite)))
    if not np.isfinite(raw) or raw <= 0:
        return 1.0
    exponent = 10.0 ** np.floor(np.log10(raw))
    for multiplier in (1.0, 2.0, 5.0, 10.0):
        cap = multiplier * exponent
        if raw <= cap:
            return float(max(cap, 1.0))
    return float(max(10.0 * exponent, 1.0))


def _signed_percent_formatter(value: float, _pos: int | None = None) -> str:
    if not np.isfinite(value):
        return ""
    if abs(value) < 1e-12:
        return "0"
    percent = 100.0 * value
    if abs(percent) >= 1000.0:
        return f"{percent / 1000.0:+.0f}k%"
    return f"{percent:+.0f}%"






def _compact_axis_formatter(value: float, _pos: int | None = None) -> str:
    if not np.isfinite(value):
        return ""
    if abs(value) >= 10:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}"
    if abs(value) >= 0.1:
        return f"{value:.2f}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _continuation_tick_label(value: float, x_col: str) -> str:
    if x_col == "categorical_share":
        return f"{100.0 * value:.0f}%"
    if abs(value) >= 1000:
        return f"{value / 1000:g}k"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _method_display_label(method: str) -> str:
    labels = {
        "BayesianNet": "BayesNet",
        "GCopula": "G-copula",
    }
    return labels.get(method, method)


def _panel_label(ax: plt.Axes, label: str, *, x: float = -0.1, y: float = 1.08) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        clip_on=False,
    )


def _line_summary(data: pd.DataFrame, *, x_col: str, metric: str) -> pd.DataFrame:
    grouped = (
        data.groupby(["method", x_col], dropna=False)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    grouped["sem"] = grouped["std"] / np.sqrt(grouped["count"].clip(lower=1))
    grouped["sem"] = grouped["sem"].fillna(0.0)
    return grouped


def make_student_t_nu_composite(
    profile: str,
    output_dir: Path = PAPER_FIG_DIR,
    *,
    experiment_dir: Path = EXPERIMENT_DIR,
) -> Path | None:
    """Main-paper composite: fixed-mixture Student-t sweep over tail heaviness."""
    path = experiment_dir / f"student_t_nu_sweep_{profile}.csv"
    if not path.exists():
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(path)
    ok_data = data[data["status"] == "ok"].copy()
    if ok_data.empty or "nu" not in ok_data:
        return None
    ok_data["nu"] = pd.to_numeric(ok_data["nu"], errors="coerce")
    ok_data = ok_data.dropna(subset=["nu"])
    if ok_data.empty:
        return None

    metrics = [
        ("mean_ks", r"$\overline{D}_{\mathrm{KS}}$"),
        ("E_spearman", "Spearman error"),
        ("E_tail_plus", r"$E_{\mathrm{tail}}$"),
    ]
    metrics = [(metric, label) for metric, label in metrics if metric in ok_data]
    if not metrics:
        return None

    nus = sorted(ok_data["nu"].dropna().unique())
    methods = _ordered_methods(ok_data["method"].dropna().unique())
    with plt.rc_context(
        {
            **ARIAL_STYLE,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
        }
    ):
        fig, axes = plt.subplots(
            len(metrics),
            1,
            figsize=(7.09, 5.1),
            squeeze=False,
            sharex=True,
        )
        legend_items = {}
        for row_index, (metric, label) in enumerate(metrics):
            ax = axes[row_index, 0]
            _panel_label(ax, string.ascii_lowercase[row_index], x=-0.10, y=1.045)
            summary = _line_summary(ok_data, x_col="nu", metric=metric)
            ymax_values = []
            for method in methods:
                method_df = summary[summary["method"] == method].sort_values("nu")
                color = METHOD_COLORS.get(method)
                if method_df.empty:
                    (line,) = ax.plot(
                        [],
                        [],
                        label=_method_display_label(method),
                        color=color,
                    )
                    legend_items.setdefault(method, line)
                    continue

                x = method_df["nu"].to_numpy(dtype=float)
                y = method_df["mean"].to_numpy(dtype=float)
                sem = method_df["sem"].to_numpy(dtype=float)
                ymax_values.extend(y[np.isfinite(y)].tolist())
                (line,) = ax.plot(
                    x,
                    y,
                    marker="o",
                    linewidth=1.35,
                    markersize=3.0,
                    markeredgewidth=0.0,
                    label=_method_display_label(method),
                    color=color,
                )
                ax.fill_between(
                    x,
                    np.maximum(0.0, y - sem),
                    y + sem,
                    alpha=0.08,
                    color=color,
                    linewidth=0,
                )
                legend_items.setdefault(method, line)

            finite_y = np.array(ymax_values, dtype=float)
            finite_y = finite_y[np.isfinite(finite_y)]
            ymax = float(np.nanmax(finite_y)) if len(finite_y) else 1.0
            if not np.isfinite(ymax) or ymax <= 0:
                ymax = 1.0
            ax.set_ylim(0.0, 1.15 * ymax)
            if metric == "E_spearman":
                ax.set_ylabel(label, labelpad=5)
            else:
                ax.set_ylabel(label, rotation=0, labelpad=18, va="center")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_formatter(FuncFormatter(_compact_axis_formatter))
            ax.tick_params(axis="both", length=2.2, width=0.45, pad=1.5)
            ax.grid(axis="y", color="0.88", linewidth=0.45)
            ax.grid(axis="x", color="0.94", linewidth=0.35)
            for side in ("top", "right", "left", "bottom"):
                ax.spines[side].set_color("0.45")
                ax.spines[side].set_linewidth(0.45)
            if row_index != len(metrics) - 1:
                ax.tick_params(axis="x", labelbottom=False)

        axes[-1, 0].set_xlabel(r"$\nu$", labelpad=4)
        for ax in axes[:, 0]:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(nus))
            ax.set_xticklabels([f"{nu:g}" for nu in nus])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(min(nus) * 0.96, max(nus) * 1.04)
        if legend_items:
            ordered_handles = [
                legend_items[method]
                for method in METHOD_ORDER
                if method in legend_items
            ]
            ordered_labels = [
                _method_display_label(method)
                for method in METHOD_ORDER
                if method in legend_items
            ]
            fig.legend(
                ordered_handles,
                ordered_labels,
                frameon=False,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.985),
                ncol=len(ordered_handles),
                handlelength=1.25,
                columnspacing=0.75,
                handletextpad=0.35,
                borderaxespad=0.0,
            )
        fig.subplots_adjust(
            left=0.12,
            right=0.985,
            top=0.91,
            bottom=0.10,
            hspace=0.24,
        )

        output = output_dir / f"fig4_student_t_nu_composite_{profile}.pdf"
        fig.savefig(output)
        plt.close(fig)
    return output


def make_real_aggregate(
    profile: str,
    output_dir: Path = PAPER_FIG_DIR,
    *,
    experiment_dir: Path = EXPERIMENT_DIR,
) -> Path | None:
    """Figure 5: real aggregate errors across Harrow and non-domestic subtypes."""
    path = experiment_dir / f"real_aggregate_{profile}.csv"
    if not path.exists():
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(path)
    metrics = [
        ("aggregate_signed_rel_total_error", "Total signed error"),
        ("aggregate_tail_signed_rel_error", "Tail-95 signed error"),
        ("aggregate_peak_rel_error_q", "Annual contribution\nq99.5 error"),
    ]
    missing = [col for col, _ in metrics if col not in data]
    if missing:
        raise ValueError(
            f"{path} is missing real aggregate metric columns {missing}; "
            "regenerate real_aggregate."
        )

    methods = _ordered_methods(data["method"].dropna().unique())
    datasets = [
        dataset
        for dataset in REAL_DATASET_ORDER
        if dataset in set(data["dataset"].dropna().astype(str))
    ]
    datasets.extend(
        sorted(
            dataset
            for dataset in set(data["dataset"].dropna().astype(str))
            if dataset not in datasets
        )
    )
    preprocessings = [
        prep
        for prep in PREPROCESSING_ORDER
        if prep in set(data["preprocessing"].dropna().astype(str))
    ]
    preprocessings.extend(
        sorted(
            prep
            for prep in set(data["preprocessing"].dropna().astype(str))
            if prep not in preprocessings
        )
    )
    if not methods or not datasets or not preprocessings:
        return None

    row_keys = [(dataset, prep) for dataset in datasets for prep in preprocessings]
    row_label_lookup = {**REAL_DATASET_LABELS, "harrow": "Domestic"}
    row_labels = [
        f"{row_label_lookup.get(dataset, dataset)}, {prep}"
        for dataset, prep in row_keys
    ]
    counts = (
        data.groupby(["dataset", "preprocessing", "method"], dropna=False)["status"]
        .agg(ok=lambda s: int((s == "ok").sum()), total="count")
        .reset_index()
    )
    count_lookup = {
        (str(row.dataset), str(row.preprocessing), str(row.method)): (
            int(row.ok),
            int(row.total),
        )
        for row in counts.itertuples(index=False)
    }

    method_labels = {
        "BayesianNet": "BayesNet",
        "GCopula": "G-copula",
    }
    ok_data = data[data["status"] == "ok"].copy()

    with plt.rc_context(ARIAL_STYLE):
        fig, axes = plt.subplots(
            1,
            len(metrics),
            figsize=(7.09, 4.9),
            squeeze=False,
            sharey=True,
        )
        for index, (ax, (metric, title)) in enumerate(
            zip(axes[0], metrics, strict=True)
        ):
            _panel_label(ax, string.ascii_lowercase[index], x=0, y=1.30)
            summary = (
                ok_data.groupby(["dataset", "preprocessing", "method"], dropna=False)[
                    metric
                ]
                .mean()
                .reset_index()
            )
            lookup = {
                (str(row.dataset), str(row.preprocessing), str(row.method)): float(
                    getattr(row, metric)
                )
                for row in summary.itertuples(index=False)
            }
            matrix = np.array(
                [
                    [lookup.get((dataset, prep, method), np.nan) for method in methods]
                    for dataset, prep in row_keys
                ],
                dtype=float,
            )
            cap = _nice_signed_log_cap(matrix)
            cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
                "signed_error",
                ["#2166AC", "#F7F7F7", "#B2182B"],
            )
            cmap.set_bad(color="0.88")
            image = ax.imshow(
                matrix,
                aspect="auto",
                cmap=cmap,
                norm=matplotlib.colors.SymLogNorm(
                    linthresh=0.1,
                    linscale=1.0,
                    vmin=-cap,
                    vmax=cap,
                    base=10,
                ),
            )
            ax.set_title("")
            ax.set_xticks(
                range(len(methods)),
                [method_labels.get(method, method) for method in methods],
                rotation=38,
                ha="right",
                rotation_mode="anchor",
            )
            ax.set_yticks(range(len(row_labels)), row_labels)
            if index:
                ax.tick_params(axis="y", labelleft=False, left=False)
            else:
                ax.tick_params(axis="y", pad=2)
            ax.tick_params(axis="x", length=0, pad=2)
            ax.tick_params(axis="y", length=0)
            ax.set_xticks(np.arange(-0.5, len(methods), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.6)
            ax.tick_params(which="minor", bottom=False, left=False)
            for spine in ax.spines.values():
                spine.set_visible(False)

            for y, (dataset, prep) in enumerate(row_keys):
                for x, method in enumerate(methods):
                    value = matrix[y, x]
                    ok_count, total_count = count_lookup.get(
                        (dataset, prep, method), (0, 0)
                    )
                    if np.isfinite(value) and abs(value) >= 1.0:
                        ax.text(
                            x,
                            y,
                            f"{value:.0%}",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="white",
                        )
                    elif not np.isfinite(value) and total_count:
                        text = "skip" if ok_count == 0 else f"{ok_count}/{total_count}"
                        ax.text(
                            x,
                            y,
                            text,
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="0.35",
                        )

            colorbar_ax = ax.inset_axes([0.06, 1.10, 0.88, 0.035])
            colorbar = fig.colorbar(
                image,
                cax=colorbar_ax,
                orientation="horizontal",
                ticks=[-cap, -0.1, 0.0, 0.1, cap],
            )
            colorbar.ax.xaxis.set_major_formatter(
                FuncFormatter(_signed_percent_formatter)
            )
            colorbar.ax.xaxis.set_ticks_position("bottom")
            colorbar.ax.set_title(title, fontsize=9, pad=4)
            colorbar.ax.tick_params(labelsize=8, length=2, pad=2)
            colorbar.outline.set_linewidth(0.4)

        fig.subplots_adjust(
            left=0.18,
            right=0.98,
            top=0.74,
            bottom=0.17,
            wspace=0.12,
        )
        output = output_dir / f"fig5_real_aggregate_{profile}.pdf"
        fig.savefig(output)
        plt.close(fig)
    return output


def make_student_t_continuations(
    profile: str,
    output_dir: Path = PAPER_FIG_DIR,
    *,
    experiment_dir: Path = EXPERIMENT_DIR,
    metrics: list | None = None,
) -> list[Path]:
    """Preferred controlled Figure 4: n, dimension, and rho continuations."""
    inputs = [
        ("student_t_n_continuation", "effective_n", "Sample size", "n", True),
        ("student_t_dim_continuation", "dim", "Dimension", "d", False),
        (
            "student_t_rho_continuation",
            "rho",
            "Scale-matrix dependence",
            r"$\rho$",
            False,
        ),
    ]
    panel_specs = []
    for experiment, x_col, title, xlabel, log_x in inputs:
        path = experiment_dir / f"{experiment}_{profile}.csv"
        if not path.exists():
            continue
        data = pd.read_csv(path)
        if x_col not in data and x_col == "effective_n" and "n_samples" in data:
            x_col = "n_samples"
        if x_col not in data:
            continue
        if "dataset" in data:
            data = data[data["dataset"] == "student_t"].copy()
        else:
            data = data.copy()
        data[x_col] = pd.to_numeric(data[x_col], errors="coerce")
        data["nu"] = pd.to_numeric(data["nu"], errors="coerce")
        data = data.dropna(subset=[x_col, "nu"])
        if not data.empty:
            panel_specs.append(
                {
                    "data": data,
                    "x_col": x_col,
                    "title": title,
                    "xlabel": xlabel,
                    "log_x": log_x,
                }
            )
    if not panel_specs:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    nus = sorted(
        {
            float(nu)
            for spec in panel_specs
            for nu in spec["data"]["nu"].dropna().unique()
        }
    )
    metric_display = {
        "mean_ks": "mean KS",
        "E_corr": "Pearson error",
        "E_spearman": "Spearman error",
        "E_tail_plus": "E_tail",
    }
    outputs = []
    with plt.rc_context(
        {
            "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        for metric, metric_label in CONTROLLED_METRICS if metrics is None else metrics:
            if not any(metric in spec["data"].columns for spec in panel_specs):
                continue

            row_limits = []
            for nu in nus:
                y_values = []
                for spec in panel_specs:
                    subset = spec["data"][np.isclose(spec["data"]["nu"], nu)]
                    ok_subset = subset[subset["status"] == "ok"].copy()
                    summary = _line_summary(
                        ok_subset, x_col=spec["x_col"], metric=metric
                    )
                    if not summary.empty:
                        y_values.extend(summary["mean"].tolist())
                finite_y = np.array(y_values, dtype=float)
                finite_y = finite_y[np.isfinite(finite_y)]
                ymax = float(np.nanmax(finite_y)) if len(finite_y) else 1.0
                if not np.isfinite(ymax) or ymax <= 0:
                    ymax = 1.0
                row_limits.append((0.0, 1.15 * ymax))

            fig, axes = plt.subplots(
                len(nus),
                len(panel_specs),
                figsize=(7.09, 5.75),
                squeeze=False,
            )
            legend_items = {}
            for row_index, nu in enumerate(nus):
                for col_index, spec in enumerate(panel_specs):
                    ax = axes[row_index, col_index]
                    panel_index = row_index * len(panel_specs) + col_index
                    _panel_label(
                        ax,
                        string.ascii_lowercase[panel_index],
                        x=-0.14,
                        y=1.045,
                    )
                    data = spec["data"]
                    x_col = spec["x_col"]
                    if metric not in data:
                        ax.set_axis_off()
                        continue
                    subset = data[np.isclose(data["nu"], nu)]
                    ok_subset = subset[subset["status"] == "ok"].copy()
                    summary = _line_summary(ok_subset, x_col=x_col, metric=metric)
                    methods = _ordered_methods(subset["method"].dropna().unique())
                    for method in methods:
                        method_df = summary[summary["method"] == method].sort_values(
                            x_col
                        )
                        color = METHOD_COLORS.get(method)
                        if not method_df.empty:
                            x = method_df[x_col].to_numpy(dtype=float)
                            y = method_df["mean"].to_numpy(dtype=float)
                            sem = method_df["sem"].to_numpy(dtype=float)
                            (line,) = ax.plot(
                                x,
                                y,
                                marker="o",
                                linewidth=1.25,
                                markersize=2.8,
                                markeredgewidth=0.0,
                                label=_method_display_label(method),
                                color=color,
                            )
                            ax.fill_between(
                                x,
                                np.maximum(0.0, y - sem),
                                y + sem,
                                alpha=0.08,
                                color=color,
                                linewidth=0,
                            )
                        else:
                            (line,) = ax.plot(
                                [],
                                [],
                                label=_method_display_label(method),
                                color=color,
                            )
                        legend_items.setdefault(method, line)

                        method_raw = subset[subset["method"] == method]
                        status_summary = (
                            method_raw.groupby(x_col, dropna=False)["status"]
                            .agg(ok=lambda s: int((s == "ok").sum()), total="count")
                            .reset_index()
                        )
                        skipped_x = status_summary.loc[
                            status_summary["ok"] < status_summary["total"], x_col
                        ]
                        if not skipped_x.empty:
                            y0, y1 = row_limits[row_index]
                            yskip = y0 + 0.045 * (y1 - y0)
                            ax.scatter(
                                skipped_x,
                                [yskip] * len(skipped_x),
                                marker="x",
                                color="0.42",
                                s=13,
                                linewidths=0.8,
                                zorder=4,
                            )

                    ticks = sorted(
                        pd.to_numeric(subset[x_col], errors="coerce").dropna().unique()
                    )
                    if spec["log_x"]:
                        ax.set_xscale("log")
                    ax.set_xticks(ticks)
                    ax.set_xticklabels(
                        [_continuation_tick_label(float(tick), x_col) for tick in ticks]
                    )
                    if row_index != len(nus) - 1:
                        ax.tick_params(axis="x", labelbottom=False)
                    else:
                        ax.set_xlabel(spec["xlabel"], labelpad=2)

                    if row_index == 0:
                        ax.set_title(spec["title"], pad=3)
                    if col_index == 0:
                        ax.text(
                            -0.20,
                            0.5,
                            rf"$\nu={nu:g}$",
                            transform=ax.transAxes,
                            ha="right",
                            va="center",
                            fontsize=7,
                        )

                    ax.set_ylim(*row_limits[row_index])
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                    ax.yaxis.set_major_formatter(FuncFormatter(_compact_axis_formatter))
                    ax.tick_params(axis="both", length=2.2, width=0.45, pad=1.5)
                    ax.grid(axis="y", color="0.88", linewidth=0.45)
                    ax.grid(axis="x", color="0.94", linewidth=0.35)
                    for side in ("top", "right", "left", "bottom"):
                        ax.spines[side].set_color("0.45")
                        ax.spines[side].set_linewidth(0.45)

            if legend_items:
                ordered_handles = [
                    legend_items[method]
                    for method in METHOD_ORDER
                    if method in legend_items
                ]
                ordered_labels = [
                    _method_display_label(method)
                    for method in METHOD_ORDER
                    if method in legend_items
                ]
                fig.legend(
                    ordered_handles,
                    ordered_labels,
                    frameon=False,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 0.985),
                    ncol=len(ordered_handles),
                    handlelength=1.25,
                    columnspacing=0.75,
                    handletextpad=0.35,
                    borderaxespad=0.0,
                )
            fig.text(
                0.012,
                0.5,
                metric_display.get(metric, metric_label),
                rotation=90,
                ha="center",
                va="center",
                fontsize=8,
            )
            fig.subplots_adjust(
                left=0.12,
                right=0.995,
                top=0.88,
                bottom=0.105,
                wspace=0.24,
                hspace=0.25,
            )
            output = output_dir / f"fig4_student_t_continuations_{metric}_{profile}.pdf"
            fig.savefig(output)
            plt.close(fig)
            outputs.append(output)
    return outputs
