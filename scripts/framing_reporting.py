"""Fit-free figures and TeX fragments for the focused paper framing."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.framing import METHODS
from scripts.paper_style import ARIAL_STYLE, BLUE, METHOD_COLORS, RED

DISPLAY = {
    "IPF": "IPF",
    "GCopula": "Gaussian copula",
    "Vine": "Vine copula",
    "BayesianNet": "Bayesian network",
}


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def concentration_figure(output, figures, *, include_pairing=True):
    curves = pd.read_csv(output / "concentration_curves.csv")
    concentration = pd.read_csv(output / "concentration_summary.csv")
    with plt.rc_context(ARIAL_STYLE):
        fig, ax = plt.subplots(figsize=(7.09, 3.25), layout="constrained")
        for key, label, color in [
            ("harrow_area", "Harrow floor area", BLUE),
            ("harrow", "Harrow annual energy", RED),
            ("hospitality", "Hospitality floor area", "#2f9c67"),
            ("shop", "Shop floor area", "#f28e2b"),
            ("warehouse", "Warehouse floor area", "#5f6caf"),
        ]:
            group = curves[curves.dataset == key]
            ax.plot(
                group["rank"] / group.n, group.share, label=label, color=color, lw=1.3
            )
        ax.plot([0, 1], [0, 1], ls="--", color=".7", lw=0.8)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Share of premises, largest contributions first",
            ylabel="Share of total energy or floor area",
        )
        ax.legend(frameon=False, loc="lower right")
        tail_share = concentration.loc[
            concentration.dataset == "harrow", "full_tail_share"
        ].iloc[0]
        ax.axvline(0.05, color=".75", ls=":", lw=0.8)
        ax.scatter([0.05], [tail_share], color=RED, s=24, zorder=3)
        ax.annotate(
            f"Top 5% of Harrow energy contributors:\n{100 * tail_share:.1f}% of estimated annual energy",
            xy=(0.05, tail_share),
            xytext=(0.21, 0.36),
            color=RED,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.95, "pad": 2},
            arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.8},
        )
        ax.spines[["top", "right"]].set_visible(False)
        save(fig, figures / "fig1_tail_dominance.pdf")

    if not include_pairing:
        return

    # Retain a standalone reporting artifact; the main paper uses headline panel d.
    permutation = json.loads((output / "tail_permutation.json").read_text())
    fig, ax = plt.subplots(figsize=(6.1, 3.0), layout="constrained")
    errors = 100 * np.asarray(permutation["errors"])
    ax.hist(
        errors, bins=28, color=RED, alpha=0.8, label="After exchanging intensity values"
    )
    ax.axvline(0, color=BLUE, lw=1.5, label="Original building records")
    ax.axvline(
        100 * permutation["expected_error"],
        color=RED,
        ls="--",
        lw=1.2,
        label=f"Mean under reshuffling: {100 * permutation['expected_error']:+.1f}%",
    )
    ax.set(
        xlabel="Change in the stock's estimated annual energy (%)",
        ylabel="Number of permutations",
        xlim=(-1, max(errors) + 1),
    )
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.text(
        0.04,
        0.95,
        "Same floor areas\nSame intensity values\nDifferent pairings",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    save(fig, figures / "tail_pairing_control_paper.pdf")


@plt.rc_context(ARIAL_STYLE)
def audit_figure(output, figures):
    scores = pd.read_csv(output / "audit_scores.csv")
    if len(scores) != 80 or any(len(scores[scores.method == m]) != 20 for m in METHODS):
        raise ValueError("Final relationship figure requires all 80 audit scores")
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.65), layout="constrained")
    for ax, letter, metric, title, ylabel in [
        (
            axes[0],
            "a",
            "geometry_conditional_ks",
            "Area–volume relationship",
            "Weighted conditional KS",
        ),
        (
            axes[1],
            "b",
            "joint_tv",
            "EPC–heating–area combinations",
            "Joint total-variation distance",
        ),
    ]:
        for i, method in enumerate(METHODS):
            values = scores.loc[scores.method == method, metric].to_numpy()
            ax.scatter(
                i + np.linspace(-0.16, 0.16, len(values)),
                values,
                s=13,
                alpha=0.65,
                color=METHOD_COLORS[method],
                marker="o",
                edgecolors="none",
            )
            ax.plot([i - 0.23, i + 0.23], [values.mean()] * 2, color="black", lw=1.7)
        ax.set_xticks(range(4), [DISPLAY[m].replace(" ", "\n") for m in METHODS])
        ax.set_title(letter, loc="left", fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    save(fig, figures / "classical_relationships_paper.pdf")
