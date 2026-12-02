"""Paper figures from completed CSVs only; no generator fitting."""

import json

import matplotlib

from scripts.paper_style import ARIAL_STYLE, BLUE, METHOD_COLORS, RED

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ["IPF", "GCopula", "Vine", "BayesianNet", "CTGAN", "Transformer"]
LABELS = [
    "IPF",
    "Gaussian\ncopula",
    "Vine",
    "Bayesian\nnetwork",
    "CTGAN",
    "Transformer",
]
COLORS = [METHOD_COLORS[method] for method in METHODS]


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _dots(ax, groups, *, scale=100):
    for x, values in enumerate(groups):
        values = np.asarray(values, float) * scale
        # Deterministic displacement, with each dot representing one replicate.
        jitter = np.linspace(-0.16, 0.16, len(values))
        ax.scatter(x + jitter, values, color=COLORS[x], s=12, alpha=0.65)
        ax.plot([x - 0.25, x + 0.25], [np.mean(values)] * 2, color="black", lw=1.8)
    ax.axhline(0, color=".6", lw=0.7, zorder=0)
    ax.grid(axis="y", alpha=0.2)


@plt.rc_context(
    {
        **ARIAL_STYLE,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
    }
)
def headline(profile, experiment_dir, output_dir):
    frame = pd.read_csv(experiment_dir / f"aggregate_decomposition_{profile}.csv")
    frame = frame[(frame.dataset == "harrow") & (frame.preprocessing == "log")]
    expected = 20 if profile == "paper" else 1
    if any(len(frame[frame.method == method]) != expected for method in METHODS):
        raise ValueError(
            "Headline requires every Harrow log replicate for all six methods"
        )
    permutation = None
    if profile == "paper":
        framing = experiment_dir / "framing"
        permutation_path = framing / "tail_permutation.json"
        permutation = json.loads(permutation_path.read_text())
        if (
            not permutation["marginals_preserved"]
            or not permutation["original_body_unchanged"]
        ):
            raise ValueError(
                "The pairing control must preserve the marginals and original body"
            )
    if permutation is None:
        fig, axes = plt.subplots(1, 3, figsize=(7.09, 3.1), layout="constrained")
    else:
        fig, grid = plt.subplots(2, 2, figsize=(7.09, 5.5), layout="constrained")
        axes = grid.ravel()
    x = np.arange(6)
    for offset, column, label, color in [
        (-0.16, "floor_area_ks", "Floor area", BLUE),
        (0.16, "energy_intensity_ks", "Energy intensity", RED),
    ]:
        means = [frame.loc[frame.method == m, column].mean() for m in METHODS]
        axes[0].bar(x + offset, means, 0.29, label=label, color=color, alpha=0.7)
    axes[0].set_ylabel(r"$\overline{D}_{\mathrm{KS}}$")
    axes[0].legend(frameon=False)
    _dots(
        axes[1], [frame.loc[frame.method == m, "total_contribution"] for m in METHODS]
    )
    axes[1].set_ylabel(r"$E_{\mathrm{tot}}$ (%)")
    body = (
        np.array(
            [frame.loc[frame.method == m, "body_contribution"].mean() for m in METHODS]
        )
        * 100
    )
    tail = (
        np.array(
            [frame.loc[frame.method == m, "tail_contribution"].mean() for m in METHODS]
        )
        * 100
    )
    axes[2].bar(x - 0.16, body, 0.3, label="Body", color=BLUE, alpha=0.7)
    axes[2].bar(x + 0.16, tail, 0.3, label="Upper tail", color=RED, alpha=0.7)
    axes[2].scatter(
        x, body + tail, marker="D", s=18, color="black", label="Net", zorder=3
    )
    axes[2].axhline(0, color=".6", lw=0.7)
    axes[2].set_ylabel("Contribution to total error (pp)")
    axes[2].legend(frameon=False)
    for ax, letter, title in zip(
        axes[:3],
        "abc",
        ["Marginal agreement", "Aggregate error", "Error decomposition"],
        strict=True,
    ):
        ax.set_title(letter, loc="left", fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(x, LABELS, rotation=40, ha="right")
        ax.spines[["top", "right"]].set_visible(False)
    if permutation is not None:
        errors = 100 * np.asarray(permutation["errors"], dtype=float)
        if len(errors) != permutation["repeats"] or not np.isfinite(errors).all():
            raise ValueError("The pairing control requires every saved permutation")
        ax = axes[3]
        counts, _, _ = ax.hist(
            errors, bins=28, color=RED, alpha=0.7, label="Reassigned intensities"
        )
        ax.axvline(0, color=BLUE, lw=1.5, label="Original stock")
        mean_change = 100 * permutation["expected_error"]
        ax.axvline(
            mean_change,
            color=RED,
            ls="--",
            lw=1.2,
            label=f"Mean under reshuffling:\n{mean_change:+.1f}%",
        )
        ax.set(
            xlabel="Change in stock annual energy (%)",
            ylabel="Number of permutations",
            xlim=(-1, max(errors) + 1),
            ylim=(0, max(counts) * 1.5),
        )
        ax.set_title("d", loc="left", fontsize=9, fontweight="bold")
        ax.set_title("Attribute-pairing control", fontsize=9)
        ax.legend(frameon=False, loc="upper right", handlelength=1.2, labelspacing=0.35)
        ax.text(
            0.05,
            0.95,
            "Same values\nDifferent pairings",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
        )
        ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, output_dir / f"headline_harrow_{profile}.pdf")


@plt.rc_context(ARIAL_STYLE)
def targeting(profile, experiment_dir, output_dir):
    frame = pd.read_csv(experiment_dir / f"epc_targeting_{profile}.csv")
    methods = METHODS[:4]
    expected = 20 if profile == "paper" else 1
    if any(
        len(frame[(frame.method == m) & (frame.status == "ok")]) != expected
        for m in methods
    ):
        raise ValueError(
            "EPC targeting figure requires all classical-method replicates"
        )
    if (frame.efg_denominator_status != "ok").any():
        raise ValueError(
            "EPC targeting contains undefined denominators; inspect raw results"
        )
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.1), layout="constrained")
    for ax, letter, column, scale, title, ylabel in [
        (
            axes[0],
            "a",
            "efg_energy_relative_error",
            100,
            "Energy assigned to EPC E/F/G",
            "Group energy error (%)",
        ),
        (
            axes[1],
            "b",
            "efg_share_error_pp",
            1,
            "Share of total energy in EPC E/F/G",
            "Share error (percentage points)",
        ),
    ]:
        _dots(ax, [frame.loc[frame.method == m, column] for m in methods], scale=scale)
        ax.set_xticks(np.arange(4), LABELS[:4])
        ax.set_title(letter, loc="left", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, output_dir / f"epc_targeting_{profile}.pdf")
