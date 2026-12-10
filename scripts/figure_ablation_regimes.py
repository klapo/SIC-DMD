#!/usr/bin/env python
"""
DMD ablation study: first-year MAE and |SIA error| per regime.

Two panels, one per error, as in figure_regime_summary.py. For every DMD variant of
the ablation study (configs/dmd-ablation.toml, plus the main model rank-5) and the
all-prior-years climatology as reference, and every regime of the fit end: the
median as a filled marker with the interquartile range as a bar, and the mean as an
open marker. All forecast snapshots with lead <= max_lead_days
(configs/hindcast.toml) of all fit ends in a regime are pooled.

The colour gives the rank of the DMD, the line style of the bar whether the fit has
eigenvalue constraints (solid) or not (dashed). The rank-5 and rank-4 fits without
constraints have no initial guess either. The rank-4 fits are on zero-mean data.

Run scripts/run_hindcast.py first, with `run_ablation = true` in
configs/hindcast.toml.

Usage:

    python figure_ablation_regimes.py
"""

import os
import tomllib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray as xr

from icedmd import evaluate

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIGURE_DIR = os.path.join(REPO_DIR, "figures")
RESULTS_DIR = os.path.join(REPO_DIR, "results")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")

# Set the plot style from the seaborn library
sns.set_style("whitegrid")
context = "paper"
sns.set_context(context, font_scale=0.8)

# Tol bright color scheme reordered to put my favorite colors first
tol_bright_reorder = [
    "#4477AA",
    "#CCBB44",
    "#EE6677",
    "#228833",
    "#66CCEE",
    "#AA3377",
    "#BBBBBB",
]
sns.set_palette(sns.color_palette(tol_bright_reorder))

# Dashes for the fits without constraints; the gaps are short (1.5 pt), so that a bar
# ending in a gap still shows its full length
DASHED = (0, (2, 1))

# Hindcast outputs, legend labels, colours and line styles, in plotting order
OUTPUTS = {
    "climatology-all-prior-years": ("Climatology, all prior years", "#BBBBBB", "-"),
    "rank-5": ("Rank 5 (IceDMD)", "#4477AA", "-"),
    "rank-5-no-constraints": ("Rank 5, no constraints", "#4477AA", DASHED),
    "rank-4": ("Rank 4 (zero mean)", "#CCBB44", "-"),
    "rank-4-no-constraints": ("Rank 4, no constraints", "#CCBB44", DASHED),
    "auto-rank-constraints": ("Automatic rank, stable", "#EE6677", "-"),
    "naive-auto-rank": ("Automatic rank, no constraints", "#EE6677", DASHED),
}


def main():
    with open(os.path.join(CONFIG_DIR, "hindcast.toml"), "rb") as f:
        hindcast = tomllib.load(f)
    regimes = hindcast["regimes"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True)
    x = np.arange(len(regimes))
    width = 0.8 / len(OUTPUTS)

    for n_out, (name, (_, colour, style)) in enumerate(OUTPUTS.items()):
        ds = xr.load_dataset(os.path.join(RESULTS_DIR, f"hindcast.{name}.nc"))
        errors = {"mae": 100 * ds.mae, "sia": abs(ds.sia_error)}
        offset = (n_out - (len(OUTPUTS) - 1) / 2) * width
        for ax, metric in zip(axes, ["mae", "sia"]):
            stats = evaluate.regime_statistics(
                errors[metric], ds.lead_days, regimes, hindcast["max_lead_days"]
            )
            ax.vlines(
                x + offset,
                stats["q25"],
                stats["q75"],
                color=colour,
                linewidth=1.5,
                linestyle=style,
            )
            ax.plot(x + offset, stats["median"], "o", color=colour, markersize=4)
            ax.plot(
                x + offset,
                stats["mean"],
                "D",
                markerfacecolor="white",
                markeredgecolor=colour,
                markersize=3.5,
            )

    axes[0].set_ylabel("MAE (percentage points)")
    axes[1].set_ylabel("|SIA error| (10$^6$ km$^2$)")
    axes[0].set_title("(a) Sea ice concentration", loc="left")
    axes[1].set_title("(b) Sea ice area", loc="left")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(list(regimes))
        ax.set_xlabel("Regime of the fit end")
        # Log scale: the errors of the variants differ by up to a factor of 10
        ax.set_yscale("log")
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", which="minor", linewidth=0.4, alpha=0.5)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    # Plain tick labels, set after the log scale so they are not replaced
    axes[0].set_yticks([5, 10, 20, 40], labels=["5", "10", "20", "40"])
    axes[1].set_yticks(
        [0.1, 0.2, 0.5, 1, 2, 5], labels=["0.1", "0.2", "0.5", "1", "2", "5"]
    )

    # Legend, filled column by column: the reference and the meaning of the markers,
    # the fits with constraints, the fits without
    models = {
        name: plt.Line2D(
            [], [], color=colour, marker="o", markersize=4, linestyle=style, label=label
        )
        for name, (label, colour, style) in OUTPUTS.items()
    }
    handles = [
        models["climatology-all-prior-years"],
        plt.Line2D(
            [],
            [],
            color="0.3",
            marker="o",
            markersize=4,
            linestyle="-",
            label="Median and interquartile range",
        ),
        plt.Line2D(
            [],
            [],
            color="0.3",
            marker="D",
            markerfacecolor="white",
            markersize=3.5,
            linestyle="none",
            label="Mean",
        ),
        models["rank-5"],
        models["rank-4"],
        models["auto-rank-constraints"],
        models["rank-5-no-constraints"],
        models["rank-4-no-constraints"],
        models["naive-auto-rank"],
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        handlelength=3,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.suptitle(
        f"DMD ablation: first-year forecast errors (lead ≤ "
        f"{hindcast['max_lead_days']} days), 125 quarterly fit ends",
        y=1.0,
    )
    fig.tight_layout()

    os.makedirs(FIGURE_DIR, exist_ok=True)
    for extension in ["png", "pdf"]:
        output = os.path.join(FIGURE_DIR, f"hindcast-ablation.{extension}")
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)


if __name__ == "__main__":
    main()
