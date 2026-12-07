#!/usr/bin/env python
"""
CRPS of the first-year SIA forecasts per regime, ranked as in SIPN South.

One panel per regime of the fit end, with one horizontal bar per hindcast output
(climatology baselines, predictive DMD configs, DAP), sorted from the best (top) to
the worst. All forecasts are single members, so the CRPS of a forecast is its
|SIA error| (10^6 km^2). The bar is its mean (as is usual for the CRPS) or, in a
second figure, its median over all forecast snapshots with lead <= max_lead_days
(configs/hindcast.toml) of all fit ends in the regime. Layout after the last figure
of the SIPN South analyses (https://fmassonn.github.io/sipn-south.github.io/analyses/).

Run scripts/run_hindcast.py first.

Usage:

    python figure_crps_regimes.py
"""

import os
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray as xr

from icedmd import evaluate

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(REPO_DIR, "results")
FIGURE_DIR = os.path.join(REPO_DIR, "figures")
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

# Hindcast outputs, labels and colours (as in figure_regime_summary.py)
OUTPUTS = {
    "climatology-all-prior-years": ("Climatology, all prior years", "#BBBBBB"),
    "climatology-lookback-trend": ("Climatology, 10-yr + trend", "#66CCEE"),
    "rank-5": ("IceDMD", "#4477AA"),
    "rank-5-no-constraints": ("IceDMD, no constraints or initial guess", "#CCBB44"),
    "naive-auto-rank": ("BOPDMD defaults, automatic rank", "#EE6677"),
    "dap": ("DAP", "#228833"),
}


def main():
    with open(os.path.join(CONFIG_DIR, "hindcast.toml"), "rb") as f:
        hindcast = tomllib.load(f)
    regimes = hindcast["regimes"]

    # Regime statistics of the CRPS of a one-member forecast = |SIA error|
    stats = []
    for name in OUTPUTS:
        ds = xr.load_dataset(os.path.join(RESULTS_DIR, f"hindcast.{name}.nc"))
        stats.append(
            evaluate.regime_statistics(
                abs(ds.sia_error), ds.lead_days, regimes, hindcast["max_lead_days"]
            )
        )

    os.makedirs(FIGURE_DIR, exist_ok=True)
    for statistic in ["mean", "median"]:
        # One row per output, one column per regime
        crps = np.array([output_stats[statistic].values for output_stats in stats])
        plot_crps(crps, statistic, regimes, hindcast["max_lead_days"])


def plot_crps(crps, statistic, regimes, max_lead_days):
    """One figure of the CRPS per regime, saved as png and pdf in FIGURE_DIR.

    :param crps: CRPS statistic, (output, regime), outputs in the order of OUTPUTS.
    :param statistic: "mean" or "median", for the title and file name.
    :param regimes: Regimes (names in order).
    :param max_lead_days: Longest lead included, for the title.
    """
    labels = [label for label, _ in OUTPUTS.values()]
    colours = [colour for _, colour in OUTPUTS.values()]
    fig, axes = plt.subplots(
        2, 2, figsize=(7.0, 4.5), sharex=True, layout="constrained"
    )
    for n_regime, (ax, regime) in enumerate(zip(axes.flat, regimes)):
        regime_crps = crps[:, n_regime]
        order = np.argsort(regime_crps)
        y = np.arange(len(order))
        ax.barh(y, regime_crps[order], height=1, color=[colours[i] for i in order])
        # Label each bar to its right; dark text, since the light bar colours are
        # hard to read as text
        for yi, i in zip(y, order):
            ax.text(
                regime_crps[i] + 0.02 * crps.max(),
                yi,
                f"{labels[i]} ({regime_crps[i]:.2f})",
                va="center",
                fontsize=6,
                color="0.2",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
            )
        ax.invert_yaxis()
        ax.set_yticks([])
        ax.grid(visible=False)
        ax.set_title(regime, loc="left")
    # Room to the right of the longest bar for its label
    axes[0, 0].set_xlim(0, 2.0 * crps.max())
    for ax in axes[1]:
        ax.set_xlabel("CRPS = |SIA error| (10$^6$ km$^2$)")
    fig.suptitle(
        f"CRPS of SIA, {statistic} over all forecasts with lead ≤ "
        f"{max_lead_days} days, by regime of the fit end"
    )

    for extension in ["png", "pdf"]:
        output = os.path.join(
            FIGURE_DIR, f"hindcast-regime-crps-{statistic}.{extension}"
        )
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
