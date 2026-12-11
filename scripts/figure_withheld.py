#!/usr/bin/env python
"""
Figures of the withheld validation.

1. withheld-first-forecast: the forecast from the record end (first fit end), MAE and
   |SIA error| by lead, one line per method.
2. withheld-regimes: the regime summary of the hindcast (figure_regime_summary.py)
   with the withheld period as a fifth regime, which pools all forecasts of
   scripts/run_withheld.py. Median as a filled marker, interquartile range as a bar,
   mean as an open marker.
3. withheld-summary: the withheld period of figure 2 on its own, one row per method
   (shown in the README).

Only the scored snapshots are used (`scored` in the outputs of run_withheld.py). With
`dry_run = true` in configs/withheld.toml, the dry-run results are shown instead and
the figures go to figures/dry-run/.

Run scripts/run_hindcast.py and scripts/run_withheld.py first.

Usage:

    python figure_withheld.py
"""

import os
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

# Outputs, legend labels and colours, in plotting order (as figure_regime_summary.py)
OUTPUTS = {
    "climatology-all-prior-years": ("Climatology, all prior years", "#BBBBBB"),
    "climatology-lookback-trend": ("Climatology, 10-yr + trend", "#66CCEE"),
    "rank-5": ("IceDMD (rank 5)", "#4477AA"),
    "rank-4": ("IceDMD (rank 4)", "#CCBB44"),
    "dap": ("DAP", "#228833"),
}


def main():
    # Read the settings and pick the folders of the withheld or the dry-run results
    with open(os.path.join(CONFIG_DIR, "hindcast.toml"), "rb") as f:
        hindcast = tomllib.load(f)
    with open(os.path.join(CONFIG_DIR, "withheld.toml"), "rb") as f:
        dry_run = tomllib.load(f)["dry_run"]
    results_dir = os.path.join(RESULTS_DIR, "dry-run") if dry_run else RESULTS_DIR
    figure_dir = os.path.join(FIGURE_DIR, "dry-run") if dry_run else FIGURE_DIR
    os.makedirs(figure_dir, exist_ok=True)

    # Load the withheld and the hindcast results of every method
    withheld_results = {
        name: xr.load_dataset(os.path.join(results_dir, f"withheld.{name}.nc"))
        for name in OUTPUTS
    }
    hindcast_results = {
        name: xr.load_dataset(os.path.join(RESULTS_DIR, f"hindcast.{name}.nc"))
        for name in OUTPUTS
    }

    # Make both figures and save them as png and pdf
    figures = {
        "withheld-first-forecast": plot_first_forecast(withheld_results, dry_run),
        "withheld-regimes": plot_regimes(
            hindcast_results, withheld_results, hindcast, dry_run
        ),
        "withheld-summary": plot_summary(
            withheld_results, hindcast["max_lead_days"], dry_run
        ),
    }
    for name, fig in figures.items():
        for extension in ["png", "pdf"]:
            output = os.path.join(figure_dir, f"{name}.{extension}")
            fig.savefig(output, dpi=300, bbox_inches="tight")
            print(output)


def plot_first_forecast(withheld_results, dry_run):
    """MAE and |SIA error| by lead of the forecast from the first fit end.

    :param withheld_results: Dict of output name -> Dataset of run_withheld.py.
    :param dry_run: Whether the results are from a dry run, for the title.
    :return: The figure.
    """
    # Plot the errors of the scored snapshots by lead, one line per method
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
    for name, (label, colour) in OUTPUTS.items():
        first = withheld_results[name].isel(fit_end=0)
        for ax, errors in zip(axes, [100 * first.mae, abs(first.sia_error)]):
            ax.plot(
                first.lead_days.where(first.scored),
                errors.where(first.scored),
                color=colour,
                linewidth=1.2,
                marker="o",
                markersize=2.5,
                label=label,
            )

    # Label the axes and add the shared legend and the title
    axes[0].set_ylabel("MAE (percentage points)")
    axes[1].set_ylabel("|SIA error| (10$^6$ km$^2$)")
    axes[0].set_title("(a) Sea ice concentration", loc="left")
    axes[1].set_title("(b) Sea ice area", loc="left")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("Lead (days)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
    )
    fit_end = pd.Timestamp(first.fit_end.values)
    title = f"Forecast from {fit_end:%Y-%m-%d}"
    fig.suptitle(f"{title} (dry run)" if dry_run else title, y=1.0)
    fig.tight_layout()
    return fig


def plot_regimes(hindcast_results, withheld_results, hindcast, dry_run):
    """The regime summary of the hindcast, with the withheld period added.

    :param hindcast_results: Dict of output name -> Dataset of run_hindcast.py.
    :param withheld_results: Dict of output name -> Dataset of run_withheld.py.
    :param hindcast: Hindcast settings (configs/hindcast.toml).
    :param dry_run: Whether the withheld results are from a dry run, for the labels.
    :return: The figure.
    """
    # Add the withheld period to the hindcast regimes and set up the axes
    new_regime = "dry run" if dry_run else "withheld"
    regimes = [*hindcast["regimes"], new_regime]
    max_lead_days = hindcast["max_lead_days"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True)
    x = np.arange(len(regimes))
    width = 0.8 / len(OUTPUTS)

    # Plot the error statistics per regime, with the methods side by side
    for n_out, (name, (label, colour)) in enumerate(OUTPUTS.items()):
        offset = (n_out - (len(OUTPUTS) - 1) / 2) * width
        old, new = hindcast_results[name], withheld_results[name]
        for ax, metric in zip(axes, ["mae", "sia"]):
            old_errors = {"mae": 100 * old.mae, "sia": abs(old.sia_error)}[metric]
            new_errors = {"mae": 100 * new.mae, "sia": abs(new.sia_error)}[metric]
            stats = pd.concat(
                [
                    evaluate.regime_statistics(
                        old_errors, old.lead_days, hindcast["regimes"], max_lead_days
                    ),
                    # All forecasts of the withheld period, scored snapshots only
                    evaluate.regime_statistics(
                        new_errors.where(new.scored),
                        new.lead_days,
                        {new_regime: ["1989-01-01", "2100-01-01"]},
                        max_lead_days,
                    ),
                ]
            )
            ax.vlines(
                x + offset, stats["q25"], stats["q75"], color=colour, linewidth=1.5
            )
            ax.plot(
                x + offset,
                stats["median"],
                "o",
                color=colour,
                markersize=4,
                label=label,
            )
            ax.plot(
                x + offset,
                stats["mean"],
                "D",
                markerfacecolor="white",
                markeredgecolor=colour,
                markersize=3.5,
            )

    # Label the axes
    axes[0].set_ylabel("MAE (percentage points)")
    axes[1].set_ylabel("|SIA error| (10$^6$ km$^2$)")
    axes[0].set_title("(a) Sea ice concentration", loc="left")
    axes[1].set_title("(b) Sea ice area", loc="left")
    # The MAE axis covers only the data range; the |SIA error| axis starts at 0
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(regimes)
        ax.set_xlabel("Regime of the fit end")
        ax.grid(axis="x", visible=False)
        # Separates the withheld period from the hindcast regimes
        ax.axvline(x[-1] - 0.5, color="0.5", linestyle=":", linewidth=0.8)

    # Legend: models, plus the meaning of the markers
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [
        plt.Line2D([], [], color="0.3", marker="o", markersize=4, linestyle="-"),
        plt.Line2D(
            [],
            [],
            color="0.3",
            marker="D",
            markerfacecolor="white",
            markersize=3.5,
            linestyle="none",
        ),
    ]
    labels += ["Median and interquartile range", "Mean"]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.12),
    )
    n_old, n_new = old.fit_end.size, new.fit_end.size
    fig.suptitle(
        f"First-year forecast errors (lead ≤ {max_lead_days} days): {n_old} fit ends "
        f"in the hindcast, {n_new} in the {new_regime}{'' if dry_run else ' period'}",
        y=1.0,
    )
    fig.tight_layout()
    return fig


def plot_summary(withheld_results, max_lead_days, dry_run):
    """Error statistics of the withheld period, pooled over all forecasts.

    :param withheld_results: Dict of output name -> Dataset of run_withheld.py.
    :param max_lead_days: Longest lead to include.
    :param dry_run: Whether the results are from a dry run, for the title.
    :return: The figure.
    """
    # Plot the statistics of the scored snapshots, one row per method
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for row, (name, (_, colour)) in enumerate(OUTPUTS.items()):
        result = withheld_results[name]
        for ax, errors in zip(axes, [100 * result.mae, abs(result.sia_error)]):
            stats = evaluate.regime_statistics(
                errors.where(result.scored),
                result.lead_days,
                {"all": ["1989-01-01", "2100-01-01"]},
                max_lead_days,
            ).loc["all"]
            ax.hlines(row, stats["q25"], stats["q75"], color=colour, linewidth=2)
            ax.plot(stats["median"], row, "o", color=colour, markersize=5.5)
            ax.plot(
                stats["mean"],
                row,
                "D",
                markerfacecolor="white",
                markeredgecolor=colour,
                markersize=4,
            )

    # Label the axes, with the first method at the top
    axes[0].set_yticks(range(len(OUTPUTS)), [label for label, _ in OUTPUTS.values()])
    axes[0].set_ylim(len(OUTPUTS) - 0.5, -0.5)
    axes[0].set_xlabel("MAE (percentage points)")
    axes[1].set_xlabel("|SIA error| (10$^6$ km$^2$)")
    axes[0].set_title("(a) Sea ice concentration", loc="left")
    axes[1].set_title("(b) Sea ice area", loc="left")
    for ax in axes:
        ax.set_xlim(left=0)
        ax.grid(axis="y", visible=False)

    # Legend: the meaning of the markers
    handles = [
        plt.Line2D([], [], color="0.3", marker="o", markersize=5.5, linewidth=2),
        plt.Line2D(
            [],
            [],
            color="0.3",
            marker="D",
            markerfacecolor="white",
            markersize=4,
            linestyle="none",
        ),
    ]
    fig.legend(
        handles,
        ["Median and interquartile range", "Mean"],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.03),
    )
    period = "dry run" if dry_run else "withheld period"
    fig.suptitle(
        f"First-year forecast errors (lead ≤ {max_lead_days} days): "
        f"{result.fit_end.size} forecasts in the {period}",
        y=1.0,
    )
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    main()
