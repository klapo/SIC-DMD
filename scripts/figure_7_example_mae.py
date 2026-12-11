#!/usr/bin/env python
"""
Figure 7: concentration error of the example forecast at full resolution.

Daily MAE over the masked cells (percentage points) of IceDMD (without and with
bagging; the bagged line is the ensemble mean), DAP and both backward-looking
climatologies, over the one-year forecast from the example fit end. The map dates of
Figure 8 are marked.

Run scripts/run_example.py first.

Usage:

    python figure_7_example_mae.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import tomllib
import xarray as xr

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EXAMPLE_RESULTS = os.path.join(REPO_DIR, "results", "example-2022-12-01.nc")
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

# Forecasts, legend labels, colours and line styles (as in the regime figure)
FORECASTS = {
    "climatology_all_prior_years": ("Climatology, all prior years", "#BBBBBB", "-"),
    "climatology_lookback_trend": ("Climatology, 10-yr + trend", "#66CCEE", "-"),
    "dap": ("DAP", "#228833", "-"),
    "icedmd": ("IceDMD", "#4477AA", "-"),
    "icedmd_bagging": ("IceDMD with bagging (ensemble mean)", "#4477AA", "--"),
}


def main():
    result = xr.load_dataset(EXAMPLE_RESULTS)
    with open(os.path.join(CONFIG_DIR, "example.toml"), "rb") as f:
        example = tomllib.load(f)
    forecast_time = result.forecast_time.values

    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for name, (label, colour, style) in FORECASTS.items():
        ax.plot(
            forecast_time,
            100 * result[f"{name}_mae"],
            color=colour,
            linestyle=style,
            linewidth=1.2,
            label=label,
        )
    for date in example["map_dates"]:
        ax.axvline(pd.Timestamp(date), color="0.5", linestyle=":", linewidth=0.8)

    ax.set_ylabel("MAE (percentage points)")
    ax.set_xlim(forecast_time[0], forecast_time[-1])
    ax.set_ylim(bottom=0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False,
        fontsize=7,
    )
    fig.tight_layout()

    os.makedirs(FIGURE_DIR, exist_ok=True)
    for extension in ["png", "pdf"]:
        output = os.path.join(FIGURE_DIR, f"figure-7-example-mae.{extension}")
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)


if __name__ == "__main__":
    main()
