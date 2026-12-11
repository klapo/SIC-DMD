#!/usr/bin/env python
"""
Figure 6: sea ice area of the example forecast at full resolution.

Over the forecast period only (from the day after the example fit end): observed
SIA and the SIA forecast of IceDMD (without and with bagging; the band is the central
95% of the bagged members' SIA), DAP and both backward-looking climatologies.

Run scripts/run_example.py first.

Usage:

    python figure_6_example_sia.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray as xr

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EXAMPLE_DATA = os.path.join(REPO_DIR, "data", "example-2022-12-01.nc")
EXAMPLE_RESULTS = os.path.join(REPO_DIR, "results", "example-2022-12-01.nc")
FIGURE_DIR = os.path.join(REPO_DIR, "figures")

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
    "icedmd": ("IceDMD (rank 5)", "#4477AA", "-"),
    "icedmd_bagging": (
        "IceDMD (rank 5) with bagging (mean, 95% of members)",
        "#4477AA",
        "--",
    ),
}


def main():
    result = xr.load_dataset(EXAMPLE_RESULTS)
    example = xr.load_dataset(EXAMPLE_DATA)
    cell_area_km2 = float(result.attrs["example_cell_area_km2"])
    forecast_time = result.forecast_time.values

    fig, ax = plt.subplots(figsize=(7.0, 2.8))

    # Bagging band: central 95% of the members' SIA
    low, high = np.percentile(result.icedmd_bagging_member_sia, [2.5, 97.5], axis=0)
    ax.fill_between(forecast_time, low, high, color="#4477AA", alpha=0.2, linewidth=0)

    for name, (label, colour, style) in FORECASTS.items():
        ax.plot(
            forecast_time,
            result[f"{name}_sia"],
            color=colour,
            linestyle=style,
            linewidth=1.2,
            label=label,
        )

    # Observations over the forecast period, thicker than the forecasts
    observed = example.observed.sel(time=forecast_time)
    observed_sia = observed.sum("cell") * cell_area_km2 / 1e6
    ax.plot(observed.time, observed_sia, color="black", linewidth=1.8, label="Observed")

    ax.set_ylabel("Sea ice area (10$^6$ km$^2$)")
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
        output = os.path.join(FIGURE_DIR, f"figure-6-example-sia.{extension}")
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)


if __name__ == "__main__":
    main()
