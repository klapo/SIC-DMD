#!/usr/bin/env python
"""
Figure 8: maps and probe time series of the example forecast at full resolution.

Part 1: concentration maps on the map dates of configs/example.toml, one row each for
the observations, IceDMD, DAP and both backward-looking climatologies (the bagged
IceDMD mean is within 0.012 of IceDMD in every cell, so it gets no row).

Part 2: daily concentration at the probe cells of configs/example.toml, over the
probe time span (2023, up to the end of the forecast): observations,
IceDMD with the bagging band (ensemble mean +/- 2 std, clipped to [0, 1]), DAP and
both climatologies, with an inset map of each probe.

Run scripts/run_example.py first.

Usage:

    python figure_8_example_maps.py
"""

import os
import tomllib

import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

from icedmd import utils

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EXAMPLE_DATA = os.path.join(REPO_DIR, "data", "example-2022-12-01.nc")
EXAMPLE_RESULTS = os.path.join(REPO_DIR, "results", "example-2022-12-01.nc")
LAND_MASK = os.path.join(REPO_DIR, "data", "land-mask.nc")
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

# Concentration maps: dark ocean to white ice, as in the original Figure 8
ICE_CMAP = LinearSegmentedColormap.from_list("ocean_ice", ["#1B2444", "#FFFFFF"])

# Forecasts, labels and colours (as in Figures 6 and 7 and the regime figure)
FORECASTS = {
    "icedmd": ("IceDMD (rank 5)", "#4477AA"),
    "dap": ("DAP", "#228833"),
    "climatology_all_prior_years": ("Climatology, all prior years", "#BBBBBB"),
    "climatology_lookback_trend": ("Climatology, 10-yr + trend", "#66CCEE"),
}


def main():
    with open(os.path.join(CONFIG_DIR, "example.toml"), "rb") as f:
        example_config = tomllib.load(f)
    result = xr.load_dataset(EXAMPLE_RESULTS)
    example = xr.load_dataset(EXAMPLE_DATA)
    mask = example.mask.values
    # land-mask.nc: 1 = ocean, 0 = land
    land = xr.load_dataset(LAND_MASK).mask.values == 0
    map_dates = [pd.Timestamp(date) for date in example_config["map_dates"]]
    os.makedirs(FIGURE_DIR, exist_ok=True)

    # Part 1: maps, one row per field, one column per date. The maps are cropped to
    # the box around the masked cells (cells that ever hold ice) plus a margin, so
    # the open ocean doesn't dominate
    margin = 10
    mask_rows = np.nonzero(mask.any(axis=1))[0]
    mask_cols = np.nonzero(mask.any(axis=0))[0]
    row_limits = (mask_rows.min() - margin, mask_rows.max() + margin)
    col_limits = (mask_cols.min() - margin, mask_cols.max() + margin)
    rows = {"observed": "Observed"}
    rows.update({name: label for name, (label, _) in FORECASTS.items()})
    fig, axes = plt.subplots(
        len(rows), len(map_dates), figsize=(6.0, 2.0 * len(rows)), squeeze=False
    )
    for n_col, date in enumerate(map_dates):
        for n_row, (name, label) in enumerate(rows.items()):
            if name == "observed":
                values = example.observed.sel(time=date).values[:, None]
            else:
                values = result[name].sel(forecast_time=date).values[:, None]
            grid = utils.to_grid(values.astype(float), mask)[0]
            grid[land] = np.nan
            ax = axes[n_row, n_col]
            ax.imshow(grid, origin="lower", cmap=ICE_CMAP, vmin=0, vmax=1)
            land_layer = np.where(land, 0.5, np.nan)
            ax.imshow(land_layer, origin="lower", cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            # imshow puts grid rows (x) on the vertical axis, columns (y) across
            ax.set_xlim(col_limits)
            ax.set_ylim(row_limits)
            ax.grid(False)
            if n_row == 0:
                ax.set_title(f"{date:%d %b %Y}")
            if n_col == 0:
                ax.set_ylabel(label)
    fig.tight_layout()
    for extension in ["png", "pdf"]:
        output = os.path.join(FIGURE_DIR, f"figure-8-example-maps-part1.{extension}")
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)
    plt.close(fig)

    # Part 2: probe time series with an inset map of each probe
    probes = example_config["probes"]
    fig = plt.figure(figsize=(7.0, 1.9 * len(probes)))
    grid_spec = fig.add_gridspec(len(probes), 2, width_ratios=[5, 1.2], wspace=0.05)
    forecast_time = result.forecast_time.values
    for n_probe, (probe, (x, y)) in enumerate(probes.items()):
        cell = int(
            np.nonzero((example.cell_x.values == x) & (example.cell_y.values == y))[0][
                0
            ]
        )
        ax = fig.add_subplot(grid_spec[n_probe, 0])
        mean = result.icedmd_bagging.isel(cell=cell).values
        std = result.icedmd_bagging_std.isel(cell=cell).values
        ax.fill_between(
            forecast_time,
            np.clip(mean - 2 * std, 0, 1),
            np.clip(mean + 2 * std, 0, 1),
            color="#4477AA",
            alpha=0.25,
            linewidth=0,
            label="IceDMD (rank 5) with bagging (mean ± 2 std)",
        )
        for name, (label, colour) in FORECASTS.items():
            ax.plot(
                forecast_time,
                result[name].isel(cell=cell),
                color=colour,
                linewidth=1.1,
                label=label,
            )
        ax.plot(
            example.time.sel(time=slice(forecast_time[0], None)),
            example.observed.isel(cell=cell).sel(time=slice(forecast_time[0], None)),
            color="black",
            linewidth=1.6,
            label="Observed",
        )
        for date in map_dates:
            ax.axvline(date, color="0.5", linestyle=":", linewidth=0.8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(
            pd.Timestamp(example_config["probe_time_span"][0]),
            pd.Timestamp(example_config["probe_time_span"][1]),
        )
        # A tick every 3 months, as in the original Figure 8
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
        ax.set_ylabel("Concentration")
        ax.text(0.01, 0.92, probe, transform=ax.transAxes, fontweight="bold")
        if n_probe < len(probes) - 1:
            ax.set_xticklabels([])

        # Inset map of the probe
        ax_map = fig.add_subplot(grid_spec[n_probe, 1])
        ax_map.imshow(
            np.where(land, 0.5, np.nan), origin="lower", cmap="gray", vmin=0, vmax=1
        )
        ax_map.plot(y, x, "o", color="#EE6677", markersize=4)
        ax_map.set_xticks([])
        ax_map.set_yticks([])
        ax_map.grid(False)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.45, 0.02),
        ncol=3,
        frameon=False,
        fontsize=7,
    )
    for extension in ["png", "pdf"]:
        output = os.path.join(FIGURE_DIR, f"figure-8-example-maps-part2.{extension}")
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)


if __name__ == "__main__":
    main()
