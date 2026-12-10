#!/usr/bin/env python
"""
Build the data files of the paper from the observations.

Reads OSI-SAF-sea-ice.anemoi.1989-01-01-2024-07-14.nc (OSI SAF daily sea ice
concentration from the Anemoi dataset, on the 432 x 432, 25 km grid, 1989-01-01 to
2024-07-14; see data/README.md) and writes into data/:

1. coarsened-15day.anemoi.v2026-12-09.nc: the 15-day snapshots for the hindcast.
   Each day is averaged over 6 x 6 blocks of cells yielding a 150 km grid. Time is
   averaged over consecutive 15-day windows starting from 1989-01-01.
2. example-2022-12-01.nc: all data for the example forecast at 25 km and daily
   resolution (configs/example.toml), on the masked cells:
   - the observed concentration from the start of the fit window (2020-12-01) to the
     end of the record (2024-07-14);
   - the all-prior-years climatology, from all days up to the fit end (2022-12-01);
   - the climatology of the 10 years up to the fit end plus a linear trend, fitted
     per cell and day of year.
   Both climatologies run to the end of the forecast (2024-12-01).

The observation file is already in the orientation of land-mask.nc and has land as
zero ice. 37 days are missing (all-NaN fields, none after 2013-05-13); each is filled
by linear interpolation in time from the valid days within 10 days. The file holds
10 GB of float32 data (uncompressed): it is read lazily, one year at a time for the
snapshots and in blocks of grid rows for the example.

This script never reads the withheld observations (from 2024-07-15).

Usage:

    python build_data.py
"""

import os
import time
import tomllib

import numpy as np
import pandas as pd
import xarray as xr

from icedmd import climatology, data, utils

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OBSERVATIONS = os.path.join(
    REPO_DIR, "data", "OSI-SAF-sea-ice.anemoi.1989-01-01-2024-07-14.nc"
)
OUTPUT_DIR = os.path.join(REPO_DIR, "data")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")

FIRST_YEAR = 1989
LAST_YEAR = 2024
# Cells per block in each direction: 6 x 25 km = 150 km
BLOCK = 6
# Grid rows (x) per block for the full-resolution climatologies
ROWS_PER_BLOCK = 48


def main():
    with open(os.path.join(CONFIG_DIR, "example.toml"), "rb") as f:
        example = tomllib.load(f)

    observations = xr.open_dataset(OBSERVATIONS, chunks={"time": 365})
    daily = fill_missing_days(observations.concentration.transpose("time", "x", "y"))

    # Coarsen the observations used for the hindcasts and ablation study, one year
    # at a time
    t_start = time.time()
    coarsened = [
        coarsen_year(daily.sel(time=str(year)).load())
        for year in range(FIRST_YEAR, LAST_YEAR + 1)
    ]
    print(
        f"coarsened {len(coarsened)} years in {time.time() - t_start:.0f} s",
        flush=True,
    )
    write_snapshots(coarsened, [year.time.size for year in coarsened])
    del coarsened

    #  Then keep the full-resolution record for the full-resolution example.
    write_example(daily, example)


def fill_missing_days(daily, max_gap_days=10):
    """Fill the missing days (all-NaN fields) by linear interpolation in time.

    Each missing day is interpolated from the valid days within `max_gap_days`; all
    other days are left as stored.

    :param daily: Daily concentration, lazy (dask), dims (time, x, y).
    :param max_gap_days: Valid days this close to a missing day are used.
    :return: Daily concentration without missing days, lazy, one chunk per 365 days.
    """
    missing = daily.isnull().all(("x", "y")).compute()
    missing_days = pd.DatetimeIndex(daily.time[missing].values)
    valid = daily.sel(time=~missing)
    gap_to_missing = np.abs(
        valid.time.values[:, None] - missing_days.values[None, :]
    ).min(axis=1)
    neighbours = valid.sel(
        time=gap_to_missing <= np.timedelta64(max_gap_days, "D")
    ).load()
    filled = neighbours.interp(time=missing_days).astype("float32")
    n_unfilled = int(filled.isnull().all(("x", "y")).sum())
    print(f"{missing_days.size} missing days filled, {n_unfilled} unfilled", flush=True)
    return (
        xr.concat([valid, filled.chunk({"time": -1})], dim="time")
        .sortby("time")
        .chunk({"time": 365})
    )


def coarsen_year(days):
    """One year of daily concentration averaged over 6 x 6 blocks (x, then y)."""
    return (
        days.to_dataset(name="concentration")
        .coarsen(x=BLOCK, boundary="trim")
        .mean()
        .coarsen(y=BLOCK, boundary="trim")
        .mean()
    )


def write_snapshots(coarsened, year_lengths):
    """The 15-day snapshot file from the coarsened years.

    The coarsened days are joined as one dask chunk per year and averaged over
    consecutive 15-day windows from the first day of the record.

    :param coarsened: Coarsened daily concentration, one dataset per year.
    :param year_lengths: Number of days in each year.
    """
    daily = xr.concat(coarsened, dim="time").chunk({"time": tuple(year_lengths)})
    snapshots = daily.resample(time="15D").mean().compute()
    snapshots.attrs["description"] = (
        "OSI SAF sea ice concentration from the Anemoi dataset (fraction of the "
        "cell, land as zero ice) "
        f"averaged over {BLOCK} x {BLOCK} cells of the 25 km grid (150 km) and over "
        "consecutive 15-day windows from the record start (time stamp: first day of "
        "the window). Missing days are filled by linear interpolation in time; "
        "see scripts/build_data.py."
    )
    output = os.path.join(OUTPUT_DIR, data.SNAPSHOT_FILE)
    snapshots.to_netcdf(output)
    print(output, flush=True)


def write_example(daily, example):
    """The example forecast data at full resolution (float32).

    :param daily: The daily record with the missing days filled, lazy (dask), dims
        (time, x, y).
    :param example: The example config (configs/example.toml).
    """
    fit_end = pd.Timestamp(example["fit_end"])
    fit_start = fit_end - pd.Timedelta(days=example["fit_window_days"])
    forecast_end = pd.Timestamp(example["forecast_end"])
    record_end = pd.Timestamp(daily.time.values[-1])

    # Fixed mask: mean concentration over the whole record, as for the hindcast
    t_start = time.time()
    mask = data.mask_mean_concentration(daily, example["mask_threshold"])
    print(f"mask: {int(mask.sum())} cells ({time.time() - t_start:.0f} s)", flush=True)

    # Observations from the start of the fit window to the end of the record
    observed = daily.sel(time=slice(fit_start, None)).load()

    # Climatology target days, past the end of the record up to the forecast end;
    # one margin day each side so a 29 February at the edge can be interpolated
    target = pd.date_range(
        fit_start - pd.Timedelta(days=1), forecast_end + pd.Timedelta(days=1)
    )
    days = xr.DataArray(target, dims="time", coords={"time": target})

    # Climatologies in blocks of grid rows, to limit memory
    blocks = {"all_prior_years": [], "lookback_trend": []}
    for row_start in range(0, daily.x.size, ROWS_PER_BLOCK):
        rows = slice(row_start, row_start + ROWS_PER_BLOCK)
        block = daily.isel(x=rows).sel(time=slice(None, fit_end)).load()
        block_mask = mask.isel(x=rows).values
        all_prior = climatology.all_prior_years_daily(
            block, fit_end, days, example["min_climatology_days"]
        )
        lookback_trend = climatology.lookback_trend_daily(
            block,
            fit_end,
            days,
            example["lookback_trend_years"],
            example["min_climatology_days"],
        )
        for name, series in [
            ("all_prior_years", all_prior),
            ("lookback_trend", lookback_trend),
        ]:
            series = series.sel(time=slice(fit_start, forecast_end))
            blocks[name].append(utils.to_space_time(series.values, block_mask))
        print(f"rows {row_start}-{row_start + ROWS_PER_BLOCK - 1} done", flush=True)

    # Cells in the order of utils.to_space_time over the whole grid (row-major)
    climatology_time = pd.date_range(fit_start, forecast_end)
    cell_x, cell_y = np.nonzero(mask.values)
    example_data = xr.Dataset(
        {
            "observed": (
                ["cell", "time"],
                utils.to_space_time(observed.values, mask.values).astype("float32"),
            ),
            "all_prior_years": (
                ["cell", "climatology_time"],
                np.concatenate(blocks["all_prior_years"]).astype("float32"),
            ),
            "lookback_trend": (
                ["cell", "climatology_time"],
                np.concatenate(blocks["lookback_trend"]).astype("float32"),
            ),
            "mask": (["x", "y"], mask.values),
        },
        coords={
            "time": observed.time.values,
            "climatology_time": climatology_time,
            "x": mask.x.values,
            "y": mask.y.values,
            "cell_x": ("cell", cell_x),
            "cell_y": ("cell", cell_y),
        },
        attrs={
            "description": (
                "Example forecast data at full resolution (432 x 432, 25 km): "
                "observed daily concentration (fraction) from the start of the fit "
                "window to the end of the record, and the backward-looking "
                "climatologies (days up to the fit end only) as daily series from "
                "the start of the fit window to the end of the forecast, on the "
                "masked cells (cell_x, cell_y index the grid). See "
                "scripts/build_data.py."
            ),
            **{f"example_{key}": str(value) for key, value in example.items()},
            "record_end": f"{record_end:%Y-%m-%d}",
        },
    )
    encoding = {
        name: {"zlib": True, "complevel": 4}
        for name in ["observed", "all_prior_years", "lookback_trend"]
    }
    output = os.path.join(OUTPUT_DIR, f"example-{fit_end:%Y-%m-%d}.nc")
    example_data.to_netcdf(output, encoding=encoding)
    print(output, flush=True)


if __name__ == "__main__":
    main()
