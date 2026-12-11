#!/usr/bin/env python
"""
Build the 15-day snapshots of the withheld test period.

The daily observations after the last full 15-day window of the train/validation
observations are averaged to 150 km and 15 days (following scripts/build_data.py).
The first window (2024-07-11 to 07-25) joins the last 4 days of the train/validation
split so that we have continuous 15-day blocks and a last window in the test split with
fewer than 15 days is dropped.

With `dry_run = true` in configs/withheld.toml, the withheld file is not opened: the
last two years of the record take its place. See data/withheld-blinding-log.md for a
record of all times the test split was touched prior to making the formal test
evaluation.

Reads from data/:

- OSI-SAF-sea-ice.anemoi.1989-01-01-2024-07-14.nc (the record);
- OSI-SAF-sea-ice.2024-07-15-present.nc (the withheld observations; not in a dry run).

Writes into data/ coarsened-15day.anemoi.withheld.nc, or
coarsened-15day.anemoi.withheld-dry-run.nc in a dry run.

Usage:

    python build_withheld_data.py
"""

import os
import tomllib

import numpy as np
import pandas as pd
import xarray as xr

from icedmd import data

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(REPO_DIR, "data")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")
RECORD = os.path.join(DATA_DIR, "OSI-SAF-sea-ice.anemoi.1989-01-01-2024-07-14.nc")
WITHHELD = os.path.join(DATA_DIR, "OSI-SAF-sea-ice.2024-07-15-present.nc")
RECORD_START = pd.Timestamp("1989-01-01")


def main():
    # Read the settings and pick the withheld or the dry-run period
    with open(os.path.join(CONFIG_DIR, "withheld.toml"), "rb") as f:
        withheld = tomllib.load(f)
    dry_run = withheld["dry_run"]
    period = withheld["dry_run_period" if dry_run else "withheld_period"]

    # The new windows start on the day after the record's last full window
    first_day = pd.Timestamp(period["record_until"]) + pd.Timedelta(days=1)
    if (first_day - RECORD_START).days % 15 != 0:
        raise ValueError(f"{first_day:%Y-%m-%d} is not the start of a 15-day window")

    # Join the last days of the train/validation split to the withheld observations (a
    # dry run only uses the former) and check that no calendar day is absent
    daily = open_daily(RECORD).sel(time=slice(first_day, None))
    if not dry_run:
        daily = xr.concat([daily, open_daily(WITHHELD)], dim="time", join="exact")
    days = pd.DatetimeIndex(daily.time.values)
    if not days.equals(pd.date_range(first_day, days[-1])):
        raise ValueError("the days are not consecutive")

    # Average to 150 km one year at a time, checking for days without data, and then
    # to 15 days
    coarsened = []
    for year in np.unique(days.year):
        year_days = daily.sel(time=str(year)).load()
        if year_days.isnull().all(("x", "y")).any():
            raise ValueError(f"{year} has missing days")
        coarsened.append(data.coarsen_days(year_days))
    snapshots = data.average_15day(coarsened)

    # Keep full windows only
    window_ends = pd.DatetimeIndex(snapshots.time.values) + pd.Timedelta(days=14)
    snapshots = snapshots.isel(time=window_ends <= days[-1])

    # Fill out the attributes.
    snapshots.attrs["description"] = (
        "OSI SAF sea ice concentration from the Anemoi dataset (fraction of the cell, "
        f"land as zero ice) averaged over {data.BLOCK} x {data.BLOCK} cells of the 25 "
        "km grid (150 km) and over 15-day windows that continue those of the record "
        "(time stamp: first day of the window); see scripts/build_withheld_data.py."
    )
    snapshots.attrs["dry_run"] = str(dry_run)
    name = "withheld-dry-run" if dry_run else "withheld"
    output = os.path.join(DATA_DIR, f"coarsened-15day.anemoi.{name}.nc")
    snapshots.to_netcdf(output)
    print(f"{output}: {snapshots.time.size} windows")


def open_daily(path):
    """Daily concentration of one file, lazy (dask), dims (time, x, y)."""
    observations = xr.open_dataset(path, chunks={"time": 365})
    return observations.concentration.transpose("time", "x", "y")


if __name__ == "__main__":
    main()
