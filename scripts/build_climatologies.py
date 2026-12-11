#!/usr/bin/env python
"""
Build the cache of backward-looking climatologies for the hindcast.

For every fit end of the hindcast grid (configs/hindcast.toml), both baselines of
`icedmd.climatology` are computed from the 15-day snapshots the fit uses (stamped on
or before the fit end) on the fit and forecast snapshots, on the masked cells
(`climatology.build_cache`). The cache is a generated file, not kept in git, rebuilt on
every run (a few seconds); the settings it was made from are stored as attributes.

Usage:

    python build_climatologies.py
"""

import os
import time
import tomllib

import pandas as pd

from icedmd import climatology, data

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(REPO_DIR, "data")
CACHE = os.path.join(REPO_DIR, "data", "climatology-cache.nc")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")


def main():
    with open(os.path.join(CONFIG_DIR, "hindcast.toml"), "rb") as f:
        settings = tomllib.load(f)

    # 15-day snapshots and the fixed mask
    snapshots = data.open_snapshots(DATA_DIR)
    mask = data.mask_mean_concentration(snapshots, settings["mask_threshold"])
    record_start = pd.Timestamp(snapshots.time.values[0])

    # The settings the climatologies depend on (not e.g. the regimes), for the record
    climatology_settings = [
        "fit_end_first",
        "fit_end_last",
        "fit_end_frequency",
        "fit_window_days",
        "forecast_days",
        "min_forecast_snapshots",
        "min_climatology_days",
        "mask_threshold",
        "lookback_trend_years",
    ]
    inputs = {
        "snapshot_file": data.SNAPSHOT_FILE,
        "record": f"{record_start:%Y-%m-%d} to {data.RECORD_END}",
        "masked_cells": int(mask.sum()),
        **{key: settings[key] for key in climatology_settings},
    }

    fit_ends = pd.date_range(
        settings["fit_end_first"],
        settings["fit_end_last"],
        freq=settings["fit_end_frequency"],
    )
    t_start = time.time()
    cache = climatology.build_cache(
        snapshots, mask, data.RECORD_END, fit_ends, settings
    )
    print(f"{cache.fit_end.size} fit ends, {time.time() - t_start:.0f} s")
    climatology.write_cache(CACHE, cache, inputs)
    print(CACHE)


if __name__ == "__main__":
    main()
