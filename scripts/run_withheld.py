#!/usr/bin/env python
"""
Forecasts over the withheld period, scored as in the hindcast.

The model configs listed in configs/withheld.toml are fit in the specified training
interval and forecast for 1 year. Both backward-looking climatologies are computed,
with the same code and settings as the hindcast (configs/hindcast.toml). The mask of
where sea ice exists comes from the train/validation interval. The 15-day snapshots
from the train/validation interval are extended with the snapshots from the withheld
interval (scripts/build_withheld_data.py) to make one continuous series. Each model is
fit to the snapshots in its training interval, while the climatologies use all snapshots
up to the end of that training interval.

The withheld run and the dry run are scored in the same way. Their outputs are identical
to scripts/run_hindcast.py with the addition of `scored`, which indicates whether a
forecast snapshot should be evaluated: its 15-day window starts on or after
first_scored_window, so that it holds no days from before the withheld period, and its
lead is <= max_lead_days. The outputs are also stamped with the git commit and the
configs for blinding purposes.

With `dry_run = true`, only the train/validation interval is used (see
configs/withheld.toml) and the outputs go to results/dry-run/. Uncommitted changes in
src/, scripts/ or configs/ are allowed and noted in the stamp. With `dry_run = false`,
the outputs go to results/ and the script stops if there are uncommitted changes, so
that the stamped commit is exactly the code that made the forecasts.

Run scripts/build_withheld_data.py first.

Usage:

    python run_withheld.py
"""

import os
import subprocess
import tomllib
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from icedmd import (
    climatology,
    data,
    hindcast_climatology,
    hindcast_dap,
    hindcast_dmd,
    predictive_dmd,
)

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(REPO_DIR, "data")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")
RESULTS_DIR = os.path.join(REPO_DIR, "results")

# PyDMD warnings that carry no information for these fits
warnings.filterwarnings("ignore", message="Input data condition number")
warnings.filterwarnings("ignore", message="Initial trial of Optimized DMD failed")


def main():
    # Read the settings, pick the withheld or the dry-run period, and get the git commit
    with open(os.path.join(CONFIG_DIR, "hindcast.toml"), "rb") as f:
        hindcast = tomllib.load(f)
    with open(os.path.join(CONFIG_DIR, "withheld.toml"), "rb") as f:
        withheld = tomllib.load(f)
    dry_run = withheld["dry_run"]
    period = withheld["dry_run_period" if dry_run else "withheld_period"]
    results_dir = os.path.join(RESULTS_DIR, "dry-run") if dry_run else RESULTS_DIR
    commit = code_version(allow_changes=dry_run)

    # Join the train/validation snapshots and the withheld snapshots into one series,
    # with the mask from the train/validation snapshots only
    record = data.open_snapshots(DATA_DIR)
    mask = data.mask_mean_concentration(record, hindcast["mask_threshold"])
    name = "withheld-dry-run" if dry_run else "withheld"
    new = data.open_snapshots(DATA_DIR, f"coarsened-15day.anemoi.{name}.nc")
    snapshots = xr.concat(
        [record.sel(time=slice(None, period["record_until"])), new],
        dim="time",
        join="exact",
    )
    if not (np.diff(snapshots.time.values) == np.timedelta64(15, "D")).all():
        raise ValueError("the snapshots are not 15 days apart")
    last_day = pd.Timestamp(snapshots.time.values[-1]) + pd.Timedelta(days=14)

    # Compute both climatologies for every fit end, using the hindcast settings except
    # for the forecast length and the fit ends
    settings = {**hindcast, "forecast_days": withheld["forecast_days"]}
    fit_ends = pd.date_range(
        period["fit_end_first"],
        period["fit_end_last"],
        freq=withheld["fit_end_frequency"],
    )
    cache = climatology.build_cache(snapshots, mask, last_day, fit_ends, settings)
    if cache.fit_end.size != fit_ends.size:
        raise ValueError("some fit ends have too few snapshots")

    # Fit, forecast, and score each model config
    results = {}
    for name in withheld["configs"]:
        config = predictive_dmd.read_config(os.path.join(CONFIG_DIR, f"{name}.toml"))
        model_hindcast = hindcast_dap if config["model"] == "dap" else hindcast_dmd
        results[name] = model_hindcast.run(snapshots, cache, settings, config, name)
        results[name].attrs["config_toml"] = read_text(f"{name}.toml")

    # Score both climatologies on the same forecast snapshots
    for name in ["all_prior_years", "lookback_trend"]:
        results[f"climatology-{name.replace('_', '-')}"] = hindcast_climatology.run(
            snapshots, cache, name
        )

    # Flag the snapshots to evaluate, stamp the commit and configs, and write to file
    os.makedirs(results_dir, exist_ok=True)
    first_scored = np.datetime64(period["first_scored_window"])
    for name, result in results.items():
        result["scored"] = (result.target_time >= first_scored) & (
            result.lead_days <= hindcast["max_lead_days"]
        )
        result.attrs["commit"] = commit
        result.attrs["dry_run"] = str(dry_run)
        result.attrs["hindcast_toml"] = read_text("hindcast.toml")
        result.attrs["withheld_toml"] = read_text("withheld.toml")
        output = os.path.join(results_dir, f"withheld.{name}.nc")
        result.to_netcdf(output)
        print(f"{output}: {result.fit_end.size} fit ends")


def code_version(allow_changes):
    """The current git commit, for the record.

    :param allow_changes: If False, uncommitted changes in src/, scripts/ or configs/
        raise an error; if True, they are only noted.
    :return: The commit hash, with a note if there are uncommitted changes.
    """
    commit = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain", "--", "src", "scripts", "configs")
    if changes and not allow_changes:
        raise RuntimeError(f"commit these changes first:\n{changes}")
    return f"{commit} with uncommitted changes" if changes else commit


def git(*arguments):
    """The output of a git command run in the repo."""
    return subprocess.run(
        ["git", *arguments], cwd=REPO_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()


def read_text(name):
    """The text of one config file."""
    with open(os.path.join(CONFIG_DIR, name)) as f:
        return f.read()


if __name__ == "__main__":
    main()
