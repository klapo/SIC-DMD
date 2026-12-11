#!/usr/bin/env python
"""
Run the hindcast of the model configs and of the climatology baselines.

Each model config listed in configs/hindcast.toml (`configs`) is run with
icedmd.hindcast_dmd or icedmd.hindcast_dap, according to its `model` entry, over the
fit ends of the climatology cache, and written to results/hindcast.<name>.nc. If
`run_ablation` is true, the extra DMD configs of the ablation study
(configs/dmd-ablation.toml) follow in the same way. The two backward-looking
climatologies of the cache are scored on the same forecast snapshots
(icedmd.hindcast_climatology) and written to results/hindcast.climatology-<name>.nc.

Build the climatology cache first (scripts/build_climatologies.py).

Usage:

    python run_hindcast.py
"""

import os
import time
import tomllib
import warnings

import xarray as xr

from icedmd import (
    data,
    hindcast_climatology,
    hindcast_dap,
    hindcast_dmd,
    predictive_dmd,
)

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(REPO_DIR, "data")
CACHE = os.path.join(REPO_DIR, "data", "climatology-cache.nc")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")
RESULTS_DIR = os.path.join(REPO_DIR, "results")

# PyDMD warnings that carry no information for these fits
warnings.filterwarnings("ignore", message="Input data condition number")
warnings.filterwarnings("ignore", message="Initial trial of Optimized DMD failed")


def main():
    with open(os.path.join(CONFIG_DIR, "hindcast.toml"), "rb") as f:
        hindcast = tomllib.load(f)
    if not os.path.exists(CACHE):
        raise FileNotFoundError(f"{CACHE}: run build_climatologies.py first")
    cache = xr.load_dataset(CACHE)
    snapshots = data.open_snapshots(DATA_DIR)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    names = hindcast["configs"]
    if hindcast["run_ablation"]:
        with open(os.path.join(CONFIG_DIR, "dmd-ablation.toml"), "rb") as f:
            names = names + tomllib.load(f)["configs"]

    for name in names:
        config = predictive_dmd.read_config(os.path.join(CONFIG_DIR, f"{name}.toml"))
        t_start = time.time()
        if config["model"] == "predictive_dmd":
            result = hindcast_dmd.run(snapshots, cache, hindcast, config, name)
        elif config["model"] == "dap":
            result = hindcast_dap.run(snapshots, cache, hindcast, config, name)
        else:
            raise ValueError(f"{name}: unknown model {config['model']}")
        # The full config, for the record
        with open(os.path.join(CONFIG_DIR, f"{name}.toml")) as f:
            result.attrs["config_toml"] = f.read()
        output = os.path.join(RESULTS_DIR, f"hindcast.{name}.nc")
        result.to_netcdf(output)
        print(f"{output} ({time.time() - t_start:.0f} s)")

    for name in ["all_prior_years", "lookback_trend"]:
        result = hindcast_climatology.run(snapshots, cache, name)
        output = os.path.join(
            RESULTS_DIR, f"hindcast.climatology-{name.replace('_', '-')}.nc"
        )
        result.to_netcdf(output)
        print(output)


if __name__ == "__main__":
    main()
