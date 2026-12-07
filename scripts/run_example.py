#!/usr/bin/env python
"""
Run the paper's example forecast at full resolution (Figs 6-8).

From the example data (scripts/build_example_data.py) and configs/example.toml, at
the example fit end, on the daily full-resolution snapshots of the masked cells:

- IceDMD without bagging (configs/rank-5.toml);
- IceDMD with bagging (configs/rank-5-bagging.toml): ensemble mean, spread and the
  SIA of every member;
- DAP (configs/dap.toml), with the anomaly steps written out;
- both backward-looking climatologies, taken from the example data.

All forecasts run daily from the day after the fit end to the forecast end and are
written to one netCDF, with their SIA (10^6 km^2) and, while observations exist,
their MAE and SIA error.

Usage:

    python run_example.py
"""

import os
import time
import tomllib
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from pydmd import BOPDMD

from icedmd import dap, evaluate, predictive_dmd, utils

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EXAMPLE_DATA = os.path.join(REPO_DIR, "data", "example-2022-12-01.nc")
EXAMPLE_RESULTS = os.path.join(REPO_DIR, "results", "example-2022-12-01.nc")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")

# PyDMD warnings that carry no information for these fits
warnings.filterwarnings("ignore", message="Input data condition number")
warnings.filterwarnings("ignore", message="Initial trial of Optimized DMD failed")


def read_model_config(name):
    """A model config from configs/<name>.toml."""
    return predictive_dmd.read_config(os.path.join(CONFIG_DIR, f"{name}.toml"))


def main():
    with open(os.path.join(CONFIG_DIR, "example.toml"), "rb") as f:
        example = tomllib.load(f)
    cell_area_km2 = example["cell_area_km2"]
    fit_end = pd.Timestamp(example["fit_end"])
    fit_start = fit_end - pd.Timedelta(days=example["fit_window_days"])
    forecast_end = pd.Timestamp(example["forecast_end"])

    example_data = xr.load_dataset(EXAMPLE_DATA)
    fit_times = pd.date_range(fit_start, fit_end)
    forecast_times = pd.date_range(fit_end + pd.Timedelta(days=1), forecast_end)
    fit_obs = example_data.observed.sel(time=fit_times).values

    # Clock in days from the first fit day
    fit_days = (fit_times - fit_start).days.values.astype(float)
    forecast_days = (forecast_times - fit_start).days.values.astype(float)

    forecasts = {}
    t_start = time.time()

    # IceDMD without bagging
    settings = predictive_dmd.bopdmd_settings(read_model_config("rank-5"))
    model = BOPDMD(**settings)
    model.fit(fit_obs, fit_days)
    forecasts["icedmd"] = predictive_dmd.clip_forecast(model, forecast_days)
    eigs_icedmd = model.eigs[np.argsort(model.eigs.imag)]
    print(f"IceDMD: {time.time() - t_start:.0f} s", flush=True)

    # IceDMD with bagging
    bagging_config = read_model_config("rank-5-bagging")
    settings = predictive_dmd.bopdmd_settings(bagging_config)
    model = BOPDMD(**settings)
    model.fit(fit_obs, fit_days)
    mean, std, member_sia = predictive_dmd.forecast_ensemble(
        model, forecast_days, bagging_config["bagging"]["seed"], cell_area_km2
    )
    forecasts["icedmd_bagging"] = mean
    eigs_bagging = model.eigs[np.argsort(model.eigs.imag)]
    print(f"IceDMD with bagging: {time.time() - t_start:.0f} s", flush=True)

    # DAP: anomalies from the all-prior-years climatology over the fit window
    climatology_fit = example_data.all_prior_years.sel(
        climatology_time=fit_times
    ).values
    climatology_forecast = example_data.all_prior_years.sel(
        climatology_time=forecast_times
    ).values
    anomaly = fit_obs - climatology_fit
    model = BOPDMD(**predictive_dmd.bopdmd_settings(read_model_config("dap")))
    model.fit(anomaly, fit_days)
    anomaly_forecast = dap.forecast_anomaly(model, forecast_days)
    forecasts["dap"] = utils.clip_concentration(climatology_forecast + anomaly_forecast)
    eig_dap = dap.eigenvalue(model)
    print(f"DAP: {time.time() - t_start:.0f} s", flush=True)

    # Climatologies
    forecasts["climatology_all_prior_years"] = climatology_forecast
    forecasts["climatology_lookback_trend"] = example_data.lookback_trend.sel(
        climatology_time=forecast_times
    ).values

    # Observations over the forecast, while they exist
    observed_times = forecast_times[forecast_times <= example_data.time.values[-1]]
    n_obs = observed_times.size
    observed = example_data.observed.sel(time=observed_times).values

    variables = {}
    for name, forecast in forecasts.items():
        variables[name] = (["cell", "forecast_time"], forecast.astype("float32"))
        variables[f"{name}_sia"] = (
            "forecast_time",
            forecast.sum(axis=0) * cell_area_km2 / 1e6,
        )
        mae = np.full(forecast_times.size, np.nan)
        sia_error = np.full(forecast_times.size, np.nan)
        mae[:n_obs] = evaluate.mae(forecast[:, :n_obs], observed)
        sia_error[:n_obs] = evaluate.sia_error(
            forecast[:, :n_obs], observed, cell_area_km2
        )
        variables[f"{name}_mae"] = ("forecast_time", mae)
        variables[f"{name}_sia_error"] = ("forecast_time", sia_error)
    variables["icedmd_bagging_std"] = (["cell", "forecast_time"], std.astype("float32"))
    variables["icedmd_bagging_member_sia"] = (["member", "forecast_time"], member_sia)
    observed_sia = np.full(forecast_times.size, np.nan)
    observed_sia[:n_obs] = observed.sum(axis=0) * cell_area_km2 / 1e6
    variables["observed_sia"] = ("forecast_time", observed_sia)
    variables["eig_icedmd"] = ("eig", eigs_icedmd)
    variables["eig_icedmd_bagging"] = ("eig", eigs_bagging)
    variables["eig_dap"] = ((), eig_dap)

    result = xr.Dataset(
        variables,
        coords={
            "forecast_time": forecast_times,
            "cell_x": example_data.cell_x,
            "cell_y": example_data.cell_y,
            "eig": np.arange(eigs_icedmd.size),
        },
        attrs={
            "description": (
                "Example forecasts at full resolution from the example fit end: "
                "IceDMD without and with bagging (mean, std over the clipped "
                "members and every member's SIA), DAP and both backward-looking "
                "climatologies, daily on the masked cells; SIA in 10^6 km^2, MAE "
                "as fraction, errors while observations exist. See "
                "scripts/run_example.py."
            ),
            **{f"example_{key}": str(value) for key, value in example.items()},
        },
    )
    # Complex eigenvalues are stored as real and imaginary parts
    for name in ["eig_icedmd", "eig_icedmd_bagging", "eig_dap"]:
        values = result[name]
        result[f"{name}_real"] = values.real
        result[f"{name}_imag"] = values.imag
        result = result.drop_vars(name)
    encoding = {
        name: {"zlib": True, "complevel": 4}
        for name in list(forecasts) + ["icedmd_bagging_std"]
    }
    os.makedirs(os.path.dirname(os.path.abspath(EXAMPLE_RESULTS)), exist_ok=True)
    result.to_netcdf(EXAMPLE_RESULTS, encoding=encoding)
    print(EXAMPLE_RESULTS)


if __name__ == "__main__":
    main()
