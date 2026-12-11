#!/usr/bin/env python
"""
Monthly sea ice area forecasts for SIPN South, December 2026 to June 2027.

IceDMD (configs/rank-5.toml) and DAP (configs/dap.toml) are fit to the latest 15-day
snapshots with the settings of the hindcast (configs/hindcast.toml: 150 km, 2-year fit
window, fixed mask). The snapshots are those of the train/validation interval extended
with the ones of the withheld interval (scripts/build_withheld_data.py), so the fit ends
with the last full 15-day window of the observations.

Both models are forecast for every day of the requested months, clipped to [0, 1] and
summed to the circumpolar sea ice area (SIA), which is then averaged per month. A
snapshot is the mean over 15 days and is stamped with the first of them, so the forecast
for a given day is the snapshot stamped 7 days earlier, whose window is centred on it.

Writes one text file per model to results/sipn/ in the format of the SIPN South
2026-2027 call, diagnostic 5 (long forecasts): one row with the comma-separated monthly
mean SIA in 10^6 km^2. The months, group name and forecast numbers are in
configs/sipn.toml. See
https://fmassonn.github.io/sipn-south.github.io/call-contributions/

Run scripts/build_withheld_data.py first.

Usage:

    python SIPN_forecast.py
"""

import os
import tomllib
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from pydmd import BOPDMD

from icedmd import climatology, dap, data, predictive_dmd, utils

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(REPO_DIR, "data")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")
OUTPUT_DIR = os.path.join(REPO_DIR, "results", "sipn")

# Length of a snapshot window, and days from its first day (the stamp) to its centre
WINDOW_DAYS = 15
CENTRE_DAYS = 7

# PyDMD warnings that carry no information for these fits
warnings.filterwarnings("ignore", message="Input data condition number")
warnings.filterwarnings("ignore", message="Initial trial of Optimized DMD failed")


def main():
    with open(os.path.join(CONFIG_DIR, "hindcast.toml"), "rb") as f:
        hindcast = tomllib.load(f)
    with open(os.path.join(CONFIG_DIR, "sipn.toml"), "rb") as f:
        sipn = tomllib.load(f)

    # Join the train/validation and the withheld snapshots into one series (the last,
    # incomplete window of the former is replaced by the first of the latter), with the
    # mask from the train/validation snapshots only
    record = data.open_snapshots(DATA_DIR)
    mask = data.mask_mean_concentration(record, hindcast["mask_threshold"])
    new = data.open_snapshots(DATA_DIR, "coarsened-15day.anemoi.withheld.nc")
    snapshots = xr.concat(
        [record.sel(time=record.time < new.time[0]), new], dim="time", join="exact"
    )
    if not (np.diff(snapshots.time.values) == np.timedelta64(WINDOW_DAYS, "D")).all():
        raise ValueError("the snapshots are not 15 days apart")

    # The fit ends with the last observed window; the forecast covers whole months
    fit_end = pd.Timestamp(snapshots.time.values[-1]) + pd.Timedelta(
        days=WINDOW_DAYS - 1
    )
    first_day = pd.Period(sipn["first_month"]).start_time.normalize()
    last_day = pd.Period(sipn["last_month"]).end_time.normalize()
    if first_day <= fit_end:
        raise ValueError(f"{first_day:%Y-%m-%d} is not after the fit end")
    days = pd.date_range(first_day, last_day)
    stamps = days - pd.Timedelta(days=CENTRE_DAYS)

    # Forecast each model, then average its daily SIA per month
    window = hindcast["fit_window_days"]
    forecasts = {
        "rank-5": forecast_icedmd(snapshots, mask, fit_end, window, stamps),
        "dap": forecast_dap(snapshots, mask, fit_end, window, stamps),
    }
    monthly = pd.DataFrame(
        {
            name: forecast.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
            for name, forecast in forecasts.items()
        },
        index=days,
    )
    monthly = monthly.resample("MS").mean()
    print(f"Fit end {fit_end:%Y-%m-%d}, monthly mean SIA (10^6 km^2):")
    print(monthly.round(4).to_string())

    # Write one file per model in the SIPN South format
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name, forecast_id in sipn["forecast_ids"].items():
        output = os.path.join(
            OUTPUT_DIR,
            f"{sipn['group_name']}_{forecast_id}_{first_day:%Y%m}-{last_day:%Y%m}"
            "_total-area-long-forecast.txt",
        )
        with open(output, "w") as f:
            f.write(",".join(f"{sia:.4f}" for sia in monthly[name]) + "\n")
        print(f"{name}: {output}")


def forecast_icedmd(snapshots, mask, fit_end, fit_window_days, stamps):
    """IceDMD (rank 5) forecast of the snapshots with the given stamps.

    :param snapshots: 15-day snapshots, dims (time, x, y).
    :param mask: Boolean mask of the cells to use, dims (x, y).
    :param fit_end: Last day of the fit window.
    :param fit_window_days: Length of the fit window (days).
    :param stamps: First days of the 15-day windows to forecast (DatetimeIndex).
    :return: Concentration, (n_space, n_forecast), clipped to [0, 1].
    """
    fit_obs, fit_times = fit_snapshots(snapshots, mask, fit_end, fit_window_days)
    model = predictive_dmd.make_model(read_model_config("rank-5"))
    model.fit(fit_obs, days_since(fit_times[0], fit_times))
    return predictive_dmd.clip_forecast(model, days_since(fit_times[0], stamps))


def forecast_dap(snapshots, mask, fit_end, fit_window_days, stamps):
    """DAP forecast of the snapshots with the given stamps.

    The anomalies from the all-prior-years climatology over the fit window are fit with
    a rank-1 DMD, and their forecast is added to the climatology.

    :param snapshots: 15-day snapshots, dims (time, x, y).
    :param mask: Boolean mask of the cells to use, dims (x, y).
    :param fit_end: Last day of the fit window.
    :param fit_window_days: Length of the fit window (days).
    :param stamps: First days of the 15-day windows to forecast (DatetimeIndex).
    :return: Concentration, (n_space, n_forecast), clipped to [0, 1].
    """
    fit_obs, fit_times = fit_snapshots(snapshots, mask, fit_end, fit_window_days)

    # All-prior-years climatology from the snapshots up to the fit end. Its windows are
    # cut at `record_end`; all observed windows are complete, so the end of the last
    # forecast window is passed instead, which keeps the forecast windows whole.
    target_times = np.concatenate([fit_times, stamps.values])
    climatology_cells = climatology.all_prior_years_15day(
        utils.to_space_time(snapshots.values, mask.values).T,
        snapshots.time.values,
        stamps[-1] + pd.Timedelta(days=WINDOW_DAYS - 1),
        fit_end,
        target_times,
    ).T
    climatology_fit = climatology_cells[:, : fit_times.size]
    climatology_forecast = climatology_cells[:, fit_times.size :]

    # Rank-1 DMD of the anomalies, its forecast added to the climatology, clipped
    model = BOPDMD(**predictive_dmd.bopdmd_settings(read_model_config("dap")))
    model.fit(fit_obs - climatology_fit, days_since(fit_times[0], fit_times))
    anomaly_forecast = dap.forecast_anomaly(model, days_since(fit_times[0], stamps))
    return utils.clip_concentration(climatology_forecast + anomaly_forecast)


def fit_snapshots(snapshots, mask, fit_end, fit_window_days):
    """The snapshots of the fit window on the masked cells, and their stamps."""
    fit_times, _ = data.fit_and_forecast_times(
        snapshots.time.values, fit_end, fit_window_days, forecast_days=0
    )
    return utils.to_space_time(snapshots.sel(time=fit_times).values, mask), fit_times


def days_since(start, times):
    """Days from `start` to each of the times, as floats."""
    return (pd.DatetimeIndex(times) - pd.Timestamp(start)).days.values.astype(float)


def read_model_config(name):
    """A model config from configs/<name>.toml."""
    return predictive_dmd.read_config(os.path.join(CONFIG_DIR, f"{name}.toml"))


if __name__ == "__main__":
    main()
