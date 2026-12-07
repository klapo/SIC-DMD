"""
Hindcast of the predictive DMD over the common fit ends.

At every fit end of the climatology cache (the 125 fit ends shared by all models and
baselines), the model in the config is fit to the 15-day snapshots of the fit window
on the masked cells and forecast over the following snapshots. The output holds the
errors per forecast snapshot and the fitted eigenvalues.

- `run`: the hindcast of one model config, as an xarray Dataset
"""

import numpy as np
import pandas as pd
import xarray as xr

from icedmd import data, evaluate, predictive_dmd, utils


def run(snapshots, cache, hindcast, config, config_name):
    """Hindcast of one predictive DMD config over the fit ends of the cache.

    :param snapshots: 15-day snapshots, dims (time, x, y).
    :param cache: Climatology cache (scripts/build_climatologies.py); gives the fit
        ends, the mask and the fit and forecast snapshots of each fit end.
    :param hindcast: Hindcast settings (configs/hindcast.toml).
    :param config: Model config (configs/<name>.toml) with model = "predictive_dmd".
    :param config_name: Name of the config, stored in the output.
    :return: Dataset with dims (fit_end, lead) and (fit_end, eig).
    """
    if config["model"] != "predictive_dmd":
        raise ValueError(f"{config_name} is not a predictive_dmd config")
    mask = cache.mask.values
    n_ends = cache.fit_end.size
    # Longest forecast (number of forecast snapshots) over the fit ends
    n_snapshots = cache.snapshot_time.notnull().sum("snapshot")
    n_lead = int((n_snapshots - cache.n_fit).max())

    mae = np.full((n_ends, n_lead), np.nan)
    sia = np.full((n_ends, n_lead), np.nan)
    obs_sia = np.full((n_ends, n_lead), np.nan)
    lead_days = np.full((n_ends, n_lead), np.nan)
    target_time = np.full((n_ends, n_lead), np.datetime64("NaT"), "datetime64[ns]")
    eigs = []

    for n_end, fit_end in enumerate(cache.fit_end.values):
        fit_times, forecast_times = data.fit_and_forecast_times(
            snapshots.time.values,
            fit_end,
            hindcast["fit_window_days"],
            hindcast["forecast_days"],
        )
        n_fit, n_fc = fit_times.size, forecast_times.size
        if not np.array_equal(
            cache.snapshot_time[n_end, : n_fit + n_fc].values,
            np.concatenate([fit_times, forecast_times]),
        ):
            raise ValueError(f"{fit_end}: snapshots differ from the cache")
        fit_obs = utils.to_space_time(snapshots.sel(time=fit_times).values, mask)
        forecast_obs = utils.to_space_time(
            snapshots.sel(time=forecast_times).values, mask
        )

        # Clock in days from the first fit snapshot; lead from the last fit snapshot
        t0 = pd.Timestamp(fit_times[0])
        fit_days = (pd.DatetimeIndex(fit_times) - t0).days.values.astype(float)
        forecast_days = (pd.DatetimeIndex(forecast_times) - t0).days.values
        forecast_days = forecast_days.astype(float)

        # Fit and forecast (clipped to [0, 1])
        model = predictive_dmd.make_model(config)
        model.fit(fit_obs, fit_days)
        forecast = predictive_dmd.clip_forecast(model, forecast_days)

        mae[n_end, :n_fc] = evaluate.mae(forecast, forecast_obs)
        sia[n_end, :n_fc] = forecast.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        obs_sia[n_end, :n_fc] = forecast_obs.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        lead_days[n_end, :n_fc] = forecast_days - fit_days[-1]
        target_time[n_end, :n_fc] = forecast_times
        eigs.append(model.eigs[np.argsort(model.eigs.imag)])

    # Eigenvalues, sorted by imaginary part; fits of lower rank are padded with NaN
    n_eig = max(e.size for e in eigs)
    eig_real = np.full((n_ends, n_eig), np.nan)
    eig_imag = np.full((n_ends, n_eig), np.nan)
    for n_end, e in enumerate(eigs):
        eig_real[n_end, : e.size] = e.real
        eig_imag[n_end, : e.size] = e.imag

    return xr.Dataset(
        {
            "mae": (["fit_end", "lead"], mae),
            "sia": (["fit_end", "lead"], sia),
            "sia_error": (["fit_end", "lead"], sia - obs_sia),
            "obs_sia": (["fit_end", "lead"], obs_sia),
            "lead_days": (["fit_end", "lead"], lead_days),
            "target_time": (["fit_end", "lead"], target_time),
            "eig_real": (["fit_end", "eig"], eig_real),
            "eig_imag": (["fit_end", "eig"], eig_imag),
        },
        coords={
            "fit_end": cache.fit_end.values,
            "lead": np.arange(1, n_lead + 1),
            "eig": np.arange(n_eig),
        },
        attrs={
            "model": "predictive_dmd",
            "config": config_name,
            "description": (
                "Hindcast of the predictive DMD: per forecast snapshot the MAE over "
                "the masked cells (fraction), the SIA and its error against the "
                "observations (10^6 km^2); eigenvalues in 1/day sorted by imaginary "
                "part. See icedmd.hindcast_dmd."
            ),
        },
    )
