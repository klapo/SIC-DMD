"""
Scores of the climatology baselines over the fit ends of a climatology cache.

The climatologies are already computed on the forecast snapshots of every fit end
(`climatology.build_cache`); here they are scored on them like the model hindcasts.

- `run`: the errors of one climatology of the cache, as an xarray Dataset
"""

import numpy as np
import xarray as xr

from icedmd import data, evaluate, utils


def run(snapshots, cache, name):
    """Errors of one cached climatology on the forecast snapshots of each fit end.

    :param snapshots: 15-day snapshots, dims (time, x, y).
    :param cache: Climatology cache.
    :param name: Variable of the cache, "all_prior_years" or "lookback_trend".
    :return: Dataset with dims (fit_end, lead), as the model hindcasts.
    """
    mask = cache.mask.values
    n_snapshots = cache.snapshot_time.notnull().sum("snapshot")
    n_lead = int((n_snapshots - cache.n_fit).max())
    shape = (cache.fit_end.size, n_lead)
    mae = np.full(shape, np.nan)
    sia = np.full(shape, np.nan)
    obs_sia = np.full(shape, np.nan)
    lead_days = np.full(shape, np.nan)
    target_time = np.full(shape, np.datetime64("NaT"), "datetime64[ns]")
    for n_end in range(cache.fit_end.size):
        n_fit = int(cache.n_fit[n_end])
        times = cache.snapshot_time[n_end].values
        forecast_times = times[n_fit:][~np.isnat(times[n_fit:])]
        n_fc = forecast_times.size
        forecast_obs = utils.to_space_time(
            snapshots.sel(time=forecast_times).values, mask
        )
        climatology = cache[name][n_end, n_fit : n_fit + n_fc].values.T

        mae[n_end, :n_fc] = evaluate.mae(climatology, forecast_obs)
        sia[n_end, :n_fc] = climatology.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        obs_sia[n_end, :n_fc] = forecast_obs.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        lead_days[n_end, :n_fc] = (
            (forecast_times - times[n_fit - 1]) / np.timedelta64(1, "D")
        ).astype(float)
        target_time[n_end, :n_fc] = forecast_times
    return xr.Dataset(
        {
            "mae": (["fit_end", "lead"], mae),
            "sia": (["fit_end", "lead"], sia),
            "sia_error": (["fit_end", "lead"], sia - obs_sia),
            "obs_sia": (["fit_end", "lead"], obs_sia),
            "lead_days": (["fit_end", "lead"], lead_days),
            "target_time": (["fit_end", "lead"], target_time),
        },
        coords={"fit_end": cache.fit_end.values, "lead": np.arange(1, n_lead + 1)},
        attrs={
            "model": "climatology",
            "config": name,
            "description": (
                f"Climatology baseline '{name}' (backward-looking, from the cache of "
                "scripts/build_climatologies.py) scored on the forecast snapshots: "
                "MAE over the masked cells (fraction), SIA and its error "
                "(10^6 km^2). See scripts/run_hindcast.py."
            ),
        },
    )
