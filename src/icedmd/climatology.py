"""
Backward-looking climatologies of sea ice concentration, used as forecast baselines.

Climatologies are constructed from the start of the data up to the end of the training
interval so that information never leaks forward.

- all prior years: the climatology of the whole record up to the end of the training
interval.
- 10-yr look-back + linear trend: the climatology of the last 10 years before the
  end of the training interval with a linear trend of the climatological anomaly
  fitted per cell and position in the annual cycle over the same years and
  extrapolated to each target.

Each comes in two versions, named by their input:

- `all_prior_years_15day`, `lookback_trend_15day`: come from the 15-day snapshots, used
by the hindcast and the ablation study (scripts/build_climatologies.py).
- `all_prior_years_daily`, `lookback_trend_daily`: come from the original daily data,
used by the full-resolution example (scripts/build_data.py).

The 15-day versions use the snapshots stamped on or before the fit end, the same
cut-off as when fitting the predictive models. The 15-day intervals are calculated from
the start of the observations which causes intervals to drift through the calendar
causing slight offsets when computing the climatologies. To solve this issue,
historical snapshots are linearly interpolated to the target snapshot's position in the
annual cycle (the centre of its window, on a 365-day calendar).

The daily versions are cut at the fit end day. They use a 365-day calendar
(29 February dropped), laid out on the real calendar of the target days (29 February
filled between 28 February and 1 March).

Testing the 15-day versions against the daily ones over the 125 hindcast fit ends
changed the first-year regime errors by at most 0.009 x 10^6 km^2 (|SIA error|) and
0.07 percentage points (MAE), far less than the gaps between methods.
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

from icedmd import data, utils

# Fewer days than this before the fit end give no climatology
MIN_DAYS = 4 * 365


def noleap_years(times):
    """Times as years on a 365-day calendar: year + (day of year - 1) / 365.

    29 February lies halfway between 28 February and 1 March. The time of day counts
    as a fraction of a day.

    :param times: Time stamps (numpy datetime64 or DatetimeIndex).
    :return: float array of years.
    """
    times = pd.DatetimeIndex(times)
    day_fraction = np.asarray((times - times.normalize()) / pd.Timedelta(days=1))
    doy = times.dayofyear.values.astype(float)
    after_feb = times.is_leap_year & (doy >= 60)
    doy = np.where(after_feb & (doy == 60), 59.5, doy)
    doy = np.where(after_feb & (doy > 60), doy - 1, doy)
    return times.year.values + (doy - 1 + day_fraction) / 365


def window_centres(snapshot_times, record_end, window_days=15):
    """Centres of the snapshot windows, as years on a 365-day calendar.

    :param snapshot_times: Snapshot time stamps (first day of each window).
    :param record_end: Last day of the record; cuts the last window.
    :param window_days: Length of each snapshot window (days).
    :return: float array of years (`noleap_years`).
    """
    stamps = pd.DatetimeIndex(snapshot_times)
    record_end = pd.Timestamp(record_end)
    last_days = stamps + pd.Timedelta(days=window_days - 1)
    last_days = last_days.where(last_days <= record_end, record_end)
    return noleap_years(stamps + (last_days - stamps) / 2)


def at_annual_phase(t_used, values_used, t_target):
    """The used snapshots interpolated to each target's phase in every year.

    For a target at time t with phase p = t - floor(t), each year y gives the
    snapshots linearly interpolated in time to y + p (across the turn of the year
    where needed). Years where y + p lies outside the used snapshots give NaN.

    :param t_used: Window centres of the used snapshots (years, increasing).
    :param values_used: Used snapshots, (n_used, n_cells).
    :param t_target: Window centres of the target snapshots (years).
    :return: (values, t): values (n_years, n_targets, n_cells) and their times
        (n_years, n_targets), NaN where outside the used snapshots.
    """
    phase = t_target - np.floor(t_target)
    years = np.arange(np.floor(t_used[0]) - 1, np.floor(t_used[-1]) + 1)
    t = years[:, None] + phase[None, :]
    inside = (t >= t_used[0]) & (t <= t_used[-1])
    t_clipped = np.clip(t, t_used[0], t_used[-1])
    upper = np.clip(np.searchsorted(t_used, t_clipped), 1, t_used.size - 1)
    lower = upper - 1
    weight = (t_clipped - t_used[lower]) / (t_used[upper] - t_used[lower])
    values = (1 - weight[..., None]) * values_used[lower]
    values += weight[..., None] * values_used[upper]
    values[~inside] = np.nan
    t[~inside] = np.nan
    return values, t


def all_prior_years_15day(
    snapshots, snapshot_times, record_end, fit_end, target_times, min_days=MIN_DAYS
):
    """All-prior-years climatology from 15-day snapshots.

    Backward-looking: uses the snapshots stamped on or before `fit_end`, so it ends
    with the last snapshot of the fit.

    The 15-day windows drift through the calendar, so snapshots from different years
    don't fall on the same day of the year. Each year's snapshots are therefore
    linearly interpolated to each target's position in the annual cycle (its window
    centre on a 365-day calendar, `at_annual_phase`), and the climatology is the mean
    over the years.

    :param snapshots: All snapshots on the masked cells, (n_time, n_cells).
    :param snapshot_times: Their time stamps (first day of each window).
    :param record_end: Last day of the record (end of the last window).
    :param fit_end: Last snapshot stamp that may be used (inclusive).
    :param target_times: Stamps of the target (fit and forecast) snapshots.
    :param min_days: Fewer days (15 per used snapshot) give None.
    :return: Climatology, (n_targets, n_cells), or None.
    """
    times = pd.DatetimeIndex(snapshot_times)
    used = times <= pd.Timestamp(fit_end)
    if 15 * used.sum() < min_days:
        return None
    values, _ = at_annual_phase(
        window_centres(times[used], record_end),
        snapshots[used],
        window_centres(target_times, record_end),
    )
    return np.nanmean(values, axis=0)


def lookback_trend_15day(
    snapshots,
    snapshot_times,
    record_end,
    fit_end,
    target_times,
    years=10,
    min_days=MIN_DAYS,
):
    """10-yr climatology + linear trend from 15-day snapshots.

    Uses the snapshots stamped in the `years` x 365 days up to `fit_end`. As in
    `all_prior_years_15day`, each look-back year's snapshots are first linearly
    interpolated to each target's position in the annual cycle (`at_annual_phase`).
    The trend is the least-squares slope against time of these interpolated values,
    per target and cell; each line passes through their mean. Climatology plus
    trend is clipped to [0, 1].

    :param snapshots: All snapshots on the masked cells, (n_time, n_cells).
    :param snapshot_times: Their time stamps (first day of each window).
    :param record_end: Last day of the record (end of the last window).
    :param fit_end: Last snapshot stamp that may be used (inclusive).
    :param target_times: Stamps of the target (fit and forecast) snapshots.
    :param years: Length of the look-back window (years of 365 days).
    :param min_days: Fewer look-back days (15 per used snapshot) give None.
    :return: Climatology, (n_targets, n_cells), or None.
    """
    times = pd.DatetimeIndex(snapshot_times)
    fit_end = pd.Timestamp(fit_end)
    lookback_start = fit_end - pd.Timedelta(days=365 * years)
    used = (times <= fit_end) & (times > lookback_start)
    if 15 * used.sum() < min_days:
        return None
    t_target = window_centres(target_times, record_end)
    t_used = window_centres(times[used], record_end)
    values, t = at_annual_phase(t_used, snapshots[used], t_target)

    # Mean and least-squares slope (1/yr) per target and cell
    mean = np.nanmean(values, axis=0)
    mean_t = np.nanmean(t, axis=0)
    dt = t - mean_t
    slope = np.nansum((values - mean) * dt[..., None], axis=0)
    slope /= np.nansum(dt**2, axis=0)[:, None]
    return np.clip(mean + slope * (t_target - mean_t)[:, None], 0.0, 1.0)


def all_prior_years_daily(daily, fit_end, days, min_days=MIN_DAYS):
    """All-prior-years climatology from daily data.

    Backward-looking: uses all days up to and including `fit_end`.

    :param daily: Daily concentration, dims (time, x, y).
    :param fit_end: Last day that may be used (inclusive).
    :param days: Target days (real calendar), with one margin day each side.
    :param min_days: Fewer days from the record start to `fit_end` give None.
    :return: Climatology with dims (time, x, y) on `days`, or None.
    """
    prior_days = daily.sel(time=slice(None, fit_end))
    if prior_days.time.size < min_days:
        return None
    prior_noleap = prior_days.convert_calendar("noleap")
    climatology = prior_noleap.groupby("time.dayofyear").mean("time")

    days_noleap = days.convert_calendar("noleap")
    series = climatology.sel(dayofyear=days_noleap.time.dt.dayofyear)
    series = series.drop_vars("dayofyear")
    series = series.convert_calendar("standard", missing=np.nan)
    return series.interpolate_na("time").transpose("time", "x", "y")


def lookback_trend_daily(daily, fit_end, days, years=10, min_days=MIN_DAYS):
    """10-yr climatology + linear trend from daily data.

    The look-back covers the `years` x 365 days up to `fit_end`. The trend is the
    least-squares slope of the climatological anomaly against time, per cell and day
    of year; each line passes through 0 at that day's mean time, since the anomaly
    has zero mean per day of year. Climatology plus trend is clipped to [0, 1].

    :param daily: Daily concentration, dims (time, x, y).
    :param fit_end: Last day that may be used (inclusive).
    :param days: Target days (real calendar), with one margin day each side.
    :param years: Length of the look-back window (years of 365 days).
    :param min_days: Fewer look-back days give None (early fit ends).
    :return: Climatology with dims (time, x, y) on `days`, or None.
    """
    lookback_start = pd.Timestamp(fit_end) - pd.Timedelta(days=365 * years - 1)
    lookback_days = daily.sel(time=slice(lookback_start, fit_end))
    if lookback_days.time.size < min_days:
        return None
    lookback_noleap = lookback_days.convert_calendar("noleap")

    # Day of year and time in years (365-day calendar) of every look-back day
    lookback_doy = lookback_noleap.time.dt.dayofyear
    lookback_t = lookback_noleap.time.dt.year + (lookback_doy - 1) / 365

    # Daily climatology and the mean time of each day of year
    climatology = lookback_noleap.groupby(lookback_doy).mean("time")
    mean_t = lookback_t.groupby(lookback_doy).mean("time")

    # Least-squares slope (1/yr) of the climatological anomaly per cell and day of year
    anomaly = lookback_noleap.groupby(lookback_doy) - climatology
    dt = lookback_t.groupby(lookback_doy) - mean_t
    slope_num = (anomaly * dt).groupby(lookback_doy).sum("time")
    slope_den = (dt**2).groupby(lookback_doy).sum("time")
    slope = slope_num / slope_den

    # Climatology plus the trend extrapolated to each target day, clipped to [0, 1]
    days_noleap = days.convert_calendar("noleap")
    target_doy = days_noleap.time.dt.dayofyear
    target_t = days_noleap.time.dt.year + (target_doy - 1) / 365
    series = climatology.sel(dayofyear=target_doy) + slope.sel(dayofyear=target_doy) * (
        target_t - mean_t.sel(dayofyear=target_doy)
    )
    series = series.clip(0.0, 1.0).drop_vars("dayofyear")
    series = series.convert_calendar("standard", missing=np.nan)
    return series.interpolate_na("time").transpose("time", "x", "y")


def build_cache(snapshots, mask, record_end, fit_ends, settings):
    """Both 15-day climatologies on the fit and forecast snapshots of each fit end.

    A fit end is skipped if its fit window starts before the first snapshot, if it has
    fewer than `min_forecast_snapshots` forecast snapshots, or if a climatology has too
    few days.

    :param snapshots: 15-day snapshots, dims (time, x, y), in memory.
    :param mask: Boolean mask of the cells to use, dims (x, y).
    :param record_end: Last day of the data (end of the last window).
    :param fit_ends: Fit ends (DatetimeIndex).
    :param settings: Dict with fit_window_days, forecast_days, min_forecast_snapshots,
        min_climatology_days and lookback_trend_years (configs/hindcast.toml).
    :return: Dataset with the climatologies (fit_end, snapshot, cell), the snapshot
        times, the number of fit snapshots and the mask; padded with NaN/NaT to the
        largest number of snapshots per fit end.
    """
    snapshot_cells = utils.to_space_time(snapshots.values, mask.values).T
    snapshot_times = snapshots.time.values
    record_start = pd.Timestamp(snapshot_times[0])

    # One row per usable fit end; snapshots are the fit window then the forecast
    rows = []
    for fit_end in fit_ends:
        fit_times, forecast_times = data.fit_and_forecast_times(
            snapshot_times,
            fit_end,
            settings["fit_window_days"],
            settings["forecast_days"],
        )
        fit_start = fit_end - pd.Timedelta(days=settings["fit_window_days"])
        if fit_start < record_start:
            continue
        if forecast_times.size < settings["min_forecast_snapshots"]:
            continue
        target_times = np.concatenate([fit_times, forecast_times])

        all_prior = all_prior_years_15day(
            snapshot_cells,
            snapshot_times,
            record_end,
            fit_end,
            target_times,
            settings["min_climatology_days"],
        )
        lookback_trend = lookback_trend_15day(
            snapshot_cells,
            snapshot_times,
            record_end,
            fit_end,
            target_times,
            settings["lookback_trend_years"],
            settings["min_climatology_days"],
        )
        if all_prior is None or lookback_trend is None:
            continue

        rows.append(
            {
                "fit_end": fit_end,
                "snapshot_time": target_times,
                "n_fit": fit_times.size,
                "all_prior_years": all_prior,
                "lookback_trend": lookback_trend,
            }
        )

    # Pad to a common number of snapshots per fit end
    n_cells = int(mask.sum())
    n_snapshots = max(row["snapshot_time"].size for row in rows)
    shape = (len(rows), n_snapshots, n_cells)
    all_prior_years = np.full(shape, np.nan, dtype="float32")
    lookback_trend = np.full(shape, np.nan, dtype="float32")
    snapshot_time = np.full(
        (len(rows), n_snapshots), np.datetime64("NaT"), "datetime64[ns]"
    )
    for n_row, row in enumerate(rows):
        n = row["snapshot_time"].size
        all_prior_years[n_row, :n] = row["all_prior_years"]
        lookback_trend[n_row, :n] = row["lookback_trend"]
        snapshot_time[n_row, :n] = row["snapshot_time"]

    return xr.Dataset(
        {
            "all_prior_years": (["fit_end", "snapshot", "cell"], all_prior_years),
            "lookback_trend": (["fit_end", "snapshot", "cell"], lookback_trend),
            "snapshot_time": (["fit_end", "snapshot"], snapshot_time),
            "n_fit": ("fit_end", [row["n_fit"] for row in rows]),
            "mask": (["x", "y"], mask.values),
        },
        coords={
            "fit_end": [row["fit_end"] for row in rows],
            "x": mask.x.values,
            "y": mask.y.values,
        },
        attrs={
            "description": (
                "Backward-looking climatologies (snapshots up to each fit end only) "
                "on the fit snapshots (first n_fit) and forecast snapshots of each fit "
                "end, masked cells in the order of utils.to_space_time; see "
                "icedmd.climatology and scripts/build_climatologies.py"
            ),
        },
    )


def write_cache(path, climatologies, inputs):
    """Write climatologies to a netCDF file, with the inputs that made them.

    :param path: Output file.
    :param climatologies: Dataset of climatologies.
    :param inputs: Dict of the inputs (strings or numbers), stored as attributes.
    """
    climatologies = climatologies.assign_attrs(
        {f"input_{key}": str(value) for key, value in inputs.items()}
    )
    encoding = {name: {"zlib": True, "complevel": 4} for name in climatologies}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    climatologies.to_netcdf(path, encoding=encoding)
