"""
Sea ice concentration data: 15-day snapshots, fit/forecast times, mask, sea ice area.

The data are OSI SAF sea ice concentration coarsened from 25 km to 150 km (6 x 6
cells), on a 72 x 72 grid. Concentration is a fraction (0-1) of the whole 150 km
cell, so land counts as zero ice. The hindcast uses the 15-day snapshots of the
whole record, in one file (scripts/build_data.py).

- `open_snapshots`: the 15-day snapshots of the whole record
- `fit_and_forecast_times`: snapshot times of one fit window and its forecast
- `mask_mean_concentration`: cells whose mean concentration exceeds a threshold
- `sea_ice_area`: sea ice area (10^6 km^2) over the masked cells
- `coarsen_days`: daily 25 km concentration averaged to the 150 km grid
- `average_15day`: the 15-day snapshots from the coarsened days
"""

import os

import pandas as pd
import xarray as xr

# The 15-day snapshots of the whole record
SNAPSHOT_FILE = "coarsened-15day.anemoi.v2026-12-09.nc"

# Last day of the record: the last snapshot window holds only 2024-07-11 to 2024-07-14
RECORD_END = "2024-07-14"

# Cells per block in each direction: 6 x 25 km = 150 km
BLOCK = 6

# Area of one 150 km cell (6 x 6 cells of 25 km), in km^2
CELL_AREA_KM2 = (25 * BLOCK) ** 2


def open_snapshots(data_dir, file_name=SNAPSHOT_FILE):
    """Read the 15-day snapshots of the whole record.

    Consecutive 15-day windows start on the first day of the record (1989-01-01);
    each snapshot is time-stamped with the first day of its window and is the mean
    of the daily data over it. The last window holds only the days left at the end
    of the record (2024-07-11 to 2024-07-14). Missing values are set to 0 (no ice).

    :param data_dir: Folder with the snapshot file.
    :param file_name: Name of the snapshot file.
    :return: 15-day snapshots, DataArray with dims (time, x, y), in memory.
    """
    path = os.path.join(data_dir, file_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No snapshot file {path}")
    snapshots = xr.load_dataset(path).concentration
    return snapshots.transpose("time", "x", "y").fillna(0)


def fit_and_forecast_times(snapshot_times, fit_end, fit_window_days, forecast_days):
    """Snapshot times of the fit window and of the forecast period of one fit end.

    The fit window holds the snapshots from `fit_end` - `fit_window_days` to
    `fit_end` (both inclusive); the forecast period the snapshots after `fit_end`, up
    to `fit_end` + `forecast_days`.

    :param snapshot_times: All snapshot time stamps (numpy datetime64).
    :param fit_end: Last day of the fit window.
    :param fit_window_days: Length of the fit window (days).
    :param forecast_days: Length of the forecast period (days).
    :return: (fit_times, forecast_times), numpy datetime64 arrays.
    """
    times = pd.DatetimeIndex(snapshot_times)
    fit_end = pd.Timestamp(fit_end)
    fit_start = fit_end - pd.Timedelta(days=fit_window_days)
    forecast_end = fit_end + pd.Timedelta(days=forecast_days)
    fit_times = times[(times >= fit_start) & (times <= fit_end)]
    forecast_times = times[(times > fit_end) & (times <= forecast_end)]
    return fit_times.values, forecast_times.values


def mask_mean_concentration(concentration, threshold=0.01):
    """Cells whose mean concentration over the given times exceeds `threshold`.

    :param concentration: Concentration, dims (time, x, y).
    :param threshold: Mean concentration (fraction) a cell must exceed.
    :return: Boolean mask, dims (x, y).
    """
    return (concentration.mean("time") > threshold).compute()


def sea_ice_area(concentration, mask, cell_area_km2=CELL_AREA_KM2):
    """Sea ice area (10^6 km^2) over the masked cells, without a threshold.

    SIA = sum of concentration x cell area over the masked cells, as in SIPN South.

    :param concentration: Concentration, dims (time, x, y) or (x, y).
    :param mask: Boolean mask, dims (x, y).
    :param cell_area_km2: Area of one cell in km^2.
    :return: Sea ice area in 10^6 km^2, dims (time,) or a scalar.
    """
    return concentration.where(mask, 0).sum(["x", "y"]) * cell_area_km2 / 1e6


def coarsen_days(days):
    """Daily 25 km concentration averaged over 6 x 6 blocks (x, then y).

    :param days: Daily concentration, DataArray with dims (time, x, y), in memory.
    :return: Dataset with the coarsened `concentration`.
    """
    return (
        days.to_dataset(name="concentration")
        .coarsen(x=BLOCK, boundary="trim")
        .mean()
        .coarsen(y=BLOCK, boundary="trim")
        .mean()
    )


def average_15day(coarsened):
    """15-day snapshots from the coarsened days.

    The days are joined as one dask chunk per dataset and averaged over consecutive
    15-day windows from the first day; each snapshot is stamped with the first day of
    its window.

    :param coarsened: List of coarsened daily datasets (`coarsen_days`), consecutive in
        time, e.g. one per year.
    :return: Dataset with the 15-day `concentration`, in memory.
    """
    lengths = tuple(days.time.size for days in coarsened)
    daily = xr.concat(coarsened, dim="time").chunk({"time": lengths})
    return daily.resample(time="15D").mean().compute()
