# Data

Put the input files in this folder. The 15-day files and the land mask are in git. The example data are built from the daily observations (below), which are on Zenodo (to be uploaded), as are the mrCOSTS fits.

## Inputs

| File | Size | Used by | Source |
|------|------|---------|--------|
| `OSI-SAF-sea-ice.anemoi.1989-01-01-2024-07-14.nc` | 772 MB | `build_data.py`, `build_withheld_data.py` | Zenodo (to be uploaded) |
| `OSI-SAF-sea-ice.2024-07-15-present.nc` | 51 MB | `build_withheld_data.py` | Zenodo (to be uploaded) |
| `coarsened-15day.anemoi.v2026-12-09.nc` | 18 MB | hindcast (`build_climatologies.py`, `run_hindcast.py`) | git, or built from the daily observations |
| `coarsened-15day.all-years.v2024-09-20.nc` | 36 MB | mrCOSTS notebook (Figs 1–5, S1) | git |
| `example-2022-12-01.nc` | 295 MB | example, Figs 6–8 (`run_example.py`, figure scripts) | Built from the daily observations |
| `land-mask.nc` | 1.5 MB | mrCOSTS notebook, Fig 8 | git |
| `mrCOSTS fits/*.nc` | 320 MB | mrCOSTS notebook (`fit = False`) | Zenodo (to be uploaded) |

- The daily observations are OSI SAF sea ice concentration (fraction of the cell, land as zero ice) on the 432 x 432, 25 km grid, 1989-01-01 to 2024-07-14. They come from the Anemoi dataset `full-sicsouth-osisaf-25p0km-1979-2026-24h-v1` (licence CC-BY-4.0, attribution EUMETSAT/OSI SAF).
- The daily observations of the withheld validation, 2024-07-15 to 2026-11-11, come from the same dataset, on the same grid.
- That dataset joins three OSI SAF products: OSI-450-a1 v3.1 (to 2002-12-31, and 2011-10-05 to 2012-07-23), OSI-458 v3.0 (2003-01-01 to 2011-10-04, and 2012-07-24 to 2020-12-31) and OSI-438 v3.0 (from 2021-01-01, including the whole withheld period).
- The 15-day file `coarsened-15day.anemoi.v2026-12-09.nc` holds these observations averaged over 6 x 6 cells (150 km) and over consecutive 15-day windows from 1989-01-01; the last window holds only 2024-07-11 to 2024-07-14.
- `coarsened-15day.all-years.v2024-09-20.nc` is the earlier version of that file, from OSI SAF v2.0 ([DOI](http://dx.doi.org/10.15770/EUM_SAF_OSI_0008)) on the same grid and windows. Only the mrCOSTS notebook uses it.
- The example file holds the full-resolution (25 km) daily data of the masked cells around the example fit end, with both backward-looking climatologies precomputed from the daily observations up to the fit end. Once it is built, the example forecast and its figures no longer need the daily observations.
- The mrCOSTS figures come from the saved fits. Refitting (`fit = True` in the notebook) with the pinned PyDMD gives somewhat different results.

## Generated

These are rebuilt by the scripts and not published:

- `climatology-cache.nc`: the hindcast climatologies (`build_climatologies.py`).
- `coarsened-15day.anemoi.withheld.nc`: the 15-day snapshots of the withheld validation, 2024-07-11 to 2026-10-28 (`build_withheld_data.py`).
- `../results/`: hindcast, withheld and example outputs (`run_hindcast.py`, `run_withheld.py`, `run_example.py`). The small hindcast and withheld outputs are in git.

## Building the data from the daily observations

Put `OSI-SAF-sea-ice.anemoi.1989-01-01-2024-07-14.nc` in this folder and run, from `scripts/`:

```bash
python build_data.py
```

It writes `coarsened-15day.anemoi.v2026-12-09.nc` and `example-2022-12-01.nc` into this folder. 37 days have no data in the observations (none after 2013-05-13); they are filled by linear interpolation in time from the valid days within 10 days.
