# IceDMD: Antarctic Sea Ice Concentration Forecasting with Dynamic Mode Decomposition

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19679651.svg)](https://doi.org/10.5281/zenodo.19679651)
[![arXiv](https://img.shields.io/badge/arXiv-2604.26594-b31b1b.svg)](https://arxiv.org/abs/2604.26594)

This repository reproduces the figures and analysis of the manuscript "Multiscale decomposition reveals predictable interannual variability and climate trends in Antarctic sea ice loss" ([DOI](https://doi.org/10.48550/arXiv.2604.26594)).

![image](https://raw.githubusercontent.com/alan-turing-institute/IceDMD-Antarctic-Paper/refs/heads/main/figures/figure1.png)

It has two parts:

- **mrCOSTS analysis** (Figs 1–5, S1): a multiresolution decomposition of the 150 km, 15-day sea ice concentration record, in a notebook.
- **IceDMD forecasts** (Figs 6–8 and the hindcast): the `icedmd` package, a predictive DMD (BOPDMD with a constrained annual, half-annual and decaying mode), compared with damped anomaly persistence (DAP) and two backward-looking climatologies. The hindcast scores every method, and the variants of a DMD ablation study (rank and eigenvalue constraints), on the same 125 quarterly fit ends at 150 km and 15 days; the example forecast (Figs 6–8) runs for one year at the full 25 km, daily resolution from 2022-12-01.

## Requirements

- Python 3.11 and the packages in `environment.yml`, including a pinned PyDMD commit (installed by conda, see below).
- About 1 GB of disk for the hindcast and mrCOSTS inputs and outputs.
- For the full-resolution example (Figs 6–8): the daily observations (772 MB), the example data built from them (295 MB) and the example output (200 MB). It has been run on a 16 GB laptop.
- Linux or macOS; on Windows, use WSL.

## Setup

```bash
conda env create -f environment.yml
conda activate sic_dmd
```

This also installs `icedmd` from `src/` as an editable package.

All commands below run from `scripts/` and take no options: the scripts use fixed paths in the repo, and the settings are in `configs/`. Outputs go to `results/` and figures to `figures/`.

## Data

The inputs are listed in [`data/README.md`](data/README.md).

These files are in git, in `data/`; the hindcast needs nothing else:

- `coarsened-15day.anemoi.v2026-12-09.nc` (18 MB): the observations averaged to 150 km and 15 days, used by the hindcast.
- `coarsened-15day.all-years.v2024-09-20.nc` (36 MB): the earlier version of that file, from OSI SAF v2.0, used only by the mrCOSTS analysis.
- `land-mask.nc` (1.5 MB): the land mask on the 25 km grid.

The full-resolution example (Figs 6–8) also needs the daily observations, which are not in git:

- `OSI-SAF-sea-ice.anemoi.1989-01-01-2024-07-14.nc` (772 MB): OSI SAF daily sea ice concentration on the 25 km grid, 1989-01-01 to 2024-07-14, on Zenodo (to be uploaded). Put it into `data/`.

Then run `build_data.py` (from `scripts/`) to create `example-2022-12-01.nc` (295 MB), the input of the example forecast. The script also rebuilds the 15-day file of the hindcast.

The mrCOSTS figures come from saved fits, which you download from Zenodo (to be uploaded) into `data/`:

- `mrCOSTS fits/*.nc` (320 MB): the saved mrCOSTS fits behind Figs 1–5 and S1.

## Hindcast

```bash
python build_climatologies.py
python run_hindcast.py
python figure_regime_summary.py
python figure_ablation_regimes.py
```

`build_climatologies.py` writes the climatology cache (`data/climatology-cache.nc`, a few seconds). The climatologies use only the 15-day snapshots up to each fit end, the same ones the fit uses. `run_hindcast.py` runs the model configs listed in `configs/hindcast.toml`, the DMD ablation configs in `configs/dmd-ablation.toml` (if `run_ablation` is true) and the two climatologies, and writes one `results/hindcast.<name>.nc` for each (about 2 min); these outputs are also in git, so the figure scripts run without the first two steps.

## Example forecast (Figs 6–8)

```bash
python build_data.py
python run_example.py
python figure_6_example_sia.py
python figure_7_example_mae.py
python figure_8_example_maps.py
```

`build_data.py` needs the daily observations in `data/`. `run_example.py` takes about 1 min and writes a 200 MB output, which is not in git.

## mrCOSTS analysis (Figs 1–5, S1)

Run the notebook `mrCOSTS analysis/ice-dmd_mrcosts-figs.ipynb` with the `sic_dmd` kernel, or its script version:

```bash
python "mrCOSTS analysis/ice-dmd_mrcosts-figs.py"
```

By default (`fit = False`) it reads the saved fits from `data/mrCOSTS fits/` and reproduces the paper's figures. With `fit = True` it refits mrCOSTS and overwrites the saved fits.

## Reproducibility notes

- The hindcast and example outputs in git were made with the package versions in `environment.yml`, but with another BLAS/LAPACK build. The BOPDMD fits without eigenvalue constraints (configs `rank-5-no-constraints`, `rank-4-no-constraints` and `naive-auto-rank`) depend on that build, so a rerun can differ at a few fit ends; in an earlier comparison this changed the regime statistics of |SIA error| by up to about 0.02 × 10⁶ km². IceDMD, the constrained rank-4 fits, DAP and the climatologies reproduce to rounding. The constrained automatic-rank fits (`auto-rank-constraints`) have not been compared between builds.
- PyDMD is pinned to a commit of the `bopdmd-stability` branch of [klapo/PyDMD](https://github.com/klapo/PyDMD); the eigenvalue constraints the model uses exist only there.
- The mrCOSTS band assignment depends on the scikit-learn version, which is pinned too.
- Refitting mrCOSTS with the pinned PyDMD gives somewhat different results from the saved fits (e.g. band periods shift by a few percent) due to changes in PyDMD, so the paper's figures come from the saved fits.

## Figures

| Script | Paper figure | Description |
|--------|--------------|-------------|
| `ice-dmd_mrcosts-figs.ipynb` | Figure 1 | Overview (mrCOSTS components) |
| `ice-dmd_mrcosts-figs.ipynb` | Figure 2 | Interannual variability (mrCOSTS) |
| `ice-dmd_mrcosts-figs.ipynb` | Figure 3 | Background mode spatial patterns |
| `ice-dmd_mrcosts-figs.ipynb` | Figure 4 | mrCOSTS band amplitudes |
| `ice-dmd_mrcosts-figs.ipynb` | Figure 5 | mrCOSTS point diagnosis |
| `figure_6_example_sia.py` | Figure 6 | Sea ice area of the example forecasts |
| `figure_7_example_mae.py` | Figure 7 | Concentration error of the example forecasts |
| `figure_8_example_maps.py` | Figure 8 | Observed and forecast concentration maps |
| `figure_regime_summary.py` | (to be placed) | Hindcast errors by regime |
| `figure_ablation_regimes.py` | (to be placed) | Hindcast errors of the DMD ablation study by regime |
| `ice-dmd_mrcosts-figs.ipynb` | Suppl. S1 | mrCOSTS fit evaluation |

## Repository structure

```
src/icedmd/
  data.py             15-day snapshots, fit/forecast times, mask, SIA
  climatology.py      backward-looking climatologies
  predictive_dmd.py   IceDMD: config, BOPDMD settings, forecasts, bagging ensemble
  dap.py              damped anomaly persistence
  evaluate.py         MAE, SIA error, regime statistics
  utils.py            small common operations
  hindcast_dmd.py     hindcast loop for IceDMD
  hindcast_dap.py     hindcast loop for DAP
  hindcast_climatology.py  scores of the climatologies on the hindcast's fit ends
configs/              hindcast.toml, dmd-ablation.toml, example.toml and one file per
                      model variant
scripts/              data from the daily observations, climatologies, hindcast,
                      example, figures
results/              hindcast outputs (in git) and the example output (not in git)
data/                 inputs, see data/README.md
figures/              figures
mrCOSTS analysis/     the mrCOSTS notebook and its script version
```

## Citation

If you use this code or data in your work, please cite:

```bibtex
@misc{yatsyshin2026multiscaledecompositionrevealspredictable,
      title={Multiscale Decomposition Reveals Predictable Interannual Variability and Climate Trends in Antarctic Sea Ice Loss},
      author={Peter Yatsyshin and Karl Lapo and Oliver Strickson and Louisa van Zeeland and J. Scott Hosking and J. Nathan Kutz},
      year={2026},
      eprint={2604.26594},
      archivePrefix={arXiv},
      primaryClass={physics.ao-ph},
      url={https://arxiv.org/abs/2604.26594},
}
```
