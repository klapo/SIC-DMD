# Blinding log of the withheld validation

Every time the observations after the training/validation period (2024-07-15 to 2026-11-11) were opened, up to and including the one evaluation run. The validation is described in the [README](../README.md#withheld-validation).

- 2026-12-03, by Claude, test of reading the downloaded dataset: the minimum, maximum and number of NaNs on 2026-09-15.
- 2026-12-03, in an exploratory notebook (not in this repo): one map of concentration and of its uncertainty on 2024-12-22, purely to see that the data exist and behave as expected.
- 2026-12-03, by Claude, data checks only: 850 days with no missing dates, values 0–1, no NaNs (land is 0), and the 6 × 6 coarsened mean of 2024-07-15 to 2024-07-25 compared with the 2024-06-26 snapshot of the record, to find the grid orientation, together with the total SIA of both. No forecast was made and nothing was scored.
- 2026-12-03, notebook cleanup: the same 2024-12-22 maps redrawn; the saved file checked for shape, attributes and zero concentration on land. Nothing summarised over the withheld period.
- 2026-12-11, by Claude, `build_withheld_data.py`: the 15-day snapshots built from the whole withheld file; looked at only the number and dates of the windows, the overall minimum and maximum, the number of NaNs, and the total SIA change from 2024-07-14 to 07-15. No forecast, no maps, nothing scored.
- 2026-12-11, by Claude, before the freeze: the dates of the 15-day snapshots, to check the 8 fit ends and the number of windows each one is scored on. No values read.
- 2026-12-11, `run_withheld.py`: the one evaluation run, from commit `3c941ab` (tag `withheld-freeze`). The data are no longer withheld from here on.
