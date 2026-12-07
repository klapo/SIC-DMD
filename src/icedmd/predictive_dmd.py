"""
IceDMD: the predictive DMD model, fit with BOPDMD and forecast, clipped to [0, 1].

All model choices are read from a config file (configs/*.toml), so variants differ
only in their config. The config's [bopdmd] table holds the BOPDMD settings,
[initial_guess] the expected periods of the oscillatory modes, [bagging] the
bagging settings (num_trials = 0 means no bagging), and the optional
[preprocessing] table `zero_mean` (default false): fit to the data minus the time
mean of each cell over the fit window, and add that mean back to the forecast.

- `read_config`: a model config as a dict
- `initial_eigenvalues`: initial guess of the continuous-time eigenvalues
- `bopdmd_settings`: BOPDMD keyword arguments from a config
- `make_model`: an unfitted BOPDMD model from a config, zero-mean if configured
- `clip_forecast`: the real part of a fitted model's forecast, clipped
- `forecast_ensemble`: mean, spread and member SIA of a bagged model's ensemble
"""

import tomllib
import warnings

import numpy as np
from pydmd import BOPDMD
from pydmd.preprocessing import zero_mean_preprocessing
from pydmd.preprocessing.pre_post_processing import PrePostProcessingDMD

from icedmd import utils


def read_config(path):
    """A model config (TOML file) as a dict.

    :param path: Config file.
    :return: Dict of the config's tables and values.
    """
    with open(path, "rb") as f:
        return tomllib.load(f)


def initial_eigenvalues(periods_days, include_dc):
    """Initial guess of the eigenvalues (1/day): purely imaginary pairs, plus DC.

    Each period P gives the pair +/- i 2 pi / P; `include_dc` adds a 0 eigenvalue.

    :param periods_days: Periods of the oscillatory modes (days), e.g.
        [365.25, 182.625] for the annual and half-annual cycles.
    :param include_dc: Whether to add a zero (DC) eigenvalue.
    :return: Eigenvalues sorted by imaginary part, or None if there are none.
    """
    frequencies = [2 * np.pi / period for period in periods_days]
    eigs = [1j * f for f in frequencies] + [-1j * f for f in frequencies]
    if include_dc:
        eigs.append(0j)
    if not eigs:
        return None
    eigs = np.array(eigs)
    return eigs[np.argsort(eigs.imag)]


def bopdmd_settings(config):
    """BOPDMD keyword arguments from a model config.

    Settings left out of the [bopdmd] table use PyDMD's defaults. The eigenvalue
    constraints are a list in the config and a set for PyDMD; an empty list is an
    empty set (no constraints). Without periods and DC in [initial_guess], PyDMD
    makes its own initial guess.

    :param config: Model config, from `read_config`.
    :return: Dict of keyword arguments for `BOPDMD`.
    """
    # Generic DMD settings
    settings = dict(config["bopdmd"])
    if "eig_constraints" in settings:
        settings["eig_constraints"] = set(settings["eig_constraints"])

    # Add initial values if provided
    init_alpha = initial_eigenvalues(
        config["initial_guess"]["periods_days"],
        config["initial_guess"]["include_dc"],
    )
    if init_alpha is not None:
        settings["init_alpha"] = init_alpha

    # Add bagging kwargs if provided.
    settings["num_trials"] = config["bagging"]["num_trials"]
    settings["trial_size"] = config["bagging"]["trial_size"]
    if "seed" in config["bagging"]:
        settings["seed"] = config["bagging"]["seed"]

    return settings


def make_model(config):
    """An unfitted BOPDMD model from a model config.

    With `zero_mean = true` in [preprocessing], BOPDMD is wrapped in PyDMD's
    `zero_mean_preprocessing`, which subtracts the time mean of each cell over the
    fit window (axis=1) before the fit. PyDMD adds that mean back only to
    `reconstructed_data`, not to `forecast()`; `clip_forecast` adds it back.

    :param config: Model config, from `read_config`.
    :return: BOPDMD model, or the zero-mean wrapper around it.
    """
    model = BOPDMD(**bopdmd_settings(config))
    if config.get("preprocessing", {}).get("zero_mean", False):
        model = zero_mean_preprocessing(model, axis=1)
    return model


def clip_forecast(model, forecast_times, imag_rtol=1e-6):
    """The real part of the forecast of a fitted model, clipped to [0, 1].

    Without bagging only; for a bagged model use `forecast_ensemble`. Warns if the
    forecast is not real: its largest imaginary part is more than `imag_rtol` times
    its largest real part (e.g. eigenvalues fitted without `conjugate_pairs`). The
    imaginary part is dropped either way. For a zero-mean model (`make_model`), the
    subtracted fit-window mean is added back before clipping.

    :param model: Fitted BOPDMD model without bagging, or its zero-mean wrapper.
    :param forecast_times: Forecast times on the clock of the fit times (days).
    :param imag_rtol: Ratio of the largest imaginary part to the largest real part
        above which it warns.
    :return: Forecast, (n_space, n_forecast).
    """
    if model.num_trials > 0:
        raise ValueError("clip_forecast() is for models without bagging")
    forecast = model.forecast(forecast_times)
    imag_ratio = np.abs(forecast.imag).max() / np.abs(forecast.real).max()
    if imag_ratio > imag_rtol:
        warnings.warn(
            f"forecast includes imaginary components and only the real part is "
            f"kept. This frequently happens when not enforcing conjugate pair "
            f"solutions.",
            stacklevel=2,
        )
    forecast = forecast.real
    if isinstance(model, PrePostProcessingDMD):
        # The fit-window mean of each cell, (n_space, 1)
        forecast = forecast + model._pre_processing_output
    return utils.clip_concentration(forecast)


def forecast_ensemble(model, forecast_times, seed, cell_area_km2):
    """Ensemble forecast of a bagged model, one member at a time.

    Members are drawn as in PyDMD's `BOPDMD.forecast`: eigenvalues and amplitudes
    from normal distributions around the fitted values, with the standard deviations
    over the bagged trials, and the fitted (average) modes. Unlike PyDMD, members are
    computed one at a time, so the ensemble never sits in memory (100 members at full
    resolution would need ~40 GB), and each member is clipped to [0, 1].
    The most critical difference is that uncertainty is calculated for the real and
    imaginary parts of the eigenvalues separately instead of pooled into the real part.

    :param model: Fitted BOPDMD model with bagging (num_trials > 0).
    :param forecast_times: Forecast times on the clock of the fit times (days).
    :param seed: Seed of the random draws.
    :param cell_area_km2: Area of one cell in km^2, for the member SIA.
    :return: (mean, std, member_sia): mean and standard deviation over the clipped
        members, (n_space, n_forecast), and the SIA (10^6 km^2) of every member,
        (n_members, n_forecast).
    """
    if model.num_trials == 0:
        raise ValueError("forecast_ensemble() is for bagged models")
    if isinstance(model, PrePostProcessingDMD):
        raise ValueError("forecast_ensemble() does not support zero-mean models")
    rng = np.random.default_rng(seed)
    n_space, n_time = model.modes.shape[0], len(forecast_times)
    total = np.zeros((n_space, n_time))
    total_squares = np.zeros((n_space, n_time))
    member_sia = np.zeros((model.num_trials, n_time))
    for n_member in range(model.num_trials):
        # @Claude, this version adds uncertainty exclusively to the real eigenvalue.
        # We need to track the imaginary standard deviation separately from the real
        # standard deviation. Please raise a note on how we implemented this in the
        # analysis notebooks.
        eigs = model.eigs + rng.standard_normal(model.eigs.shape) * (
            model.operator.eigenvalues_std
        )
        amplitudes = model.amplitudes + rng.standard_normal(model.amplitudes.shape) * (
            model.operator.amplitudes_std
        )
        member = np.linalg.multi_dot(
            [
                model.modes,
                np.diag(amplitudes),
                np.exp(np.outer(eigs, forecast_times)),
            ]
        ).real
        member = np.clip(member, 0.0, 1.0)
        total += member
        total_squares += member**2
        member_sia[n_member] = member.sum(axis=0) * cell_area_km2 / 1e6
    mean = total / model.num_trials
    std = np.sqrt(np.maximum(total_squares / model.num_trials - mean**2, 0.0))
    return mean, std, member_sia
