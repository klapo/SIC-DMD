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
- `fit_ensemble`: bagged members, each a separate fit
- `forecast_ensemble`: mean, spread and member SIA of the bagged members' forecast
"""

import tomllib
import warnings

import numpy as np
from pydmd import BOPDMD
from pydmd.preprocessing import zero_mean_preprocessing
from pydmd.preprocessing.pre_post_processing import PrePostProcessingDMD
from pydmd.utils import compute_svd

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

    Without bagging only; see `fit_ensemble` for bagging. Warns if the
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


def fit_ensemble(config, fit_data, fit_times):
    """Manual bagging: every member is its own BOPDMD fit to a random subset.

    Member n is fit with `num_trials=1` and the seed `seed + n` to a random fraction
    `trial_size` of the snapshots, and keeps its own eigenvalues, modes and amplitudes.
    The eigenvalues of each member are sorted by their imaginary part, so a column of
    `eigs` is the same term in every member, and the spread of its real part (growth or
    decay) and of its imaginary part (period) can be evaluated separately.

    PyDMD's own bagging (`num_trials` > 1) is not used because it pools the spread of
    the real and imaginary parts into one standard deviation, which its forecast then
    adds to the real part only, i.e. as spurious growth or decay.

    :param config: Model config, from `read_config`, with an integer svd_rank,
        use_proj = true and num_trials > 0 (the number of members).
    :param fit_data: Data to fit, (n_space, n_fit).
    :param fit_times: Times of the fit snapshots (days), (n_fit,).
    :return: (eigs, modes, amplitudes) of the members: (n_members, rank),
        (n_members, n_space, rank) and (n_members, rank).
    """
    if config["bagging"]["num_trials"] == 0:
        raise ValueError("fit_ensemble() is for configs with bagging")
    if config.get("preprocessing", {}).get("zero_mean", False):
        raise ValueError("fit_ensemble() does not support zero-mean models")
    settings = bopdmd_settings(config)
    n_members, rank = settings.pop("num_trials"), settings["svd_rank"]
    base_seed = settings.pop("seed")

    # Project onto the leading spatial modes once, instead of in every member's fit (as
    # use_proj does); the fits are the same, but do not repeat the SVD of the full data
    basis = compute_svd(fit_data, rank)[0]
    projected_data = basis.T @ fit_data

    eigs = np.zeros((n_members, rank), dtype=complex)
    modes = np.zeros((n_members, fit_data.shape[0], rank), dtype=complex)
    amplitudes = np.zeros((n_members, rank), dtype=complex)
    for n_member in range(n_members):
        model = BOPDMD(num_trials=1, seed=base_seed + n_member, **settings)
        model.fit(projected_data, fit_times)
        order = np.argsort(model.eigs.imag)
        eigs[n_member] = model.eigs[order]
        modes[n_member] = basis @ model.modes[:, order]
        amplitudes[n_member] = model.amplitudes[order]
    return eigs, modes, amplitudes


def forecast_ensemble(eigs, modes, amplitudes, forecast_times, cell_area_km2):
    """Ensemble forecast of the bagged members, one member at a time.

    Each member is forecast with its own eigenvalues, modes and amplitudes and clipped
    to [0, 1] before averaging. Members are computed one at a time, so their
    forecasts are never all in memory.

    :param eigs: Eigenvalues of the members, (n_members, rank), from `fit_ensemble`.
    :param modes: Modes of the members, (n_members, n_space, rank).
    :param amplitudes: Amplitudes of the members, (n_members, rank).
    :param forecast_times: Forecast times on the clock of the fit times (days).
    :param cell_area_km2: Area of one cell in km^2, for the member SIA.
    :return: (mean, std, member_sia): mean and standard deviation over the clipped
        members, (n_space, n_forecast), and the SIA (10^6 km^2) of every member,
        (n_members, n_forecast).
    """
    n_members, n_space = modes.shape[:2]
    total = np.zeros((n_space, len(forecast_times)))
    total_squares = np.zeros((n_space, len(forecast_times)))
    member_sia = np.zeros((n_members, len(forecast_times)))
    for n_member in range(n_members):
        time_dynamics = amplitudes[n_member, :, None] * np.exp(
            np.outer(eigs[n_member], forecast_times)
        )
        member = utils.clip_concentration((modes[n_member] @ time_dynamics).real)
        total += member
        total_squares += member**2
        member_sia[n_member] = member.sum(axis=0) * cell_area_km2 / 1e6
    mean = total / n_members
    std = np.sqrt(np.maximum(total_squares / n_members - mean**2, 0.0))
    return mean, std, member_sia
