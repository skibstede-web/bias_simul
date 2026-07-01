"""Analytical sweep helpers for NIR diversion-decision probabilities."""

from collections.abc import Sequence
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bias_simul.probabilities import (
    dwcr95,
    p_nir_says_acceptable,
    p_nir_says_unacceptable,
)

TRULY_ACCEPTABLE = "truly_acceptable"
TRULY_UNACCEPTABLE = "truly_unacceptable"

PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE = (
    "p_nir_says_acceptable_given_material_truly_unacceptable"
)
PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE = (
    "p_nir_says_unacceptable_given_material_truly_acceptable"
)

SWEEP_COLUMNS = [
    "true_concentration",
    "bias",
    "rmsep",
    "lower_limit",
    "upper_limit",
    "dwcr95",
    "material_state",
    "p_nir_says_acceptable",
    "p_nir_says_unacceptable",
    PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE,
    PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE,
]

FloatArray = NDArray[np.float64]


def _validate_limits(lower_limit: float, upper_limit: float) -> None:
    if upper_limit <= lower_limit:
        msg = "upper_limit must be greater than lower_limit"
        raise ValueError(msg)


def _as_float_array(values: Sequence[float] | FloatArray, name: str) -> FloatArray:
    array = cast(FloatArray, np.asarray(values, dtype=np.float64))
    if array.ndim != 1:
        msg = f"{name} must be one-dimensional"
        raise ValueError(msg)
    return array


def _validate_positive_values(values: FloatArray, name: str) -> None:
    if np.any(values <= 0):
        msg = f"all {name} values must be greater than 0"
        raise ValueError(msg)


def _probability_row(
    true_concentration: float,
    bias: float,
    rmsep: float,
    lower_limit: float,
    upper_limit: float,
) -> dict[str, float | str]:
    state = material_state(true_concentration, lower_limit, upper_limit)
    probability_acceptable = p_nir_says_acceptable(
        true_concentration=true_concentration,
        bias=bias,
        rmsep=rmsep,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    probability_unacceptable = p_nir_says_unacceptable(
        true_concentration=true_concentration,
        bias=bias,
        rmsep=rmsep,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    is_truly_unacceptable = state == TRULY_UNACCEPTABLE

    return {
        "true_concentration": true_concentration,
        "bias": bias,
        "rmsep": rmsep,
        "lower_limit": lower_limit,
        "upper_limit": upper_limit,
        "dwcr95": dwcr95(rmsep, lower_limit, upper_limit),
        "material_state": state,
        "p_nir_says_acceptable": probability_acceptable,
        "p_nir_says_unacceptable": probability_unacceptable,
        PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE: (
            probability_acceptable if is_truly_unacceptable else np.nan
        ),
        PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE: (
            np.nan if is_truly_unacceptable else probability_unacceptable
        ),
    }


def material_state(
    true_concentration: float,
    lower_limit: float,
    upper_limit: float,
) -> str:
    """Return whether true concentration is inside or outside diversion limits."""
    _validate_limits(lower_limit, upper_limit)
    if lower_limit <= true_concentration <= upper_limit:
        return TRULY_ACCEPTABLE
    return TRULY_UNACCEPTABLE


def make_true_concentration_grid(
    lower_limit: float,
    upper_limit: float,
    margin: float = 20.0,
    step: float = 1.0,
) -> FloatArray:
    """Return a true-concentration grid spanning limits plus margin."""
    _validate_limits(lower_limit, upper_limit)
    if margin < 0:
        msg = "margin must be greater than or equal to 0"
        raise ValueError(msg)
    if step <= 0:
        msg = "step must be greater than 0"
        raise ValueError(msg)

    start = lower_limit - margin
    stop = upper_limit + margin
    count = int(np.floor((stop - start) / step)) + 1
    grid = start + step * np.arange(count + 1, dtype=np.float64)
    return grid[grid <= stop + step * 1e-9]


def decision_probability_curve(
    true_concentrations: Sequence[float] | FloatArray,
    bias: float,
    rmsep: float,
    lower_limit: float,
    upper_limit: float,
) -> pd.DataFrame:
    """Return decision probabilities across true concentration values."""
    concentrations = _as_float_array(true_concentrations, "true_concentrations")
    rows = [
        _probability_row(
            true_concentration=float(true_concentration),
            bias=bias,
            rmsep=rmsep,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )
        for true_concentration in concentrations
    ]
    return pd.DataFrame(rows, columns=SWEEP_COLUMNS)


def bias_sweep_at_true_concentration(
    true_concentration: float,
    biases: Sequence[float] | FloatArray,
    rmsep: float,
    lower_limit: float,
    upper_limit: float,
) -> pd.DataFrame:
    """Return decision probabilities across analytical bias values."""
    bias_values = _as_float_array(biases, "biases")
    rows = [
        _probability_row(
            true_concentration=true_concentration,
            bias=float(bias),
            rmsep=rmsep,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )
        for bias in bias_values
    ]
    return pd.DataFrame(rows, columns=SWEEP_COLUMNS)


def dwcr_sweep_at_true_concentration(
    true_concentration: float,
    dwcr95_values: Sequence[float] | FloatArray,
    bias: float,
    lower_limit: float,
    upper_limit: float,
) -> pd.DataFrame:
    """Return decision probabilities across DWCR95 values."""
    _validate_limits(lower_limit, upper_limit)
    dwcr_values = _as_float_array(dwcr95_values, "dwcr95_values")
    _validate_positive_values(dwcr_values, "DWCR95")

    diversion_window = upper_limit - lower_limit
    rows = [
        _probability_row(
            true_concentration=true_concentration,
            bias=bias,
            rmsep=float(dwcr_value * diversion_window / 4),
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )
        for dwcr_value in dwcr_values
    ]
    return pd.DataFrame(rows, columns=SWEEP_COLUMNS)


def bias_dwcr_grid_at_true_concentration(
    true_concentration: float,
    biases: Sequence[float] | FloatArray,
    dwcr95_values: Sequence[float] | FloatArray,
    lower_limit: float,
    upper_limit: float,
) -> pd.DataFrame:
    """Return tidy decision probabilities for every bias and DWCR95 combination."""
    _validate_limits(lower_limit, upper_limit)
    bias_values = _as_float_array(biases, "biases")
    dwcr_values = _as_float_array(dwcr95_values, "dwcr95_values")
    _validate_positive_values(dwcr_values, "DWCR95")

    diversion_window = upper_limit - lower_limit
    rows = [
        _probability_row(
            true_concentration=true_concentration,
            bias=float(bias),
            rmsep=float(dwcr_value * diversion_window / 4),
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )
        for bias in bias_values
        for dwcr_value in dwcr_values
    ]
    return pd.DataFrame(rows, columns=SWEEP_COLUMNS)
