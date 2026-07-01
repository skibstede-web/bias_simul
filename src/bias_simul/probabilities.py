"""Analytical probabilities for NIR diversion decisions."""

from scipy.stats import norm


def _validate_prediction_inputs(
    rmsep: float, lower_limit: float, upper_limit: float
) -> None:
    if rmsep <= 0:
        msg = "rmsep must be greater than 0"
        raise ValueError(msg)
    if upper_limit <= lower_limit:
        msg = "upper_limit must be greater than lower_limit"
        raise ValueError(msg)


def dwcr95(
    rmsep: float,
    lower_limit: float,
    upper_limit: float,
) -> float:
    """Return the Diversion Window Coverage Ratio using approximate 95% width."""
    _validate_prediction_inputs(rmsep, lower_limit, upper_limit)
    return 4 * rmsep / (upper_limit - lower_limit)


def p_nir_says_acceptable(
    true_concentration: float,
    bias: float,
    rmsep: float,
    lower_limit: float,
    upper_limit: float,
) -> float:
    """Return P(lower_limit <= NIR prediction <= upper_limit)."""
    _validate_prediction_inputs(rmsep, lower_limit, upper_limit)
    shifted_true = true_concentration + bias
    upper_z = (upper_limit - shifted_true) / rmsep
    lower_z = (lower_limit - shifted_true) / rmsep
    return float(norm.cdf(upper_z) - norm.cdf(lower_z))


def p_nir_says_unacceptable(
    true_concentration: float,
    bias: float,
    rmsep: float,
    lower_limit: float,
    upper_limit: float,
) -> float:
    """Return P(NIR prediction is outside the diversion limits)."""
    return 1 - p_nir_says_acceptable(
        true_concentration=true_concentration,
        bias=bias,
        rmsep=rmsep,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )


def p_nir_says_acceptable_given_material_truly_unacceptable(
    true_concentration: float,
    bias: float,
    rmsep: float,
    lower_limit: float,
    upper_limit: float,
) -> float:
    """Return missed-diversion probability for truly unacceptable material."""
    _validate_prediction_inputs(rmsep, lower_limit, upper_limit)
    if lower_limit <= true_concentration <= upper_limit:
        msg = "true_concentration must be outside the diversion limits"
        raise ValueError(msg)
    return p_nir_says_acceptable(
        true_concentration=true_concentration,
        bias=bias,
        rmsep=rmsep,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )


def p_nir_says_unacceptable_given_material_truly_acceptable(
    true_concentration: float,
    bias: float,
    rmsep: float,
    lower_limit: float,
    upper_limit: float,
) -> float:
    """Return false-diversion probability for truly acceptable material."""
    _validate_prediction_inputs(rmsep, lower_limit, upper_limit)
    if true_concentration < lower_limit or true_concentration > upper_limit:
        msg = "true_concentration must be inside the diversion limits"
        raise ValueError(msg)
    return p_nir_says_unacceptable(
        true_concentration=true_concentration,
        bias=bias,
        rmsep=rmsep,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
