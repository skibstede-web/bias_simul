"""Tests for analytical NIR diversion-decision probabilities."""

import pytest

from bias_simul.probabilities import (
    dwcr95,
    p_nir_says_acceptable,
    p_nir_says_acceptable_given_material_truly_unacceptable,
    p_nir_says_unacceptable,
    p_nir_says_unacceptable_given_material_truly_acceptable,
)


def test_dwcr95_calculation() -> None:
    assert dwcr95(rmsep=10, lower_limit=80, upper_limit=120) == pytest.approx(1.0)


def test_zero_bias_on_target_false_diversion_probability() -> None:
    probability = p_nir_says_unacceptable_given_material_truly_acceptable(
        true_concentration=100,
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    assert probability == pytest.approx(0.0455, abs=0.001)


def test_zero_bias_high_side_missed_diversion_probability() -> None:
    probability = p_nir_says_acceptable_given_material_truly_unacceptable(
        true_concentration=125,
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    assert probability == pytest.approx(0.3085, abs=0.001)


def test_zero_bias_low_side_missed_diversion_probability_symmetry() -> None:
    low_side_probability = p_nir_says_acceptable_given_material_truly_unacceptable(
        true_concentration=75,
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )
    high_side_probability = p_nir_says_acceptable_given_material_truly_unacceptable(
        true_concentration=125,
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    assert low_side_probability == pytest.approx(0.3085, abs=0.001)
    assert low_side_probability == pytest.approx(high_side_probability)


def test_positive_bias_creates_asymmetric_quality_risk() -> None:
    low_side_probability = p_nir_says_acceptable_given_material_truly_unacceptable(
        true_concentration=75,
        bias=10,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )
    high_side_probability = p_nir_says_acceptable_given_material_truly_unacceptable(
        true_concentration=125,
        bias=10,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    assert low_side_probability > high_side_probability


def test_negative_bias_creates_opposite_asymmetric_quality_risk() -> None:
    low_side_probability = p_nir_says_acceptable_given_material_truly_unacceptable(
        true_concentration=75,
        bias=-10,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )
    high_side_probability = p_nir_says_acceptable_given_material_truly_unacceptable(
        true_concentration=125,
        bias=-10,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    assert high_side_probability > low_side_probability


@pytest.mark.parametrize(
    "rmsep",
    [0, -1],
)
def test_rmsep_must_be_positive(rmsep: float) -> None:
    with pytest.raises(ValueError, match="rmsep"):
        p_nir_says_acceptable(
            true_concentration=100,
            bias=0,
            rmsep=rmsep,
            lower_limit=80,
            upper_limit=120,
        )


@pytest.mark.parametrize(
    ("lower_limit", "upper_limit"),
    [(120, 120), (121, 120)],
)
def test_upper_limit_must_be_greater_than_lower_limit(
    lower_limit: float,
    upper_limit: float,
) -> None:
    with pytest.raises(ValueError, match="upper_limit"):
        p_nir_says_unacceptable(
            true_concentration=100,
            bias=0,
            rmsep=10,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )


def test_truly_unacceptable_probability_rejects_true_concentration_inside_limits() -> (
    None
):
    with pytest.raises(ValueError, match="outside"):
        p_nir_says_acceptable_given_material_truly_unacceptable(
            true_concentration=100,
            bias=0,
            rmsep=10,
            lower_limit=80,
            upper_limit=120,
        )


def test_truly_acceptable_probability_rejects_true_concentration_outside_limits() -> (
    None
):
    with pytest.raises(ValueError, match="inside"):
        p_nir_says_unacceptable_given_material_truly_acceptable(
            true_concentration=125,
            bias=0,
            rmsep=10,
            lower_limit=80,
            upper_limit=120,
        )
