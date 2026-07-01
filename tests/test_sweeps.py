"""Tests for analytical sweep helpers."""

import numpy as np
import pandas as pd
import pytest

from bias_simul.sweeps import (
    PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE,
    PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE,
    bias_dwcr_grid_at_true_concentration,
    bias_sweep_at_true_concentration,
    decision_probability_curve,
    dwcr_sweep_at_true_concentration,
    make_true_concentration_grid,
    material_state,
)

EXPECTED_SWEEP_COLUMNS = {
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
}


def test_material_state_classifies_limits_inclusively() -> None:
    assert material_state(100, lower_limit=80, upper_limit=120) == "truly_acceptable"
    assert material_state(80, lower_limit=80, upper_limit=120) == "truly_acceptable"
    assert material_state(120, lower_limit=80, upper_limit=120) == "truly_acceptable"
    assert material_state(75, lower_limit=80, upper_limit=120) == "truly_unacceptable"
    assert material_state(125, lower_limit=80, upper_limit=120) == "truly_unacceptable"


def test_make_true_concentration_grid_covers_expected_range() -> None:
    grid = make_true_concentration_grid(
        lower_limit=80,
        upper_limit=120,
        margin=20,
        step=1,
    )

    assert grid[0] == pytest.approx(60)
    assert grid[-1] == pytest.approx(140)


def test_decision_probability_curve_returns_expected_columns() -> None:
    df = decision_probability_curve(
        true_concentrations=[75, 100, 125],
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    assert EXPECTED_SWEEP_COLUMNS.issubset(df.columns)


def test_decision_probability_curve_fills_conditional_probability_columns() -> None:
    df = decision_probability_curve(
        true_concentrations=[75, 100, 125],
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    ).set_index("true_concentration")

    assert pd.notna(df.loc[75, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE])
    assert pd.notna(df.loc[125, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE])
    assert pd.isna(df.loc[100, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE])
    assert pd.notna(df.loc[100, PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE])
    assert pd.isna(df.loc[75, PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE])
    assert pd.isna(df.loc[125, PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE])


def test_bias_sweep_at_true_concentration_returns_one_row_per_bias() -> None:
    biases = np.array([-10, 0, 10], dtype=np.float64)

    df = bias_sweep_at_true_concentration(
        true_concentration=100,
        biases=biases,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    assert len(df) == len(biases)
    assert df["bias"].to_list() == pytest.approx(biases)


def test_dwcr_sweep_at_true_concentration_converts_dwcr95_to_rmsep() -> None:
    df = dwcr_sweep_at_true_concentration(
        true_concentration=100,
        dwcr95_values=[1],
        bias=0,
        lower_limit=80,
        upper_limit=120,
    )

    assert df.loc[0, "rmsep"] == pytest.approx(10)


def test_bias_dwcr_grid_at_true_concentration_returns_one_row_per_combination() -> None:
    biases = [-10, 0, 10]
    dwcr95_values = [0.5, 1.0]

    df = bias_dwcr_grid_at_true_concentration(
        true_concentration=100,
        biases=biases,
        dwcr95_values=dwcr95_values,
        lower_limit=80,
        upper_limit=120,
    )

    assert len(df) == len(biases) * len(dwcr95_values)


def test_positive_bias_creates_higher_low_side_missed_diversion_probability() -> None:
    df = decision_probability_curve(
        true_concentrations=[75, 125],
        bias=10,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    ).set_index("true_concentration")

    assert (
        df.loc[75, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE]
        > df.loc[125, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE]
    )


def test_negative_bias_creates_higher_high_side_missed_diversion_probability() -> None:
    df = decision_probability_curve(
        true_concentrations=[75, 125],
        bias=-10,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    ).set_index("true_concentration")

    assert (
        df.loc[125, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE]
        > df.loc[75, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE]
    )


@pytest.mark.parametrize(
    ("lower_limit", "upper_limit"),
    [(120, 120), (121, 120)],
)
def test_material_state_validates_limits(
    lower_limit: float, upper_limit: float
) -> None:
    with pytest.raises(ValueError, match="upper_limit"):
        material_state(100, lower_limit=lower_limit, upper_limit=upper_limit)


@pytest.mark.parametrize("dwcr95_values", [[0], [-1], [0.5, -1]])
def test_dwcr_sweeps_validate_positive_dwcr95(dwcr95_values: list[float]) -> None:
    with pytest.raises(ValueError, match="DWCR95"):
        dwcr_sweep_at_true_concentration(
            true_concentration=100,
            dwcr95_values=dwcr95_values,
            bias=0,
            lower_limit=80,
            upper_limit=120,
        )
