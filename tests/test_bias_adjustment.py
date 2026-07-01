"""Tests for constrained NIR bias-adjustment simulation helpers."""

import numpy as np
import pandas as pd
import pytest

from bias_simul.bias_adjustment import (
    BiasAdjustmentConfig,
    add_adjusted_decisions_to_process,
    apply_bias_adjustment_to_process,
    calculate_adjusted_vs_unadjusted_metrics,
    estimate_bias_adjustment,
)
from bias_simul.process import (
    NIR_SAYS_ACCEPTABLE,
    NIR_SAYS_UNACCEPTABLE,
    TRULY_ACCEPTABLE,
    TRULY_UNACCEPTABLE,
    SpikeEvent,
    calculate_process_decision_metrics,
    simulate_process_run,
)


def test_valid_bias_adjustment_config() -> None:
    config = BiasAdjustmentConfig(
        target=100,
        reference_start_min=0,
        reference_end_min=5,
    )

    assert config.min_reference_points == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target": np.nan, "reference_start_min": 0, "reference_end_min": 5},
        {"target": 100, "reference_start_min": -1, "reference_end_min": 5},
        {"target": 100, "reference_start_min": 5, "reference_end_min": 5},
        {
            "target": 100,
            "reference_start_min": 0,
            "reference_end_min": 5,
            "min_reference_points": 0,
        },
        {
            "target": 100,
            "reference_start_min": 0,
            "reference_end_min": 5,
            "max_abs_beta": 0,
        },
    ],
)
def test_bias_adjustment_config_validation(
    kwargs: dict[str, float | int],
) -> None:
    with pytest.raises(ValueError):
        BiasAdjustmentConfig(**kwargs)


def test_estimate_bias_adjustment_applies_valid_beta() -> None:
    df = pd.DataFrame(
        {"time_min": [0, 1, 2, 3, 4], "nir_prediction": [110, 110, 110, 110, 110]}
    )
    config = BiasAdjustmentConfig(
        target=100,
        reference_start_min=0,
        reference_end_min=5,
        min_reference_points=3,
        max_abs_beta=None,
    )

    estimate = estimate_bias_adjustment(df, config)

    assert estimate.reference_mean_prediction == pytest.approx(110)
    assert estimate.estimated_bias == pytest.approx(10)
    assert estimate.beta_estimated == pytest.approx(-10)
    assert estimate.beta_applied == pytest.approx(-10)
    assert estimate.adjustment_applied is True
    assert estimate.reason == "applied"


def test_max_abs_beta_rejects_large_adjustment() -> None:
    df = pd.DataFrame(
        {"time_min": [0, 1, 2, 3, 4], "nir_prediction": [110, 110, 110, 110, 110]}
    )
    config = BiasAdjustmentConfig(
        target=100,
        reference_start_min=0,
        reference_end_min=5,
        min_reference_points=3,
        max_abs_beta=5,
    )

    estimate = estimate_bias_adjustment(df, config)

    assert estimate.beta_estimated == pytest.approx(-10)
    assert estimate.beta_applied == pytest.approx(0)
    assert estimate.adjustment_applied is False
    assert "max_abs_beta" in estimate.reason


def test_insufficient_reference_points_raises_value_error() -> None:
    df = pd.DataFrame(
        {"time_min": [0, 1, 2, 3, 4], "nir_prediction": [110, 110, 110, 110, 110]}
    )
    config = BiasAdjustmentConfig(
        target=100,
        reference_start_min=0,
        reference_end_min=5,
        min_reference_points=6,
    )

    with pytest.raises(ValueError, match="min_reference_points"):
        estimate_bias_adjustment(df, config)


@pytest.mark.parametrize(
    "df", [pd.DataFrame({"time_min": [0]}), pd.DataFrame({"nir_prediction": [100]})]
)
def test_missing_columns_raise_value_error(df: pd.DataFrame) -> None:
    config = BiasAdjustmentConfig(
        target=100,
        reference_start_min=0,
        reference_end_min=5,
        min_reference_points=1,
    )

    with pytest.raises(ValueError, match="missing required columns"):
        estimate_bias_adjustment(df, config)


def test_apply_bias_adjustment_to_process_adds_columns() -> None:
    df = pd.DataFrame(
        {"time_min": [0, 1, 2, 3, 4], "nir_prediction": [110, 110, 110, 110, 110]}
    )
    config = BiasAdjustmentConfig(
        target=100,
        reference_start_min=0,
        reference_end_min=5,
        min_reference_points=3,
    )

    adjusted_df, estimate = apply_bias_adjustment_to_process(df, config)

    expected_columns = {
        "nir_prediction_adjusted",
        "beta_estimated",
        "beta_applied",
        "bias_adjustment_applied",
        "bias_adjustment_reason",
        "reference_start_min",
        "reference_end_min",
        "reference_mean_prediction",
        "estimated_bias",
    }
    assert expected_columns.issubset(adjusted_df.columns)
    assert estimate.beta_applied == pytest.approx(-10)
    assert adjusted_df["nir_prediction_adjusted"].to_list() == pytest.approx([100] * 5)


def test_add_adjusted_decisions_to_process_works() -> None:
    df = pd.DataFrame(
        {
            "material_state": [TRULY_ACCEPTABLE, TRULY_ACCEPTABLE, TRULY_UNACCEPTABLE],
            "nir_prediction_adjusted": [100, 125, 100],
        }
    )

    adjusted_df = add_adjusted_decisions_to_process(
        df,
        lower_limit=80,
        upper_limit=120,
    )

    assert adjusted_df["nir_decision_adjusted"].to_list() == [
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_UNACCEPTABLE,
        NIR_SAYS_ACCEPTABLE,
    ]
    assert adjusted_df["decision_outcome_adjusted"].to_list() == [
        "acceptable_material_accepted",
        "acceptable_material_diverted",
        "unacceptable_material_accepted",
    ]


def test_adjusted_metrics_improve_deterministic_biased_process() -> None:
    process_df = simulate_process_run(
        batch_length_min=20,
        throughput_kg_per_min=5,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=10,
        rmsep=0.1,
        seed=42,
        spike_events=[SpikeEvent(start_min=12, duration_min=3, amplitude=-25)],
    )
    config = BiasAdjustmentConfig(
        target=100,
        reference_start_min=5,
        reference_end_min=10,
        min_reference_points=5,
        max_abs_beta=15,
    )

    adjusted_df, estimate = apply_bias_adjustment_to_process(process_df, config)
    adjusted_df = add_adjusted_decisions_to_process(
        adjusted_df,
        lower_limit=80,
        upper_limit=120,
    )
    comparison = calculate_adjusted_vs_unadjusted_metrics(adjusted_df).set_index(
        "scenario"
    )

    assert estimate.beta_estimated == pytest.approx(-10, abs=0.2)
    assert (
        comparison.loc[
            "bias_adjusted",
            "p_nir_says_acceptable_given_material_truly_unacceptable",
        ]
        <= comparison.loc[
            "unadjusted",
            "p_nir_says_acceptable_given_material_truly_unacceptable",
        ]
    )
    assert (
        comparison.loc[
            "bias_adjusted",
            "unacceptable_material_accepted_mass_kg",
        ]
        <= comparison.loc["unadjusted", "unacceptable_material_accepted_mass_kg"]
    )


def test_calculate_process_decision_metrics_backward_compatibility() -> None:
    process_df = simulate_process_run(
        batch_length_min=10,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        seed=1,
    )

    metrics = calculate_process_decision_metrics(process_df)

    assert metrics["n_observations"] == len(process_df)
