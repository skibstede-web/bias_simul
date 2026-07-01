"""Tests for configurable NIR diversion decision rules."""

import numpy as np
import pytest

from bias_simul.decision_rules import (
    DecisionRuleConfig,
    add_rule_based_decisions_to_process,
    apply_confirmation_logic,
    apply_decision_rule,
    compare_raw_and_rule_based_metrics,
    raw_limit_decision,
    rolling_mean_signal,
)
from bias_simul.process import (
    NIR_SAYS_ACCEPTABLE,
    NIR_SAYS_UNACCEPTABLE,
    SpikeEvent,
    simulate_process_run,
)


def test_valid_decision_rule_config() -> None:
    config = DecisionRuleConfig(
        smoothing_window_points=3,
        confirmation_points=2,
        reset_confirmation_points=2,
        minimum_diversion_points=3,
    )

    assert config.smoothing_window_points == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"smoothing_window_points": 0},
        {"confirmation_points": 0},
        {"reset_confirmation_points": 0},
        {"minimum_diversion_points": 0},
        {"smoothing_window_points": 1.5},
        {"confirmation_points": "2"},
    ],
)
def test_decision_rule_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        DecisionRuleConfig(**kwargs)


def test_rolling_mean_signal() -> None:
    signal = np.array([1, 2, 3, 4], dtype=np.float64)

    smoothed = rolling_mean_signal(signal, window_points=2)
    unsmoothed = rolling_mean_signal(signal, window_points=1)

    assert smoothed == pytest.approx([1.0, 1.5, 2.5, 3.5])
    assert unsmoothed == pytest.approx(signal)
    assert unsmoothed is not signal


def test_raw_limit_decision() -> None:
    signal = np.array([75, 100, 125], dtype=np.float64)

    decisions = raw_limit_decision(signal, lower_limit=80, upper_limit=120)

    assert decisions.tolist() == [
        NIR_SAYS_UNACCEPTABLE,
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_UNACCEPTABLE,
    ]


def test_apply_confirmation_logic_immediate_mode() -> None:
    raw_decision = np.array(
        [NIR_SAYS_ACCEPTABLE, NIR_SAYS_UNACCEPTABLE, NIR_SAYS_ACCEPTABLE]
    )

    rule_based = apply_confirmation_logic(
        raw_decision,
        confirmation_points=1,
        reset_confirmation_points=1,
        minimum_diversion_points=1,
    )

    assert rule_based.tolist() == raw_decision.tolist()


def test_apply_confirmation_logic_requires_confirmation() -> None:
    raw_decision = np.array(
        [
            NIR_SAYS_ACCEPTABLE,
            NIR_SAYS_UNACCEPTABLE,
            NIR_SAYS_ACCEPTABLE,
            NIR_SAYS_UNACCEPTABLE,
            NIR_SAYS_UNACCEPTABLE,
        ]
    )

    rule_based = apply_confirmation_logic(
        raw_decision,
        confirmation_points=2,
        reset_confirmation_points=1,
        minimum_diversion_points=1,
    )

    assert rule_based.tolist() == [
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_UNACCEPTABLE,
    ]


def test_apply_confirmation_logic_reset_confirmation() -> None:
    raw_decision = np.array(
        [
            NIR_SAYS_UNACCEPTABLE,
            NIR_SAYS_UNACCEPTABLE,
            NIR_SAYS_ACCEPTABLE,
            NIR_SAYS_UNACCEPTABLE,
            NIR_SAYS_ACCEPTABLE,
            NIR_SAYS_ACCEPTABLE,
        ]
    )

    rule_based = apply_confirmation_logic(
        raw_decision,
        confirmation_points=1,
        reset_confirmation_points=2,
        minimum_diversion_points=1,
    )

    assert rule_based[2] == NIR_SAYS_UNACCEPTABLE
    assert rule_based[3] == NIR_SAYS_UNACCEPTABLE
    assert rule_based[4] == NIR_SAYS_UNACCEPTABLE
    assert rule_based[5] == NIR_SAYS_ACCEPTABLE


def test_minimum_diversion_points() -> None:
    raw_decision = np.array(
        [
            NIR_SAYS_UNACCEPTABLE,
            NIR_SAYS_ACCEPTABLE,
            NIR_SAYS_ACCEPTABLE,
            NIR_SAYS_ACCEPTABLE,
        ]
    )

    rule_based = apply_confirmation_logic(
        raw_decision,
        confirmation_points=1,
        reset_confirmation_points=1,
        minimum_diversion_points=3,
    )

    assert rule_based.tolist() == [
        NIR_SAYS_UNACCEPTABLE,
        NIR_SAYS_UNACCEPTABLE,
        NIR_SAYS_UNACCEPTABLE,
        NIR_SAYS_ACCEPTABLE,
    ]


def test_apply_decision_rule_output_columns() -> None:
    predictions = np.array([75, 100, 125], dtype=np.float64)

    df = apply_decision_rule(
        predictions,
        lower_limit=80,
        upper_limit=120,
        config=DecisionRuleConfig(),
    )

    assert set(df.columns) == {
        "nir_prediction",
        "nir_prediction_smoothed",
        "raw_nir_decision",
        "rule_based_nir_decision",
    }
    assert len(df) == len(predictions)


def test_add_rule_based_decisions_to_process() -> None:
    process_df = simulate_process_run(
        batch_length_min=1,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        seed=1,
    )

    rule_df = add_rule_based_decisions_to_process(process_df, DecisionRuleConfig())

    expected_columns = {
        "nir_prediction_smoothed",
        "raw_nir_decision_from_smoothed",
        "rule_based_nir_decision",
        "decision_outcome_rule_based",
    }
    assert expected_columns.issubset(rule_df.columns)
    assert set(rule_df["decision_outcome_rule_based"]).issubset(
        {
            "acceptable_material_accepted",
            "acceptable_material_diverted",
            "unacceptable_material_diverted",
            "unacceptable_material_accepted",
        }
    )


def test_compare_raw_and_rule_based_metrics() -> None:
    process_df = simulate_process_run(
        batch_length_min=1,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        seed=1,
    )
    rule_df = add_rule_based_decisions_to_process(process_df, DecisionRuleConfig())

    comparison = compare_raw_and_rule_based_metrics(rule_df)

    assert comparison["scenario"].to_list() == ["raw_single_observation", "rule_based"]
    assert {
        "p_nir_says_acceptable_given_material_truly_unacceptable",
        "p_nir_says_unacceptable_given_material_truly_acceptable",
        "mass_fraction_nir_says_acceptable_given_material_truly_unacceptable",
        "mass_fraction_nir_says_unacceptable_given_material_truly_acceptable",
        "unacceptable_material_accepted_mass_kg",
        "acceptable_material_diverted_mass_kg",
        "total_mass_kg",
        "truly_acceptable_mass_kg",
        "truly_unacceptable_mass_kg",
    }.issubset(comparison.columns)


def test_smoothing_confirmation_can_reduce_unnecessary_diversion() -> None:
    process_df = simulate_process_run(
        batch_length_min=60,
        throughput_kg_per_min=5,
        sampling_interval_s=5,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=10,
        seed=42,
    )
    raw_df = add_rule_based_decisions_to_process(process_df, DecisionRuleConfig())
    moderate_df = add_rule_based_decisions_to_process(
        process_df,
        DecisionRuleConfig(
            smoothing_window_points=3,
            confirmation_points=2,
            reset_confirmation_points=1,
            minimum_diversion_points=1,
        ),
    )

    raw_metrics = compare_raw_and_rule_based_metrics(raw_df).set_index("scenario")
    moderate_metrics = compare_raw_and_rule_based_metrics(moderate_df).set_index(
        "scenario"
    )

    assert (
        moderate_metrics.loc[
            "rule_based",
            "p_nir_says_unacceptable_given_material_truly_acceptable",
        ]
        <= raw_metrics.loc[
            "rule_based",
            "p_nir_says_unacceptable_given_material_truly_acceptable",
        ]
    )


def test_strong_confirmation_can_increase_missed_short_excursion() -> None:
    process_df = simulate_process_run(
        batch_length_min=5,
        throughput_kg_per_min=5,
        sampling_interval_s=5,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        spike_events=[SpikeEvent(start_min=1, duration_min=0.25, amplitude=30)],
        seed=42,
    )
    raw_df = add_rule_based_decisions_to_process(process_df, DecisionRuleConfig())
    strong_df = add_rule_based_decisions_to_process(
        process_df,
        DecisionRuleConfig(
            smoothing_window_points=1,
            confirmation_points=5,
            reset_confirmation_points=1,
            minimum_diversion_points=1,
        ),
    )

    raw_metrics = compare_raw_and_rule_based_metrics(raw_df).set_index("scenario")
    strong_metrics = compare_raw_and_rule_based_metrics(strong_df).set_index("scenario")

    assert (
        strong_metrics.loc[
            "rule_based",
            "p_nir_says_acceptable_given_material_truly_unacceptable",
        ]
        >= raw_metrics.loc[
            "rule_based",
            "p_nir_says_acceptable_given_material_truly_unacceptable",
        ]
    )
