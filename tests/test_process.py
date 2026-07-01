"""Tests for process simulation tools."""

import numpy as np
import pytest

from bias_simul.process import (
    ACCEPTABLE_MATERIAL_ACCEPTED,
    ACCEPTABLE_MATERIAL_DIVERTED,
    NIR_SAYS_ACCEPTABLE,
    NIR_SAYS_UNACCEPTABLE,
    TRULY_ACCEPTABLE,
    TRULY_UNACCEPTABLE,
    UNACCEPTABLE_MATERIAL_ACCEPTED,
    UNACCEPTABLE_MATERIAL_DIVERTED,
    SpikeEvent,
    calculate_process_decision_metrics,
    classify_decision_outcome_array,
    classify_material_state_array,
    classify_nir_decision_array,
    make_time_grid,
    make_true_concentration_profile,
    simulate_nir_predictions,
    simulate_process_run,
    summarize_bias_scenarios,
    summarize_spike_scenarios,
)

REQUIRED_PROCESS_COLUMNS = {
    "time_min",
    "time_s",
    "sampling_interval_s",
    "throughput_kg_per_min",
    "mass_kg",
    "target",
    "lower_limit",
    "upper_limit",
    "bias",
    "rmsep",
    "true_concentration",
    "nir_prediction",
    "material_state",
    "nir_decision",
    "decision_outcome",
}


def test_valid_spike_event() -> None:
    spike_event = SpikeEvent(start_min=2, duration_min=3, amplitude=30)

    assert spike_event.shape == "step"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_min": -1, "duration_min": 1, "amplitude": 30},
        {"start_min": 0, "duration_min": 0, "amplitude": 30},
        {"start_min": 0, "duration_min": 1, "amplitude": 30, "shape": "pulse"},
    ],
)
def test_spike_event_validation(kwargs: dict[str, float | str]) -> None:
    with pytest.raises(ValueError):
        SpikeEvent(**kwargs)


def test_make_time_grid_covers_expected_range() -> None:
    time_min = make_time_grid(batch_length_min=10, sampling_interval_s=60)

    assert time_min[0] == pytest.approx(0)
    assert time_min[-1] == pytest.approx(10)
    assert np.diff(time_min).mean() == pytest.approx(1)


def test_make_true_concentration_profile_without_spikes() -> None:
    time_min = make_time_grid(batch_length_min=10, sampling_interval_s=60)

    profile = make_true_concentration_profile(time_min=time_min, target=100)

    assert np.all(profile == pytest.approx(100))


def test_step_spike_profile_uses_start_inclusive_end_exclusive_window() -> None:
    time_min = make_time_grid(batch_length_min=10, sampling_interval_s=60)
    spike_event = SpikeEvent(start_min=2, duration_min=3, amplitude=30, shape="step")

    profile = make_true_concentration_profile(
        time_min=time_min,
        target=100,
        spike_events=[spike_event],
    )

    assert np.all(profile[(time_min >= 2) & (time_min < 5)] == pytest.approx(130))
    assert np.all(profile[(time_min < 2) | (time_min >= 5)] == pytest.approx(100))


def test_ramp_spike_profile_returns_to_target_and_reaches_peak() -> None:
    time_min = make_time_grid(batch_length_min=10, sampling_interval_s=60)
    spike_event = SpikeEvent(start_min=2, duration_min=4, amplitude=30, shape="ramp")

    profile = make_true_concentration_profile(
        time_min=time_min,
        target=100,
        spike_events=[spike_event],
    )

    assert profile[time_min == 2] == pytest.approx(100)
    assert profile.max() == pytest.approx(130)
    assert profile[time_min == 6] == pytest.approx(100)


def test_gaussian_spike_profile_reaches_peak_and_is_small_far_from_spike() -> None:
    time_min = make_time_grid(batch_length_min=10, sampling_interval_s=60)
    spike_event = SpikeEvent(
        start_min=2, duration_min=6, amplitude=30, shape="gaussian"
    )

    profile = make_true_concentration_profile(
        time_min=time_min,
        target=100,
        spike_events=[spike_event],
    )

    assert profile.max() == pytest.approx(130)
    assert profile[time_min == 0] == pytest.approx(100, abs=0.02)
    assert profile[time_min == 10] == pytest.approx(100, abs=0.02)


def test_simulate_nir_predictions_reproducibility() -> None:
    true_concentration = np.array([100, 101, 102], dtype=np.float64)

    first = simulate_nir_predictions(true_concentration, bias=1, rmsep=2, seed=1)
    second = simulate_nir_predictions(true_concentration, bias=1, rmsep=2, seed=1)
    third = simulate_nir_predictions(true_concentration, bias=1, rmsep=2, seed=2)

    assert first == pytest.approx(second)
    assert not np.allclose(first, third)


def test_classification_arrays() -> None:
    values = np.array([75, 100, 125], dtype=np.float64)

    material_state = classify_material_state_array(
        values, lower_limit=80, upper_limit=120
    )
    nir_decision = classify_nir_decision_array(values, lower_limit=80, upper_limit=120)

    assert material_state.tolist() == [
        TRULY_UNACCEPTABLE,
        TRULY_ACCEPTABLE,
        TRULY_UNACCEPTABLE,
    ]
    assert nir_decision.tolist() == [
        NIR_SAYS_UNACCEPTABLE,
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_UNACCEPTABLE,
    ]


def test_decision_outcome_classification_includes_all_categories() -> None:
    material_state = np.array(
        [
            TRULY_ACCEPTABLE,
            TRULY_ACCEPTABLE,
            TRULY_UNACCEPTABLE,
            TRULY_UNACCEPTABLE,
        ]
    )
    nir_decision = np.array(
        [
            NIR_SAYS_ACCEPTABLE,
            NIR_SAYS_UNACCEPTABLE,
            NIR_SAYS_UNACCEPTABLE,
            NIR_SAYS_ACCEPTABLE,
        ]
    )

    outcomes = classify_decision_outcome_array(material_state, nir_decision)

    assert outcomes.tolist() == [
        ACCEPTABLE_MATERIAL_ACCEPTED,
        ACCEPTABLE_MATERIAL_DIVERTED,
        UNACCEPTABLE_MATERIAL_DIVERTED,
        UNACCEPTABLE_MATERIAL_ACCEPTED,
    ]


def test_simulate_process_run_output_structure() -> None:
    df = simulate_process_run(
        batch_length_min=10,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=1,
        seed=1,
    )

    assert REQUIRED_PROCESS_COLUMNS.issubset(df.columns)
    assert not df.empty
    assert (df["mass_kg"] > 0).all()
    assert df["mass_kg"].sum() == pytest.approx(10, abs=1)


def test_metrics_with_no_spike_and_low_rmsep() -> None:
    df = simulate_process_run(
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

    metrics = calculate_process_decision_metrics(df)

    assert metrics["n_truly_unacceptable"] == 0
    assert np.isnan(metrics["p_nir_says_acceptable_given_material_truly_unacceptable"])
    assert metrics[
        "p_nir_says_unacceptable_given_material_truly_acceptable"
    ] == pytest.approx(0)
    assert metrics["acceptable_material_diverted_mass_kg"] == pytest.approx(0)


def test_metrics_with_deterministic_high_spike() -> None:
    df = simulate_process_run(
        batch_length_min=10,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        spike_events=[SpikeEvent(start_min=2, duration_min=3, amplitude=30)],
        seed=1,
    )

    metrics = calculate_process_decision_metrics(df)

    assert metrics["n_truly_unacceptable"] > 0
    assert metrics[
        "p_nir_says_acceptable_given_material_truly_unacceptable"
    ] == pytest.approx(0)
    assert metrics["unacceptable_material_accepted_mass_kg"] == pytest.approx(0)


def test_positive_bias_increases_low_side_missed_diversion_risk() -> None:
    base_kwargs = {
        "batch_length_min": 10,
        "throughput_kg_per_min": 1,
        "sampling_interval_s": 60,
        "target": 100,
        "lower_limit": 80,
        "upper_limit": 120,
        "rmsep": 0.1,
        "spike_events": [SpikeEvent(start_min=2, duration_min=3, amplitude=-25)],
        "seed": 1,
    }
    no_bias_metrics = calculate_process_decision_metrics(
        simulate_process_run(bias=0, **base_kwargs)
    )
    positive_bias_metrics = calculate_process_decision_metrics(
        simulate_process_run(bias=10, **base_kwargs)
    )

    assert (
        positive_bias_metrics["p_nir_says_acceptable_given_material_truly_unacceptable"]
        > no_bias_metrics["p_nir_says_acceptable_given_material_truly_unacceptable"]
    )


def test_negative_bias_increases_high_side_missed_diversion_risk() -> None:
    base_kwargs = {
        "batch_length_min": 10,
        "throughput_kg_per_min": 1,
        "sampling_interval_s": 60,
        "target": 100,
        "lower_limit": 80,
        "upper_limit": 120,
        "rmsep": 0.1,
        "spike_events": [SpikeEvent(start_min=2, duration_min=3, amplitude=25)],
        "seed": 1,
    }
    no_bias_metrics = calculate_process_decision_metrics(
        simulate_process_run(bias=0, **base_kwargs)
    )
    negative_bias_metrics = calculate_process_decision_metrics(
        simulate_process_run(bias=-10, **base_kwargs)
    )

    assert (
        negative_bias_metrics["p_nir_says_acceptable_given_material_truly_unacceptable"]
        > no_bias_metrics["p_nir_says_acceptable_given_material_truly_unacceptable"]
    )


def test_summarize_bias_scenarios_returns_one_row_per_bias() -> None:
    biases = [-10.0, 0.0, 10.0]

    summary = summarize_bias_scenarios(
        batch_length_min=10,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        biases=biases,
        rmsep=0.1,
        spike_events=[SpikeEvent(start_min=2, duration_min=3, amplitude=30)],
        seed=1,
    )

    assert len(summary) == len(biases)
    assert summary["bias"].to_list() == pytest.approx(biases)
    assert "p_nir_says_acceptable_given_material_truly_unacceptable" in summary
    assert "unacceptable_material_accepted_mass_kg" in summary


def test_summarize_spike_scenarios_returns_one_row_per_scenario_and_bias() -> None:
    biases = [-10.0, 0.0, 10.0]
    scenarios = {
        "high_side_spike": [SpikeEvent(start_min=2, duration_min=3, amplitude=30)],
        "low_side_spike": [SpikeEvent(start_min=2, duration_min=3, amplitude=-30)],
    }

    summary = summarize_spike_scenarios(
        scenarios=scenarios,
        biases=biases,
        batch_length_min=10,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        rmsep=0.1,
        seed=1,
    )

    assert len(summary) == len(scenarios) * len(biases)
    assert set(summary["scenario"]) == set(scenarios)
    assert "p_nir_says_unacceptable_given_material_truly_acceptable" in summary


def test_summarize_spike_scenarios_rejects_empty_scenarios() -> None:
    with pytest.raises(ValueError, match="scenarios"):
        summarize_spike_scenarios(
            scenarios={},
            biases=[0.0],
            batch_length_min=10,
            throughput_kg_per_min=1,
            sampling_interval_s=60,
            target=100,
            lower_limit=80,
            upper_limit=120,
            rmsep=0.1,
            seed=1,
        )
