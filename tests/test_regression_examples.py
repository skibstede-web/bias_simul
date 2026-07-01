"""Regression tests for stable core example behavior."""

import pytest

from bias_simul import (
    SpikeEvent,
    calculate_process_decision_metrics,
    dwcr95,
    p_nir_says_acceptable_given_material_truly_unacceptable,
    p_nir_says_unacceptable_given_material_truly_acceptable,
    simulate_process_run,
)


def test_probability_example_regression() -> None:
    target = 100
    lower_limit = 80
    upper_limit = 120
    bias = 0
    rmsep = 10

    assert dwcr95(rmsep, lower_limit, upper_limit) == pytest.approx(1.0)
    assert p_nir_says_unacceptable_given_material_truly_acceptable(
        target, bias, rmsep, lower_limit, upper_limit
    ) == pytest.approx(0.0455, abs=0.001)
    assert p_nir_says_acceptable_given_material_truly_unacceptable(
        75, bias, rmsep, lower_limit, upper_limit
    ) == pytest.approx(0.3085, abs=0.001)
    assert p_nir_says_acceptable_given_material_truly_unacceptable(
        125, bias, rmsep, lower_limit, upper_limit
    ) == pytest.approx(0.3085, abs=0.001)


def test_positive_bias_asymmetry_regression() -> None:
    low_side = p_nir_says_acceptable_given_material_truly_unacceptable(
        75, 10, 10, 80, 120
    )
    high_side = p_nir_says_acceptable_given_material_truly_unacceptable(
        125, 10, 10, 80, 120
    )

    assert low_side > high_side


def test_negative_bias_asymmetry_regression() -> None:
    low_side = p_nir_says_acceptable_given_material_truly_unacceptable(
        75, -10, 10, 80, 120
    )
    high_side = p_nir_says_acceptable_given_material_truly_unacceptable(
        125, -10, 10, 80, 120
    )

    assert high_side > low_side


def test_deterministic_process_spike_regression() -> None:
    process_df = simulate_process_run(
        batch_length_min=30,
        throughput_kg_per_min=5,
        sampling_interval_s=5,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        spike_events=[SpikeEvent(start_min=10, duration_min=5, amplitude=30)],
        seed=42,
    )
    metrics = calculate_process_decision_metrics(process_df)

    assert metrics["n_truly_unacceptable"] > 0
    assert metrics["unacceptable_material_accepted_mass_kg"] == pytest.approx(0)
    assert metrics[
        "p_nir_says_acceptable_given_material_truly_unacceptable"
    ] == pytest.approx(0)
