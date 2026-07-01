"""Tests for physical delay and diverter material-fate helpers."""

import numpy as np
import pandas as pd
import pytest

from bias_simul.delays import (
    ACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER,
    ACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER,
    UNACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER,
    UNACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER,
    DelayConfig,
    add_control_state_at_diverter,
    add_diverter_outcomes,
    add_material_at_diverter_state,
    calculate_diverter_material_metrics,
    classify_diverter_material_outcome_array,
    compare_measurement_and_diverter_metrics,
    shift_series_by_time,
)
from bias_simul.process import (
    NIR_SAYS_ACCEPTABLE,
    NIR_SAYS_UNACCEPTABLE,
    TRULY_ACCEPTABLE,
    TRULY_UNACCEPTABLE,
    SpikeEvent,
    simulate_process_run,
)


def test_delay_config_validation_and_properties() -> None:
    config = DelayConfig(
        sensor_to_diverter_delay_s=30,
        decision_computation_delay_s=5,
        actuator_delay_s=10,
    )

    assert config.total_material_delay_s == pytest.approx(30)
    assert config.total_control_delay_s == pytest.approx(15)
    assert config.net_alignment_delay_s == pytest.approx(-15)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sensor_to_diverter_delay_s": -1},
        {"decision_computation_delay_s": -1},
        {"actuator_delay_s": -1},
        {"sensor_to_diverter_delay_s": np.nan},
    ],
)
def test_delay_config_rejects_invalid_delays(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        DelayConfig(**kwargs)


def test_shift_series_by_time_zero_delay() -> None:
    shifted = shift_series_by_time(
        np.array(["A", "B", "C"], dtype=object),
        np.array([0, 1, 2], dtype=np.float64),
        delay_s=0,
        fill_value="A",
    )

    assert shifted.tolist() == ["A", "B", "C"]


def test_shift_series_by_time_positive_delay() -> None:
    shifted = shift_series_by_time(
        np.array(["A", "B", "C", "D"], dtype=object),
        np.array([0, 1, 2, 3], dtype=np.float64),
        delay_s=1,
        fill_value="A",
    )

    assert shifted.tolist() == ["A", "A", "B", "C"]


def test_shift_series_by_time_nonuniform_increasing_time() -> None:
    shifted = shift_series_by_time(
        np.array(["A", "B", "C", "D"], dtype=object),
        np.array([0, 1, 3, 6], dtype=np.float64),
        delay_s=2,
        fill_value="A",
    )

    assert shifted.tolist() == ["A", "A", "B", "C"]


def test_add_material_at_diverter_state() -> None:
    df = pd.DataFrame(
        {
            "time_s": [0, 1, 2, 3],
            "true_concentration": [100, 130, 130, 100],
            "material_state": [
                TRULY_ACCEPTABLE,
                TRULY_UNACCEPTABLE,
                TRULY_UNACCEPTABLE,
                TRULY_ACCEPTABLE,
            ],
        }
    )

    result = add_material_at_diverter_state(
        df,
        DelayConfig(sensor_to_diverter_delay_s=1),
    )

    assert result["true_concentration_at_diverter"].to_list() == pytest.approx(
        [100, 100, 130, 130]
    )
    assert result["material_state_at_diverter"].to_list() == [
        TRULY_ACCEPTABLE,
        TRULY_ACCEPTABLE,
        TRULY_UNACCEPTABLE,
        TRULY_UNACCEPTABLE,
    ]


def test_add_control_state_at_diverter() -> None:
    df = pd.DataFrame(
        {
            "time_s": [0, 1, 2, 3],
            "nir_decision": [
                NIR_SAYS_ACCEPTABLE,
                NIR_SAYS_UNACCEPTABLE,
                NIR_SAYS_UNACCEPTABLE,
                NIR_SAYS_ACCEPTABLE,
            ],
        }
    )

    result = add_control_state_at_diverter(
        df,
        DelayConfig(decision_computation_delay_s=1),
    )

    assert result["diverter_state"].to_list() == [
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_ACCEPTABLE,
        NIR_SAYS_UNACCEPTABLE,
        NIR_SAYS_UNACCEPTABLE,
    ]


def test_classify_diverter_material_outcome_array() -> None:
    outcomes = classify_diverter_material_outcome_array(
        np.array(
            [
                TRULY_ACCEPTABLE,
                TRULY_ACCEPTABLE,
                TRULY_UNACCEPTABLE,
                TRULY_UNACCEPTABLE,
            ]
        ),
        np.array(
            [
                NIR_SAYS_ACCEPTABLE,
                NIR_SAYS_UNACCEPTABLE,
                NIR_SAYS_UNACCEPTABLE,
                NIR_SAYS_ACCEPTABLE,
            ]
        ),
    )

    assert outcomes.tolist() == [
        ACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER,
        ACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER,
        UNACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER,
        UNACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER,
    ]


def test_add_diverter_outcomes_output_columns() -> None:
    df = simulate_process_run(
        batch_length_min=1,
        throughput_kg_per_min=1,
        sampling_interval_s=30,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        seed=1,
    )

    result = add_diverter_outcomes(
        df,
        DelayConfig(sensor_to_diverter_delay_s=30),
    )

    assert {
        "true_concentration_at_diverter",
        "material_state_at_diverter",
        "diverter_state",
        "diverter_material_outcome",
    }.issubset(result.columns)


def test_calculate_diverter_material_metrics() -> None:
    df = pd.DataFrame(
        {
            "diverter_material_outcome": [
                ACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER,
                ACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER,
                UNACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER,
                UNACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER,
            ],
            "mass_kg": [1.0, 2.0, 3.0, 4.0],
        }
    )

    metrics = calculate_diverter_material_metrics(df)

    assert metrics["n_truly_acceptable_at_diverter"] == 2
    assert metrics["n_truly_unacceptable_at_diverter"] == 2
    assert metrics[
        "p_diverter_accepts_material_given_material_truly_unacceptable_at_diverter"
    ] == pytest.approx(0.5)
    assert metrics[
        "p_diverter_diverts_material_given_material_truly_acceptable_at_diverter"
    ] == pytest.approx(0.5)
    assert metrics["total_mass_kg_at_diverter"] == pytest.approx(10)
    assert metrics["truly_acceptable_mass_kg_at_diverter"] == pytest.approx(3)
    assert metrics["truly_unacceptable_mass_kg_at_diverter"] == pytest.approx(7)
    assert metrics["acceptable_material_diverted_mass_kg_at_diverter"] == pytest.approx(
        2
    )
    assert metrics[
        "unacceptable_material_accepted_mass_kg_at_diverter"
    ] == pytest.approx(4)
    assert metrics[
        "mass_fraction_diverter_accepts_material_given_material_truly_unacceptable_at_diverter"
    ] == pytest.approx(4 / 7)


def test_compare_measurement_and_diverter_metrics() -> None:
    df = simulate_process_run(
        batch_length_min=1,
        throughput_kg_per_min=1,
        sampling_interval_s=30,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        seed=1,
    )
    df = add_diverter_outcomes(df, DelayConfig())

    comparison = compare_measurement_and_diverter_metrics(df)

    assert comparison["scenario"].to_list() == [
        "measurement_point",
        "physical_diverter",
    ]
    assert {
        "p_accepts_unacceptable_material",
        "p_diverts_acceptable_material",
        "mass_fraction_accepts_unacceptable_material",
        "mass_fraction_diverts_acceptable_material",
        "unacceptable_material_accepted_mass_kg",
        "acceptable_material_diverted_mass_kg",
        "total_mass_kg",
    }.issubset(comparison.columns)


def test_late_control_can_increase_physical_unacceptable_material_accepted() -> None:
    df = simulate_process_run(
        batch_length_min=1,
        throughput_kg_per_min=1,
        sampling_interval_s=1,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=0,
        rmsep=0.1,
        spike_events=[SpikeEvent(start_min=0.2, duration_min=0.2, amplitude=30)],
        seed=42,
    )
    aligned_df = add_diverter_outcomes(
        df,
        DelayConfig(
            sensor_to_diverter_delay_s=10,
            decision_computation_delay_s=5,
            actuator_delay_s=5,
        ),
    )
    late_df = add_diverter_outcomes(
        df,
        DelayConfig(
            sensor_to_diverter_delay_s=10,
            decision_computation_delay_s=10,
            actuator_delay_s=5,
        ),
    )

    aligned_metrics = calculate_diverter_material_metrics(aligned_df)
    late_metrics = calculate_diverter_material_metrics(late_df)

    assert (
        late_metrics["unacceptable_material_accepted_mass_kg_at_diverter"]
        >= aligned_metrics["unacceptable_material_accepted_mass_kg_at_diverter"]
    )
