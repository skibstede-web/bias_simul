"""Tests for reusable notebook widget helpers."""

import ipywidgets as widgets
import pytest

from bias_simul.widgets import (
    controls_to_values,
    create_decision_probability_controls,
    create_process_controls,
    display_controls,
)


def test_create_decision_probability_controls_returns_expected_keys() -> None:
    controls = create_decision_probability_controls()

    assert set(controls) == {
        "target",
        "lower_limit",
        "upper_limit",
        "bias",
        "rmsep",
        "concentration_margin",
        "concentration_step",
        "low_side_offset",
        "high_side_offset",
    }
    assert all(isinstance(control, widgets.Widget) for control in controls.values())


def test_create_process_controls_returns_expected_keys() -> None:
    controls = create_process_controls()

    assert {
        "batch_length_min",
        "throughput_kg_per_min",
        "sampling_interval_s",
        "target",
        "lower_limit",
        "upper_limit",
        "bias",
        "rmsep",
        "seed",
        "spike_start_min",
        "spike_duration_min",
        "spike_amplitude",
        "spike_shape",
        "smoothing_window_points",
        "confirmation_points",
        "reset_confirmation_points",
        "minimum_diversion_points",
        "use_bias_adjustment",
        "reference_start_min",
        "reference_end_min",
        "max_abs_beta",
        "sensor_to_diverter_delay_s",
        "decision_computation_delay_s",
        "actuator_delay_s",
    }.issubset(controls)
    assert all(isinstance(control, widgets.Widget) for control in controls.values())


def test_controls_to_values_returns_values() -> None:
    controls = {
        "bias": widgets.FloatSlider(value=3.0),
        "seed": widgets.IntText(value=42),
    }

    values = controls_to_values(controls)

    assert values == {"bias": 3.0, "seed": 42}


def test_display_controls_returns_widget() -> None:
    controls = create_decision_probability_controls()

    layout = display_controls(controls, columns=3)

    assert isinstance(layout, widgets.Widget)


@pytest.mark.parametrize("columns", [0, -1, 1.5, True])
def test_display_controls_rejects_invalid_columns(columns: object) -> None:
    with pytest.raises(ValueError, match="columns"):
        display_controls(create_decision_probability_controls(), columns=columns)
