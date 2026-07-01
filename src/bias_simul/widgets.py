"""Reusable ipywidgets controls for bias-simul notebooks."""

from collections.abc import Mapping

import ipywidgets as widgets

WidgetMap = dict[str, widgets.Widget]


def create_decision_probability_controls() -> WidgetMap:
    """Return controls for the decision-probability simulation notebook."""
    return {
        "target": widgets.FloatSlider(
            value=100.0,
            min=50.0,
            max=150.0,
            step=1.0,
            description="Target",
        ),
        "lower_limit": widgets.FloatSlider(
            value=80.0,
            min=50.0,
            max=120.0,
            step=1.0,
            description="Lower limit",
        ),
        "upper_limit": widgets.FloatSlider(
            value=120.0,
            min=80.0,
            max=150.0,
            step=1.0,
            description="Upper limit",
        ),
        "bias": widgets.FloatSlider(
            value=0.0,
            min=-30.0,
            max=30.0,
            step=1.0,
            description="Bias",
        ),
        "rmsep": widgets.FloatSlider(
            value=10.0,
            min=0.1,
            max=30.0,
            step=0.5,
            description="RMSEP",
        ),
        "concentration_margin": widgets.FloatSlider(
            value=20.0,
            min=0.0,
            max=50.0,
            step=1.0,
            description="Margin",
        ),
        "concentration_step": widgets.FloatSlider(
            value=1.0,
            min=0.1,
            max=5.0,
            step=0.1,
            description="Grid step",
        ),
        "low_side_offset": widgets.FloatSlider(
            value=5.0,
            min=1.0,
            max=30.0,
            step=1.0,
            description="Low offset",
        ),
        "high_side_offset": widgets.FloatSlider(
            value=5.0,
            min=1.0,
            max=30.0,
            step=1.0,
            description="High offset",
        ),
    }


def create_process_controls() -> WidgetMap:
    """Return controls for the process spike simulation notebook."""
    return {
        "batch_length_min": widgets.FloatSlider(
            value=60.0,
            min=5.0,
            max=240.0,
            step=5.0,
            description="Batch min",
        ),
        "throughput_kg_per_min": widgets.FloatSlider(
            value=5.0,
            min=0.1,
            max=50.0,
            step=0.1,
            description="kg/min",
        ),
        "sampling_interval_s": widgets.FloatSlider(
            value=5.0,
            min=1.0,
            max=60.0,
            step=1.0,
            description="Sample s",
        ),
        "target": widgets.FloatSlider(
            value=100.0,
            min=50.0,
            max=150.0,
            step=1.0,
            description="Target",
        ),
        "lower_limit": widgets.FloatSlider(
            value=80.0,
            min=50.0,
            max=120.0,
            step=1.0,
            description="Lower limit",
        ),
        "upper_limit": widgets.FloatSlider(
            value=120.0,
            min=80.0,
            max=150.0,
            step=1.0,
            description="Upper limit",
        ),
        "bias": widgets.FloatSlider(
            value=0.0,
            min=-30.0,
            max=30.0,
            step=1.0,
            description="Bias",
        ),
        "rmsep": widgets.FloatSlider(
            value=10.0,
            min=0.1,
            max=30.0,
            step=0.5,
            description="RMSEP",
        ),
        "seed": widgets.IntText(value=42, description="Seed"),
        "spike_start_min": widgets.FloatSlider(
            value=20.0,
            min=0.0,
            max=240.0,
            step=1.0,
            description="Spike start",
        ),
        "spike_duration_min": widgets.FloatSlider(
            value=5.0,
            min=0.1,
            max=60.0,
            step=0.5,
            description="Spike min",
        ),
        "spike_amplitude": widgets.FloatSlider(
            value=30.0,
            min=-50.0,
            max=50.0,
            step=1.0,
            description="Spike amp",
        ),
        "spike_shape": widgets.Dropdown(
            options=["step", "ramp", "gaussian"],
            value="step",
            description="Spike shape",
        ),
        "smoothing_window_points": widgets.IntSlider(
            value=1,
            min=1,
            max=20,
            step=1,
            description="Smooth pts",
        ),
        "confirmation_points": widgets.IntSlider(
            value=1,
            min=1,
            max=20,
            step=1,
            description="Confirm pts",
        ),
        "reset_confirmation_points": widgets.IntSlider(
            value=1,
            min=1,
            max=20,
            step=1,
            description="Reset pts",
        ),
        "minimum_diversion_points": widgets.IntSlider(
            value=1,
            min=1,
            max=20,
            step=1,
            description="Min divert",
        ),
        "use_bias_adjustment": widgets.Checkbox(
            value=False,
            description="Bias adjust",
        ),
        "reference_start_min": widgets.FloatSlider(
            value=5.0,
            min=0.0,
            max=240.0,
            step=1.0,
            description="Ref start",
        ),
        "reference_end_min": widgets.FloatSlider(
            value=15.0,
            min=0.1,
            max=240.0,
            step=1.0,
            description="Ref end",
        ),
        "max_abs_beta": widgets.FloatSlider(
            value=15.0,
            min=0.1,
            max=50.0,
            step=0.5,
            description="Max beta",
        ),
        "sensor_to_diverter_delay_s": widgets.FloatSlider(
            value=30.0,
            min=0.0,
            max=300.0,
            step=1.0,
            description="Material s",
        ),
        "decision_computation_delay_s": widgets.FloatSlider(
            value=5.0,
            min=0.0,
            max=120.0,
            step=1.0,
            description="Compute s",
        ),
        "actuator_delay_s": widgets.FloatSlider(
            value=5.0,
            min=0.0,
            max=120.0,
            step=1.0,
            description="Actuator s",
        ),
    }


def controls_to_values(controls: Mapping[str, widgets.Widget]) -> dict[str, object]:
    """Return a dictionary mapping control names to their current values."""
    return {name: control.value for name, control in controls.items()}


def display_controls(
    controls: Mapping[str, widgets.Widget],
    columns: int = 2,
) -> widgets.Widget:
    """Return a grid layout containing controls without displaying it."""
    if not isinstance(columns, int) or isinstance(columns, bool) or columns <= 0:
        msg = "columns must be a positive integer"
        raise ValueError(msg)

    grid_template_columns = " ".join(["minmax(260px, 1fr)"] * columns)
    return widgets.GridBox(
        children=list(controls.values()),
        layout=widgets.Layout(grid_template_columns=grid_template_columns),
    )
