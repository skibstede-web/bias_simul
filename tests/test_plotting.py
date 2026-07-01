"""Tests for matplotlib plotting helpers."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.axes
import matplotlib.figure
import pandas as pd
import pytest

from bias_simul.plotting import (
    plot_adjusted_vs_unadjusted_metric_comparison,
    plot_bias_dwcr_heatmap,
    plot_bias_sweep,
    plot_decision_outcome_timeline,
    plot_diverter_alignment_time_series,
    plot_diverter_state_timeline,
    plot_dwcr_sweep,
    plot_measurement_vs_diverter_metric_comparison,
    plot_process_metric_vs_bias,
    plot_process_time_series,
    plot_probability_curve,
    plot_raw_vs_rule_based_metric_comparison,
    plot_raw_vs_rule_based_time_series,
    plot_two_probability_columns,
    plot_unadjusted_vs_adjusted_time_series,
)
from bias_simul.bias_adjustment import (
    BiasAdjustmentConfig,
    add_adjusted_decisions_to_process,
    apply_bias_adjustment_to_process,
    calculate_adjusted_vs_unadjusted_metrics,
)
from bias_simul.decision_rules import (
    DecisionRuleConfig,
    add_rule_based_decisions_to_process,
    compare_raw_and_rule_based_metrics,
)
from bias_simul.delays import (
    DelayConfig,
    add_diverter_outcomes,
    compare_measurement_and_diverter_metrics,
)
from bias_simul.process import (
    SpikeEvent,
    simulate_process_run,
    summarize_spike_scenarios,
)
from bias_simul.sweeps import (
    PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE,
    bias_dwcr_grid_at_true_concentration,
    bias_sweep_at_true_concentration,
    decision_probability_curve,
    dwcr_sweep_at_true_concentration,
)


def _assert_figure_axes(result: object) -> None:
    figure, axes = result
    assert isinstance(figure, matplotlib.figure.Figure)
    assert isinstance(axes, matplotlib.axes.Axes)


def test_plot_probability_curve_returns_figure_and_axes() -> None:
    df = decision_probability_curve(
        true_concentrations=[75, 100, 125],
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    _assert_figure_axes(plot_probability_curve(df, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE))


def test_plot_two_probability_columns_returns_figure_and_axes() -> None:
    df = decision_probability_curve(
        true_concentrations=[75, 100, 125],
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    _assert_figure_axes(plot_two_probability_columns(df))


def test_plot_bias_sweep_returns_figure_and_axes() -> None:
    df = bias_sweep_at_true_concentration(
        true_concentration=75,
        biases=[-10, 0, 10],
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )

    _assert_figure_axes(plot_bias_sweep(df, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE))


def test_plot_dwcr_sweep_returns_figure_and_axes() -> None:
    df = dwcr_sweep_at_true_concentration(
        true_concentration=75,
        dwcr95_values=[0.5, 1.0, 1.5],
        bias=0,
        lower_limit=80,
        upper_limit=120,
    )

    _assert_figure_axes(plot_dwcr_sweep(df, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE))


def test_plot_bias_dwcr_heatmap_returns_figure_and_axes() -> None:
    df = bias_dwcr_grid_at_true_concentration(
        true_concentration=75,
        biases=[-10, 0, 10],
        dwcr95_values=[0.5, 1.0],
        lower_limit=80,
        upper_limit=120,
    )

    _assert_figure_axes(plot_bias_dwcr_heatmap(df, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE))


def test_plot_process_time_series_returns_figure_and_axes() -> None:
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

    _assert_figure_axes(plot_process_time_series(df))


def test_plot_decision_outcome_timeline_returns_figure_and_axes() -> None:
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

    _assert_figure_axes(plot_decision_outcome_timeline(df))


def test_plot_process_metric_vs_bias_returns_figure_and_axes() -> None:
    df = summarize_spike_scenarios(
        scenarios={
            "high_side_spike": [SpikeEvent(start_min=2, duration_min=3, amplitude=30)],
            "low_side_spike": [SpikeEvent(start_min=2, duration_min=3, amplitude=-30)],
        },
        biases=[-10, 0, 10],
        batch_length_min=10,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        rmsep=0.1,
        seed=1,
    )

    _assert_figure_axes(
        plot_process_metric_vs_bias(
            df,
            metric_columns=["p_nir_says_acceptable_given_material_truly_unacceptable"],
            scenario_column="scenario",
        )
    )


def test_adjustment_plotting_helpers_return_figure_and_axes() -> None:
    df = simulate_process_run(
        batch_length_min=10,
        throughput_kg_per_min=1,
        sampling_interval_s=60,
        target=100,
        lower_limit=80,
        upper_limit=120,
        bias=5,
        rmsep=0.1,
        seed=1,
    )
    adjusted_df, _ = apply_bias_adjustment_to_process(
        df,
        BiasAdjustmentConfig(
            target=100,
            reference_start_min=0,
            reference_end_min=5,
            min_reference_points=5,
            max_abs_beta=10,
        ),
    )
    adjusted_df = add_adjusted_decisions_to_process(
        adjusted_df,
        lower_limit=80,
        upper_limit=120,
    )
    metrics_df = calculate_adjusted_vs_unadjusted_metrics(adjusted_df)

    _assert_figure_axes(plot_unadjusted_vs_adjusted_time_series(adjusted_df))
    _assert_figure_axes(
        plot_adjusted_vs_unadjusted_metric_comparison(
            metrics_df,
            metric_columns=["p_nir_says_acceptable_given_material_truly_unacceptable"],
        )
    )


def test_rule_based_plotting_helpers_return_figure_and_axes() -> None:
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
    rule_df = add_rule_based_decisions_to_process(
        df,
        DecisionRuleConfig(smoothing_window_points=2),
    )
    metrics_df = compare_raw_and_rule_based_metrics(rule_df)

    _assert_figure_axes(plot_raw_vs_rule_based_time_series(rule_df))
    _assert_figure_axes(
        plot_raw_vs_rule_based_metric_comparison(
            metrics_df,
            metric_columns=["p_nir_says_acceptable_given_material_truly_unacceptable"],
        )
    )


def test_diverter_plotting_helpers_return_figure_and_axes() -> None:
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
    delayed_df = add_diverter_outcomes(
        df,
        DelayConfig(sensor_to_diverter_delay_s=60, decision_computation_delay_s=60),
    )
    metrics_df = compare_measurement_and_diverter_metrics(delayed_df)

    _assert_figure_axes(plot_diverter_alignment_time_series(delayed_df))
    _assert_figure_axes(plot_diverter_state_timeline(delayed_df))
    _assert_figure_axes(
        plot_measurement_vs_diverter_metric_comparison(
            metrics_df,
            metric_columns=["p_accepts_unacceptable_material"],
        )
    )


def test_plot_probability_curve_raises_value_error_if_required_columns_are_missing() -> (
    None
):
    df = pd.DataFrame({PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE: [0.1, 0.2]})

    with pytest.raises(ValueError, match="missing required columns"):
        plot_probability_curve(df, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE)


def test_plot_probability_curve_raises_value_error_if_multiple_limits_are_present() -> (
    None
):
    df = decision_probability_curve(
        true_concentrations=[75, 100],
        bias=0,
        rmsep=10,
        lower_limit=80,
        upper_limit=120,
    )
    df.loc[1, "upper_limit"] = 125

    with pytest.raises(ValueError, match="unique upper_limit"):
        plot_probability_curve(df, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE)


def test_plot_bias_dwcr_heatmap_raises_value_error_if_grid_is_incomplete() -> None:
    df = bias_dwcr_grid_at_true_concentration(
        true_concentration=75,
        biases=[-10, 0],
        dwcr95_values=[0.5, 1.0],
        lower_limit=80,
        upper_limit=120,
    ).drop(index=0)

    with pytest.raises(ValueError, match="complete grid"):
        plot_bias_dwcr_heatmap(df, PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE)


def test_diverter_alignment_plot_raises_value_error_if_required_columns_missing() -> (
    None
):
    with pytest.raises(ValueError, match="missing required columns"):
        plot_diverter_alignment_time_series(pd.DataFrame({"time_min": [0]}))
