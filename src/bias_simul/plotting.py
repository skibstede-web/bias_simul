"""Matplotlib plotting helpers for NIR diversion-decision sweeps."""

from collections.abc import Sequence
from typing import cast

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bias_simul.process import (
    ACCEPTABLE_MATERIAL_ACCEPTED,
    ACCEPTABLE_MATERIAL_DIVERTED,
    UNACCEPTABLE_MATERIAL_ACCEPTED,
    UNACCEPTABLE_MATERIAL_DIVERTED,
)
from bias_simul.sweeps import (
    PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE,
    PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE,
)

PROBABILITY_LABELS = {
    PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE: (
        "P(NIR says acceptable | material is truly unacceptable)"
    ),
    PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE: (
        "P(NIR says unacceptable | material is truly acceptable)"
    ),
    "p_nir_says_acceptable": "P(NIR says acceptable)",
    "p_nir_says_unacceptable": "P(NIR says unacceptable)",
}

FigureAxes = tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
FloatArray = NDArray[np.float64]

DECISION_OUTCOME_ORDER = [
    ACCEPTABLE_MATERIAL_ACCEPTED,
    ACCEPTABLE_MATERIAL_DIVERTED,
    UNACCEPTABLE_MATERIAL_DIVERTED,
    UNACCEPTABLE_MATERIAL_ACCEPTED,
]


def _require_columns(df: pd.DataFrame, columns: set[str]) -> None:
    missing = sorted(columns.difference(df.columns))
    if missing:
        msg = f"missing required columns: {', '.join(missing)}"
        raise ValueError(msg)


def _validate_probability_column(df: pd.DataFrame, probability_column: str) -> None:
    if probability_column not in df.columns:
        msg = f"probability_column {probability_column!r} is not present in dataframe"
        raise ValueError(msg)


def _probability_label(probability_column: str) -> str:
    return PROBABILITY_LABELS.get(probability_column, probability_column)


def _single_unique_value(df: pd.DataFrame, column: str) -> float:
    values = df[column].dropna().unique()
    if len(values) != 1:
        msg = f"expected exactly one unique {column} value"
        raise ValueError(msg)
    return float(values[0])


def _new_axes() -> FigureAxes:
    figure, axes = plt.subplots()
    return figure, axes


def plot_probability_curve(
    df: pd.DataFrame,
    probability_column: str,
    title: str | None = None,
) -> FigureAxes:
    """Plot probability against true concentration with diversion-limit markers."""
    _require_columns(df, {"true_concentration", "lower_limit", "upper_limit"})
    _validate_probability_column(df, probability_column)
    lower_limit = _single_unique_value(df, "lower_limit")
    upper_limit = _single_unique_value(df, "upper_limit")

    figure, axes = _new_axes()
    axes.plot(df["true_concentration"], df[probability_column])
    axes.axvline(lower_limit, linestyle="--", linewidth=1)
    axes.axvline(upper_limit, linestyle="--", linewidth=1)
    axes.set_xlabel("true_concentration")
    axes.set_ylabel(_probability_label(probability_column))
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_two_probability_columns(
    df: pd.DataFrame,
    title: str | None = None,
) -> FigureAxes:
    """Plot the two primary conditional probabilities against true concentration."""
    probability_columns = {
        PROB_ACCEPTABLE_GIVEN_UNACCEPTABLE,
        PROB_UNACCEPTABLE_GIVEN_ACCEPTABLE,
    }
    _require_columns(df, {"true_concentration", *probability_columns})

    figure, axes = _new_axes()
    for probability_column in probability_columns:
        axes.plot(
            df["true_concentration"],
            df[probability_column],
            label=_probability_label(probability_column),
        )
    axes.set_xlabel("true_concentration")
    axes.set_ylabel("Decision-risk probability")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_bias_sweep(
    df: pd.DataFrame,
    probability_column: str,
    title: str | None = None,
) -> FigureAxes:
    """Plot probability against analytical bias."""
    _require_columns(df, {"bias"})
    _validate_probability_column(df, probability_column)

    figure, axes = _new_axes()
    axes.plot(df["bias"], df[probability_column])
    axes.set_xlabel("bias")
    axes.set_ylabel(_probability_label(probability_column))
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_dwcr_sweep(
    df: pd.DataFrame,
    probability_column: str,
    title: str | None = None,
) -> FigureAxes:
    """Plot probability against DWCR95."""
    _require_columns(df, {"dwcr95"})
    _validate_probability_column(df, probability_column)

    figure, axes = _new_axes()
    axes.plot(df["dwcr95"], df[probability_column])
    axes.set_xlabel("DWCR95")
    axes.set_ylabel(_probability_label(probability_column))
    if title is not None:
        axes.set_title(title)
    return figure, axes


def _heatmap_grid(
    df: pd.DataFrame,
    probability_column: str,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    bias_values = cast(FloatArray, np.sort(df["bias"].unique().astype(np.float64)))
    dwcr_values = cast(FloatArray, np.sort(df["dwcr95"].unique().astype(np.float64)))
    expected_rows = len(bias_values) * len(dwcr_values)
    grid_keys = df[["bias", "dwcr95"]].drop_duplicates()
    if len(grid_keys) != expected_rows or len(df) != expected_rows:
        msg = "bias and DWCR95 combinations must form a complete grid"
        raise ValueError(msg)

    pivot = df.pivot(index="dwcr95", columns="bias", values=probability_column)
    pivot = pivot.reindex(index=dwcr_values, columns=bias_values)
    if pivot.isna().any().any():
        msg = "bias and DWCR95 combinations must form a complete grid"
        raise ValueError(msg)

    values = cast(FloatArray, pivot.to_numpy(dtype=np.float64))
    return bias_values, dwcr_values, values


def plot_bias_dwcr_heatmap(
    df: pd.DataFrame,
    probability_column: str,
    title: str | None = None,
) -> FigureAxes:
    """Plot a heatmap of probability values across bias and DWCR95."""
    _require_columns(df, {"bias", "dwcr95"})
    _validate_probability_column(df, probability_column)
    bias_values, dwcr_values, values = _heatmap_grid(df, probability_column)

    figure, axes = _new_axes()
    image = axes.imshow(
        values,
        aspect="auto",
        origin="lower",
        extent=(
            float(bias_values.min()),
            float(bias_values.max()),
            float(dwcr_values.min()),
            float(dwcr_values.max()),
        ),
    )
    axes.set_xlabel("bias")
    axes.set_ylabel("DWCR95")
    if title is not None:
        axes.set_title(title)
    figure.colorbar(image, ax=axes, label=_probability_label(probability_column))
    return figure, axes


def plot_process_time_series(
    df: pd.DataFrame,
    title: str | None = None,
) -> FigureAxes:
    """Plot true concentration and NIR prediction over process time."""
    _require_columns(
        df,
        {
            "time_min",
            "true_concentration",
            "nir_prediction",
            "lower_limit",
            "upper_limit",
        },
    )
    lower_limit = _single_unique_value(df, "lower_limit")
    upper_limit = _single_unique_value(df, "upper_limit")

    figure, axes = _new_axes()
    axes.plot(df["time_min"], df["true_concentration"], label="true_concentration")
    axes.plot(df["time_min"], df["nir_prediction"], label="nir_prediction")
    axes.axhline(lower_limit, linestyle="--", linewidth=1, label="lower_limit")
    axes.axhline(upper_limit, linestyle="--", linewidth=1, label="upper_limit")
    axes.set_xlabel("time (min)")
    axes.set_ylabel("concentration (% label claim)")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_decision_outcome_timeline(
    df: pd.DataFrame,
    title: str | None = None,
) -> FigureAxes:
    """Plot decision outcome category over process time."""
    _require_columns(df, {"time_min", "decision_outcome"})
    outcome_positions = {
        outcome: index for index, outcome in enumerate(DECISION_OUTCOME_ORDER)
    }
    unknown_outcomes = sorted(set(df["decision_outcome"]).difference(outcome_positions))
    if unknown_outcomes:
        msg = f"decision_outcome contains unexpected values: {', '.join(unknown_outcomes)}"
        raise ValueError(msg)

    figure, axes = _new_axes()
    y_values = df["decision_outcome"].map(outcome_positions)
    axes.scatter(df["time_min"], y_values, s=12)
    axes.set_xlabel("time (min)")
    axes.set_ylabel("decision_outcome")
    axes.set_yticks(list(outcome_positions.values()))
    axes.set_yticklabels(list(outcome_positions.keys()))
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_process_metric_vs_bias(
    df: pd.DataFrame,
    metric_columns: Sequence[str],
    scenario_column: str | None = None,
    title: str | None = None,
) -> FigureAxes:
    """Plot one or more process decision metrics against analytical bias."""
    if not metric_columns:
        msg = "metric_columns must contain at least one metric column"
        raise ValueError(msg)
    _require_columns(df, {"bias", *metric_columns})
    if scenario_column is not None:
        _require_columns(df, {scenario_column})

    figure, axes = _new_axes()
    if scenario_column is None:
        for metric_column in metric_columns:
            axes.plot(
                df["bias"],
                df[metric_column],
                marker="o",
                label=_probability_label(metric_column),
            )
    else:
        for scenario_name, scenario_df in df.groupby(scenario_column, sort=False):
            for metric_column in metric_columns:
                axes.plot(
                    scenario_df["bias"],
                    scenario_df[metric_column],
                    marker="o",
                    label=f"{scenario_name}: {_probability_label(metric_column)}",
                )

    axes.set_xlabel("bias")
    axes.set_ylabel("process decision metric")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_unadjusted_vs_adjusted_time_series(
    df: pd.DataFrame,
    title: str | None = None,
) -> FigureAxes:
    """Plot true, unadjusted NIR, and adjusted NIR concentration over time."""
    _require_columns(
        df,
        {
            "time_min",
            "true_concentration",
            "nir_prediction",
            "nir_prediction_adjusted",
            "lower_limit",
            "upper_limit",
        },
    )
    lower_limit = _single_unique_value(df, "lower_limit")
    upper_limit = _single_unique_value(df, "upper_limit")

    figure, axes = _new_axes()
    axes.plot(df["time_min"], df["true_concentration"], label="true_concentration")
    axes.plot(df["time_min"], df["nir_prediction"], label="nir_prediction")
    axes.plot(
        df["time_min"],
        df["nir_prediction_adjusted"],
        label="nir_prediction_adjusted",
    )
    axes.axhline(lower_limit, linestyle="--", linewidth=1, label="lower_limit")
    axes.axhline(upper_limit, linestyle="--", linewidth=1, label="upper_limit")
    axes.set_xlabel("time (min)")
    axes.set_ylabel("concentration (% label claim)")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_adjusted_vs_unadjusted_metric_comparison(
    metrics_df: pd.DataFrame,
    metric_columns: Sequence[str],
    title: str | None = None,
) -> FigureAxes:
    """Plot selected metrics for unadjusted and bias-adjusted scenarios."""
    if not metric_columns:
        msg = "metric_columns must contain at least one metric column"
        raise ValueError(msg)
    _require_columns(metrics_df, {"scenario", *metric_columns})

    figure, axes = _new_axes()
    x_positions = np.arange(len(metrics_df), dtype=np.float64)
    width = 0.8 / len(metric_columns)
    for index, metric_column in enumerate(metric_columns):
        offset = (index - (len(metric_columns) - 1) / 2) * width
        axes.bar(
            x_positions + offset,
            metrics_df[metric_column],
            width=width,
            label=_probability_label(metric_column),
        )
    axes.set_xticks(x_positions)
    axes.set_xticklabels(metrics_df["scenario"])
    axes.set_ylabel("metric value")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_raw_vs_rule_based_time_series(
    df: pd.DataFrame,
    title: str | None = None,
) -> FigureAxes:
    """Plot true, raw NIR, and optional smoothed NIR concentration over time."""
    _require_columns(
        df,
        {
            "time_min",
            "true_concentration",
            "nir_prediction",
            "lower_limit",
            "upper_limit",
        },
    )
    lower_limit = _single_unique_value(df, "lower_limit")
    upper_limit = _single_unique_value(df, "upper_limit")

    figure, axes = _new_axes()
    axes.plot(df["time_min"], df["true_concentration"], label="true_concentration")
    axes.plot(df["time_min"], df["nir_prediction"], label="nir_prediction")
    if "nir_prediction_smoothed" in df.columns:
        axes.plot(
            df["time_min"],
            df["nir_prediction_smoothed"],
            label="nir_prediction_smoothed",
        )
    axes.axhline(lower_limit, linestyle="--", linewidth=1, label="lower_limit")
    axes.axhline(upper_limit, linestyle="--", linewidth=1, label="upper_limit")
    axes.set_xlabel("time (min)")
    axes.set_ylabel("concentration (% label claim)")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_raw_vs_rule_based_metric_comparison(
    metrics_df: pd.DataFrame,
    metric_columns: Sequence[str],
    title: str | None = None,
) -> FigureAxes:
    """Plot selected metrics for raw and rule-based decision scenarios."""
    if not metric_columns:
        msg = "metric_columns must contain at least one metric column"
        raise ValueError(msg)
    _require_columns(metrics_df, {"scenario", *metric_columns})

    figure, axes = _new_axes()
    x_positions = np.arange(len(metrics_df), dtype=np.float64)
    width = 0.8 / len(metric_columns)
    for index, metric_column in enumerate(metric_columns):
        offset = (index - (len(metric_columns) - 1) / 2) * width
        axes.bar(
            x_positions + offset,
            metrics_df[metric_column],
            width=width,
            label=_probability_label(metric_column),
        )
    axes.set_xticks(x_positions)
    axes.set_xticklabels(metrics_df["scenario"])
    axes.set_ylabel("metric value")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_diverter_alignment_time_series(
    df: pd.DataFrame,
    title: str | None = None,
) -> FigureAxes:
    """Plot sensor and diverter-arrival true concentration over time."""
    _require_columns(
        df,
        {
            "time_min",
            "true_concentration",
            "true_concentration_at_diverter",
            "lower_limit",
            "upper_limit",
        },
    )
    lower_limit = _single_unique_value(df, "lower_limit")
    upper_limit = _single_unique_value(df, "upper_limit")

    figure, axes = _new_axes()
    axes.plot(df["time_min"], df["true_concentration"], label="true_concentration")
    axes.plot(
        df["time_min"],
        df["true_concentration_at_diverter"],
        label="true_concentration_at_diverter",
    )
    axes.axhline(lower_limit, linestyle="--", linewidth=1, label="lower_limit")
    axes.axhline(upper_limit, linestyle="--", linewidth=1, label="upper_limit")
    axes.set_xlabel("time (min)")
    axes.set_ylabel("concentration (% label claim)")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_diverter_state_timeline(
    df: pd.DataFrame,
    title: str | None = None,
) -> FigureAxes:
    """Plot physical diverter state over process time."""
    _require_columns(df, {"time_min", "diverter_state"})
    state_positions = {
        "nir_says_acceptable": 0,
        "nir_says_unacceptable": 1,
    }
    unknown_states = sorted(set(df["diverter_state"]).difference(state_positions))
    if unknown_states:
        msg = f"diverter_state contains unexpected values: {', '.join(unknown_states)}"
        raise ValueError(msg)

    y_values = df["diverter_state"].map(state_positions)
    figure, axes = _new_axes()
    axes.step(df["time_min"], y_values, where="post")
    axes.set_xlabel("time (min)")
    axes.set_ylabel("diverter_state")
    axes.set_yticks(list(state_positions.values()))
    axes.set_yticklabels(list(state_positions.keys()))
    if title is not None:
        axes.set_title(title)
    return figure, axes


def plot_measurement_vs_diverter_metric_comparison(
    metrics_df: pd.DataFrame,
    metric_columns: Sequence[str],
    title: str | None = None,
) -> FigureAxes:
    """Plot selected measurement-point and physical-diverter metrics."""
    if not metric_columns:
        msg = "metric_columns must contain at least one metric column"
        raise ValueError(msg)
    _require_columns(metrics_df, {"scenario", *metric_columns})

    figure, axes = _new_axes()
    x_positions = np.arange(len(metrics_df), dtype=np.float64)
    width = 0.8 / len(metric_columns)
    for index, metric_column in enumerate(metric_columns):
        offset = (index - (len(metric_columns) - 1) / 2) * width
        axes.bar(
            x_positions + offset,
            metrics_df[metric_column],
            width=width,
            label=_probability_label(metric_column),
        )
    axes.set_xticks(x_positions)
    axes.set_xticklabels(metrics_df["scenario"])
    axes.set_ylabel("metric value")
    axes.legend()
    if title is not None:
        axes.set_title(title)
    return figure, axes
