"""Constrained NIR bias-adjustment simulation helpers."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bias_simul.process import (
    calculate_process_decision_metrics,
    classify_decision_outcome_array,
    classify_nir_decision_array,
)


@dataclass(frozen=True)
class BiasAdjustmentConfig:
    """Configuration for a reference-window NIR bias adjustment simulation."""

    target: float
    reference_start_min: float
    reference_end_min: float
    min_reference_points: int = 10
    max_abs_beta: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.target):
            msg = "target must be finite"
            raise ValueError(msg)
        if self.reference_start_min < 0:
            msg = "reference_start_min must be greater than or equal to 0"
            raise ValueError(msg)
        if self.reference_end_min <= self.reference_start_min:
            msg = "reference_end_min must be greater than reference_start_min"
            raise ValueError(msg)
        if self.min_reference_points <= 0:
            msg = "min_reference_points must be greater than 0"
            raise ValueError(msg)
        if self.max_abs_beta is not None and self.max_abs_beta <= 0:
            msg = "max_abs_beta must be greater than 0 when provided"
            raise ValueError(msg)


@dataclass(frozen=True)
class BiasAdjustmentEstimate:
    """Estimated and applied NIR bias adjustment diagnostics."""

    beta_estimated: float
    beta_applied: float
    reference_mean_prediction: float
    estimated_bias: float
    n_reference_points: int
    adjustment_applied: bool
    reason: str


def _require_columns(df: pd.DataFrame, columns: set[str]) -> None:
    missing_columns = sorted(columns.difference(df.columns))
    if missing_columns:
        msg = f"missing required columns: {', '.join(missing_columns)}"
        raise ValueError(msg)


def estimate_bias_adjustment(
    df: pd.DataFrame,
    config: BiasAdjustmentConfig,
    time_col: str = "time_min",
    prediction_col: str = "nir_prediction",
) -> BiasAdjustmentEstimate:
    """Estimate beta from a stable reference window and apply configured safeguards."""
    _require_columns(df, {time_col, prediction_col})
    reference_window = df[
        (df[time_col] >= config.reference_start_min)
        & (df[time_col] < config.reference_end_min)
    ]
    n_reference_points = len(reference_window)
    if n_reference_points < config.min_reference_points:
        msg = "reference window contains fewer than min_reference_points observations"
        raise ValueError(msg)

    reference_predictions = reference_window[prediction_col].to_numpy(dtype=np.float64)
    if not np.isfinite(reference_predictions).all():
        msg = "prediction values in the reference window must be finite"
        raise ValueError(msg)

    reference_mean_prediction = float(reference_predictions.mean())
    estimated_bias = reference_mean_prediction - config.target
    beta_estimated = config.target - reference_mean_prediction
    beta_applied = beta_estimated
    adjustment_applied = True
    reason = "applied"

    if config.max_abs_beta is not None and abs(beta_estimated) > config.max_abs_beta:
        beta_applied = 0.0
        adjustment_applied = False
        reason = "estimated beta exceeds max_abs_beta"

    return BiasAdjustmentEstimate(
        beta_estimated=beta_estimated,
        beta_applied=beta_applied,
        reference_mean_prediction=reference_mean_prediction,
        estimated_bias=estimated_bias,
        n_reference_points=n_reference_points,
        adjustment_applied=adjustment_applied,
        reason=reason,
    )


def apply_bias_adjustment_to_process(
    df: pd.DataFrame,
    config: BiasAdjustmentConfig,
    time_col: str = "time_min",
    prediction_col: str = "nir_prediction",
    adjusted_prediction_col: str = "nir_prediction_adjusted",
) -> tuple[pd.DataFrame, BiasAdjustmentEstimate]:
    """Return a process DataFrame with constrained adjusted NIR predictions."""
    estimate = estimate_bias_adjustment(
        df=df,
        config=config,
        time_col=time_col,
        prediction_col=prediction_col,
    )
    adjusted_df = df.copy()
    adjusted_df[adjusted_prediction_col] = (
        adjusted_df[prediction_col] + estimate.beta_applied
    )
    adjusted_df["beta_estimated"] = estimate.beta_estimated
    adjusted_df["beta_applied"] = estimate.beta_applied
    adjusted_df["bias_adjustment_applied"] = estimate.adjustment_applied
    adjusted_df["bias_adjustment_reason"] = estimate.reason
    adjusted_df["reference_start_min"] = config.reference_start_min
    adjusted_df["reference_end_min"] = config.reference_end_min
    adjusted_df["reference_mean_prediction"] = estimate.reference_mean_prediction
    adjusted_df["estimated_bias"] = estimate.estimated_bias
    return adjusted_df, estimate


def add_adjusted_decisions_to_process(
    df: pd.DataFrame,
    lower_limit: float,
    upper_limit: float,
    adjusted_prediction_col: str = "nir_prediction_adjusted",
) -> pd.DataFrame:
    """Return a process DataFrame with adjusted NIR decisions and outcomes."""
    _require_columns(df, {"material_state", adjusted_prediction_col})
    adjusted_df = df.copy()
    adjusted_df["nir_decision_adjusted"] = classify_nir_decision_array(
        adjusted_df[adjusted_prediction_col].to_numpy(dtype=np.float64),
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    adjusted_df["decision_outcome_adjusted"] = classify_decision_outcome_array(
        adjusted_df["material_state"].to_numpy(dtype=np.str_),
        adjusted_df["nir_decision_adjusted"].to_numpy(dtype=np.str_),
    )
    return adjusted_df


def calculate_adjusted_vs_unadjusted_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return tidy metrics comparing unadjusted and bias-adjusted decisions."""
    _require_columns(df, {"decision_outcome", "decision_outcome_adjusted"})
    rows = []
    for scenario, decision_outcome_col in [
        ("unadjusted", "decision_outcome"),
        ("bias_adjusted", "decision_outcome_adjusted"),
    ]:
        rows.append(
            {
                "scenario": scenario,
                **calculate_process_decision_metrics(
                    df,
                    decision_outcome_col=decision_outcome_col,
                ),
            }
        )
    return pd.DataFrame(rows)
