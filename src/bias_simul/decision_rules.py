"""Configurable diversion decision rules for NIR process simulations."""

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bias_simul.process import (
    NIR_SAYS_ACCEPTABLE,
    NIR_SAYS_UNACCEPTABLE,
    calculate_process_decision_metrics,
    classify_decision_outcome_array,
    classify_nir_decision_array,
)

FloatArray = NDArray[np.float64]
StringArray = NDArray[np.str_]


@dataclass(frozen=True)
class DecisionRuleConfig:
    """Configuration for rule-based NIR diversion decisions."""

    smoothing_window_points: int = 1
    confirmation_points: int = 1
    reset_confirmation_points: int = 1
    minimum_diversion_points: int = 1

    def __post_init__(self) -> None:
        _validate_positive_integer(
            self.smoothing_window_points,
            "smoothing_window_points",
        )
        _validate_positive_integer(self.confirmation_points, "confirmation_points")
        _validate_positive_integer(
            self.reset_confirmation_points,
            "reset_confirmation_points",
        )
        _validate_positive_integer(
            self.minimum_diversion_points,
            "minimum_diversion_points",
        )


def _validate_positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"{name} must be a positive integer"
        raise ValueError(msg)
    if value <= 0:
        msg = f"{name} must be a positive integer"
        raise ValueError(msg)


def _validate_limits(lower_limit: float, upper_limit: float) -> None:
    if upper_limit <= lower_limit:
        msg = "upper_limit must be greater than lower_limit"
        raise ValueError(msg)


def _as_non_empty_finite_array(signal: FloatArray, name: str) -> FloatArray:
    array = cast(FloatArray, np.asarray(signal, dtype=np.float64))
    if array.ndim != 1:
        msg = f"{name} must be one-dimensional"
        raise ValueError(msg)
    if len(array) == 0:
        msg = f"{name} must be non-empty"
        raise ValueError(msg)
    if not np.isfinite(array).all():
        msg = f"{name} values must be finite"
        raise ValueError(msg)
    return array


def _require_columns(df: pd.DataFrame, columns: set[str]) -> None:
    missing_columns = sorted(columns.difference(df.columns))
    if missing_columns:
        msg = f"missing required columns: {', '.join(missing_columns)}"
        raise ValueError(msg)


def _single_unique_limit(df: pd.DataFrame, column: str) -> float:
    values = df[column].dropna().unique()
    if len(values) != 1:
        msg = f"expected exactly one unique {column} value"
        raise ValueError(msg)
    return float(values[0])


def _validate_raw_decision(raw_decision: StringArray) -> StringArray:
    raw_values = cast(StringArray, np.asarray(raw_decision, dtype=np.str_))
    if raw_values.ndim != 1:
        msg = "raw_decision must be one-dimensional"
        raise ValueError(msg)
    if len(raw_values) == 0:
        msg = "raw_decision must be non-empty"
        raise ValueError(msg)
    valid_values = {NIR_SAYS_ACCEPTABLE, NIR_SAYS_UNACCEPTABLE}
    unexpected_values = sorted(set(raw_values.tolist()).difference(valid_values))
    if unexpected_values:
        msg = f"raw_decision contains unexpected values: {', '.join(unexpected_values)}"
        raise ValueError(msg)
    return raw_values


def rolling_mean_signal(
    signal: FloatArray,
    window_points: int,
) -> FloatArray:
    """Return a causal rolling mean signal with the same length as the input."""
    _validate_positive_integer(window_points, "window_points")
    signal_values = _as_non_empty_finite_array(signal, "signal")
    if window_points == 1:
        return signal_values.copy()
    return cast(
        FloatArray,
        pd.Series(signal_values)
        .rolling(window=window_points, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float64),
    )


def raw_limit_decision(
    signal: FloatArray,
    lower_limit: float,
    upper_limit: float,
) -> StringArray:
    """Return raw single-observation NIR decisions from concentration limits."""
    _validate_limits(lower_limit, upper_limit)
    signal_values = _as_non_empty_finite_array(signal, "signal")
    return classify_nir_decision_array(
        signal_values,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )


def apply_confirmation_logic(
    raw_decision: StringArray,
    confirmation_points: int = 1,
    reset_confirmation_points: int = 1,
    minimum_diversion_points: int = 1,
) -> StringArray:
    """Apply confirmation, reset, and minimum-duration logic to raw decisions."""
    _validate_positive_integer(confirmation_points, "confirmation_points")
    _validate_positive_integer(reset_confirmation_points, "reset_confirmation_points")
    _validate_positive_integer(minimum_diversion_points, "minimum_diversion_points")
    raw_values = _validate_raw_decision(raw_decision)

    state = NIR_SAYS_ACCEPTABLE
    consecutive_unacceptable = 0
    consecutive_acceptable = 0
    diversion_points_elapsed = 0
    output: list[str] = []

    for raw_value in raw_values:
        if state == NIR_SAYS_ACCEPTABLE:
            if raw_value == NIR_SAYS_UNACCEPTABLE:
                consecutive_unacceptable += 1
            else:
                consecutive_unacceptable = 0

            if consecutive_unacceptable >= confirmation_points:
                state = NIR_SAYS_UNACCEPTABLE
                diversion_points_elapsed = 1
                consecutive_acceptable = 0
                output.append(NIR_SAYS_UNACCEPTABLE)
            else:
                output.append(NIR_SAYS_ACCEPTABLE)
            continue

        if raw_value == NIR_SAYS_ACCEPTABLE:
            consecutive_acceptable += 1
        else:
            consecutive_acceptable = 0

        if (
            diversion_points_elapsed >= minimum_diversion_points
            and consecutive_acceptable >= reset_confirmation_points
        ):
            output.append(NIR_SAYS_ACCEPTABLE)
            state = NIR_SAYS_ACCEPTABLE
            consecutive_unacceptable = 0
            consecutive_acceptable = 0
            diversion_points_elapsed = 0
        else:
            output.append(NIR_SAYS_UNACCEPTABLE)
            diversion_points_elapsed += 1

    return cast(StringArray, np.asarray(output, dtype=np.str_))


def apply_decision_rule(
    nir_prediction: FloatArray,
    lower_limit: float,
    upper_limit: float,
    config: DecisionRuleConfig,
) -> pd.DataFrame:
    """Apply smoothing and rule-based diversion logic to NIR predictions."""
    _validate_limits(lower_limit, upper_limit)
    predictions = _as_non_empty_finite_array(nir_prediction, "nir_prediction")
    smoothed = rolling_mean_signal(
        predictions,
        window_points=config.smoothing_window_points,
    )
    raw_decision = raw_limit_decision(
        smoothed,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    rule_based_decision = apply_confirmation_logic(
        raw_decision,
        confirmation_points=config.confirmation_points,
        reset_confirmation_points=config.reset_confirmation_points,
        minimum_diversion_points=config.minimum_diversion_points,
    )
    return pd.DataFrame(
        {
            "nir_prediction": predictions,
            "nir_prediction_smoothed": smoothed,
            "raw_nir_decision": raw_decision,
            "rule_based_nir_decision": rule_based_decision,
        }
    )


def add_rule_based_decisions_to_process(
    df: pd.DataFrame,
    config: DecisionRuleConfig,
    prediction_col: str = "nir_prediction",
    decision_col: str = "rule_based_nir_decision",
    outcome_col: str = "decision_outcome_rule_based",
    smoothed_prediction_col: str = "nir_prediction_smoothed",
    raw_decision_col: str = "raw_nir_decision_from_smoothed",
) -> pd.DataFrame:
    """Return a process DataFrame with rule-based NIR decisions and outcomes."""
    _require_columns(
        df, {prediction_col, "material_state", "lower_limit", "upper_limit"}
    )
    lower_limit = _single_unique_limit(df, "lower_limit")
    upper_limit = _single_unique_limit(df, "upper_limit")

    decision_rule_df = apply_decision_rule(
        df[prediction_col].to_numpy(dtype=np.float64),
        lower_limit=lower_limit,
        upper_limit=upper_limit,
        config=config,
    )
    output_df = df.copy()
    output_df[smoothed_prediction_col] = decision_rule_df[
        "nir_prediction_smoothed"
    ].to_numpy()
    output_df[raw_decision_col] = decision_rule_df["raw_nir_decision"].to_numpy()
    output_df[decision_col] = decision_rule_df["rule_based_nir_decision"].to_numpy()
    output_df[outcome_col] = classify_decision_outcome_array(
        output_df["material_state"].to_numpy(dtype=np.str_),
        output_df[decision_col].to_numpy(dtype=np.str_),
    )
    return output_df


def compare_raw_and_rule_based_metrics(
    df: pd.DataFrame,
    raw_outcome_col: str = "decision_outcome",
    rule_based_outcome_col: str = "decision_outcome_rule_based",
) -> pd.DataFrame:
    """Return tidy metrics comparing raw and rule-based process decisions."""
    _require_columns(df, {raw_outcome_col, rule_based_outcome_col})
    rows = []
    for scenario, decision_outcome_col in [
        ("raw_single_observation", raw_outcome_col),
        ("rule_based", rule_based_outcome_col),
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
