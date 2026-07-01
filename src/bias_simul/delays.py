"""Physical delay and diverter material-fate simulation helpers."""

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bias_simul.process import (
    NIR_SAYS_ACCEPTABLE,
    NIR_SAYS_UNACCEPTABLE,
    TRULY_ACCEPTABLE,
    TRULY_UNACCEPTABLE,
    calculate_process_decision_metrics,
)

ACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER = "acceptable_material_accepted_at_diverter"
ACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER = "acceptable_material_diverted_at_diverter"
UNACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER = (
    "unacceptable_material_diverted_at_diverter"
)
UNACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER = (
    "unacceptable_material_accepted_at_diverter"
)

FloatArray = NDArray[np.float64]
StringArray = NDArray[np.str_]
ObjectArray = NDArray[np.object_]


@dataclass(frozen=True)
class DelayConfig:
    """Fixed plug-flow-style material and control delay configuration."""

    sensor_to_diverter_delay_s: float = 0.0
    decision_computation_delay_s: float = 0.0
    actuator_delay_s: float = 0.0

    def __post_init__(self) -> None:
        _validate_delay(self.sensor_to_diverter_delay_s, "sensor_to_diverter_delay_s")
        _validate_delay(
            self.decision_computation_delay_s, "decision_computation_delay_s"
        )
        _validate_delay(self.actuator_delay_s, "actuator_delay_s")

    @property
    def total_material_delay_s(self) -> float:
        """Return material transport delay from sensor to diverter."""
        return self.sensor_to_diverter_delay_s

    @property
    def total_control_delay_s(self) -> float:
        """Return delay from measurement to physical diverter-state change."""
        return self.decision_computation_delay_s + self.actuator_delay_s

    @property
    def net_alignment_delay_s(self) -> float:
        """Return control delay minus material delay."""
        return self.total_control_delay_s - self.total_material_delay_s


def _validate_delay(delay_s: float, name: str) -> None:
    if not np.isfinite(delay_s) or delay_s < 0:
        msg = f"{name} must be finite and greater than or equal to 0"
        raise ValueError(msg)


def _require_columns(df: pd.DataFrame, columns: set[str]) -> None:
    missing_columns = sorted(columns.difference(df.columns))
    if missing_columns:
        msg = f"missing required columns: {', '.join(missing_columns)}"
        raise ValueError(msg)


def _validate_time_s(time_s: FloatArray) -> FloatArray:
    time_values = cast(FloatArray, np.asarray(time_s, dtype=np.float64))
    if time_values.ndim != 1:
        msg = "time_s must be one-dimensional"
        raise ValueError(msg)
    if len(time_values) == 0:
        msg = "time_s must be non-empty"
        raise ValueError(msg)
    if not np.isfinite(time_values).all():
        msg = "time_s values must be finite"
        raise ValueError(msg)
    if np.any(np.diff(time_values) <= 0):
        msg = "time_s must be strictly increasing"
        raise ValueError(msg)
    return time_values


def _safe_fraction(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float(np.nan)
    return numerator / denominator


def shift_series_by_time(
    values: NDArray[np.object_] | StringArray | FloatArray,
    time_s: FloatArray,
    delay_s: float,
    fill_value: object,
) -> ObjectArray:
    """Shift values forward in time using nearest previous shifted value."""
    _validate_delay(delay_s, "delay_s")
    time_values = _validate_time_s(time_s)
    value_array = np.asarray(values, dtype=object)
    if value_array.ndim != 1:
        msg = "values must be one-dimensional"
        raise ValueError(msg)
    if len(value_array) != len(time_values):
        msg = "values and time_s must have the same length"
        raise ValueError(msg)
    if delay_s == 0:
        return cast(ObjectArray, value_array.copy())

    source_times = time_values - delay_s
    source_indices = np.searchsorted(time_values, source_times, side="right") - 1
    shifted = np.empty(len(value_array), dtype=object)
    for index, source_index in enumerate(source_indices):
        shifted[index] = fill_value if source_index < 0 else value_array[source_index]
    return cast(ObjectArray, shifted)


def add_material_at_diverter_state(
    df: pd.DataFrame,
    delay_config: DelayConfig,
    true_concentration_col: str = "true_concentration",
    material_state_col: str = "material_state",
) -> pd.DataFrame:
    """Add material concentration and state arriving at the physical diverter."""
    _require_columns(df, {"time_s", true_concentration_col, material_state_col})
    output_df = df.copy()
    output_df["true_concentration_at_diverter"] = shift_series_by_time(
        output_df[true_concentration_col].to_numpy(dtype=np.float64),
        output_df["time_s"].to_numpy(dtype=np.float64),
        delay_s=delay_config.sensor_to_diverter_delay_s,
        fill_value=float(output_df[true_concentration_col].iloc[0]),
    ).astype(np.float64)
    output_df["material_state_at_diverter"] = shift_series_by_time(
        output_df[material_state_col].to_numpy(dtype=object),
        output_df["time_s"].to_numpy(dtype=np.float64),
        delay_s=delay_config.sensor_to_diverter_delay_s,
        fill_value=output_df[material_state_col].iloc[0],
    ).astype(str)
    return output_df


def add_control_state_at_diverter(
    df: pd.DataFrame,
    delay_config: DelayConfig,
    decision_col: str = "nir_decision",
) -> pd.DataFrame:
    """Add physical diverter state after decision computation and actuator delay."""
    _require_columns(df, {"time_s", decision_col})
    decisions = df[decision_col].to_numpy(dtype=str)
    unexpected_values = sorted(
        set(decisions.tolist()).difference({NIR_SAYS_ACCEPTABLE, NIR_SAYS_UNACCEPTABLE})
    )
    if unexpected_values:
        msg = (
            f"{decision_col} contains unexpected values: {', '.join(unexpected_values)}"
        )
        raise ValueError(msg)

    output_df = df.copy()
    output_df["diverter_state"] = shift_series_by_time(
        decisions.astype(object),
        output_df["time_s"].to_numpy(dtype=np.float64),
        delay_s=delay_config.total_control_delay_s,
        fill_value=NIR_SAYS_ACCEPTABLE,
    ).astype(str)
    return output_df


def classify_diverter_material_outcome_array(
    material_state_at_diverter: StringArray,
    diverter_state: StringArray,
) -> StringArray:
    """Classify material fate at the physical diverter."""
    material_values = cast(
        StringArray,
        np.asarray(material_state_at_diverter, dtype=np.str_),
    )
    diverter_values = cast(StringArray, np.asarray(diverter_state, dtype=np.str_))
    if material_values.ndim != 1 or diverter_values.ndim != 1:
        msg = "material_state_at_diverter and diverter_state must be one-dimensional"
        raise ValueError(msg)
    if len(material_values) != len(diverter_values):
        msg = "material_state_at_diverter and diverter_state must have the same length"
        raise ValueError(msg)

    unexpected_material = sorted(
        set(material_values.tolist()).difference({TRULY_ACCEPTABLE, TRULY_UNACCEPTABLE})
    )
    if unexpected_material:
        msg = "material_state_at_diverter contains unexpected values: " + ", ".join(
            unexpected_material
        )
        raise ValueError(msg)
    unexpected_diverter = sorted(
        set(diverter_values.tolist()).difference(
            {NIR_SAYS_ACCEPTABLE, NIR_SAYS_UNACCEPTABLE}
        )
    )
    if unexpected_diverter:
        msg = f"diverter_state contains unexpected values: {', '.join(unexpected_diverter)}"
        raise ValueError(msg)

    outcomes = []
    for material_state, diverter_state in zip(
        material_values,
        diverter_values,
        strict=True,
    ):
        if material_state == TRULY_ACCEPTABLE and diverter_state == NIR_SAYS_ACCEPTABLE:
            outcomes.append(ACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER)
        elif material_state == TRULY_ACCEPTABLE:
            outcomes.append(ACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER)
        elif diverter_state == NIR_SAYS_UNACCEPTABLE:
            outcomes.append(UNACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER)
        else:
            outcomes.append(UNACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER)
    return cast(StringArray, np.asarray(outcomes, dtype=np.str_))


def add_diverter_outcomes(
    df: pd.DataFrame,
    delay_config: DelayConfig,
    decision_col: str = "nir_decision",
) -> pd.DataFrame:
    """Add delayed material, delayed diverter state, and physical outcomes."""
    output_df = add_material_at_diverter_state(df, delay_config)
    output_df = add_control_state_at_diverter(
        output_df,
        delay_config,
        decision_col=decision_col,
    )
    output_df["diverter_material_outcome"] = classify_diverter_material_outcome_array(
        output_df["material_state_at_diverter"].to_numpy(dtype=np.str_),
        output_df["diverter_state"].to_numpy(dtype=np.str_),
    )
    return output_df


def calculate_diverter_material_metrics(
    df: pd.DataFrame,
    outcome_col: str = "diverter_material_outcome",
    mass_col: str = "mass_kg",
) -> dict[str, float]:
    """Return physical diverter material-fate metrics."""
    _require_columns(df, {outcome_col, mass_col})
    mass = df[mass_col].to_numpy(dtype=np.float64)
    if not np.isfinite(mass).all() or np.any(mass < 0):
        msg = "mass values must be finite and non-negative"
        raise ValueError(msg)

    outcomes = df[outcome_col]
    acceptable_accepted = outcomes == ACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER
    acceptable_diverted = outcomes == ACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER
    unacceptable_diverted = outcomes == UNACCEPTABLE_MATERIAL_DIVERTED_AT_DIVERTER
    unacceptable_accepted = outcomes == UNACCEPTABLE_MATERIAL_ACCEPTED_AT_DIVERTER
    truly_acceptable = acceptable_accepted | acceptable_diverted
    truly_unacceptable = unacceptable_diverted | unacceptable_accepted

    n_truly_acceptable = float(truly_acceptable.sum())
    n_truly_unacceptable = float(truly_unacceptable.sum())
    n_acceptable_diverted = float(acceptable_diverted.sum())
    n_unacceptable_accepted = float(unacceptable_accepted.sum())

    mass_series = df[mass_col]
    truly_acceptable_mass = float(mass_series[truly_acceptable].sum())
    truly_unacceptable_mass = float(mass_series[truly_unacceptable].sum())
    acceptable_diverted_mass = float(mass_series[acceptable_diverted].sum())
    unacceptable_accepted_mass = float(mass_series[unacceptable_accepted].sum())

    return {
        "n_observations_at_diverter": float(len(df)),
        "n_truly_acceptable_at_diverter": n_truly_acceptable,
        "n_truly_unacceptable_at_diverter": n_truly_unacceptable,
        "n_acceptable_material_diverted_at_diverter": n_acceptable_diverted,
        "n_unacceptable_material_accepted_at_diverter": n_unacceptable_accepted,
        "p_diverter_accepts_material_given_material_truly_unacceptable_at_diverter": (
            _safe_fraction(n_unacceptable_accepted, n_truly_unacceptable)
        ),
        "p_diverter_diverts_material_given_material_truly_acceptable_at_diverter": (
            _safe_fraction(n_acceptable_diverted, n_truly_acceptable)
        ),
        "total_mass_kg_at_diverter": float(mass_series.sum()),
        "truly_acceptable_mass_kg_at_diverter": truly_acceptable_mass,
        "truly_unacceptable_mass_kg_at_diverter": truly_unacceptable_mass,
        "acceptable_material_diverted_mass_kg_at_diverter": acceptable_diverted_mass,
        "unacceptable_material_accepted_mass_kg_at_diverter": unacceptable_accepted_mass,
        "mass_fraction_diverter_accepts_material_given_material_truly_unacceptable_at_diverter": (
            _safe_fraction(unacceptable_accepted_mass, truly_unacceptable_mass)
        ),
        "mass_fraction_diverter_diverts_material_given_material_truly_acceptable_at_diverter": (
            _safe_fraction(acceptable_diverted_mass, truly_acceptable_mass)
        ),
    }


def compare_measurement_and_diverter_metrics(
    df: pd.DataFrame,
    measurement_outcome_col: str = "decision_outcome",
    diverter_outcome_col: str = "diverter_material_outcome",
) -> pd.DataFrame:
    """Return common metrics comparing measurement-point and diverter material fate."""
    measurement_metrics = calculate_process_decision_metrics(
        df,
        decision_outcome_col=measurement_outcome_col,
    )
    diverter_metrics = calculate_diverter_material_metrics(
        df,
        outcome_col=diverter_outcome_col,
    )
    return pd.DataFrame(
        [
            {
                "scenario": "measurement_point",
                "p_accepts_unacceptable_material": measurement_metrics[
                    "p_nir_says_acceptable_given_material_truly_unacceptable"
                ],
                "p_diverts_acceptable_material": measurement_metrics[
                    "p_nir_says_unacceptable_given_material_truly_acceptable"
                ],
                "mass_fraction_accepts_unacceptable_material": measurement_metrics[
                    "mass_fraction_nir_says_acceptable_given_material_truly_unacceptable"
                ],
                "mass_fraction_diverts_acceptable_material": measurement_metrics[
                    "mass_fraction_nir_says_unacceptable_given_material_truly_acceptable"
                ],
                "unacceptable_material_accepted_mass_kg": measurement_metrics[
                    "unacceptable_material_accepted_mass_kg"
                ],
                "acceptable_material_diverted_mass_kg": measurement_metrics[
                    "acceptable_material_diverted_mass_kg"
                ],
                "total_mass_kg": measurement_metrics["total_mass_kg"],
            },
            {
                "scenario": "physical_diverter",
                "p_accepts_unacceptable_material": diverter_metrics[
                    "p_diverter_accepts_material_given_material_truly_unacceptable_at_diverter"
                ],
                "p_diverts_acceptable_material": diverter_metrics[
                    "p_diverter_diverts_material_given_material_truly_acceptable_at_diverter"
                ],
                "mass_fraction_accepts_unacceptable_material": diverter_metrics[
                    "mass_fraction_diverter_accepts_material_given_material_truly_unacceptable_at_diverter"
                ],
                "mass_fraction_diverts_acceptable_material": diverter_metrics[
                    "mass_fraction_diverter_diverts_material_given_material_truly_acceptable_at_diverter"
                ],
                "unacceptable_material_accepted_mass_kg": diverter_metrics[
                    "unacceptable_material_accepted_mass_kg_at_diverter"
                ],
                "acceptable_material_diverted_mass_kg": diverter_metrics[
                    "acceptable_material_diverted_mass_kg_at_diverter"
                ],
                "total_mass_kg": diverter_metrics["total_mass_kg_at_diverter"],
            },
        ]
    )
