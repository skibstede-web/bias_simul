"""Process simulation tools for NIR diversion-decision risk."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

TRULY_ACCEPTABLE = "truly_acceptable"
TRULY_UNACCEPTABLE = "truly_unacceptable"
NIR_SAYS_ACCEPTABLE = "nir_says_acceptable"
NIR_SAYS_UNACCEPTABLE = "nir_says_unacceptable"
ACCEPTABLE_MATERIAL_ACCEPTED = "acceptable_material_accepted"
ACCEPTABLE_MATERIAL_DIVERTED = "acceptable_material_diverted"
UNACCEPTABLE_MATERIAL_DIVERTED = "unacceptable_material_diverted"
UNACCEPTABLE_MATERIAL_ACCEPTED = "unacceptable_material_accepted"

_SPIKE_SHAPES = {"step", "ramp", "gaussian"}
_MATERIAL_STATES = {TRULY_ACCEPTABLE, TRULY_UNACCEPTABLE}
_NIR_DECISIONS = {NIR_SAYS_ACCEPTABLE, NIR_SAYS_UNACCEPTABLE}
_PROCESS_COLUMNS = {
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

FloatArray = NDArray[np.float64]
StringArray = NDArray[np.str_]


@dataclass(frozen=True)
class SpikeEvent:
    """API concentration spike event in percentage label claim units."""

    start_min: float
    duration_min: float
    amplitude: float
    shape: str = "step"

    def __post_init__(self) -> None:
        if self.start_min < 0:
            msg = "start_min must be greater than or equal to 0"
            raise ValueError(msg)
        if self.duration_min <= 0:
            msg = "duration_min must be greater than 0"
            raise ValueError(msg)
        if self.shape not in _SPIKE_SHAPES:
            msg = "shape must be one of: gaussian, ramp, step"
            raise ValueError(msg)


def _validate_limits(lower_limit: float, upper_limit: float) -> None:
    if upper_limit <= lower_limit:
        msg = "upper_limit must be greater than lower_limit"
        raise ValueError(msg)


def _as_non_empty_float_array(
    values: Sequence[float] | FloatArray,
    name: str,
) -> FloatArray:
    array = cast(FloatArray, np.asarray(values, dtype=np.float64))
    if array.ndim != 1:
        msg = f"{name} must be one-dimensional"
        raise ValueError(msg)
    if len(array) == 0:
        msg = f"{name} must be non-empty"
        raise ValueError(msg)
    return array


def _validate_expected_values(
    values: StringArray,
    expected_values: set[str],
    name: str,
) -> None:
    observed_values = set(np.unique(values).tolist())
    unexpected_values = sorted(observed_values.difference(expected_values))
    if unexpected_values:
        msg = f"{name} contains unexpected values: {', '.join(unexpected_values)}"
        raise ValueError(msg)


def _safe_fraction(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float(np.nan)
    return numerator / denominator


def make_time_grid(
    batch_length_min: float,
    sampling_interval_s: float,
) -> FloatArray:
    """Return a time grid in minutes from 0 to the batch length."""
    if batch_length_min <= 0:
        msg = "batch_length_min must be greater than 0"
        raise ValueError(msg)
    if sampling_interval_s <= 0:
        msg = "sampling_interval_s must be greater than 0"
        raise ValueError(msg)

    sampling_interval_min = sampling_interval_s / 60
    count = int(np.floor(batch_length_min / sampling_interval_min))
    grid = sampling_interval_min * np.arange(count + 1, dtype=np.float64)
    return grid[grid <= batch_length_min + sampling_interval_min * 1e-9]


def make_true_concentration_profile(
    time_min: FloatArray,
    target: float,
    spike_events: Sequence[SpikeEvent] | None = None,
) -> FloatArray:
    """Return the true concentration profile across time."""
    time_values = _as_non_empty_float_array(time_min, "time_min")
    if not np.isfinite(target):
        msg = "target must be finite"
        raise ValueError(msg)

    profile = np.full_like(time_values, fill_value=target, dtype=np.float64)
    if spike_events is None:
        return profile

    for spike_event in spike_events:
        profile += _spike_contribution(time_values, spike_event)
    return profile


def _spike_contribution(time_min: FloatArray, spike_event: SpikeEvent) -> FloatArray:
    if spike_event.shape == "step":
        return _step_spike(time_min, spike_event)
    if spike_event.shape == "ramp":
        return _ramp_spike(time_min, spike_event)
    return _gaussian_spike(time_min, spike_event)


def _spike_window_mask(
    time_min: FloatArray, spike_event: SpikeEvent
) -> NDArray[np.bool_]:
    end_min = spike_event.start_min + spike_event.duration_min
    return (time_min >= spike_event.start_min) & (time_min < end_min)


def _step_spike(time_min: FloatArray, spike_event: SpikeEvent) -> FloatArray:
    contribution = np.zeros_like(time_min, dtype=np.float64)
    contribution[_spike_window_mask(time_min, spike_event)] = spike_event.amplitude
    return contribution


def _ramp_spike(time_min: FloatArray, spike_event: SpikeEvent) -> FloatArray:
    contribution = np.zeros_like(time_min, dtype=np.float64)
    mask = _spike_window_mask(time_min, spike_event)
    relative_time = (time_min[mask] - spike_event.start_min) / spike_event.duration_min
    contribution[mask] = np.where(
        relative_time <= 0.5,
        spike_event.amplitude * relative_time / 0.5,
        spike_event.amplitude * (1 - relative_time) / 0.5,
    )
    return contribution


def _gaussian_spike(time_min: FloatArray, spike_event: SpikeEvent) -> FloatArray:
    center_min = spike_event.start_min + spike_event.duration_min / 2
    sigma = spike_event.duration_min / 6
    z_score = (time_min - center_min) / sigma
    return spike_event.amplitude * np.exp(-0.5 * z_score**2)


def simulate_nir_predictions(
    true_concentration: FloatArray,
    bias: float,
    rmsep: float,
    seed: int | None = None,
) -> FloatArray:
    """Return simulated NIR predictions with analytical bias and random error."""
    true_values = _as_non_empty_float_array(true_concentration, "true_concentration")
    if rmsep <= 0:
        msg = "rmsep must be greater than 0"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    random_error = rng.normal(loc=0, scale=rmsep, size=true_values.shape)
    return true_values + bias + random_error


def classify_material_state_array(
    true_concentration: FloatArray,
    lower_limit: float,
    upper_limit: float,
) -> StringArray:
    """Classify true concentrations as truly acceptable or unacceptable."""
    _validate_limits(lower_limit, upper_limit)
    true_values = _as_non_empty_float_array(true_concentration, "true_concentration")
    return cast(
        StringArray,
        np.where(
            (true_values >= lower_limit) & (true_values <= upper_limit),
            TRULY_ACCEPTABLE,
            TRULY_UNACCEPTABLE,
        ),
    )


def classify_nir_decision_array(
    nir_prediction: FloatArray,
    lower_limit: float,
    upper_limit: float,
) -> StringArray:
    """Classify NIR predictions as acceptable or unacceptable decisions."""
    _validate_limits(lower_limit, upper_limit)
    predictions = _as_non_empty_float_array(nir_prediction, "nir_prediction")
    return cast(
        StringArray,
        np.where(
            (predictions >= lower_limit) & (predictions <= upper_limit),
            NIR_SAYS_ACCEPTABLE,
            NIR_SAYS_UNACCEPTABLE,
        ),
    )


def classify_decision_outcome_array(
    material_state: StringArray,
    nir_decision: StringArray,
) -> StringArray:
    """Classify combined true-material state and NIR decision outcomes."""
    material_values = cast(StringArray, np.asarray(material_state, dtype=np.str_))
    decision_values = cast(StringArray, np.asarray(nir_decision, dtype=np.str_))
    if material_values.ndim != 1 or decision_values.ndim != 1:
        msg = "material_state and nir_decision must be one-dimensional"
        raise ValueError(msg)
    if len(material_values) != len(decision_values):
        msg = "material_state and nir_decision must have the same length"
        raise ValueError(msg)
    _validate_expected_values(material_values, _MATERIAL_STATES, "material_state")
    _validate_expected_values(decision_values, _NIR_DECISIONS, "nir_decision")

    outcomes = []
    for state, decision in zip(material_values, decision_values, strict=True):
        if state == TRULY_ACCEPTABLE and decision == NIR_SAYS_ACCEPTABLE:
            outcomes.append(ACCEPTABLE_MATERIAL_ACCEPTED)
        elif state == TRULY_ACCEPTABLE and decision == NIR_SAYS_UNACCEPTABLE:
            outcomes.append(ACCEPTABLE_MATERIAL_DIVERTED)
        elif state == TRULY_UNACCEPTABLE and decision == NIR_SAYS_UNACCEPTABLE:
            outcomes.append(UNACCEPTABLE_MATERIAL_DIVERTED)
        else:
            outcomes.append(UNACCEPTABLE_MATERIAL_ACCEPTED)
    return cast(StringArray, np.asarray(outcomes, dtype=np.str_))


def simulate_process_run(
    batch_length_min: float,
    throughput_kg_per_min: float,
    sampling_interval_s: float,
    target: float,
    lower_limit: float,
    upper_limit: float,
    bias: float,
    rmsep: float,
    spike_events: Sequence[SpikeEvent] | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Simulate a process run with true concentration, NIR predictions, and decisions."""
    if throughput_kg_per_min <= 0:
        msg = "throughput_kg_per_min must be greater than 0"
        raise ValueError(msg)
    _validate_limits(lower_limit, upper_limit)

    time_min = make_time_grid(batch_length_min, sampling_interval_s)
    true_concentration = make_true_concentration_profile(
        time_min=time_min,
        target=target,
        spike_events=spike_events,
    )
    nir_prediction = simulate_nir_predictions(
        true_concentration=true_concentration,
        bias=bias,
        rmsep=rmsep,
        seed=seed,
    )
    material_state = classify_material_state_array(
        true_concentration=true_concentration,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    nir_decision = classify_nir_decision_array(
        nir_prediction=nir_prediction,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    decision_outcome = classify_decision_outcome_array(material_state, nir_decision)
    sampling_interval_min = sampling_interval_s / 60

    return pd.DataFrame(
        {
            "time_min": time_min,
            "time_s": time_min * 60,
            "sampling_interval_s": sampling_interval_s,
            "throughput_kg_per_min": throughput_kg_per_min,
            "mass_kg": throughput_kg_per_min * sampling_interval_min,
            "target": target,
            "lower_limit": lower_limit,
            "upper_limit": upper_limit,
            "bias": bias,
            "rmsep": rmsep,
            "true_concentration": true_concentration,
            "nir_prediction": nir_prediction,
            "material_state": material_state,
            "nir_decision": nir_decision,
            "decision_outcome": decision_outcome,
        }
    )


def calculate_process_decision_metrics(
    df: pd.DataFrame,
    decision_outcome_col: str = "decision_outcome",
) -> dict[str, float]:
    """Return observation-count and mass-based process decision metrics."""
    required_columns = _PROCESS_COLUMNS.difference({"decision_outcome"}) | {
        decision_outcome_col
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        msg = f"missing required columns: {', '.join(missing_columns)}"
        raise ValueError(msg)

    truly_acceptable = df["material_state"] == TRULY_ACCEPTABLE
    truly_unacceptable = df["material_state"] == TRULY_UNACCEPTABLE
    acceptable_material_diverted = (
        df[decision_outcome_col] == ACCEPTABLE_MATERIAL_DIVERTED
    )
    unacceptable_material_accepted = (
        df[decision_outcome_col] == UNACCEPTABLE_MATERIAL_ACCEPTED
    )
    nir_says_acceptable = df[decision_outcome_col].isin(
        [ACCEPTABLE_MATERIAL_ACCEPTED, UNACCEPTABLE_MATERIAL_ACCEPTED]
    )
    nir_says_unacceptable = df[decision_outcome_col].isin(
        [ACCEPTABLE_MATERIAL_DIVERTED, UNACCEPTABLE_MATERIAL_DIVERTED]
    )

    n_truly_acceptable = float(truly_acceptable.sum())
    n_truly_unacceptable = float(truly_unacceptable.sum())
    n_acceptable_material_diverted = float(acceptable_material_diverted.sum())
    n_unacceptable_material_accepted = float(unacceptable_material_accepted.sum())

    mass = df["mass_kg"]
    truly_acceptable_mass_kg = float(mass[truly_acceptable].sum())
    truly_unacceptable_mass_kg = float(mass[truly_unacceptable].sum())
    acceptable_material_diverted_mass_kg = float(
        mass[acceptable_material_diverted].sum()
    )
    unacceptable_material_accepted_mass_kg = float(
        mass[unacceptable_material_accepted].sum()
    )

    return {
        "n_observations": float(len(df)),
        "n_truly_acceptable": n_truly_acceptable,
        "n_truly_unacceptable": n_truly_unacceptable,
        "n_nir_says_acceptable": float(nir_says_acceptable.sum()),
        "n_nir_says_unacceptable": float(nir_says_unacceptable.sum()),
        "n_acceptable_material_diverted": n_acceptable_material_diverted,
        "n_unacceptable_material_accepted": n_unacceptable_material_accepted,
        "p_nir_says_acceptable_given_material_truly_unacceptable": _safe_fraction(
            n_unacceptable_material_accepted,
            n_truly_unacceptable,
        ),
        "p_nir_says_unacceptable_given_material_truly_acceptable": _safe_fraction(
            n_acceptable_material_diverted,
            n_truly_acceptable,
        ),
        "total_mass_kg": float(mass.sum()),
        "truly_acceptable_mass_kg": truly_acceptable_mass_kg,
        "truly_unacceptable_mass_kg": truly_unacceptable_mass_kg,
        "acceptable_material_diverted_mass_kg": acceptable_material_diverted_mass_kg,
        "unacceptable_material_accepted_mass_kg": unacceptable_material_accepted_mass_kg,
        "mass_fraction_nir_says_acceptable_given_material_truly_unacceptable": (
            _safe_fraction(
                unacceptable_material_accepted_mass_kg,
                truly_unacceptable_mass_kg,
            )
        ),
        "mass_fraction_nir_says_unacceptable_given_material_truly_acceptable": (
            _safe_fraction(
                acceptable_material_diverted_mass_kg,
                truly_acceptable_mass_kg,
            )
        ),
    }


def summarize_bias_scenarios(
    batch_length_min: float,
    throughput_kg_per_min: float,
    sampling_interval_s: float,
    target: float,
    lower_limit: float,
    upper_limit: float,
    biases: Sequence[float],
    rmsep: float,
    spike_events: Sequence[SpikeEvent],
    seed: int | None = None,
) -> pd.DataFrame:
    """Return process decision metrics for one spike scenario across bias values."""
    bias_values = _as_non_empty_float_array(biases, "biases")
    rows = []
    for bias in bias_values:
        process_df = simulate_process_run(
            batch_length_min=batch_length_min,
            throughput_kg_per_min=throughput_kg_per_min,
            sampling_interval_s=sampling_interval_s,
            target=target,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
            bias=float(bias),
            rmsep=rmsep,
            spike_events=spike_events,
            seed=seed,
        )
        rows.append(
            {"bias": float(bias), **calculate_process_decision_metrics(process_df)}
        )
    return pd.DataFrame(rows)


def summarize_spike_scenarios(
    scenarios: Mapping[str, Sequence[SpikeEvent]],
    biases: Sequence[float],
    batch_length_min: float,
    throughput_kg_per_min: float,
    sampling_interval_s: float,
    target: float,
    lower_limit: float,
    upper_limit: float,
    rmsep: float,
    seed: int | None = None,
) -> pd.DataFrame:
    """Return process decision metrics for named spike scenarios across biases."""
    if not scenarios:
        msg = "scenarios must contain at least one named spike scenario"
        raise ValueError(msg)

    scenario_frames = []
    for scenario_name, spike_events in scenarios.items():
        scenario_df = summarize_bias_scenarios(
            batch_length_min=batch_length_min,
            throughput_kg_per_min=throughput_kg_per_min,
            sampling_interval_s=sampling_interval_s,
            target=target,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
            biases=biases,
            rmsep=rmsep,
            spike_events=spike_events,
            seed=seed,
        )
        scenario_df.insert(0, "scenario", scenario_name)
        scenario_frames.append(scenario_df)
    return pd.concat(scenario_frames, ignore_index=True)
