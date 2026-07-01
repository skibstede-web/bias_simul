"""Simple process spike simulation example for bias-simul."""

from pathlib import Path

import pandas as pd

from bias_simul import (
    SimulationExportBundle,
    SpikeEvent,
    calculate_process_decision_metrics,
    export_simulation_bundle,
    simulate_process_run,
)


def run_example(export_outputs: bool = False) -> pd.DataFrame:
    process_df = simulate_process_run(
        batch_length_min=60.0,
        throughput_kg_per_min=5.0,
        sampling_interval_s=5.0,
        target=100.0,
        lower_limit=80.0,
        upper_limit=120.0,
        bias=10.0,
        rmsep=10.0,
        spike_events=[SpikeEvent(start_min=20.0, duration_min=5.0, amplitude=-30.0)],
        seed=42,
    )
    metrics = calculate_process_decision_metrics(process_df)

    print("Process spike simulation example")
    print(f"n_observations: {metrics['n_observations']:.0f}")
    print(
        "P(NIR says acceptable | material is truly unacceptable): "
        f"{metrics['p_nir_says_acceptable_given_material_truly_unacceptable']:.4f}"
    )
    print(
        "P(NIR says unacceptable | material is truly acceptable): "
        f"{metrics['p_nir_says_unacceptable_given_material_truly_acceptable']:.4f}"
    )
    print(
        "unacceptable_material_accepted_mass_kg: "
        f"{metrics['unacceptable_material_accepted_mass_kg']:.4f}"
    )

    if export_outputs:
        bundle = SimulationExportBundle(
            scenario_name="process_spike_example",
            parameters={
                "batch_length_min": 60.0,
                "throughput_kg_per_min": 5.0,
                "sampling_interval_s": 5.0,
                "target": 100.0,
                "lower_limit": 80.0,
                "upper_limit": 120.0,
                "bias": 10.0,
                "rmsep": 10.0,
                "spike": "low-side step spike, amplitude -30",
                "seed": 42,
            },
            metrics=metrics,
            time_series=process_df,
            notes="Deterministic process spike example export.",
        )
        exported = export_simulation_bundle(bundle, Path("examples") / "output")
        print("Exported files:")
        for name, path in exported.items():
            print(f"  {name}: {path}")

    return process_df


def main() -> None:
    run_example(export_outputs=False)


if __name__ == "__main__":
    main()
