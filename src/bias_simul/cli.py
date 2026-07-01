"""Minimal command-line interface for bias-simul demos."""

import argparse
from pathlib import Path

from bias_simul import (
    SimulationExportBundle,
    SpikeEvent,
    calculate_process_decision_metrics,
    dwcr95,
    export_simulation_bundle,
    p_nir_says_acceptable_given_material_truly_unacceptable,
    p_nir_says_unacceptable_given_material_truly_acceptable,
    simulate_process_run,
)


def _run_demo(export: bool, output_dir: Path, seed: int) -> None:
    target = 100.0
    lower_limit = 80.0
    upper_limit = 120.0
    bias = 0.0
    rmsep = 10.0

    print("bias-simul demo")
    print("\nAnalytical probability example")
    print(f"DWCR95: {dwcr95(rmsep, lower_limit, upper_limit):.4f}")
    print(
        "P(NIR says unacceptable | material is truly acceptable at 100): "
        f"{p_nir_says_unacceptable_given_material_truly_acceptable(target, bias, rmsep, lower_limit, upper_limit):.4f}"
    )
    print(
        "P(NIR says acceptable | material is truly unacceptable at 75): "
        f"{p_nir_says_acceptable_given_material_truly_unacceptable(75.0, bias, rmsep, lower_limit, upper_limit):.4f}"
    )

    print("\nProcess spike example")
    process_df = simulate_process_run(
        batch_length_min=60.0,
        throughput_kg_per_min=5.0,
        sampling_interval_s=5.0,
        target=target,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
        bias=10.0,
        rmsep=rmsep,
        spike_events=[SpikeEvent(start_min=20.0, duration_min=5.0, amplitude=-30.0)],
        seed=seed,
    )
    metrics = calculate_process_decision_metrics(process_df)
    print(
        "P(NIR says acceptable | material is truly unacceptable): "
        f"{metrics['p_nir_says_acceptable_given_material_truly_unacceptable']:.4f}"
    )
    print(
        "P(NIR says unacceptable | material is truly acceptable): "
        f"{metrics['p_nir_says_unacceptable_given_material_truly_acceptable']:.4f}"
    )

    if export:
        bundle = SimulationExportBundle(
            scenario_name="cli_demo",
            parameters={
                "seed": seed,
                "target": target,
                "lower_limit": lower_limit,
                "upper_limit": upper_limit,
                "bias": 10.0,
                "rmsep": rmsep,
                "spike": "low-side step spike, amplitude -30",
            },
            metrics=metrics,
            time_series=process_df,
            notes="CLI demo export.",
        )
        exported = export_simulation_bundle(bundle, output_dir)
        print("\nExported files:")
        for name, path in exported.items():
            print(f"  {name}: {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="bias-simul command-line demos")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo_parser = subparsers.add_parser("demo", help="run deterministic demo scenarios")
    demo_parser.add_argument(
        "--export", action="store_true", help="export demo outputs"
    )
    demo_parser.add_argument(
        "--output-dir",
        default="outputs/demo",
        type=Path,
        help="directory for exported demo outputs",
    )
    demo_parser.add_argument("--seed", default=42, type=int, help="random seed")

    args = parser.parse_args(argv)
    if args.command == "demo":
        _run_demo(export=args.export, output_dir=args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
