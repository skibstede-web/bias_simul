"""Tests for lightweight simulation reporting and exports."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from bias_simul.reporting import (
    SimulationExportBundle,
    create_markdown_report,
    ensure_output_dir,
    export_simulation_bundle,
    mapping_to_dataframe,
    sanitize_filename,
    save_dataframe_csv,
    save_figure_png,
)


def test_simulation_export_bundle_validation_valid() -> None:
    bundle = SimulationExportBundle(
        scenario_name="scenario",
        parameters={"bias": 10},
        metrics={"metric": 1},
    )

    assert bundle.scenario_name == "scenario"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scenario_name": " ", "parameters": {"bias": 10}, "metrics": {"m": 1}},
        {"scenario_name": "x", "parameters": {}, "metrics": {"m": 1}},
        {
            "scenario_name": "x",
            "parameters": {"bias": 10},
            "metrics": {"m": 1},
            "time_series": pd.DataFrame(),
        },
        {
            "scenario_name": "x",
            "parameters": {"bias": 10},
            "metrics": {"m": 1},
            "additional_tables": {"": pd.DataFrame({"a": [1]})},
        },
        {
            "scenario_name": "x",
            "parameters": {"bias": 10},
            "metrics": {"m": 1},
            "additional_tables": {"table": {"a": 1}},
        },
    ],
)
def test_simulation_export_bundle_validation_errors(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SimulationExportBundle(**kwargs)


def test_sanitize_filename() -> None:
    sanitized = sanitize_filename("High Side Spike +10% Bias")

    assert "high_side_spike" in sanitized
    assert "10_bias" in sanitized
    assert ":" not in sanitize_filename("bad:name?.csv")
    assert "?" not in sanitize_filename("bad:name?.csv")
    assert sanitize_filename("<>:/\\|?*") == "simulation"


def test_ensure_output_dir(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output_dir = ensure_output_dir(tmp_path / "exports")

    assert output_dir.exists()
    assert output_dir.is_dir()

    file_path = tmp_path / "file.txt"
    file_path.write_text("content", encoding="utf-8")
    with pytest.raises(ValueError):
        ensure_output_dir(file_path)


def test_mapping_to_dataframe() -> None:
    df = mapping_to_dataframe({"bias": 10, "rmsep": 5})

    assert df.columns.to_list() == ["parameter", "value"]
    assert len(df) == 2
    assert df["parameter"].to_list() == ["bias", "rmsep"]


def test_save_dataframe_csv(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output_path = save_dataframe_csv(
        pd.DataFrame({"bias": [10]}),
        tmp_path / "nested" / "parameters.csv",
    )

    assert output_path.exists()
    assert pd.read_csv(output_path).loc[0, "bias"] == 10

    with pytest.raises(ValueError):
        save_dataframe_csv(pd.DataFrame(), tmp_path / "empty.csv")


def test_save_figure_png(tmp_path) -> None:  # type: ignore[no-untyped-def]
    figure, axes = plt.subplots()
    axes.plot([0, 1], [0, 1])

    output_path = save_figure_png(figure, tmp_path / "figure.png")

    assert output_path.exists()
    assert output_path.stat().st_size > 0
    with pytest.raises(ValueError):
        save_figure_png(figure, tmp_path / "bad.png", dpi=0)
    plt.close(figure)


def test_create_markdown_report_contains_expected_content() -> None:
    bundle = SimulationExportBundle(
        scenario_name="High Side Spike",
        parameters={"bias": 10},
        metrics={"p_metric": 0.1},
        notes="Example notes",
    )

    report = create_markdown_report(bundle)

    assert "High Side Spike" in report
    assert "bias" in report
    assert "p_metric" in report
    assert "Assumptions And Limitations" in report
    assert "P(NIR says acceptable | material is truly unacceptable)" in report
    assert "P(NIR says unacceptable | material is truly acceptable)" in report


def test_export_simulation_bundle(tmp_path) -> None:  # type: ignore[no-untyped-def]
    figure, axes = plt.subplots()
    axes.plot([0, 1], [0, 1])
    bundle = SimulationExportBundle(
        scenario_name="Export Scenario",
        parameters={"bias": 10, "rmsep": 5},
        metrics={"metric": 0.5},
        time_series=pd.DataFrame({"time_min": [0, 1], "value": [100, 101]}),
        additional_tables={"bias comparison": pd.DataFrame({"bias": [0, 10]})},
        notes="Export test",
    )

    exported = export_simulation_bundle(
        bundle,
        output_dir=tmp_path,
        figures={"time series": figure},
    )

    assert exported["parameters"].name == "parameters.csv"
    assert exported["metrics"].name == "metrics.csv"
    assert exported["time_series"].name == "time_series.csv"
    assert "table_bias_comparison" in exported
    assert "figure_time_series" in exported
    assert exported["figure_time_series"].suffix == ".png"
    assert exported["report"].name == "report.md"
    assert all(path.exists() for path in exported.values())
    plt.close(figure)
