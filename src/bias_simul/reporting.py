"""Lightweight export and Markdown reporting helpers for simulations."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re

import matplotlib.figure
import pandas as pd


@dataclass(frozen=True)
class SimulationExportBundle:
    """Container for reproducible simulation export content."""

    scenario_name: str
    parameters: Mapping[str, object]
    metrics: Mapping[str, object] | pd.DataFrame
    time_series: pd.DataFrame | None = None
    additional_tables: Mapping[str, pd.DataFrame] | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if not self.scenario_name.strip():
            msg = "scenario_name must be non-empty"
            raise ValueError(msg)
        if not self.parameters:
            msg = "parameters must not be empty"
            raise ValueError(msg)
        if self.time_series is not None and self.time_series.empty:
            msg = "time_series must not be empty when provided"
            raise ValueError(msg)
        if self.additional_tables is not None:
            for table_name, table in self.additional_tables.items():
                if not table_name.strip():
                    msg = "additional_tables keys must be non-empty strings"
                    raise ValueError(msg)
                if not isinstance(table, pd.DataFrame):
                    msg = "additional_tables values must be pandas DataFrames"
                    raise ValueError(msg)


def sanitize_filename(name: str) -> str:
    """Return a safe lowercase filename stem for Windows-compatible exports."""
    sanitized = name.lower().replace("%", "")
    sanitized = re.sub(r'[<>:"/\\|?*]+', "_", sanitized)
    sanitized = re.sub(r"[^a-z0-9._\-\s]+", "_", sanitized)
    sanitized = re.sub(r"\s+", "_", sanitized)
    sanitized = re.sub(r"_+", "_", sanitized).strip("_")
    return sanitized or "simulation"


def ensure_output_dir(path: str | Path) -> Path:
    """Create an output directory if needed and return it as a Path."""
    output_path = Path(path)
    if output_path.exists() and output_path.is_file():
        msg = "output directory path points to an existing file"
        raise ValueError(msg)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def mapping_to_dataframe(
    mapping: Mapping[str, object],
    key_col: str = "parameter",
    value_col: str = "value",
) -> pd.DataFrame:
    """Convert a mapping to a two-column DataFrame, preserving insertion order."""
    rows = [
        {key_col: key, value_col: _export_value(value)}
        for key, value in mapping.items()
    ]
    return pd.DataFrame(rows, columns=[key_col, value_col])


def _export_value(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _metrics_to_dataframe(metrics: Mapping[str, object] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(metrics, pd.DataFrame):
        return metrics.copy()
    return mapping_to_dataframe(metrics, key_col="metric", value_col="value")


def _dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    columns = [str(column) for column in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[column]) for column in df.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def save_dataframe_csv(
    df: pd.DataFrame,
    path: str | Path,
    index: bool = False,
) -> Path:
    """Save a non-empty DataFrame to CSV and return the output path."""
    if df.empty:
        msg = "df must not be empty"
        raise ValueError(msg)
    output_path = Path(path)
    ensure_output_dir(output_path.parent)
    df.to_csv(output_path, index=index)
    return output_path


def save_figure_png(
    fig: matplotlib.figure.Figure,
    path: str | Path,
    dpi: int = 150,
) -> Path:
    """Save a matplotlib figure to PNG and return the output path."""
    if not isinstance(dpi, int) or isinstance(dpi, bool) or dpi <= 0:
        msg = "dpi must be a positive integer"
        raise ValueError(msg)
    output_path = Path(path)
    ensure_output_dir(output_path.parent)
    fig.savefig(output_path, dpi=dpi, format="png", bbox_inches="tight")
    return output_path


def create_markdown_report(
    bundle: SimulationExportBundle,
    exported_files: Mapping[str, Path] | None = None,
) -> str:
    """Return a concise Markdown report for a simulation export bundle."""
    parameters_df = mapping_to_dataframe(bundle.parameters)
    metrics_df = _metrics_to_dataframe(bundle.metrics)
    lines = [
        f"# {bundle.scenario_name}",
        "",
        "This lightweight report summarizes a bias-simul scientific simulation export.",
        "",
    ]
    if bundle.notes:
        lines.extend(["## Notes", "", bundle.notes, ""])

    lines.extend(
        [
            "## Primary Decision-Risk Probabilities",
            "",
            "- P(NIR says acceptable | material is truly unacceptable)",
            "- P(NIR says unacceptable | material is truly acceptable)",
            "",
            "## Parameters",
            "",
            _dataframe_to_markdown_table(parameters_df),
            "",
            "## Metrics",
            "",
            _dataframe_to_markdown_table(metrics_df),
            "",
        ]
    )

    if exported_files:
        lines.extend(["## Exported Files", ""])
        for logical_name, file_path in exported_files.items():
            lines.append(f"- {logical_name}: `{file_path}`")
        lines.append("")

    lines.extend(
        [
            "## Assumptions And Limitations",
            "",
            "This simulation is intended for scientific exploration of NIR diversion-decision behavior. It uses simplified assumptions for analytical error, process events, decision rules, and physical delay. Results should be interpreted as simulation outputs under the stated assumptions, not as proof of process performance or regulatory acceptability.",
            "",
        ]
    )
    return "\n".join(lines)


def export_simulation_bundle(
    bundle: SimulationExportBundle,
    output_dir: str | Path,
    figures: Mapping[str, matplotlib.figure.Figure] | None = None,
) -> dict[str, Path]:
    """Export a simulation bundle to a scenario-specific folder."""
    scenario_dir = ensure_output_dir(
        Path(output_dir) / sanitize_filename(bundle.scenario_name)
    )
    exported_files: dict[str, Path] = {}

    exported_files["parameters"] = save_dataframe_csv(
        mapping_to_dataframe(bundle.parameters),
        scenario_dir / "parameters.csv",
    )
    exported_files["metrics"] = save_dataframe_csv(
        _metrics_to_dataframe(bundle.metrics),
        scenario_dir / "metrics.csv",
    )

    if bundle.time_series is not None:
        exported_files["time_series"] = save_dataframe_csv(
            bundle.time_series,
            scenario_dir / "time_series.csv",
        )

    if bundle.additional_tables is not None:
        for table_name, table in bundle.additional_tables.items():
            safe_table_name = sanitize_filename(table_name)
            exported_files[f"table_{safe_table_name}"] = save_dataframe_csv(
                table,
                scenario_dir / f"{safe_table_name}.csv",
            )

    if figures is not None:
        for figure_name, figure in figures.items():
            if not figure_name.strip():
                msg = "figure keys must be non-empty strings"
                raise ValueError(msg)
            if not isinstance(figure, matplotlib.figure.Figure):
                msg = "figures values must be matplotlib Figure objects"
                raise ValueError(msg)
            safe_figure_name = sanitize_filename(figure_name)
            exported_files[f"figure_{safe_figure_name}"] = save_figure_png(
                figure,
                scenario_dir / f"{safe_figure_name}.png",
            )

    report_text = create_markdown_report(bundle, exported_files=exported_files)
    report_path = scenario_dir / "report.md"
    report_path.write_text(report_text, encoding="utf-8")
    exported_files["report"] = report_path
    return exported_files
