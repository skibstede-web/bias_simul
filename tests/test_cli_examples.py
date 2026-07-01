"""Tests for examples and CLI entry points."""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_simple_probability_example_runs() -> None:
    result = _run_command([sys.executable, "examples/simple_probability_example.py"])

    assert result.returncode == 0, result.stderr
    assert "DWCR95" in result.stdout


def test_process_spike_example_runs() -> None:
    result = _run_command([sys.executable, "examples/process_spike_example.py"])

    assert result.returncode == 0, result.stderr
    assert "Process spike simulation example" in result.stdout


def test_cli_demo_runs() -> None:
    result = _run_command([sys.executable, "-m", "bias_simul.cli", "demo"])

    assert result.returncode == 0, result.stderr
    assert "bias-simul demo" in result.stdout


def test_cli_demo_export_creates_report(tmp_path: Path) -> None:
    result = _run_command(
        [
            sys.executable,
            "-m",
            "bias_simul.cli",
            "demo",
            "--export",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "cli_demo" / "report.md").exists()
