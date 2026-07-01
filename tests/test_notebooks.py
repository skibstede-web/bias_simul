"""Notebook execution tests."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATHS = [
    PROJECT_ROOT / "notebooks" / "01_decision_probability_simulation.ipynb",
    PROJECT_ROOT / "notebooks" / "02_process_spike_simulation.ipynb",
]


@pytest.mark.parametrize("notebook_path", NOTEBOOK_PATHS)
def test_notebook_executes(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": PROJECT_ROOT}},
    )

    client.execute()
