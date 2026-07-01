"""Tests for documentation file presence and key README content."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_documentation_files_exist_and_are_non_empty() -> None:
    for relative_path in [
        "README.md",
        "docs/assumptions_and_limitations.md",
        "docs/model_overview.md",
        "docs/usage_examples.md",
    ]:
        path = PROJECT_ROOT / relative_path
        assert path.exists()
        assert path.read_text(encoding="utf-8").strip()


def test_readme_contains_core_terms() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    assert "DWCR95" in readme
    assert "P(NIR says acceptable | material is truly unacceptable)" in readme
    assert "P(NIR says unacceptable | material is truly acceptable)" in readme
