# Usage Examples

Install dependencies:

```bash
uv sync
```

Run tests:

```bash
uv run pytest
```

Start JupyterLab:

```bash
uv run jupyter lab
```

Run examples:

```bash
uv run python examples/simple_probability_example.py
uv run python examples/process_spike_example.py
```

Run the CLI demo:

```bash
uv run python -m bias_simul.cli demo
```

Run the project quality gate:

```bash
uv run python scripts/check_project.py
```
