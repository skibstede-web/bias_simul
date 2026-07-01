# bias-simul

## Project Purpose

`bias-simul` supports scientific exploration of NIR diversion-decision behavior under stated assumptions. It simulates how analytical bias, RMSEP, process excursions, decision rules, bias adjustment, and physical delays can affect diversion decisions.

## Core Decision-Risk Probabilities

The package focuses on two primary probabilities:

- `P(NIR says acceptable | material is truly unacceptable)`
- `P(NIR says unacceptable | material is truly acceptable)`

These probabilities can be evaluated analytically and in simulated continuous manufacturing process scenarios, including mass-based equivalents.

## DWCR95 Definition

The Diversion Window Coverage Ratio at approximately 95% prediction coverage is:

```text
DWCR95 = 4 * RMSEP / (upper_limit - lower_limit)
```

Here, `4 * RMSEP` approximates the two-sided prediction-error width using `+/- 2 x RMSEP`.

## Installation With uv

```bash
uv sync
```

For development and tests:

```bash
uv sync --dev
```

## Running Tests

```bash
uv run pytest
uv run ruff check .
uv run mypy src
```

A convenience quality gate is also available:

```bash
uv run python scripts/check_project.py
```

## Running Notebooks

Start JupyterLab:

```bash
uv run jupyter lab
```

Open:

- [notebooks/01_decision_probability_simulation.ipynb](notebooks/01_decision_probability_simulation.ipynb)
- [notebooks/02_process_spike_simulation.ipynb](notebooks/02_process_spike_simulation.ipynb)

The notebooks include static reproducible sections and optional ipywidgets controls.

## Running Examples

```bash
uv run python examples/simple_probability_example.py
uv run python examples/process_spike_example.py
uv run python -m bias_simul.cli demo
uv run bias-simul demo
```

The CLI can export demo outputs when requested:

```bash
uv run python -m bias_simul.cli demo --export --output-dir outputs/demo
```

## Exporting Results

Notebook exports are optional and disabled by default with `export_outputs = False`. When enabled, exports can include:

- input parameters
- metrics tables
- process time-series data
- scenario comparison tables
- selected matplotlib figures
- a concise Markdown report

The Markdown report is a lightweight scientific simulation summary, not a formal regulatory report.

## Assumptions And Limitations

Key assumptions are documented in [docs/assumptions_and_limitations.md](docs/assumptions_and_limitations.md). In brief:

- NIR prediction is modeled as true concentration + bias + normally distributed random error.
- RMSEP is treated as an approximate prediction error standard deviation.
- Process spikes, decision rules, bias adjustment, and physical delays are simplified simulation constructs.
- No full residence-time distribution is implemented.
- No GMP or regulatory acceptability conclusion is implied.

## Project Structure

```text
bias_simul/
├── docs/
├── examples/
├── notebooks/
├── scripts/
├── src/bias_simul/
│   ├── probabilities.py
│   ├── sweeps.py
│   ├── process.py
│   ├── bias_adjustment.py
│   ├── decision_rules.py
│   ├── delays.py
│   ├── plotting.py
│   ├── widgets.py
│   ├── reporting.py
│   └── cli.py
└── tests/
```
