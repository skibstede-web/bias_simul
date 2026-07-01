# Model Overview

`bias_simul` is organized into small modules with tested responsibilities.

- `probabilities.py`: analytical probabilities and DWCR95.
- `sweeps.py`: tidy DataFrame generation for concentration, bias, DWCR95, and grid sweeps.
- `process.py`: time grids, process spikes, NIR prediction simulation, decisions, and process metrics.
- `bias_adjustment.py`: constrained reference-window bias adjustment simulation.
- `decision_rules.py`: rolling mean smoothing, confirmation logic, and rule-based decision comparisons.
- `delays.py`: fixed material/control delay alignment and physical diverter material-fate metrics.
- `plotting.py`: matplotlib plotting helpers for probability, process, rule, delay, and export workflows.
- `widgets.py`: reusable ipywidgets controls for notebooks.
- `reporting.py`: CSV, PNG, and Markdown export helpers.

The notebooks use these modules as thin interfaces rather than carrying scientific logic in notebook-only code.
