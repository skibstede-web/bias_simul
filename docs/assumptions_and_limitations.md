# Assumptions And Limitations

This tool supports scientific exploration of NIR diversion-decision behavior under stated assumptions.

## Scientific Assumptions

- NIR prediction is simulated as true concentration + bias + random error.
- Random error is normally distributed with standard deviation RMSEP.
- RMSEP is used as an approximate prediction error standard deviation.
- DWCR95 is defined as `4 * RMSEP / diversion window`.
- Process spikes are simplified deterministic events.
- Bias adjustment assumes a stable, target-centered reference window.
- Decision rules are simplified state-machine rules.
- Physical delay is modeled as fixed plug-flow-style delay.
- No full residence-time distribution is implemented.
- No GMP or regulatory acceptability conclusion is implied.

## Primary Decision-Risk Probabilities

- P(NIR says acceptable | material is truly unacceptable)
- P(NIR says unacceptable | material is truly acceptable)

Results should be interpreted as simulation outputs under the configured assumptions.
