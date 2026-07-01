"""Tools for simulating NIR diversion-decision risk."""

from bias_simul.bias_adjustment import (
    BiasAdjustmentConfig,
    BiasAdjustmentEstimate,
    add_adjusted_decisions_to_process,
    apply_bias_adjustment_to_process,
    calculate_adjusted_vs_unadjusted_metrics,
)
from bias_simul.decision_rules import (
    DecisionRuleConfig,
    add_rule_based_decisions_to_process,
    compare_raw_and_rule_based_metrics,
)
from bias_simul.delays import (
    DelayConfig,
    add_diverter_outcomes,
    calculate_diverter_material_metrics,
    compare_measurement_and_diverter_metrics,
)
from bias_simul.probabilities import (
    dwcr95,
    p_nir_says_acceptable,
    p_nir_says_acceptable_given_material_truly_unacceptable,
    p_nir_says_unacceptable,
    p_nir_says_unacceptable_given_material_truly_acceptable,
)
from bias_simul.process import (
    SpikeEvent,
    calculate_process_decision_metrics,
    simulate_process_run,
)
from bias_simul.reporting import SimulationExportBundle, export_simulation_bundle

__version__ = "0.1.0"

__all__ = [
    "BiasAdjustmentConfig",
    "BiasAdjustmentEstimate",
    "DecisionRuleConfig",
    "DelayConfig",
    "SimulationExportBundle",
    "SpikeEvent",
    "__version__",
    "add_adjusted_decisions_to_process",
    "add_diverter_outcomes",
    "add_rule_based_decisions_to_process",
    "apply_bias_adjustment_to_process",
    "calculate_adjusted_vs_unadjusted_metrics",
    "calculate_diverter_material_metrics",
    "calculate_process_decision_metrics",
    "compare_measurement_and_diverter_metrics",
    "compare_raw_and_rule_based_metrics",
    "dwcr95",
    "export_simulation_bundle",
    "p_nir_says_acceptable",
    "p_nir_says_acceptable_given_material_truly_unacceptable",
    "p_nir_says_unacceptable",
    "p_nir_says_unacceptable_given_material_truly_acceptable",
    "simulate_process_run",
]
