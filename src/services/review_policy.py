"""Shared evidence and intervention guidance for model-driven case review."""

SOURCE_AUTHORITY_POLICY = (
    "Preserve the original requirement, supplied inputs and target runtime constraints. "
    "Distinguish measured case facts from generated plans and assumptions. Before adopting "
    "a reference setting, check the actual source and disclose any assumption needed."
)


CAUSAL_INTERVENTION_POLICY = (
    "Trace the observed behavior to the effective inputs and operations of the latest attempt. "
    "Use actual changes and outcomes from earlier attempts to assess the proposed intervention. "
    "State its expected effect, what observation would test it and what remains uncertain. "
    "For resource limits, use measured progress and the available budget to assess feasibility."
)
