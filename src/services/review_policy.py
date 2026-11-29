"""Shared evidence and intervention guidance for model-driven case review."""

SOURCE_AUTHORITY_POLICY = (
    "Only the original user requirement and user-supplied inputs establish constraints. "
    "Generated plans, boundary-role descriptions and metadata are fallible inferences; "
    "they cannot add requirements. In a generated case, current and canonical files "
    "are also agent outputs, not independently user-supplied facts. Verify any claimed "
    "user constraint against the original requirement and any reference claim against "
    "the actual reference contents. For settings the user leaves unspecified, compatible "
    "concrete values in the actual reference may be adopted as disclosed assumptions. "
    "Missing from generated notes is not proof of unavailable source data. Check that "
    "evidence before stopping, and do not substitute undefined placeholders for usable "
    "reference data. Preserve explicit user restrictions on assumptions and required "
    "validated data; never replace specified physics with a preferred template."
)


CAUSAL_INTERVENTION_POLICY = (
    "Before proposing an intervention, trace how it would change the effective behavior "
    "observed in the latest run. Distinguish an active constraint or bottleneck from an "
    "inactive limit, unused setting or value overridden elsewhere. A changed input is "
    "not evidence of a changed mechanism. Explain why the intervention can affect the "
    "observed limitation, and what response would challenge that explanation. For a "
    "resource failure, use observed progress and the available budget to estimate the "
    "improvement needed and whether the proposed mechanism could plausibly supply it; "
    "account for changing cost over the run rather than assuming constant throughput. "
    "Reconcile the latest failure with earlier observed constraints. Trace actual "
    "input changes and execution outcomes across attempts; proposed edits and prior "
    "diagnoses are not evidence of what ran. Explain whether the next intervention "
    "would reintroduce a previously observed failure or leave another known obstacle "
    "to completion unresolved. Partial progress without an error does not establish "
    "completion, stability over the full interval or physical accuracy. Assess the "
    "joint feasibility of the remaining constraints rather than only suppressing "
    "the most recent symptom. "
    "When efficacy remains uncertain, describe a discriminating trial and its limits "
    "instead of presenting the intended effect as established."
)
