"""Post-run visual reasoning with bounded observation and existing stage repairs."""

import json
from typing import Literal, get_args

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from . import get_llm_service
from .case_inputs import read_case_inputs, format_case_inputs, canonical_input_protections
from .case_paths import safe_case_path
from .execution_logs import declared_startup_inputs, execution_log_context
from .review import SolverReviewDecision, apply_stage_decision
from .review_history import ReviewHistory
from .review_policy import CAUSAL_INTERVENTION_POLICY
from .solver_execution import read_case_application
from .visual_observation import ObservationRequest, observe_results, inspect_result_catalog as result_catalog
from .visual_checkpoint import restore_visual_checkpoint
from .solver_attempts import solver_attempt_contract
from .structured_response import invoke_validated_response
from .reference_inputs import reference_input_catalog, read_reference_inputs
from .visual_study import (
    EvidenceRecord, VerificationPlan, ExperimentAssessment, GridAnalysisRequest,
    NumericalCheck, calculate_evidence,
    start_run, retain_run, study_context, schedule_experiment, assess_experiment,
    abandon_experiment, changed_inputs, check_experiment_inputs, observe_runs, grid_convergence, validate_baseline_times,
    validate_experiment_selection,
)
from openfoam_target import runtime_openfoam_target


MODEL_LAYER_POLICY = (
    "Interpret base/reference properties and active closures at their native configuration "
    "layers. A base property may parameterize a constitutive model, so different nominal "
    "and effective values do not alone establish conflicting requirements. Establish the "
    "actual relationship before declaring a conflict."
)


VISUAL_REVIEW_PROMPT = """Review a completed OpenFOAM run. Preserve the original
physical requirements and distinguish setup compliance, observed behavior, and
numerical verification. Native completion and a plausible image establish only
part of the evidence.

Define acceptance_scope once. Name the primary physical claim the user needs and
the closest competing explanation. Before choosing a view, identify a measurable
distinction and derive its expected direction, scale, location, or balance from
the stated physics, realized inputs, or a compatible independent reference.
Explain consequential assumptions. Avoid invented targets, tolerances and
ambiguities. In required_verification, quote an exact original clause only if the
user explicitly requires a verification result for completion. Ordinary requests
to compute, report or plot are not verification requirements. Use null otherwise.

Inspect the highest-value evidence first:
- Choose field, signed component, physical location and saved time from the actual
  result catalog. Ask what each plausible explanation would predict at that location
  or time, then measure where the predictions differ most. Compare with the
  realized initial state when the claim concerns evolution. An evolved pattern
  alone cannot distinguish mechanisms that predict similar qualitative changes.
- For geometry, establish flow direction and measure where computational cells
  exist. An uncolored slice (field=null) measures section bounds and area. Use
  original cell profiles when interpolation could conceal gaps or reversals.
- Use volume_mean, volume_integral or volume_rms for original cell values and
  patch_sum for saved signed flux. Use volume_selection to measure a physical box
  or a scalar-defined subset when a global value can hide the mechanism. Check
  sampled volume and cell count. A varying mask can change support across runs.
  Request calculations with action="inspect" for consequential arithmetic, cite
  operand sources and units, and use calculations=[] for terminal decisions.
- For cross-run observations use run_ids, matched coordinates and the same saved
  physical times. If any time within a justified interval answers the same question,
  predeclare a physical_time time_window and use time=null for all measurements.
  The tool uses the latest time actually saved in every run within that interval.
  Honor a task-specified exact time. For genuinely steady equations use
  basis="steady_state" and time=null with separate convergence evidence. Same camera
  and color limits aid comparison. Neither interpolated detail nor denser probes
  add resolution. Use field_comparison for measured changes in a selected native
  field and region or physical box. Whole vectors retain direction. Read both
  sampling directions and their coverage. A local discrepancy or low overlap
  does not identify its cause; the measurement includes mesh mapping effects.
- Use the reference inputs only to interpret active implementation choices. Use
  exact evidence IDs from available_evidence_ids in evidence for pass or repair.
  Earlier evidence can support a continuing study. Cite a fresh image from
  the selected run for a pass or from the current run for repair. Explain
  observed facts and inferences in summary and evidence_record.
  Previous diagnoses are fallible. Use a fresh current image before pass or repair.
- When a requested mechanism is absent, identify what drives it. Inspect the
  realized initial state, boundary driving, or active model and compare the
  relevant inputs with a compatible native reference, if available. Unspecified
  settings are implementation assumptions that can be revised with evidence.
  If one missing enabling condition explains the result, test a single supported
  change and measure an evolved response beyond the quantity directly prescribed.

Choose the least costly action that could settle the target:
- Inspect when a measurement could resolve uncertainty without edits.
- Repair a demonstrated input defect with the smallest supported change. Say
  what was wrong and how to verify the correction directly against the requirement
  using the candidate's inputs and results. Assess the resulting behavior on the
  new completed run. Use an experiment when the conclusion needs a measured effect.
  Compare the proposed controls with the prepared controls and actual outcomes of
  prior solver attempts. If the proposal reinstates a condition implicated in an
  earlier failure, identify a further change that could alter that mechanism. If
  the only difference concerns output, establish whether it changes the effective
  integration or merely its reporting. Preserve the exact original requirement
  and leave it unresolved when a feasible correction remains unsupported.
- For an uncertain numerical intervention, attach an experiment. Predeclare one
  controlled change, invariant physics and controls, primary measurement, local
  evidence, predicted response and falsifier. Use a tolerance only if the task
  supplies it or a justified engineering criterion applies; otherwise report
  the measured magnitude and uncertainty. Check the baseline has the target and
  that candidate start, end, step control, write cadence and output retention can
  supply matching evidence. An adaptive run's last time may not recur. Declare
  candidate_clock="fixed_step" only when the standard double-precision fixed-step
  clock applies and execution neither changes it nor creates extra time folders.
  Keep a feasible save schedule within the original requirements. File tasks and
  operation_request must describe the same candidate. Declare each edited input
  in target_files before the trial. Grid trials keep solver operations and settings
  unchanged and edit only mesh inputs. Time trials change only numerical clock
  controls in controlDict, with output scheduling changes if needed. Use
  controlled_comparison for changes outside those scopes. Use repair_mesh with operation_request
  for mesh work and repair_solver for changes without remeshing. The existing
  Runner will execute the candidate. Keep operations null when the current
  execution plan suffices.
- When pending_experiment is set, use its automatically measured comparison.
  Request a new observation only if it answers a question the existing evidence
  cannot resolve. For pass or unresolved, fill experiment_assessment to identify
  the result to deliver. A further repair always continues from the current
  candidate if the paired evidence is complete and constraints hold. Put the
  measured outcome and why another trial is justified in summary and uncertainty.
  Its experiment_assessment may be null. For a final selection, explain the benefit
  against mesh size and solver time when
  available. A pass requires complete paired evidence and fresh images of the
  selected run. If paired evidence is incomplete, select the baseline and
  report unresolved.
- For a grid study, respect the stated mesh and computational limits. Two grids
  show sensitivity. Three systematically refined levels can support conditional
  grid_analysis on matching whole-region volume measures linked by verified
  grid-only trials. Mark temporal_and_iterative_controlled true only with evidence
  for both and describe it. Use cell-selected measurements for sensitivity.
  Cell count alone does not establish a comparable grid family.
  Local refinement, discontinuities and adaptive timestep changes complicate the
  inference. Never claim universal grid independence or experimental accuracy.
- Plan trials using the current rerun_budget and any tighter limits stated in the
  original requirement. Count only replacements against the workflow budget.
  Before stopping an unfinished verification, check the remaining count and
  whether a justified comparison still fits. For unresolved, use
  unresolved_reason="rerun_budget_exhausted" only when remaining is zero. For
  other barriers, use "no_supported_resolution" and identify the actual evidence
  gap or constraint in the uncertainty.
- Pass when evidence supports the established acceptance_scope. Explain why any
  remaining uncertainty is immaterial to that scope. If consequential evidence
  is missing, inspect, try a justified repair, or return unresolved. Preserve the
  original scope even if a weaker claim would pass. Report what was established
  and what remains open.

Use only the structured response. Set unused optional objects to null and unused
calculations to []. Missing data and exhausted budgets cannot justify a pass.
""" + "\n" + MODEL_LAYER_POLICY + "\n" + CAUSAL_INTERVENTION_POLICY + "\n"

VISUAL_DECISION_AUDIT_PROMPT = """Audit the proposed conclusion under the same policy and acceptance scope.
Challenge the causal argument with counterevidence. Are measured facts distinct
from assumptions? Could the observations discriminate competing explanations?
For a proposed pass, check that the conclusion resolves the established scope
and original requirement. If it relies on an optional question, keep that
question optional. If it relies on a broad trend, check which distinct physical
explanations remain compatible with the measurement and whether they matter.
Reconstruct consequential signed claims from measurements and coordinates before
agreeing with their labels. If an edit is proposed to improve a field, check that
the proposed measurement would distinguish improvement from mere change.
Check for missing consequential evidence, inappropriate convergence estimates,
confounded experiments and unjustified candidate selection. Can both runs supply
the planned physical times and comparable sampling support? Does a changed mask
or coordinate support explain the measured effect? Challenge unnecessary
edits. If a requested mechanism is absent, check whether unexamined references or
inputs could identify a missing enabling condition within the task's constraints.
Challenge unsupported rejection and unsupported acceptance. Do not add new
physical requirements or demand universal validation. Retain a supported decision;
otherwise inspect, propose a feasible justified change, or report unresolved.
Check any claim that the last permitted trial has run against rerun_budget and
the original requirement. A prior assessment is not a limit. If budget remains,
distinguish a failed comparison from evidence that further trials cannot help.
"""


class VisualMeshRepair(SolverReviewDecision):
    action: Literal["repair_mesh"]
    operation_request: str = Field(min_length=1,
        description="Required mesh change for this single candidate, consistent with the file tasks. "
                    "Do not ask the Mesh Planner to execute later candidates or the entire study. "
                    "Solver-only experiments use repair_solver; the Runner executes the study automatically.")


class VisualSolverRepair(SolverReviewDecision):
    action: Literal["repair_solver"]
    operation_request: None = None


class VisualReviewStep(BaseModel):
    action: Literal["inspect", "pass", "repair", "unresolved"]
    summary: str = Field(min_length=1)
    evidence: list[str] = Field(description="Exact evidence IDs from tool results for pass or repair")
    uncertainty: str
    unresolved_reason: Literal["rerun_budget_exhausted", "no_supported_resolution"] | None = Field(
        default=None, description="For unresolved decisions only. Workflow rerun exhaustion requires rerun_budget.remaining=0. "
                                  "For other barriers, describe the evidence or user constraint in uncertainty.")
    observation: ObservationRequest | None
    calculations: list[NumericalCheck] = Field(default_factory=list, max_length=6,
        description="Unevaluated arithmetic requests, allowed only with action='inspect'. "
                    "Wait for returned values before deciding; use [] for all other actions.")
    repair: VisualMeshRepair | VisualSolverRepair | None
    acceptance_scope: str | None = Field(default=None,
        description="Task-derived conclusions being assessed; null retains the existing scope")
    required_verification: str | None = Field(default=None, min_length=1, max_length=1000,
        description="Exact original clause requiring a verification result for completion, or null for ordinary simulation")
    evidence_record: EvidenceRecord | None = None
    experiment: VerificationPlan | None = None
    experiment_assessment: ExperimentAssessment | None = None
    grid_analysis: GridAnalysisRequest | None = Field(default=None,
        description="Optional tool-calculated convergence estimate for this inspect's matched observations")

    @model_validator(mode="after")
    def coherent_action(self, info: ValidationInfo):
        if (self.action == "inspect") != (self.observation is not None or bool(self.calculations)):
            raise ValueError("Only inspect supplies observations or calculations; inspect requires at least one")
        if (self.action == "repair") != (self.repair is not None):
            raise ValueError("Only repair supplies a repair plan")
        if self.action in {"pass", "repair"} and not self.evidence:
            raise ValueError("Acceptance and correction require evidence")
        if (self.action == "unresolved") != (self.unresolved_reason is not None):
            raise ValueError("Unresolved decisions require unresolved_reason; use null for other actions")
        if (self.action == "repair" and self.experiment_assessment is not None
                and self.experiment_assessment.selected_run != "current"):
            raise ValueError("Further repair edits the current run: select 'current' in experiment_assessment. "
                             "To retain the baseline, use a terminal pass or unresolved decision instead.")
        if self.experiment is not None and self.action != "repair":
            raise ValueError("Only repair can schedule an experiment")
        if self.grid_analysis is not None and (self.action != "inspect" or self.observation is None or not self.observation.run_ids):
            raise ValueError("Grid analysis requires an inspect with matched run IDs")
        if info.context is not None and self.action != "inspect":
            remaining = info.context["rerun_budget"]["remaining"]
            if self.unresolved_reason == "rerun_budget_exhausted" and remaining:
                raise ValueError(f"The workflow still allows {remaining} rerun(s). Reconsider a supported trial "
                                 "or state the actual reason verification cannot be resolved.")
            current_id = info.context["current_run_id"]
            study = info.context["study"]
            if self.action == "repair" and self.experiment_assessment is None and study.get("pending") is not None:
                self.experiment_assessment = ExperimentAssessment(
                    interpretation=self.summary, supporting_evidence=self.evidence[:12], contradicting_evidence=[],
                    remaining_uncertainty=self.uncertainty, selected_run="current",
                    selection_reason=self.repair.reason)
            selected = validate_experiment_selection(study, current_id,
                                                     self.experiment_assessment, action=self.action)
            if self.action in {"pass", "repair"}:
                evidence = info.context["evidence_ids"]
                if unknown := set(self.evidence) - evidence.keys():
                    raise ValueError(f"Unknown evidence IDs: {', '.join(sorted(unknown))}")
                if not any(evidence[key] == (selected or current_id) for key in self.evidence):
                    raise ValueError("Cite fresh visual evidence from the selected run")
            if self.experiment is not None:
                validate_baseline_times(self.experiment, info.context["catalog"])
        return self


class VisualObservationStep(VisualReviewStep):
    """Acquire current-run evidence before proposing acceptance or another edit."""
    action: Literal["inspect", "unresolved"]


class VisualConclusionStep(VisualReviewStep):
    """Conclude from acquired evidence when no further observations are available."""
    action: Literal["pass", "repair", "unresolved"]


class VisualUnresolvedStep(VisualReviewStep):
    """Missing current images and exhausted observations cannot support acceptance or edits."""
    action: Literal["unresolved"]


def _request_step(client, prompt, system, images, label, record, *, schema, validation_context):
    step, _ = invoke_validated_response(
        client, prompt, system, schema, label,
        invoke_kwargs={"pydantic_obj": schema, "image_paths": images}, record=record,
        validation_context=validation_context)
    if step is None:
        raise ValueError("Invalid visual decision after one schema correction; see the round report")
    return step


def _implementation_reference_context(state, max_bytes=64_000):
    """Carry bounded selected input data across the planning/review boundary."""
    return reference_input_catalog(state.get("tutorial_reference"), max_bytes)


def _evidence_ids(study, history, turns, artifacts):
    observed = [trial.get("comparison") for trial in study["experiments"]]
    observed.extend(turn.get("observation") for record in history[-2:] for turn in record["observations"])
    observed.extend(turn.get("observation") for turn in turns)
    ids = {}
    for item in filter(None, observed):
        for record in [*item["artifacts"], item.get("field_comparison") or {}, *item.get("calculations", [])]:
            if record.get("evidence_id") and not record.get("error"):
                ids[record["evidence_id"]] = None
    ids.update({item["evidence_id"]: item["run_id"] for item in artifacts})
    return ids


def review_visual_results(state):
    """Observe a successful current result; return a verdict or stage repair tasks."""
    config = state["config"]
    if not config.enable_visual_review:
        return {}
    history = list(state.get("visual_review_history") or [])
    round_number = len(history) + 1
    journal = ReviewHistory(state["case_dir"], state.get("case_import_report_dir"))
    relative_dir = f".foamagent/visual-review/round-{round_number:03d}"
    round_path = safe_case_path(state["case_dir"], relative_dir, "report.json").parent
    turns, artifacts, response_errors = [], [], []
    def rejected_response(event, **details):
        response_errors.append({"event": event, **details})
    report = {"action": "unresolved", "summary": "Visual review did not complete",
              "evidence": [], "uncertainty": "", "observation": None, "repair": None}
    termination = "visual_review_unresolved"
    repairs = {}
    study, current_id = None, None
    reruns_used = state.get("visual_review_reruns", 0)
    rerun_budget = {"limit": config.max_visual_review_reruns, "used": reruns_used,
                    "remaining": max(0, config.max_visual_review_reruns - reruns_used)}
    try:
        execution = state.get("solver_execution") or {}
        if not execution.get("executed") or execution.get("error_logs") or state.get("error_logs"):
            raise ValueError("Visual Review requires a successfully executed current result")
        client = get_llm_service(state.get("llm_service"), config)
        protected = canonical_input_protections(
            state.get("case_input_source_dir"), declared_startup_inputs(state["solver_operations"]))
        files, omitted = read_case_inputs(state["case_dir"], protected_inputs=protected)
        catalog = result_catalog(state["case_dir"])
        study, current_id = start_run(state.get("visual_review_study"), round_number, catalog,
                                      solver_seconds=execution.get("attempt_seconds"))
        validation_context = {"study": study, "current_run_id": current_id, "catalog": catalog,
                              "rerun_budget": rerun_budget}
        observation_kwargs = dict(protected_inputs=protected,
            source_input_dir=state.get("case_input_source_dir"), openfoam_target=runtime_openfoam_target(config))
        consumed = 0
        if study.get("pending") is not None:
            experiment = study["experiments"][study["pending"]]
            baseline = next(r for r in study["runs"] if r["id"] == experiment["baseline"])
            experiment["actual_input_changes"] = changed_inputs(
                baseline["checkpoint"]["directory"] + "/result", state["case_dir"], protected)
            experiment["input_check"] = check_experiment_inputs(state, baseline, experiment, protected)
            if config.max_visual_review_observations > 0:
                measurement = ObservationRequest.model_validate({**experiment["plan"]["measurements"],
                    "run_ids": [experiment["baseline"], "current"]})
                observed = observe_runs(state, study, current_id, measurement,
                    f"{relative_dir}/experiment", observe_results, **observation_kwargs)
                turns.append({"experiment_measurement": measurement.model_dump(), "observation": observed})
                artifacts.extend(observed["artifacts"])
                experiment["comparison"] = observed
                consumed = 1
        context = {"original_requirement": state["user_requirement"], "rerun_budget": rerun_budget,
                   "case_inputs": format_case_inputs(files), "omitted_inputs": omitted,
                   "application": read_case_application(state["case_dir"],
                       openfoam_target=runtime_openfoam_target(config), timeout=60),
                   "results": catalog,
                   "native_completion_evidence": execution_log_context(state["case_dir"]),
                   "solver_attempt_contract": solver_attempt_contract(config),
                   "runtime_evidence": journal.context(events={"run_started", "run_result", "file_repair"},
                                                       stage="solver", max_bytes=32_000),
                   "planning_assumptions": state.get("similar_case_advice"),
                   "implementation_reference": _implementation_reference_context(state),
                   "mesh_boundary_plan": state.get("mesh_boundary_plan"),
                   "previous_reviews": history[-2:], "last_applied_changes": state.get("last_repair")}
        for index in range(consumed, config.max_visual_review_observations + 1):
            imaged_runs = [item["run_id"] for item in artifacts]
            current_image_count = imaged_runs.count(current_id)
            evidence_ids = _evidence_ids(study, history, turns, artifacts)
            validation_context["evidence_ids"] = evidence_ids
            if index < config.max_visual_review_observations:
                schema = VisualReviewStep if current_image_count else VisualObservationStep
            else:
                schema = VisualConclusionStep if current_image_count else VisualUnresolvedStep
            allowed = list(get_args(schema.model_fields["action"].annotation))
            context.update(study_context(study, current_id),
                acceptance_scope=study.get("acceptance_scope", state["user_requirement"]),
                required_verification=study.get("required_verification"))
            prompt = json.dumps({**context, "current_observations": turns,
                                 "current_result_status": "native execution completed after the last applied changes",
                                 "current_image_count": current_image_count, "allowed_actions": allowed,
                                 "available_evidence_ids": evidence_ids,
                                 "remaining_observations": config.max_visual_review_observations - index},
                                ensure_ascii=False)
            system = VISUAL_REVIEW_PROMPT
            if not current_image_count and index < config.max_visual_review_observations:
                system += ("\nCURRENT PHASE: inspect the already completed current run. "
                           "Previous reviews describe earlier runs; the last applied edit is not "
                           "waiting to execute. Return inspect (plots, selected reference inputs and/or calculations) "
                           "or unresolved. Acceptance or another edit requires fresh current images first.")
            if index == config.max_visual_review_observations:
                system += ("\nCURRENT PHASE: no observations remain. Return a supported conclusion "
                           "using the available evidence and allowed actions. If evidence is insufficient, "
                           "return unresolved and identify what is missing. Exhausting the budget is "
                           "not evidence for acceptance or a reason to relax the original requirement.")
            step = _request_step(
                client, prompt, system,
                [item["output_path"] for item in artifacts], "visual_review", rejected_response,
                schema=schema, validation_context=validation_context)
            turns.append({"decision": step.model_dump()})
            if step.action != "inspect" and current_image_count:
                proposed = step.model_dump()
                turns[-1].update(proposed_decision=proposed, decision=None)
                audit_context = {**context, "current_observations": turns,
                                 "current_result_status": "native execution completed after the last applied changes",
                                 "current_image_count": current_image_count, "allowed_actions": allowed,
                                 "available_evidence_ids": evidence_ids,
                                 "proposed_conclusion": proposed,
                                 "remaining_observations": config.max_visual_review_observations - index}
                step = _request_step(
                    client,
                    json.dumps(audit_context, ensure_ascii=False),
                    system + "\n" + VISUAL_DECISION_AUDIT_PROMPT,
                    [item["output_path"] for item in artifacts], "visual_review_audit", rejected_response,
                    schema=schema, validation_context=validation_context)
                turns[-1]["decision"] = step.model_dump()
            if step.acceptance_scope:
                study.setdefault("acceptance_scope", step.acceptance_scope)
            clause = (step.required_verification or "").strip()
            if clause and clause in state["user_requirement"]:
                study["required_verification"] = study.get("required_verification") or clause
            else:
                study.setdefault("required_verification", None)
            if step.evidence_record:
                study["evidence"].append({"run_id": current_id, **step.evidence_record.model_dump()})
                study["evidence"] = study["evidence"][-12:]
            if step.action == "inspect":
                if index == config.max_visual_review_observations:
                    report["summary"] = "Observation budget exhausted without a final verdict"
                    break
                try:
                    observed = (observe_runs(state, study, current_id, step.observation,
                        f"{relative_dir}/observation-{index:02d}", observe_results, **observation_kwargs)
                        if step.observation is not None else {"artifacts": [], "error": None})
                    if step.grid_analysis:
                        observed["grid_convergence"] = grid_convergence(
                            observed, step.grid_analysis, experiments=study["experiments"])
                except (ValueError, KeyError, TypeError) as exc:
                    observed = {"artifacts": [], "error": str(exc)}
                if step.observation is not None and step.observation.reference_files:
                    observed["reference_inputs"] = read_reference_inputs(
                        state.get("tutorial_reference"),
                        [request.model_dump() for request in step.observation.reference_files])
                if step.calculations:
                    observed["calculations"] = calculate_evidence(
                        step.calculations, f"{relative_dir}/observation-{index:02d}")
                turns[-1]["observation"] = observed
                artifacts.extend(observed["artifacts"])
                continue
            report = step.model_dump()
            repairs.update(assess_experiment(state, study, current_id, step.experiment_assessment,
                                            action=step.action))
            if step.action == "repair":
                if not rerun_budget["remaining"]:
                    report.update(action="unresolved", repair=None,
                                  summary="Visual correction requested after the rerun budget was exhausted: " + step.summary)
                    termination = "visual_review_rerun_limit"
                else:
                    checkpoint = retain_run(state, study, current_id)
                    repairs.update(apply_stage_decision(state, "solver", step.repair))
                    if step.experiment:
                        repairs["review_analysis"] += "\nControlled verification plan:\n" + json.dumps(
                            step.experiment.model_dump(), ensure_ascii=False)
                    repairs.update(repair_source="visual_review", workflow_status="running",
                                   visual_review_checkpoint=checkpoint,
                                   visual_review_reruns=reruns_used + 1)
                    if step.experiment:
                        schedule_experiment(study, current_id, step.experiment, step.repair)
            break
    except Exception as exc:
        report.update(action="unresolved", repair=None, summary=f"Visual review could not complete: {exc}")
        termination = "visual_review_failed"
        if (study is None and (state.get("visual_review_study") or {}).get("pending") is not None
                and (state.get("solver_execution") or {}).get("executed")
                and not state.get("error_logs") and not state["solver_execution"].get("error_logs")):
            # Even a catalog/provider failure must not silently adopt an unassessed candidate.
            study, current_id = start_run(state["visual_review_study"], round_number, {})
    if study is not None and report["action"] == "unresolved" and study.get("pending") is not None:
        try:
            repairs.update(abandon_experiment(state, study, current_id))
        except (OSError, ValueError) as exc:
            report["uncertainty"] += f"; could not restore experiment baseline: {exc}"
            termination = "visual_review_restore_failed"
    elif (report["action"] == "unresolved" and state.get("visual_review_checkpoint") and history
          and history[-1]["report"]["action"] == "repair" and not history[-1]["report"].get("experiment")):
        # The correction ran, but the replacement was not verified. Let the
        # same finalizer used for failed repairs deliver the saved baseline.
        report["review_reason"] = termination
        termination = "visual_review_repair_unverified"
    if study is not None:
        report["acceptance_scope"] = study.get("acceptance_scope", state["user_requirement"])
        report["required_verification"] = study.get("required_verification")
        report["selected_run"] = current_id
        if (study["experiments"] and study["experiments"][-1].get("selected_run")
                and study["experiments"][-1].get("candidate") == current_id):
            report["selected_run"] = study["experiments"][-1]["selected_run"]
        study_path = safe_case_path(state["case_dir"], ".foamagent/visual-review", "study.json")
        study_path.parent.mkdir(parents=True, exist_ok=True)
        study_path.write_text(json.dumps(study, ensure_ascii=False, indent=2), encoding="utf-8")
    record = {"round": round_number, "input_fingerprint": state.get("last_run_input_fingerprint"),
              "rerun_budget": rerun_budget,
              "report": report, "observations": turns, "artifacts": artifacts,
              "response_validation_errors": response_errors}
    round_path.mkdir(parents=True, exist_ok=True)
    safe_case_path(round_path, "", "report.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    history.append(record)
    journal.append("visual_review", stage="solver", report=report,
                   observation_count=len(turns), artifacts=[item["output_path"] for item in artifacts])
    _save_summary(state, report)
    result = {"visual_review_report": report, "visual_review_history": history,
              "visual_review_study": study, "termination_reason": None, **repairs}
    if report["action"] == "pass":
        result.update(workflow_status="success", workflow_message=report["summary"],
                      visual_review_checkpoint=None)
    elif report["action"] == "unresolved":
        result.update(workflow_status="partial_success", termination_reason=termination,
                      workflow_message=report["summary"])
        if termination != "visual_review_repair_unverified":
            result["visual_review_checkpoint"] = None
        if termination == "visual_review_restore_failed":
            # The canonical directory may contain a partial restoration. Saved
            # native completion does not certify that mixed result for delivery.
            errors = [{"file": "visual_review", "error_content": report["uncertainty"]}]
            result.update(workflow_status="failed", error_logs=errors,
                          solver_execution={"executed": False, "error_logs": errors})
    return result


def _save_summary(state, report):
    path = safe_case_path(state["case_dir"], ".foamagent/visual-review", "final.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def finalize_visual_delivery(state):
    """Deliver a safe native result even when its advisory review is unresolved."""
    verdict = state.get("visual_review_report") or {}
    execution = state.get("solver_execution") or {}
    if (verdict.get("action") != "unresolved" or state.get("workflow_status") != "partial_success"
            or not execution.get("executed") or execution.get("error_logs") or state.get("error_logs")):
        return state
    study = state.get("visual_review_study") or {}
    report = {**verdict, "review_reason": state.get("termination_reason"),
              "required_verification": study.get("required_verification") or verdict.get("required_verification")}
    _save_summary(state, report)
    result = {**state, "visual_review_report": report}
    # If review failed before establishing scope, we cannot presume that any
    # verification requested by the user was optional.
    if "required_verification" in study and not report["required_verification"]:
        result.update(workflow_status="success", termination_reason=None)
    return result


def finish_unapplied_visual_repair(state, result):
    """A declined edit is not a failed solver run; retain unchanged completed results."""
    execution = state.get("solver_execution") or {}
    if (state.get("repair_source") != "visual_review" or not result.get("error_logs")
            or result.get("updated_files") or not execution.get("executed") or execution.get("error_logs")):
        return result
    uncertain = {"hpc_submission_unconfirmed", "hpc_job_state_unconfirmed"}
    if state.get("termination_reason") in uncertain or result.get("termination_reason") in uncertain:
        return result
    errors = result["error_logs"]
    # An unchanged writer result does not imply an unchanged case: earlier mesh
    # work may already have replaced geometry and canonical inputs. Restore the
    # complete transaction before claiming that completed results were retained.
    restored = {}
    if state.get("visual_review_checkpoint"):
        restored = restore_visual_checkpoint({**state, **result, "workflow_status": "failed",
            "termination_reason": "visual_review_repair_unavailable"})
        if restored.get("termination_reason") != "visual_review_repair_failed":
            return restored  # Do not clear a failed or unconfirmed restoration.
    message = "The proposed visual correction could not be applied; the completed simulation was retained."
    report = {**(restored.get("visual_review_report") or state.get("visual_review_report") or {}), "action": "unresolved", "repair": None,
              "summary": message, "uncertainty": json.dumps(errors, ensure_ascii=False)}
    ReviewHistory(state["case_dir"], state.get("case_import_report_dir")).append(
        "visual_repair_unavailable", stage="solver", report=report, errors=errors)
    _save_summary(state, report)
    return {**result, **restored, "error_logs": [], "solver_execution": restored.get("solver_execution", execution),
            "workflow_status": "partial_success", "termination_reason": "visual_review_repair_unavailable",
            "workflow_message": message, "visual_review_report": report,
            "visual_review_reruns": max(0, state.get("visual_review_reruns", 0) - 1)}
