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
from .result_delivery import publish_result
from .visual_checkpoint import restore_visual_checkpoint
from .solver_attempts import solver_attempt_contract
from .structured_response import invoke_validated_response, requirement_excerpt
from .reference_inputs import uniform_initial_differences, reference_input_catalog, read_reference_inputs
from .visual_study import (
    EvidenceRecord, VerificationPlan, ExperimentAssessment, GridAnalysisRequest,
    NumericalCheck, calculate_evidence,
    start_run, retain_run, study_context, schedule_experiment, assess_experiment,
    abandon_experiment, changed_inputs, check_experiment_inputs, observe_runs, grid_convergence, validate_baseline_times,
    validate_experiment_selection,
)
from openfoam_target import runtime_openfoam_target


VISUAL_REVIEW_PROMPT = """Review the completed OpenFOAM run against the original requirement.
State the acceptance scope. If the user requires verification for completion,
quote the original clause in required_verification. Use null for advisory review.

Choose measurements that can distinguish the requested behavior from plausible
alternatives. Specify the field, component, region, physical location and time.
Check units, boundary and initial conditions, and the limits of the sampling
method. Use the catalog, actual inputs and compatible references to explain
assumptions. In evidence, copy exact IDs from available_evidence_ids as separate strings. Put explanations and
measured values in evidence_record. Cite a fresh image of the selected run.

Inspect when more evidence could settle the question. Repair a demonstrated
input defect through the owning stage. A plausible cause can be tested before it
is established. When the observed behavior misses the requirement, compare
effective settings to the corresponding selected reference entries, including
units and applied scaling. When a compatible reference differs on an unspecified
input, consider a controlled_comparison varying just that input. Predict an
observable that distinguishes the hypotheses after initialization effects decay.
A new controlled trial uses action=repair with repair, experiment and its measurements;
inspect only reads existing runs. Supply each measurement's own physical time,
including any optional field norm. Declare any input fields that preprocessing will rewrite
in experiment.preprocessing_outputs before running the trial. Preserve the baseline and promote a candidate
only on paired evidence. For a
numerical trial, predeclare the
change, quantities to compare, invariants and expected response. Preserve the
user's physics, resource limits and any specified tolerance. Check that both
runs can supply the requested observations at comparable locations and times.
Use steady-state alignment only with convergence evidence for each run. Field
comparisons depend on spatial coverage and reader precision. Two grids show
sensitivity. An order or GCI estimate requires systematic refinement and
controlled temporal and iterative errors.

For a pending experiment, assess the measured effect and explicitly select the
result to deliver. A further trial starts from that selected simulation and its inputs.
A pass or further trial requires complete paired evidence.
If the inputs or measurements cannot support the comparison, retain the
baseline and report the outstanding uncertainty. Prefer inspection to another
run when it can answer the same question. Use the remaining budget only for a
justified trial. Return unresolved if consequential evidence is unavailable.
""" + CAUSAL_INTERVENTION_POLICY

VISUAL_DECISION_AUDIT_PROMPT = """Check the proposed decision against the original
requirement, current measurements and remaining budget. Verify the claimed
sign, magnitude, units, spatial support and time alignment where relevant.
For a trial, check the actual input changes and whether the measured effect
supports choosing that run. Retain a supported conclusion or return a decision
that identifies the evidence still needed. Before accepting no_supported_resolution
with reruns available, inspect the referenced input if needed and evaluate the
most plausible reversible single-change trial. Request it when it can distinguish
the hypotheses within the user's constraints; otherwise explain the specific
obstacle in uncertainty. Assess feasibility for the individual hypothesis, even if another
part of the task still lacks evidence. A reversible diagnostic variation of an unspecified
input can establish sensitivity without validating its reference value as the final
physical setting. Carry out that comparison when it can resolve a relevant subquestion,
and report separately which requirements remain unverified."""


class VisualMeshRepair(SolverReviewDecision):
    action: Literal["repair_mesh"]
    operation_request: str = Field(min_length=1,
        description="Required mesh change for this single candidate, consistent with the file tasks. "
                    "Do not ask the Mesh Planner to execute later candidates or the entire study. "
                    "Solver-only experiments use repair_solver; the Runner executes the study automatically.")


class VisualSolverRepair(SolverReviewDecision):
    action: Literal["repair_solver"]
    operation_request: None = None


class TrialBarrier(BaseModel):
    candidate_input: str = Field(min_length=1, description="File path of the most relevant initialization difference")
    reason: Literal["conflicts_with_requirement", "physically_incompatible", "unrelated_to_observation",
                    "already_tested", "resource_limit", "measurement_unavailable"]
    evidence: str = Field(min_length=1, description=(
        "Explain specifically why varying this entry alone cannot usefully test a hypothesis. "
        "A different unresolved requirement can remain open after the trial."))


class VisualReviewStep(BaseModel):
    action: Literal["inspect", "pass", "repair", "unresolved"]
    summary: str = Field(min_length=1)
    evidence: list[str] = Field(description="Exact evidence IDs from tool results for pass or repair")
    uncertainty: str
    unresolved_reason: Literal["rerun_budget_exhausted", "no_supported_resolution"] | None = Field(
        default=None, description="For unresolved decisions only. Workflow rerun exhaustion requires rerun_budget.remaining=0. "
                                  "For other barriers, describe the evidence or user constraint in uncertainty.")
    trial_barrier: TrialBarrier | None = Field(default=None, description=(
        "When ending review with unused reruns, existing observations and measured reference input "
        "differences, justify declining the most relevant untested comparison. Otherwise null."))
    observation: ObservationRequest | None
    calculations: list[NumericalCheck] = Field(default_factory=list, max_length=6,
        description="Unevaluated arithmetic requests, allowed only with action='inspect'. "
                    "Wait for returned values before deciding; use [] for all other actions.")
    repair: VisualMeshRepair | VisualSolverRepair | None
    acceptance_scope: str | None = Field(default=None,
        description="Task-derived conclusions being assessed; null retains the existing scope")
    required_verification: str | None = Field(min_length=1, max_length=1000,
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
        if self.experiment is not None and self.action != "repair":
            raise ValueError("Only repair can schedule an experiment")
        if self.grid_analysis is not None and (self.action != "inspect" or self.observation is None or not self.observation.run_ids):
            raise ValueError("Grid analysis requires an inspect with matched run IDs")
        if info.context is not None and self.required_verification is not None:
            clause = requirement_excerpt(self.required_verification, info.context["original_requirement"])
            if clause is None:
                raise ValueError("required_verification must quote the original requirement verbatim; "
                                 "correct the quotation if verification is required")
            self.required_verification = clause
        if info.context is not None and self.action != "inspect":
            remaining = info.context["rerun_budget"]["remaining"]
            if self.unresolved_reason == "rerun_budget_exhausted" and remaining:
                raise ValueError(f"The workflow still allows {remaining} rerun(s). Reconsider a supported trial "
                                 "or state the actual reason verification cannot be resolved.")
            if self.unresolved_reason == "no_supported_resolution" and remaining and not self.uncertainty.strip():
                raise ValueError("Explain what prevents a distinguishing observation or controlled trial "
                                 "with the remaining budget, or propose that trial.")
            differences = info.context.get("initialization_differences") or []
            if (self.unresolved_reason == "no_supported_resolution" and remaining and differences
                    and info.context.get("evidence_ids") and not self.experiment_assessment):
                if not self.trial_barrier or self.trial_barrier.candidate_input not in {
                        row["file"] for row in differences}:
                    raise ValueError("Evaluate the strongest initialization_differences entry. Schedule a "
                                     "controlled_comparison to test its effect, or identify that exact file "
                                     "and the concrete obstacle in trial_barrier. Other unknowns may stay open.")
            self.evidence = [entry.strip() for entry in self.evidence]
            current_id = info.context["current_run_id"]
            study = info.context["study"]
            selected = validate_experiment_selection(study, current_id,
                                                     self.experiment_assessment, action=self.action)
            if self.action in {"pass", "repair"}:
                evidence = info.context["evidence_ids"]
                if unknown := set(self.evidence) - evidence.keys():
                    raise ValueError(f"Unknown evidence IDs: {', '.join(sorted(unknown))}")
                if not any(evidence[key] == (selected or current_id) for key in self.evidence):
                    raise ValueError("Cite fresh visual evidence from the selected run")
            if self.experiment is not None:
                baseline_catalog = (next(run["catalog"] for run in study["runs"] if run["id"] == selected)
                                    if selected and selected != current_id else info.context["catalog"])
                validate_baseline_times(self.experiment, baseline_catalog)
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


def review_visual_results(state, *, advisory=False):
    """Observe a successful current result; return a verdict or stage repair tasks."""
    config = state["config"]
    if not config.enable_visual_review:
        return {}
    history = list(state.get("visual_review_history") or [])
    round_number = len(history) + 1
    journal = ReviewHistory(state["case_dir"], state.get("case_import_report_dir"))
    relative_dir = (".foamagent/mcp-review" if advisory else
                    f".foamagent/visual-review/round-{round_number:03d}")
    round_path = safe_case_path(state["case_dir"], relative_dir, "report.json").parent
    turns, artifacts, response_errors = [], [], []
    def rejected_response(event, **details):
        response_errors.append({"event": event, **details})
    report = {"action": "unresolved", "summary": "Visual review did not complete",
              "evidence": [], "uncertainty": "", "observation": None, "repair": None}
    termination = "visual_review_unresolved"
    repairs = {}
    study, current_id, selected_id = None, None, None
    reruns_used = state.get("visual_review_reruns", 0)
    rerun_budget = {"limit": config.max_visual_review_reruns, "used": reruns_used,
                    "remaining": max(0, config.max_visual_review_reruns - reruns_used)}
    try:
        execution = state.get("solver_execution") or {}
        if not execution.get("executed") or execution.get("error_logs") or state.get("error_logs"):
            raise ValueError("Visual Review requires a successfully executed current result")
        if not history and not advisory:
            publish_result(state, "run-001", review_status="pending")
        client = get_llm_service(state.get("llm_service"), config)
        protected = canonical_input_protections(
            state.get("case_input_source_dir"), declared_startup_inputs(state["solver_operations"]))
        files, omitted = read_case_inputs(state["case_dir"], protected_inputs=protected)
        catalog = result_catalog(state["case_dir"])
        study, current_id = start_run(state.get("visual_review_study"), round_number, catalog,
                                      solver_seconds=execution.get("attempt_seconds"))
        differences = uniform_initial_differences(state.get("tutorial_reference"), files)
        validation_context = {
            "initialization_differences": differences,
            "original_requirement": state["user_requirement"], "study": study,
            "current_run_id": current_id, "catalog": catalog, "rerun_budget": rerun_budget,
        }
        observation_kwargs = dict(protected_inputs=protected,
            source_input_dir=state.get("case_input_source_dir"), openfoam_target=runtime_openfoam_target(config))
        consumed = 0
        if study.get("pending") is not None:
            experiment = study["experiments"][study["pending"]]
            baseline = next(r for r in study["runs"] if r["id"] == experiment["baseline"])
            experiment["actual_input_changes"] = changed_inputs(
                baseline["checkpoint"]["directory"] + "/result", state["case_dir"], protected)
            measurement = ObservationRequest.model_validate({**experiment["plan"]["measurements"],
                "run_ids": [experiment["baseline"], "current"]})
            observed = observe_runs(state, study, current_id, measurement,
                f"{relative_dir}/experiment", observe_results, **observation_kwargs)
            turns.append({"experiment_measurement": measurement.model_dump(), "observation": observed})
            artifacts.extend(observed["artifacts"])
            experiment["comparison"] = observed
            experiment["input_check"] = check_experiment_inputs(state, baseline, experiment, protected)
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
                   "initialization_differences": differences,
                   "planning_assumptions": state.get("similar_case_advice"),
                   "implementation_reference": reference_input_catalog(state.get("tutorial_reference")),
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
            decision_context = {**context, "current_observations": list(turns),
                                "current_result_status": "native execution completed after the last applied changes",
                                "current_image_count": current_image_count, "allowed_actions": allowed,
                                "available_evidence_ids": evidence_ids,
                                "remaining_observations": config.max_visual_review_observations - index}
            system = VISUAL_REVIEW_PROMPT
            if not current_image_count and index < config.max_visual_review_observations:
                system += "\nInspect the completed current run or report why inspection cannot proceed."
            if index == config.max_visual_review_observations:
                system += "\nObservation budget exhausted. Return a supported conclusion or report the missing evidence."
            step = _request_step(
                client, json.dumps(decision_context, ensure_ascii=False), system,
                [item["output_path"] for item in artifacts], "visual_review", rejected_response,
                schema=schema, validation_context=validation_context)
            turns.append({"decision": step.model_dump()})
            if step.action != "inspect" and current_image_count:
                if step.required_verification:
                    study["required_verification"] = study.get("required_verification") or step.required_verification
                proposed = step.model_dump()
                turns[-1].update(proposed_decision=proposed, decision=None)
                audit_context = {**decision_context, "proposed_conclusion": proposed}
                step = _request_step(
                    client,
                    json.dumps(audit_context, ensure_ascii=False),
                    system + "\n" + VISUAL_DECISION_AUDIT_PROMPT,
                    [item["output_path"] for item in artifacts], "visual_review_audit", rejected_response,
                    schema=schema, validation_context=validation_context)
                turns[-1]["decision"] = step.model_dump()
            if step.acceptance_scope:
                study.setdefault("acceptance_scope", step.acceptance_scope)
            if step.required_verification:
                study["required_verification"] = study.get("required_verification") or step.required_verification
            elif step.action != "inspect":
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
            selected_id = (study["experiments"][-1]["selected_run"] if step.experiment_assessment else current_id)
            if step.action == "repair" and not advisory:
                if not rerun_budget["remaining"]:
                    report.update(action="unresolved", repair=None,
                                  summary="Visual correction requested after the rerun budget was exhausted: " + step.summary)
                    termination = "visual_review_rerun_limit"
                else:
                    selected_state = {**state, **repairs}
                    checkpoint = retain_run(selected_state, study, selected_id)
                    # An unassessed intermediate edit must not replace the previous delivery.
                    if state.get("visual_review_checkpoint") and step.experiment_assessment is None:
                        checkpoint = state["visual_review_checkpoint"]
                    publish_result(selected_state, f"run-{checkpoint['round']:03d}", checkpoint=checkpoint,
                                   review_status="trial_pending")
                    repairs.update(apply_stage_decision(selected_state, "solver", step.repair))
                    if step.experiment:
                        repairs["review_analysis"] += "\nControlled verification plan:\n" + json.dumps(
                            step.experiment.model_dump(), ensure_ascii=False)
                    repairs.update(repair_source="visual_review", workflow_status="running",
                                   visual_review_checkpoint=checkpoint,
                                   visual_review_reruns=reruns_used + 1)
                    if step.experiment:
                        schedule_experiment(study, selected_id, step.experiment, step.repair)
            break
    except Exception as exc:
        report.update(action="unresolved", repair=None, summary=f"Visual review could not complete: {exc}")
        termination = "visual_review_failed"
        if (study is None and (state.get("visual_review_study") or {}).get("pending") is not None
                and (state.get("solver_execution") or {}).get("executed")
                and not state.get("error_logs") and not state["solver_execution"].get("error_logs")):
            # Even a catalog/provider failure must not silently adopt an unassessed candidate.
            study, current_id = start_run(state["visual_review_study"], round_number, {})
        if study is not None and not study.get("required_verification"):
            study.pop("required_verification", None)  # This round did not establish advisory scope.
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
        report["selected_run"] = selected_id or current_id
        if (study["experiments"] and study["experiments"][-1].get("selected_run")
                and study["experiments"][-1].get("candidate") == current_id):
            report["selected_run"] = study["experiments"][-1]["selected_run"]
        study_path = safe_case_path(state["case_dir"], relative_dir if advisory else ".foamagent/visual-review", "study.json")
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
    if advisory:
        # Standalone review never selects deliveries, saves checkpoints or applies a repair.
        return {"visual_review_report": report, "visual_review_history": history}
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
    if (report["action"] in {"pass", "unresolved"} and report.get("selected_run")
            and result.get("workflow_status") != "failed" and not result.get("visual_review_checkpoint")
            and (state.get("solver_execution") or {}).get("executed")):
        publish_result({**state, **repairs}, report["selected_run"], review_status=report["action"])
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
