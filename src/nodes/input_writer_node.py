"""Thin LangGraph adapter for OpenFOAM input generation and rewriting."""
from logger import print

from pathlib import Path
from utils import scan_case_directory, load_case_files
from services.input_writer import initial_write, build_allrun, rewrite_files
from services.case_paths import safe_case_relative_path
from services.stage_plan import check_stage_operations, check_stage_inputs, check_stage_script, stage_outcome, pending_file_creates, unwritten_file_errors, check_file_targets
from services.review_history import ReviewHistory
from services.case_inputs import read_case_inputs, canonical_input_protections, format_case_inputs
from services.case_workspace import CaseWorkspace
from services.static_review import finish_static_repair
from translation.esi_translator import convert_case_to_esi_if_needed
from openfoam_target import database_path_for_config, generation_convention, uses_legacy_esi_translation
from services.execution_logs import declared_startup_inputs, check_execution_outputs, diagnostic_outputs
from services.run_hpc import hpc_execution_outputs
from services.visual_review import finish_unapplied_visual_repair

_REPAIR_NOT_APPLIED = "repair_not_applied"

def input_writer_node(state):
    """Edit clean inputs, then expose those inputs to review and execution."""
    original = state
    targets = [safe_case_relative_path(task['folder_name'], task['file_name']).as_posix()
               for task in state.get('subtasks', [])] if state['input_writer_mode'] != 'rewrite' else []
    targets.extend(task['file'] for task in (state.get('rewrite_plan') or {}).get('target_files', []))
    protected = canonical_input_protections(state.get('case_input_source_dir'),
                                            declared_startup_inputs(state['solver_operations']))
    errors = check_file_targets(state['case_dir'], [*targets, *protected])
    if not errors:
        outputs = hpc_execution_outputs('solver') if state.get('requires_hpc') else ['Allrun.out', 'Allrun.err']
        errors = check_execution_outputs(outputs, protected)
    if errors:
        outcome = {'executed': False, 'error_logs': errors}
        out = {'error_logs': errors, 'solver_execution': outcome,
               **stage_outcome(state, 'solver', outcome)}
        if (_preflight_repair_made_no_progress(state)
                and not check_stage_script(state['case_dir'], state['solver_operations'], 'solver')):
            out.update(error_logs=state['error_logs'], workflow_status='failed',
                       termination_reason='repair_made_no_progress')
        return finish_unapplied_visual_repair(original, out)
    if state.get("case_input_source_dir"):
        CaseWorkspace(state['case_dir'], state['case_input_source_dir']).retain_startup_inputs(
            declared_startup_inputs(state['solver_operations']))
        state = {**state, "case_dir": state["case_input_source_dir"],
                 "case_import_report_dir": original.get("case_import_report_dir") or str(Path(original["case_dir"]) / ".foamagent")}
    out = _write_solver_inputs(state)
    out = finish_unapplied_visual_repair(original, out)
    if out.get("termination_reason") == "visual_review_repair_unavailable":
        return out
    if out.get("error_logs"):
        outcome = {"executed": False, "error_logs": out["error_logs"]}
        out.update(solver_execution=outcome, **stage_outcome(original, "solver", outcome))
    history = ReviewHistory(original["case_dir"], original.get("case_import_report_dir"))
    if (state["input_writer_mode"] == "rewrite" or state.get('error_logs')) and state.get("repair_source") != "static_review":
        history.append("file_repair", stage="solver", source=state.get("repair_source"),
                       runtime_loop=state.get("loop_count", 0),
                       updated_files=out.get("updated_files", []), file_diffs=out.get("file_diffs", []))
    if out.get("workflow_status") != "failed" and not out.get("error_logs"):
        if original.get("case_input_source_dir"):
            CaseWorkspace(original["case_dir"], original["case_input_source_dir"]).restore_inputs(
                protected_inputs=declared_startup_inputs(original['solver_operations']))
        out.update(load_case_files(original))
    out.update(finish_static_repair(original, "solver", out))
    return out


def _write_solver_inputs(state):
    errors = check_stage_operations(state["solver_operations"], "solver")
    if errors:
        return {"error_logs": errors}
    state = dict(state)
    state['solver_script_dirty'] = state['solver_script_dirty'] or bool(
        check_stage_script(state['case_dir'], state['solver_operations'], 'solver'))
    state["user_requirement"] += (
        f"\n<actual_mesh>{state.get('mesh_info') or {}}</actual_mesh>\n"
        f"<mesh_execution>{state.get('mesh_execution')}</mesh_execution>\n"
        f"<mesh_boundary_plan>{state.get('mesh_boundary_plan') or []}</mesh_boundary_plan>\n"
        "Mesh operations belong to Allmesh and Meshing. When writing Allrun, "
        "preserve its solver-only stage; do not add mesh generation, conversion, "
        "checks, modifications or cleanup. Physical field preparation and "
        "solver-parallel decomposition remain in Allrun."
    )
    mode = state["input_writer_mode"]
    created_allrun = False
    
    if mode == "rewrite":
        out = _rewrite_mode(state) if (state.get("rewrite_plan") or {}).get("target_files") else {}
        if _preflight_repair_made_no_progress(state):
            out.update(error_logs=state['error_logs'], workflow_status='failed',
                       termination_reason='repair_made_no_progress')
            return out
    else:
        out = _initial_write_mode(state)
        receipts = out['written_files']
        out.update(
            subtasks=pending_file_creates(state['subtasks'], receipts),
            pending_solver_subtasks=pending_file_creates(state.get('pending_solver_subtasks') or [], receipts),
        )
        if not out.get("error_logs"):
            created_allrun = 'Allrun' in receipts
            out['input_writer_mode'] = 'rewrite' if not out['subtasks'] else 'initial'
            if (state.get("rewrite_plan") or {}).get("target_files"):
                rewritten = _rewrite_mode({**state, **out})
                out = {**out, **rewritten,
                    'written_files': list(dict.fromkeys([*out.get('written_files', []), *rewritten.get('written_files', [])])),
                    'updated_files': list(dict.fromkeys([*out.get('updated_files', []), *rewritten.get('updated_files', [])])),
                    'file_diffs': [*out.get('file_diffs', []), *rewritten.get('file_diffs', [])]}
    out['last_repair'] = {'updated_files': out.get('updated_files', []),
                          'file_diffs': out.get('file_diffs', [])}
    if (state.get('repair_source') != 'static_review' and state.get('error_logs')
            and not out.get('updated_files') and not state.get('repairing_mesh')
            and not state['solver_script_dirty'] and not _preflight_plan_repaired(state)):
        return _unapplied_repair(state, out)
    if out.get("error_logs"):
        return out
    script_written = created_allrun or 'Allrun' in out.get('written_files', [])
    if (not (Path(state["case_dir"]) / "Allrun").is_file()
            or (state['solver_script_dirty'] and not script_written)):
        _build_solver_allrun({**state, **out})
    out.update(load_case_files({**state, **out}))
    out.update(error_logs=[], rewrite_plan=None, solver_script_dirty=False, cross_stage_request=None,
               pending_solver_operations=[])
    return out


def _unapplied_repair(state, result):
    errors = [*state['error_logs'], *result.get('error_logs', [])]
    targets = (state.get('rewrite_plan') or {}).get('target_files', [])
    reconsidered = any(isinstance(error, dict) and error.get('code') == _REPAIR_NOT_APPLIED
                       for error in state['error_logs'])
    if state.get('repair_source') == 'runtime' and targets and not reconsidered:
        paths = ', '.join(task['file'] for task in targets)
        errors.append({'file': 'input_writer', 'code': _REPAIR_NOT_APPLIED,
                       'error_content': f'The Writer applied no changes to the requested targets ({paths}). '
                                        'No solver run followed. Reconcile the original failure with the '
                                        'actual current inputs and pending tasks before proposing another edit.'})
        return {**result, 'error_logs': errors, 'workflow_status': 'running', 'termination_reason': None}
    return {**result, 'error_logs': errors, 'workflow_status': 'failed',
            'termination_reason': 'repair_made_no_progress',
            'workflow_message': 'Repair made no file changes; execution was not started.'}


def _preflight_repair_made_no_progress(state):
    return (state['input_writer_mode'] == 'rewrite'
            and not (state.get('rewrite_plan') or {}).get('target_files') and state.get('error_logs')
            and not state.get('repairing_mesh') and not state['solver_script_dirty']
            and not _preflight_plan_repaired(state))


def _preflight_plan_repaired(state):
    """A proven operation, dependency or task correction can resolve preflight."""
    plan = state.get('rewrite_plan') or {}
    if plan.get('execution_plan_repaired') and not check_stage_operations(state['solver_operations'], 'solver'):
        return True
    outputs = (hpc_execution_outputs('solver') if state.get('requires_hpc') else ['Allrun.out', 'Allrun.err']) + diagnostic_outputs(state['case_dir'])
    return bool(plan.get('dependencies_changed') or plan.get('cancelled_tasks')) and not check_stage_inputs(
        state['case_dir'], state['solver_operations'], 'solver') and not check_execution_outputs(
        outputs, canonical_input_protections(state.get('case_input_source_dir'),
                                             declared_startup_inputs(state['solver_operations'])))


def _build_solver_allrun(state):
    config = state["config"]
    return build_allrun(
        case_dir=state["case_dir"], database_path=str(database_path_for_config(config)),
        searchdocs=config.searchdocs, dir_structure=state.get("dir_structure") or {},
        case_info=state.get("case_info") or f"solver: {state.get('case_solver') or ''}",
        allrun_reference=state.get("allrun_reference") or "",
        mesh_type=state.get("mesh_type"), mesh_commands=[],
        user_requirement=state["user_requirement"], llm_service=state.get("llm_service"),
        config=config, openfoam_fork=generation_convention(config), phase="solver",
        operations=state["solver_operations"],
    )

def _rewrite_mode(state):
    """Rewrite mode: delegate to service to modify files based on review analysis."""
    print("<input_writer mode=\"rewrite\">")
    if not state.get("review_analysis"):
        return {}
    history = ReviewHistory(state["case_dir"], state.get("case_import_report_dir"))
    static_repair = state.get("repair_source") == "static_review"
    write_dir = state.get("case_input_source_dir") or state["case_dir"]
    if state.get("case_input_source_dir"):
        foamfiles, omitted = read_case_inputs(
            write_dir, protected_inputs=canonical_input_protections(
                state['case_input_source_dir'], declared_startup_inputs(state['solver_operations'])))
        directory = scan_case_directory(write_dir)
    else:
        foamfiles, omitted = state.get("foamfiles"), state.get("input_omissions")
        directory = state.get("dir_structure", {})
    out = rewrite_files(
        case_dir=write_dir,
        error_logs=state.get("error_logs", []),
        review_analysis=state.get("review_analysis", ""),
        rewrite_plan=state.get("rewrite_plan"),
        user_requirement=state.get("user_requirement", "")
        + f"\n<solver_reference>{state.get('tutorial_reference') or ''}</solver_reference>",
        foamfiles=foamfiles,
        dir_structure=directory,
        openfoam_fork=generation_convention(state["config"]),
        case_solver=state.get("case_solver", ""),
        allrun_reference=state.get("allrun_reference") or "",
        operations=state["solver_operations"],
        llm_service=state.get("llm_service"),
        config=state['config'],
        review_context=history.context(events={"file_repair", "static_review_exit"}) if static_repair else "",
        tutorial_reference=state.get("tutorial_reference") or "",
        omitted_files=omitted,
        static_repair=static_repair,
    )
    print("</input_writer>")
    
    if uses_legacy_esi_translation(state["config"]):
        convert_case_to_esi_if_needed(write_dir, state["config"])
    
    # Rescan the directory and foam files to reflect any translations
    out["dir_structure"] = scan_case_directory(write_dir)
    out["foamfiles"], out["input_omissions"] = read_case_inputs(
        write_dir, protected_inputs=canonical_input_protections(
            state.get('case_input_source_dir'), declared_startup_inputs(state['solver_operations'])))
    return out

def _initial_write_mode(state):
    """
    Initial write mode: Generate files from scratch
    """
    print("<input_writer mode=\"initial\">")
    
    config = state["config"]
    current_inputs, omitted = read_case_inputs(
        state['case_dir'], protected_inputs=canonical_input_protections(
            state.get('case_input_source_dir'), declared_startup_inputs(state['solver_operations'])))
    write_out = initial_write(
        case_dir=state["case_dir"],
        subtasks=state["subtasks"],
        user_requirement=state["user_requirement"]
        + f'\n<current_case_inputs>{format_case_inputs(current_inputs)}</current_case_inputs>'
        + f'\n<omitted_files>{omitted}</omitted_files>',
        tutorial_reference=state["tutorial_reference"],
        case_solver=state["case_solver"],
        allrun_reference=state.get("allrun_reference") or "",
        allrun_phase="solver",
        operations=state["solver_operations"],
        case_info=state.get("case_info", ""),
        openfoam_fork=generation_convention(config),
        generation_mode=getattr(config, "generation_mode", "sequential_dependency"),
        similar_case_advice=state.get("similar_case_advice"),
        reuse_generated_dir=getattr(config, "reuse_generated_dir", ""),
        llm_service=state.get("llm_service"),
        config=config,
    )
    pending = pending_file_creates(state['subtasks'], write_out['written_files'])
    if pending and not write_out.get('error_logs'):
        write_out['error_logs'] = unwritten_file_errors(
            safe_case_relative_path(t['folder_name'], t['file_name']).as_posix() for t in pending)
    if write_out.get('error_logs'):
        return {**write_out, **load_case_files(state)}

    print("</input_writer>")

    if uses_legacy_esi_translation(config):
        convert_case_to_esi_if_needed(state["case_dir"], config)
    
    # Rescan the directory and foam files to reflect any translations
    dir_structure = scan_case_directory(state["case_dir"])
    foamfiles, omitted = read_case_inputs(
        state["case_dir"], protected_inputs=canonical_input_protections(
            state.get('case_input_source_dir'), declared_startup_inputs(state['solver_operations'])))

    return {
        "dir_structure": dir_structure,
        "commands": [],
        "foamfiles": foamfiles,
        "written_files": write_out['written_files'],
        "updated_files": write_out['updated_files'],
        "input_omissions": omitted,
    }

