"""Shared input restoration and failed-input stopping for solver runners."""
from logger import print
import json
from time import monotonic
from utils import read_case_text

from .case_inputs import case_input_fingerprint, canonical_input_protections, dictionary_code
from .case_workspace import prepare_case_workspace
from .execution_logs import declared_startup_inputs, check_execution_outputs
from .review_history import ReviewHistory
from .stage_plan import stage_outcome
from .run_hpc import hpc_execution_outputs
from .case_paths import safe_case_path
from .visual_study import candidate_time_conflict


def solver_attempt_contract(config):
    """Describe full-workflow execution capabilities to the model reviewers."""
    return {
        'restart': 'fresh_from_canonical_initial_inputs',
        'previous_computed_times': 'removed_before_each_attempt',
        'continuation': 'Changing startFrom to latestTime alone cannot retain or resume previous computed states.',
        'wall_time_limit_seconds': config.max_time_limit,
    }


def _prepared_controls(case_dir):
    """Snapshot written clock and write controls before any solver script runs."""
    try:
        limit = 4096
        content = read_case_text(safe_case_path(case_dir, 'system', 'controlDict'), errors='replace', limit=limit)
    except (OSError, ValueError):
        return None
    text = '\n'.join(line.strip() for line in dictionary_code(content).splitlines() if line.strip())
    return {'excerpt': text, 'possibly_truncated': len(content.encode('utf-8')) >= limit}


def prepare_solver_attempt(state, runner):
    protected = canonical_input_protections(
        state.get('case_input_source_dir'), declared_startup_inputs(state['solver_operations']))
    outputs = hpc_execution_outputs('solver') if runner == 'hpc' else ['Allrun.out', 'Allrun.err']
    errors = check_execution_outputs(outputs, protected)
    if errors:
        # A rejected output declaration is not an established canonical input.
        current = {**state, 'case_input_source_dir': state.get('case_input_source_dir'),
                   'last_run_input_fingerprint': None}
        outcome = {'executed': False, 'error_logs': errors}
        return {**current, **record_solver_attempt(current, {
            **stage_outcome(current, 'solver', outcome),
            'error_logs': errors, 'solver_execution': outcome}, runner)}, True
    workspace = prepare_case_workspace(
        state['case_dir'], state.get('case_import_report_dir'), state.get('case_input_source_dir'),
        protected_inputs=declared_startup_inputs(state['solver_operations']))
    current = {**state, 'case_input_source_dir': str(workspace.source_dir) if workspace else None,
               'visual_review_report': None}
    fingerprint = case_input_fingerprint(
        current['case_dir'], protected_inputs=canonical_input_protections(
            current['case_input_source_dir'], declared_startup_inputs(current['solver_operations'])))
    current['last_run_input_fingerprint'] = fingerprint
    history = ReviewHistory(current['case_dir'], current.get('case_import_report_dir'))
    if fingerprint and any(
            entry.get('input_fingerprint') == fingerprint and entry['report']['action'] == 'repair'
            for entry in current.get('visual_review_history', [])):
        message = 'Visual repair revisited inputs already rejected by Visual Review; execution was not repeated.'
        return _skip_visual_attempt(current, history, 'visual_review_no_progress', 'revisited_visual_inputs', message)
    failed = current.get('failed_run_inputs') or {}
    if fingerprint and fingerprint in failed:
        message = 'Repair restored inputs that already failed in this workflow; execution was not repeated.'
        history.append('run_skipped', stage='solver', reason='revisited_failed_inputs',
                       input_fingerprint=fingerprint, runtime_loop=current.get('loop_count', 0))
        print(f'<runner>{message}</runner>')
        return {**current, 'workflow_status': 'failed', 'termination_reason': 'repair_made_no_progress',
                'workflow_message': message, 'error_logs': failed[fingerprint]}, True
    if workspace and current.get('visual_review_checkpoint'):
        conflict = candidate_time_conflict(current['case_dir'], workspace.source_dir, current.get('visual_review_study'))
        if conflict:
            current['solver_execution'] = {'executed': False, 'error_logs': []}
            return _skip_visual_attempt(current, history, 'visual_review_repair_unverified',
                                        'unreachable_measurement_times', conflict)
    history.append('run_started', stage='solver', runner=runner, input_fingerprint=fingerprint,
                   runtime_loop=current.get('loop_count', 0), prepared_control_dict=_prepared_controls(current['case_dir']))
    current['solver_attempt_started'] = monotonic()
    return current, False


def _skip_visual_attempt(state, history, termination, reason, message):
    report = dict(action='unresolved', summary=message, evidence=[], uncertainty='', repair=None, observation=None)
    history.append('run_skipped', stage='solver', reason=reason, input_fingerprint=state['last_run_input_fingerprint'],
                   detail=message)
    summary_path = safe_case_path(state['case_dir'], '.foamagent/visual-review', 'final.json')
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return {**state, 'workflow_status': 'partial_success', 'termination_reason': termination,
            'workflow_message': message, 'visual_review_report': report,
            'visual_review_reruns': max(0, state.get('visual_review_reruns', 0) - 1)}, True


def record_solver_attempt(state, result, runner):
    fingerprint = state['last_run_input_fingerprint']
    failed = dict(state.get('failed_run_inputs') or {})
    errors = result.get('error_logs') or []
    started = state.get('solver_attempt_started')
    if started is not None and result.get('solver_execution'):
        result = {**result, 'solver_execution': {**result['solver_execution'],
                                                  'attempt_seconds': monotonic() - started}}
    if fingerprint and errors and (result.get('solver_execution') or {}).get('executed'):
        failed[fingerprint] = errors
    ReviewHistory(state['case_dir'], state.get('case_import_report_dir')).append(
        'run_result', stage='solver', runner=runner, input_fingerprint=fingerprint,
        runtime_loop=state.get('loop_count', 0), job_id=result.get('job_id'), error_logs=errors,
        executed=bool((result.get('solver_execution') or {}).get('executed')),
        attempt_seconds=(result.get('solver_execution') or {}).get('attempt_seconds'))
    return {**result, 'case_input_source_dir': state['case_input_source_dir'],
            'failed_run_inputs': failed, 'last_run_input_fingerprint': fingerprint}
