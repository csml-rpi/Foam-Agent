"""Retain a completed simulation while testing a visual correction."""

import json
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile

from logger import active_log_paths, print
from .case_paths import safe_case_path
from .case_workspace import CaseWorkspace
from .result_delivery import publish_result
from .review_history import ReviewHistory


def _copy_case(source, destination):
    source = Path(source).resolve()
    active = {path.resolve() for path in active_log_paths()}
    def ignore(directory, names):
        return [name for name in names if
                Path(directory) == source and name == '.foamagent'
                or (Path(directory) / name).resolve() in active]
    shutil.copytree(source, destination, symlinks=True, ignore=ignore)


def save_visual_checkpoint(state, round_number):
    """Retain a complete run once, including its matching canonical inputs."""
    root = safe_case_path(state['case_dir'], '.foamagent/visual-review/runs', f'run-{round_number:03d}')
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise ValueError(f"Completed run already exists: {root.name}")
    with tempfile.TemporaryDirectory(prefix='.checkpoint-', dir=root.parent) as temporary:
        staging = Path(temporary) / 'new'
        _copy_case(state['case_dir'], staging / 'result')
        source = state.get('case_input_source_dir')
        if source:
            shutil.copytree(source, staging / 'inputs', symlinks=True)
        retained = deepcopy({key: state.get(key) for key in (
            'solver_execution', 'solver_operations', 'mesh_operations', 'mesh_info',
            'mesh_boundary_plan', 'last_run_input_fingerprint', 'case_input_source_dir',
            'job_id', 'cluster_info', 'slurm_script_path')})
        record = {'directory': str(root), 'round': round_number, 'state': retained}
        (staging / 'checkpoint.json').write_text(json.dumps(record, indent=2, default=str), encoding='utf-8')
        staging.rename(root)
    return record


def checkpoint_path(state, checkpoint):
    root = safe_case_path(state['case_dir'], '.foamagent/visual-review/runs',
                          f"run-{checkpoint['round']:03d}")
    if str(root) != checkpoint['directory'] or not (root / 'result').is_dir():
        raise ValueError('Invalid completed-run snapshot')
    return root


def _unconfirmed_writer(state):
    return (state.get('termination_reason') in {'hpc_submission_unconfirmed', 'hpc_job_state_unconfirmed'}
            or any(job.get('writer_stopped') is False
                   for key in ('mesh_jobs', 'solver_jobs') for job in state.get(key) or []))


def select_visual_checkpoint(state, checkpoint):
    """Stage a reviewed result and its inputs before replacing the live pair."""
    if _unconfirmed_writer(state):
        raise ValueError('Cannot select a result while remote job termination is unconfirmed')
    root = checkpoint_path(state, checkpoint)
    retained = deepcopy(checkpoint['state'])
    case = Path(state['case_dir']).resolve()
    source_dir = retained.get('case_input_source_dir')
    source = CaseWorkspace(str(case), source_dir).source_dir if source_dir else None
    protected = {'.foamagent'}
    protected.update(path.name for path in active_log_paths() if path.parent.resolve() == case)
    with ExitStack() as cleanup:
        staging = Path(tempfile.mkdtemp(prefix='.visual-restore-', dir=case))
        cleanup.callback(shutil.rmtree, staging, ignore_errors=True)
        staged_result, previous_result = staging / 'result', staging / 'previous'
        shutil.copytree(root / 'result', staged_result, symlinks=True)
        previous_result.mkdir()
        outgoing = [(entry, previous_result / entry.name) for entry in case.iterdir()
                    if entry != staging and entry.name not in protected]
        incoming = [(entry, case / entry.name) for entry in staged_result.iterdir()
                    if entry.name not in protected]
        recovery_dirs = [staging]
        if source is not None:
            # Imported cases can keep canonical inputs on a separate filesystem.
            inputs = Path(tempfile.mkdtemp(prefix='.visual-restore-', dir=source.parent))
            cleanup.callback(shutil.rmtree, inputs, ignore_errors=True)
            shutil.copytree(root / 'inputs', inputs / 'new', symlinks=True)
            outgoing.append((source, inputs / 'previous'))
            incoming.append((inputs / 'new', source))
            recovery_dirs.append(inputs)

        moved = []
        try:
            for origin, destination in [*outgoing, *incoming]:
                origin.rename(destination)
                moved.append((origin, destination))
        except BaseException:
            try:
                for origin, destination in reversed(moved):
                    destination.rename(origin)
            except OSError as error:
                cleanup.pop_all()  # Keep the original files available for recovery.
                paths = ', '.join(str(path) for path in recovery_dirs)
                raise OSError(f'Could not undo the result switch; recovery files are in {paths}: {error}') from error
            raise
    return {**state, **retained}


def restore_visual_checkpoint(state):
    """A failed correction leaves a diagnosed, unresolved prior completed result."""
    checkpoint = state.get('visual_review_checkpoint')
    if _unconfirmed_writer(state):
        return state  # An unconfirmed remote job may still be writing this case.
    reason = state.get('termination_reason')
    if not checkpoint or reason == 'visual_review_restore_failed':
        return state
    if not (state.get('workflow_status') == 'failed' or state.get('error_logs')
            or (state.get('solver_execution') or {}).get('error_logs')
            or reason in {'visual_review_no_progress', 'visual_review_repair_unverified'}):
        return state
    history = ReviewHistory(state['case_dir'], state.get('case_import_report_dir'))
    failure = {key: state.get(key) for key in ('workflow_status', 'termination_reason',
                                               'workflow_message', 'error_logs', 'solver_execution')}
    try:
        root = checkpoint_path(state, checkpoint)
        # Preserve the failed candidate and native logs before restoring delivery.
        archive = Path(tempfile.mkdtemp(prefix='failed-repair-', dir=root.parent))
        _copy_case(state['case_dir'], archive / 'result')
        if state.get('case_input_source_dir'):
            shutil.copytree(state['case_input_source_dir'], archive / 'inputs', symlinks=True)
        (archive / 'failure.json').write_text(json.dumps(failure, indent=2, default=str), encoding='utf-8')
        restored = select_visual_checkpoint(state, checkpoint)
        publish_result(restored, f"run-{checkpoint['round']:03d}", review_status="unresolved")
        case = Path(state['case_dir'])
        message = 'The visual correction did not produce a verified replacement; the previous completed result was restored.'
        if reason == 'visual_review_repair_unverified' and failure['workflow_message']:
            message = f"{failure['workflow_message']} The previous completed result was restored."
        report = {**(state.get('visual_review_report') or {}), 'action': 'unresolved',
                  'summary': message, 'repair': None, 'uncertainty': json.dumps(failure, ensure_ascii=False, default=str),
                  'retained_result_round': checkpoint['round'], 'selected_run': f"run-{checkpoint['round']:03d}",
                  'failed_candidate': str(archive)}
        safe_case_path(case, '.foamagent/visual-review', 'final.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        history.append('visual_repair_rolled_back', stage='solver', report=report, failure=failure)
        study = deepcopy(state.get('visual_review_study'))
        if study is not None and study.get('pending') is not None:
            experiment = study['experiments'][study['pending']]
            experiment.update(failure=failure, failed_candidate=str(archive),
                              selected_run=report['selected_run'])
            study['pending'] = None
            safe_case_path(case, '.foamagent/visual-review', 'study.json').write_text(
                json.dumps(study, indent=2, default=str), encoding='utf-8')
        return {**restored, 'error_logs': [], 'workflow_status': 'partial_success',
                'termination_reason': 'visual_review_repair_failed', 'workflow_message': message,
                'visual_review_report': report, 'visual_review_study': study, 'visual_review_checkpoint': None}
    except (OSError, ValueError) as error:
        history.append('visual_rollback_failed', stage='solver', error=str(error))
        errors = [{'file': 'visual_review', 'error_content': str(error)}]
        return {**state, 'workflow_status': 'failed', 'termination_reason': 'visual_review_restore_failed',
                'solver_execution': {'executed': False, 'error_logs': errors}, 'error_logs': errors,
                'workflow_message': f'Visual correction failed; restoring the completed result also failed: {error}'}


def restore_interrupted_visual_trial(state, error):
    """Use the last graph state when a node or route cannot return an update."""
    if not state.get('visual_review_checkpoint'):
        return None
    failed = {**state, 'workflow_status': 'failed',
              'termination_reason': 'hpc_job_state_unconfirmed' if _unconfirmed_writer(state) else 'visual_trial_interrupted',
              'error_logs': [{'file': 'workflow', 'error_content': f'{type(error).__name__}: {error}'}]}
    try:
        return restore_visual_checkpoint(failed)
    except Exception as restore_error:
        print(f'<visual_restore_error>{restore_error}</visual_restore_error>')
        return {**failed, 'termination_reason': 'visual_review_restore_failed'}
