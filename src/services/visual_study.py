"""Evidence and controlled experiments for Visual Review, independent of graph routing.

No benchmark data or acceptance thresholds enter this service. Snapshots belong to
completed native runs; comparisons read those snapshots and write only observations.
"""

from copy import deepcopy
import ast
import difflib
import math
import operator
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from utils import _time_directory_value, case_file_key, read_case_text, resolve_case_file

from .case_inputs import canonical_input_protections, case_input_digests, dictionary_code, dictionary_entries, read_case_inputs
from .case_paths import safe_case_path
from .execution_logs import declared_startup_inputs, execution_log_context
from .visual_checkpoint import checkpoint_path, save_visual_checkpoint, select_visual_checkpoint
from .visual_observation import (
    ComparisonAlignment, FieldComparison, ObservationPlot, ObservationRequest, compare_completed_fields,
)


class NumericalCheck(BaseModel):
    expression: str = Field(min_length=1, max_length=256,
        description="Scalar arithmetic using numeric literals, parentheses, +, -, *, / and ** only")
    basis: str = Field(min_length=1,
        description="Explain the physical relation and cite the input or observation sources of its operands")
    units: str = Field(min_length=1,
        description="Expected result units, or dimensionless; this annotation is not a tool-verified dimensional analysis")


def calculate_evidence(requests, evidence_prefix):
    """Evaluate bounded arithmetic, never Python code or a physical acceptance rule."""
    operations = {ast.Add: operator.add, ast.Sub: operator.sub,
                  ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}

    def evaluate(node, depth=0):
        if depth > 16:
            raise ValueError("Expression nesting limit exceeded")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand, depth + 1) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in operations:
            left, right = evaluate(node.left, depth + 1), evaluate(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(right) > 32:
                raise ValueError("Exponent magnitude limit exceeded")
            value = operations[type(node.op)](left, right)
        else:
            raise ValueError("Only numeric scalar arithmetic is supported")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError("Result must be finite, real and within the supported magnitude")
        return value

    records = []
    for index, request in enumerate(requests):
        record = {"evidence_id": f"{evidence_prefix}/calculation-{index:02d}",
                  **request.model_dump(),
                  "scope": "Computed arithmetic only. Operand provenance, physical relation and units remain claims to assess."}
        try:
            tree = ast.parse(request.expression, mode='eval')
            if sum(1 for _ in ast.walk(tree)) > 64:
                raise ValueError("Expression size limit exceeded")
            record['value'] = evaluate(tree.body)
        except (SyntaxError, ValueError, ArithmeticError) as error:
            record['error'] = str(error)
        records.append(record)
    return records


class EvidenceRecord(BaseModel):
    question: str = Field(min_length=1)
    hypotheses_and_predictions: list[str] = Field(min_length=1, max_length=6)
    supporting_evidence: list[str] = Field(default_factory=list, max_length=12,
        description="Observation IDs plus measured facts; explanations are not measurements")
    contradicting_evidence: list[str] = Field(default_factory=list, max_length=12)
    remaining_uncertainty: str
    next_action_rationale: str


class ExperimentMeasurements(BaseModel):
    """Run-independent measurements; the controller binds baseline and candidate."""
    question: str = Field(min_length=1)
    alignment: ComparisonAlignment | None = None
    plots: list[ObservationPlot] = Field(min_length=1, max_length=6)
    field_comparison: FieldComparison | None = None


class VerificationPlan(BaseModel):
    kind: Literal["grid_refinement", "time_refinement", "controlled_comparison"]
    question: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    prediction: str = Field(min_length=1)
    falsifying_observation: str = Field(min_length=1)
    controlled_change: str = Field(min_length=1,
        description="The change from the current baseline to this next candidate only; agree with the repair tasks and operation request")
    invariants: list[str] = Field(min_length=1, max_length=12)
    constraint_basis: str = Field(min_length=1,
        description="Explain compatibility with the original requirement, including fixed mesh/time/runtime limits")
    measurements: ExperimentMeasurements
    candidate_clock: Literal["fixed_step"] | None = Field(default=None,
        description="Use fixed_step only for a transient candidate with a standard double-precision OpenFOAM clock, literal fixed steps, and no operation that changes the clock or creates additional time folders. Otherwise use null.")

    @model_validator(mode="after")
    def reproducible_measurement(self):
        validate_comparison(self.measurements)
        return self


class ExperimentAssessment(BaseModel):
    interpretation: str = Field(min_length=1)
    supporting_evidence: list[str] = Field(max_length=12)
    contradicting_evidence: list[str] = Field(max_length=12)
    remaining_uncertainty: str
    selected_run: str = Field(description="Use current when continuing repairs; for a terminal decision, current or the pending experiment's baseline ID. Select the canonical result for this action, not a hypothetical fallback or an accuracy score")
    selection_reason: str = Field(min_length=1)


class GridAnalysisRequest(BaseModel):
    plot_index: int = Field(ge=0, description="Index of a volume_mean, volume_integral or volume_rms in the matched observation")
    dimension: Literal[1, 2, 3]
    systematic_family: bool = Field(description="True only with evidence of comparable systematic refinement; not arbitrary AMR cell counts")
    spatial_family_evidence: str = Field(min_length=1)
    temporal_and_iterative_controlled: bool = Field(
        description="True only if evidence shows temporal and iterative errors are controlled for this quantity")
    temporal_and_iterative_evidence: str = Field(min_length=1,
        description="Explain whether time and iteration errors are controlled; a claim here does not independently prove it")


def validate_comparison(request):
    if not request.plots and request.field_comparison is None:
        raise ValueError("A matched comparison requires physical measurements")
    implicit_time = request.alignment is not None and (
        request.alignment.basis == "steady_state" or request.alignment.time_window is not None)
    measurements = [*request.plots, request.field_comparison] if request.field_comparison else request.plots
    if implicit_time and any(item.time is not None for item in measurements):
        raise ValueError("Steady-state and time-window alignments require time=null for all measurements")
    if not implicit_time and any(item.time is None for item in measurements):
        raise ValueError("Matched comparisons require explicit physical times or a declared alignment")
    for plot in request.plots:
        if plot.kind in {"slice", "streamlines", "vectors"} and plot.origin is None:
            raise ValueError("Matched spatial views require an explicit physical origin")
        if plot.kind == "profile" and (plot.line_start is None or plot.line_end is None):
            raise ValueError("Matched profiles require physical endpoints")


def start_run(study, round_number, catalog, *, solver_seconds=None):
    study = deepcopy(study or {"runs": [], "experiments": [], "evidence": []})
    run_id = f"run-{round_number:03d}"
    if any(run['id'] == run_id for run in study['runs']):
        raise ValueError("Review round already registered")
    study['runs'].append({"id": run_id, "round": round_number, "catalog": catalog,
                          "checkpoint": None, "solver_attempt_seconds": solver_seconds})
    pending = study.get('pending')
    if pending is not None:
        study['experiments'][pending]['candidate'] = run_id
    return study, run_id


def retain_run(state, study, run_id):
    run = next(run for run in study['runs'] if run['id'] == run_id)
    if run['checkpoint'] is None:
        run['checkpoint'] = save_visual_checkpoint(state, run['round'])
    return run['checkpoint']


def study_context(study, current_id):
    experiments = []
    for experiment in study['experiments']:
        item = {key: value for key, value in experiment.items() if key != 'comparison'}
        if experiment.get('comparison'):
            item['comparison_evidence'] = [
                {key: artifact[key] for key in ('run_id', 'evidence_id', 'actual_time', 'value', 'cells',
                                                'sampled_volume', 'selected_cells') if key in artifact}
                for artifact in experiment['comparison']['artifacts']]
            item['comparison_error'] = experiment['comparison'].get('error')
            if 'field_comparison' in experiment['comparison']:
                item['matched_field_evidence'] = experiment['comparison']['field_comparison']
        experiments.append(item)
    return {"current_run_id": current_id,
            "completed_runs": [{"id": r['id'], "catalog": r['catalog'],
                                "solver_attempt_seconds": r.get('solver_attempt_seconds'),
                                "available": r['id'] == current_id or r['checkpoint'] is not None}
                               for r in study['runs']],
            "evidence_memory": study['evidence'], "experiments": experiments,
            "pending_experiment": study.get('pending')}


def schedule_experiment(study, current_id, plan, repair):
    allowed = sorted({case_file_key(task.file) for task in repair.target_files if task.task_action == 'write'})
    if repair.action == 'repair_mesh':
        allowed.append('Allmesh')
    elif repair.operations is not None:
        allowed.append('Allrun')
    study['experiments'].append({"baseline": current_id, "plan": plan.model_dump(),
                                 "candidate": None, "assessment": None, "declared_inputs": allowed})
    study['pending'] = len(study['experiments']) - 1


def validate_baseline_times(plan, catalog):
    """A rerun cannot supply an output missing from its saved baseline."""
    resolve_comparison_time(plan.measurements, {"baseline": catalog})


def resolve_comparison_time(measurements, catalogs):
    """Require exact saved times; resolve a declared window before reading fields."""
    times = {run_id: set(catalog.get('times', [])) for run_id, catalog in catalogs.items()}
    window = measurements.alignment.time_window if measurements.alignment else None
    if window is not None:
        low, high = window
        common = set.intersection(*times.values())
        shared = max((time for time in common if low <= time <= high), default=None)
        if shared is None:
            raise ValueError(f"No shared saved time in [{low:g}, {high:g}] for {', '.join(times)}")
        return shared
    required = _explicit_times(measurements)
    missing = {run_id: sorted(required - available) for run_id, available in times.items()
               if required - available}
    if missing:
        raise ValueError(f"Declared physical times are missing from the saved outputs: {missing}")
    return None


def _explicit_times(measurements):
    times = {plot.time for plot in measurements.plots}
    if measurements.field_comparison:
        times.add(measurements.field_comparison.time)
    return times - {None}


def candidate_time_conflict(case_dir, input_dir, study):
    """Find necessary time conflicts for a declared fixed clock using written inputs.

    This checks reachability, including an allowance for time-name rounding. Write
    intervals and retained output are verified from actual saved results.
    """
    study = study or {}
    pending = study.get('pending')
    if pending is None:
        return None
    experiment = study['experiments'][pending]
    plan = experiment['plan']
    if plan.get('candidate_clock') != 'fixed_step':
        return None
    measurements = ExperimentMeasurements.model_validate(plan['measurements'])
    alignment = measurements.alignment
    if alignment and alignment.basis == 'steady_state':
        return None
    try:
        contents = read_case_text(safe_case_path(case_dir, 'system', 'controlDict'), limit=64_000)
        code = dictionary_code(contents)
        if len(contents) >= 64_000 or '#' in code or '$' in code:
            return None
        controls = {}
        for key, lo, hi in dictionary_entries(code):
            if hi is None or key[0] in controls:
                return None
            controls[key[0]] = code[lo:hi].strip().removesuffix(';').strip()
        if (controls.get('startFrom') != 'startTime' or controls.get('stopAt', 'endTime') != 'endTime'
                or controls.get('adjustTimeStep') not in {'no', 'false', 'off'}
                or controls.get('writeControl') not in {'timeStep', 'runTime'}
                or ''.join(controls.get('functions', '{}').split()) != '{}'
                or ''.join(controls.get('libs', '()').split()) != '()'):
            return None
        start, end, step = (float(controls[key]) for key in ('startTime', 'endTime', 'deltaT'))
        precision = int(controls.get('timePrecision', '6'))
        time_format = controls.get('timeFormat', 'general')
        if not (0 <= start <= end and step > 0 and math.isfinite(end + step)
                and 1 <= precision <= 17 and time_format in {'general', 'scientific', 'fixed'}):
            return None
        scale = end + step
        steps = (end - start) / step + 2
        # A full least-significant digit and a conservative addition-error bound.
        exponent = 0 if time_format == 'fixed' else math.floor(math.log10(scale)) + 1
        tolerance = 10.0 ** (exponent - precision) + 8 * steps * math.ulp(scale)
        if not math.isfinite(tolerance):
            return None
        initial = {_time_directory_value(path.name) for path in Path(input_dir).iterdir() if path.is_dir()}
    except (OSError, ValueError, KeyError, OverflowError):
        return None  # Includes, custom clocks and unreadable controls provide no forecast.

    def reachable(time):
        if time in initial:
            return True
        if not start - tolerance <= time <= scale + tolerance:
            return False
        offset = (time - start) / step
        if not math.isfinite(offset):
            return True  # An unresolved numerical bound cannot rule out the measurement.
        nearest_step = round(offset)
        return abs(time - (start + nearest_step * step)) <= tolerance

    clock = f'startTime={start:g}, endTime={end:g}, deltaT={step:g}'
    window = alignment.time_window if alignment else None
    if window is not None:
        baseline = next(run['catalog']['times'] for run in study['runs'] if run['id'] == experiment['baseline'])
        low, high = window
        if not any(low <= time <= high and reachable(time) for time in baseline):
            return f'No baseline output in [{low:g}, {high:g}] is reachable on the candidate fixed-step clock ({clock}).'
    else:
        missing = sorted(time for time in _explicit_times(measurements) if not reachable(time))
        if missing:
            return f'Required saved times {missing} are unreachable on the candidate fixed-step clock ({clock}).'
    return None


def validate_experiment_selection(study, current_id, assessment, *, action):
    """Validate a proposed selection before touching either saved result."""
    pending = study.get('pending')
    if pending is None:
        if assessment is not None:
            raise ValueError("No pending experiment to assess")
        return None
    experiment = study['experiments'][pending]
    if assessment is None:
        raise ValueError("Assess the pending experiment before selecting a result or making another change")
    selected = current_id if assessment.selected_run == 'current' else assessment.selected_run
    if selected not in {current_id, experiment['baseline']}:
        raise ValueError("Select the current candidate or this experiment's baseline")
    if selected == current_id or action == "pass":
        check = experiment.get('input_check') or {}
        if not check.get('passed'):
            raise ValueError("Trial inputs do not establish the declared controlled comparison: "
                             + "; ".join(check.get('issues', [])))
        comparison = experiment.get('comparison') or {}
        runs = comparison.get('runs', [])
        expected = len(experiment['plan']['measurements']['plots'])
        field = comparison.get('field_comparison')
        if (comparison.get('error') or [run['run_id'] for run in runs] != [experiment['baseline'], current_id]
                or any(len(run['artifacts']) != expected for run in runs)
                or (experiment['plan']['measurements'].get('field_comparison')
                    and not (field and field.get('complete_support')))):
            raise ValueError("The declared measurements need complete paired evidence before passing or selecting the candidate")
    if selected != current_id and action == "repair":
        raise ValueError("Retaining the baseline ends this experiment; do not repair a different run using candidate evidence")
    return selected


def assess_experiment(state, study, current_id, assessment, *, action):
    selected = validate_experiment_selection(study, current_id, assessment, action=action)
    if selected is None:
        return {}
    experiment = study['experiments'][study['pending']]
    updates = {}
    if selected != current_id:
        retain_run(state, study, current_id)
        baseline = next(r for r in study['runs'] if r['id'] == selected)
        restored = select_visual_checkpoint(state, baseline['checkpoint'])
        updates = {key: restored[key] for key in baseline['checkpoint']['state']}
    experiment['assessment'] = assessment.model_dump()
    experiment['selected_run'] = selected
    study['pending'] = None
    return updates


def abandon_experiment(state, study, current_id):
    """Unassessed verification candidates never silently replace their baseline."""
    if study.get('pending') is None:
        return {}
    return assess_experiment(state, study, current_id, ExperimentAssessment(
        interpretation="Verification could not be concluded", supporting_evidence=[],
        contradicting_evidence=[], remaining_uncertainty="No valid completed assessment",
        selected_run=study['experiments'][study['pending']]['baseline'],
        selection_reason="Retain baseline; preserve the completed candidate for inspection"), action="unresolved")


def changed_inputs(baseline, current, protected=()):
    """Expose actual bounded input differences, not just the proposed edit."""
    def read(path):
        files, omitted = read_case_inputs(str(path), protected_inputs=protected)
        return {str(Path(f.folder_name) / f.file_name): f.content for f in files.list_foamfile}, omitted
    before, missing_before = read(baseline)
    after, missing_after = read(current)
    changes = []
    for name in sorted(before.keys() | after.keys()):
        if before.get(name) != after.get(name):
            diff = ''.join(difflib.unified_diff(before.get(name, '').splitlines(True),
                after.get(name, '').splitlines(True), fromfile=f'baseline/{name}', tofile=f'candidate/{name}'))
            changes.append({"path": name, "diff": diff[:4000], "truncated": len(diff) > 4000})
    return {"changes": changes[:32], "truncated": len(changes) > 32,
            "omitted_baseline": missing_before, "omitted_candidate": missing_after,
            "scope": "Bounded native inputs, not a complete mesh or binary-asset comparison. Inspect catalogs and geometry as well."}


_CLOCK_CONTROLS = {"deltaT", "adjustTimeStep", "maxDeltaT", "maxCo", "maxAlphaCo"}
_WRITE_CONTROLS = {"writeControl", "writeInterval", "purgeWrite", "timeFormat", "timePrecision"}


def _clock_values(root):
    file = resolve_case_file(safe_case_path(root, 'system', 'controlDict'))
    code = dictionary_code(read_case_text(file, limit=64_000))
    if len(code) >= 64_000 or '#' in code or '$' in code:
        raise ValueError("Cannot establish unchanged non-clock controls from a dynamic controlDict")
    values = {}
    for key, start, end in dictionary_entries(code):
        if end is None or key[0] in values:
            raise ValueError("Ambiguous entries in controlDict")
        values[key[0]] = tuple(re.findall(r'"(?:\\.|[^"\\])*"|[{}();\[\]]|[^\s{}();\[\]"]+', code[start:end]))
    return values


def check_experiment_inputs(state, baseline, experiment, protected):
    """Check complete input deltas in the canonical and executed case trees."""
    checkpoint = checkpoint_path(state, baseline['checkpoint'])
    current = Path(state['case_dir']).resolve()
    pairs = [("executed", checkpoint / 'result', current)]
    source = state.get('case_input_source_dir')
    if source:
        pairs.insert(0, ("canonical", checkpoint / 'inputs', source))

    allowed = set(experiment['declared_inputs'])
    kind = experiment['plan']['kind']
    previous = baseline['checkpoint']['state']
    solver_files = set(map(case_file_key, declared_startup_inputs(
        [*(previous.get('solver_operations') or []), *state['solver_operations']])))
    mesh_files = set(map(case_file_key, declared_startup_inputs(previous.get('mesh_operations') or [])))
    mesh_files.update({'Allmesh', 'system/blockMeshDict', 'generate_mesh.py', 'geometry.msh'})
    active_meshes = []
    if kind == 'grid_refinement':
        mesh_info = state.get('mesh_info') or {}
        for info in mesh_info.get('regions', {"": mesh_info}).values():
            directory = info.get('poly_mesh_path')
            if directory:
                path = Path(directory)
                active_meshes.append(path.relative_to(current) if path.is_absolute() else path)
        allowed &= mesh_files - solver_files
    elif kind == 'time_refinement':
        allowed &= {'system/controlDict'}

    issues, differences, all_changes = [], {}, set()
    keep = canonical_input_protections(source, protected)
    if (checkpoint / 'inputs').is_dir():
        keep = canonical_input_protections(checkpoint / 'inputs', keep)
    if kind in {'grid_refinement', 'time_refinement'}:
        before_program = [(op['executor'], op['command']) for op in previous.get('solver_operations') or []]
        after_program = [(op['executor'], op['command']) for op in state['solver_operations']]
        if before_program != after_program:
            issues.append("Solver program changed during a numerical refinement")
    for name, before, after in pairs:
        before_files, before_omitted = case_input_digests(before, protected_inputs=keep)
        after_files, after_omitted = case_input_digests(after, protected_inputs=keep)
        unknown = sorted(before_omitted.keys() | after_omitted.keys())
        if unknown:
            issues.append(f"{name} inputs could not be compared: {', '.join(unknown[:12])}")
        changed = {case_file_key(path) for path in before_files.keys() | after_files.keys()
                   if before_files.get(path) != after_files.get(path)}
        differences[name] = sorted(changed)
        all_changes.update(changed)
        unexpected = sorted(path for path in changed - allowed
                            if not any(Path(path).is_relative_to(mesh) for mesh in active_meshes))
        if unexpected:
            issues.append(f"{name} inputs changed outside the trial: {', '.join(unexpected[:12])}")
        if kind == 'time_refinement' and 'system/controlDict' in changed:
            try:
                left, right = _clock_values(before), _clock_values(after)
                keys = {key for key in left.keys() | right.keys() if left.get(key) != right.get(key)}
                if keys - _CLOCK_CONTROLS - _WRITE_CONTROLS:
                    issues.append(f"{name} non-clock controls changed: {', '.join(sorted(keys - _CLOCK_CONTROLS - _WRITE_CONTROLS))}")
                if not keys & _CLOCK_CONTROLS:
                    issues.append(f"{name} clock did not change")
            except (OSError, ValueError) as error:
                issues.append(str(error))
    if not all_changes:
        issues.append("No changed inputs were observed")
    if kind == 'grid_refinement' and not any(
            Path(path).is_relative_to(mesh) for path in all_changes for mesh in active_meshes):
        issues.append("No change in the delivered mesh was observed")
    return {"passed": not issues, "issues": issues, "changed_paths": differences}


def _expanded_plot_scales(request, pinned, comparisons):
    """Expand automatic baseline scales only where a comparable view clips data."""
    expanded = {}
    for index, (requested, used) in enumerate(zip(request.plots, pinned.plots)):
        if requested.color_limits is not None or used.color_limits is None:
            continue
        ranges = [run['artifacts'][index].get('plotted_range') for run in comparisons]
        if any(not r or r.get('min') is None or r.get('max') is None for r in ranges):
            continue
        low, high = used.color_limits
        limits = [min(low, *(r['min'] for r in ranges)), max(high, *(r['max'] for r in ranges))]
        if limits != used.color_limits:
            expanded[index] = limits
    return expanded


def observe_runs(state, study, current_id, request, relative_dir, observer, **kwargs):
    """Use one measurement definition for all selected completed runs."""
    ids = [current_id if item == 'current' else item for item in request.run_ids] or [current_id]
    if len(set(ids)) != len(ids):
        raise ValueError("Comparison run IDs must be unique")
    runs = {r['id']: r for r in study['runs']}
    if any(item not in runs for item in ids):
        raise ValueError("Unknown completed run ID")
    if request.field_comparison is not None and len(ids) < 2:
        raise ValueError("Field comparison requires at least two completed runs")
    alignment = request.alignment.model_dump() if request.alignment else {"basis": "physical_time"}
    resolved = None
    if request.run_ids:
        validate_comparison(request)
        try:
            resolved = resolve_comparison_time(request, {item: runs[item]['catalog'] for item in ids})
        except ValueError as error:
            return {"artifacts": [], "runs": [], "error": str(error), "alignment": alignment}
    pinned = request.model_copy(deep=True)
    pinned.run_ids = []
    pinned.alignment = None
    pinned.field_comparison = None
    field_request = request.field_comparison
    if resolved is not None:
        for spec in pinned.plots:
            spec.time = resolved
        if field_request is not None:
            field_request = field_request.model_copy(update={"time": resolved})
    def render(run_id, source, plan, destination):
        arguments = dict(kwargs)
        if run_id != current_id:
            arguments['result_source'] = source
        observed = observer(state['case_dir'], plan, destination, **arguments)
        records = observed.get('artifacts', [])
        for i, artifact in enumerate(records):
            artifact.update(run_id=run_id, evidence_id=f'{destination}/plot-{i:02d}')
        return {"run_id": run_id, "artifacts": records, "error": observed.get('error')}

    comparisons, errors, sources = [], [], []
    for index, run_id in enumerate(ids):
        source = state['case_dir'] if run_id == current_id else str(checkpoint_path(state, runs[run_id]['checkpoint']) / 'result')
        sources.append((run_id, source))
        comparison = render(run_id, source, pinned, f'{relative_dir}/{run_id}')
        records = comparison['artifacts']
        if request.alignment is not None and request.alignment.basis == "steady_state":
            comparison['native_completion_evidence'] = execution_log_context(source)
        comparisons.append(comparison)
        if comparison['error']:
            errors.append({"run_id": run_id, "error": comparison['error']})
        if index == 0 and len(ids) > 1:
            if len(records) != len(pinned.plots):
                break  # No unpaired fallback with different automatic scales.
            for spec, record in zip(pinned.plots, records):
                if record.get('camera'):
                    spec.camera_position, spec.focal_point, spec.view_up = record['camera']
                if spec.color_limits is None and record.get('color_limits'):
                    spec.color_limits = record['color_limits']
    expanded = {}
    if len(comparisons) == len(ids) > 1 and not errors and all(len(c['artifacts']) == len(pinned.plots) for c in comparisons):
        expanded = _expanded_plot_scales(request, pinned, comparisons)
    if expanded:
        plan = pinned.model_copy(update={'plots': [pinned.plots[index].model_copy(update={'color_limits': limits})
                                                    for index, limits in expanded.items()]})
        aligned = [render(run_id, source, plan, f'{relative_dir}/{run_id}/matched-scales') for run_id, source in sources]
        for rerendered in aligned:
            if rerendered['error'] or len(rerendered['artifacts']) != len(expanded):
                errors.append({'run_id': rerendered['run_id'], 'error': rerendered['error'] or 'Missing aligned view'})
        if errors:
            expanded = {}
        else:
            for comparison, rerendered in zip(comparisons, aligned):
                for index, artifact in zip(expanded, rerendered['artifacts']):
                    comparison['artifacts'][index] = artifact
    field_evidence = {}
    if field_request is not None and len(sources) == len(ids):
        measured = compare_completed_fields(state['case_dir'], sources, field_request)
        if measured.get('error'):
            errors.append({"field_comparison": measured['error']})
        field_evidence['field_comparison'] = {**measured, "request": field_request.model_dump(),
                                             "evidence_id": f'{relative_dir}/field-comparison'}
    artifacts = [artifact for comparison in comparisons for artifact in comparison['artifacts']]
    return {"artifacts": artifacts, "runs": comparisons, "error": errors or None, **field_evidence,
            "alignment": alignment, "resolved_time": resolved,
            "expanded_plot_scales": expanded,
            "comparison_basis": "Same physical request and baseline camera. Automatic scales span the matched views. Explicit limits may clip. Profile cell IDs are run-local."}


def grid_convergence(observed, request, *, experiments=()):
    """Conditional three-grid estimate from tool measurements, never model values.

    Only equal-ratio, monotonic, systematic refinement is estimated. Other patterns
    remain sensitivity evidence. No numerical value here is an acceptance verdict.
    """
    result = {"status": "sensitivity_only", "assumptions": request.model_dump(),
              "alignment": observed.get('alignment', {"basis": "physical_time"}),
              "levels": [], "limitations": "Systematic refinement and control of temporal/iterative error require separate evidence. Three points alone do not prove the asymptotic regime."}
    if observed.get('error'):
        return {**result, "reason": "Incomplete matched observations"}
    for run in observed.get('runs', []):
        records = run['artifacts']
        if request.plot_index >= len(records):
            return {**result, "reason": "Missing requested scalar measurement"}
        record = records[request.plot_index]
        if not all(key in record for key in ('value', 'cells', 'domain_volume', 'region_bounds')):
            return {**result, "reason": "Use a measured volume_mean, volume_integral or volume_rms"}
        result['levels'].append({"run_id": run['run_id'], "value": record['value'],
            "cells": record['cells'], "volume": record['domain_volume'],
            "bounds": record['region_bounds'], "time": record['actual_time'],
            "sampled_volume": record.get('sampled_volume', record['domain_volume']),
            "volume_selection": (record.get('request') or {}).get('volume_selection'),
            "evidence_id": record['evidence_id']})
    levels = sorted(result['levels'], key=lambda level: level['cells'])
    if len(levels) < 2:
        return {**result, "reason": "At least two measured levels are needed"}
    result['successive_absolute_changes'] = [abs(b['value'] - a['value']) for a, b in zip(levels, levels[1:])]
    if not request.systematic_family or len(levels) != 3:
        return {**result, "reason": "Conditional order estimation requires three systematic levels"}
    if not request.temporal_and_iterative_controlled:
        return {**result, "reason": "Temporal and iterative errors have not been controlled"}
    verified_pairs = {frozenset((trial['baseline'], trial['candidate'])) for trial in experiments
                      if trial['plan']['kind'] == 'grid_refinement' and trial.get('input_check', {}).get('passed')}
    ids = {level['run_id'] for level in levels}
    if sum(pair <= ids for pair in verified_pairs) < 2:
        return {**result, "reason": "These levels do not share verified grid-only input changes"}
    if any(not math.isfinite(x['value']) or x['cells'] <= 0 or x['volume'] <= 0 for x in levels):
        return {**result, "reason": "Invalid measured values or mesh sizes"}
    steady = result['alignment']['basis'] == "steady_state"
    if any((not steady and x['time'] != levels[0]['time']) or x['bounds'] != levels[0]['bounds'] or
           not math.isclose(x['volume'], levels[0]['volume'], rel_tol=1e-6) for x in levels[1:]):
        return {**result, "reason": "Physical time or measured domain differs"}
    if any(x['volume_selection'] is not None or
           not math.isclose(x['sampled_volume'], x['volume'], rel_tol=1e-6) for x in levels):
        return {**result, "reason": "Conditional order estimation requires matched whole-region measurements; cell-selected support can change with the grid"}
    r_coarse = (levels[1]['cells'] / levels[0]['cells']) ** (1 / request.dimension)
    r_fine = (levels[2]['cells'] / levels[1]['cells']) ** (1 / request.dimension)
    result['effective_refinement_ratios'] = [r_coarse, r_fine]
    if min(r_coarse, r_fine) < 1.1 or not math.isclose(r_coarse, r_fine, rel_tol=0.01):
        return {**result, "reason": "This estimator requires separated, approximately equal refinement ratios"}
    coarse, medium, fine = [x['value'] for x in levels]
    d_coarse, d_fine = coarse - medium, medium - fine
    if d_coarse * d_fine <= 0 or abs(d_coarse) <= abs(d_fine):
        return {**result, "reason": "Constant, oscillatory, or non-decreasing differences do not establish this convergence model"}
    order = math.log(abs(d_coarse / d_fine)) / math.log(r_fine)
    correction = (fine - medium) / math.expm1(order * math.log(r_fine))
    uncertainty = 1.25 * abs(correction)
    return {**result, "status": "conditional_estimate", "observed_order": order,
            "extrapolated_value": fine + correction, "fine_grid_absolute_gci": uncertainty,
            "fine_grid_relative_gci": uncertainty / abs(fine) if abs(fine) > 1e-12 * max(abs(coarse), abs(medium), abs(fine)) else None,
            "safety_factor": 1.25}
