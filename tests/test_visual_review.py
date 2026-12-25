"""User-visible visual assessment, repair, and image transport workflows."""
# ruff: noqa: E402 -- Local modules require the source-path bootstrap below.

import gzip
import importlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from config import Config
from main import initialize_state, workflow_exit_code
from services import visual_review as review


def _step(action, **payload):
    payload.setdefault('required_verification', None)
    if action == 'unresolved':
        payload.setdefault('unresolved_reason', 'no_supported_resolution')
    return dict(action=action, summary="Observed the current result", evidence=["Current field image"],
                uncertainty="Available measurements cannot distinguish the remaining causes." if action == "unresolved" else "",
                observation=None, repair=None, **payload)


def _inspect():
    step = _step("inspect")
    step["observation"] = dict(question="Does the field match the requested problem?", plots=[dict(
        kind="slice", field="U", time=None, region=None, component=0,
        normal=[0, 0, 1], view="xy", description="Midplane velocity")])
    return step


def _repair(stage="solver"):
    step = _step("repair")
    step["repair"] = dict(action="repair_mesh" if stage == "mesh" else "repair_solver",
                          diagnosis="The current input contradicts the requirement", evidence=["Image and input"],
                          reason="Correct the demonstrated discrepancy", operations=None,
                          operation_request="Correct the requested domain" if stage == "mesh" else None,
                          target_files=[dict(file="system/blockMeshDict" if stage == "mesh" else "0/U",
                                             stage=stage, changes="Restore the requested physical input")])
    return step


@pytest.fixture
def visual_case(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("Offline visual review must not contact a model endpoint")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    (tmp_path / "0").mkdir()
    (tmp_path / "0/U").write_text("original input")
    (tmp_path / "system").mkdir()
    (tmp_path / "system/controlDict").write_text("application icoFoam;")
    monkeypatch.setattr(review, "result_catalog", lambda _: dict(times=[0, 1], regions={}))

    def observe(case_dir, request, relative_dir, **kwargs):
        if not request.plots:
            return dict(error=None, artifacts=[])
        directory = Path(case_dir) / relative_dir
        directory.mkdir(parents=True)
        path = directory / "plot-00.png"
        Image.new("RGB", (32, 32), "red").save(path)
        return dict(error=None, artifacts=[dict(output_path=str(path), request=request.plots[0].model_dump(),
                                                actual_time=1)])

    monkeypatch.setattr(review, "observe_results", observe)
    state = initialize_state("Preserve this original physical problem", Config(execution_mode="fast"),
                             requires_visualization=False)
    state.update(case_dir=str(tmp_path), solver_operations=[], case_solver="icoFoam",
                 solver_execution=dict(executed=True, error_logs=[]), error_logs=[],
                 workflow_status="reviewing")
    return state


def _respond(schema, context, response):
    evidence = response.get('evidence', [])
    if 'Current field image' in evidence:
        selected = (response.get('experiment_assessment') or {}).get('selected_run')
        run = context['current_run_id'] if selected in (None, 'current') else selected
        matches = [key for key, owner in context['available_evidence_ids'].items() if owner == run]
        if matches:
            response = {**response, 'evidence': [matches[0] if key == 'Current field image' else key for key in evidence]}
    return schema.model_validate(response)


def _responses(state, sequence, audits=None):
    responses = iter(sequence)
    audited_responses = iter(audits) if audits is not None else None
    calls = []
    def invoke(prompt, system, *, pydantic_obj, image_paths):
        context = json.loads(prompt)
        calls.append(dict(context=context, images=list(image_paths), system=system))
        if "proposed_conclusion" in context:
            response = next(audited_responses) if audited_responses is not None else context["proposed_conclusion"]
        else:
            response = next(responses)
        return _respond(pydantic_obj, context, response)
    state["llm_service"] = SimpleNamespace(invoke=invoke)
    return calls


def test_graph_observes_repairs_reruns_and_accepts_current_images(visual_case, monkeypatch):
    """A visual correction follows the shared writer/runner graph and is inspected afresh."""
    app = importlib.import_module("main")
    state = visual_case
    calls = _responses(state, [_inspect(), _repair(), _inspect(), _step("pass")])
    requirement = state["user_requirement"]
    monkeypatch.setattr(app, "preparation_node", lambda _: {})
    monkeypatch.setattr(app, "meshing_planner_node", lambda _: dict(mesh_type="standard_mesh"))
    monkeypatch.setattr(app, "standard_meshing_node", lambda _: dict(error_logs=[], mesh_info={}))
    monkeypatch.setattr(app, "solver_planner_node", lambda _: dict(solver_planned=True))
    runs = []

    def writer(current):
        if current.get("repair_source") == "visual_review":
            assert current["rewrite_plan"]["target_files"][0]["file"] == "0/U"
            assert not current["error_logs"]
            (Path(current["case_dir"]) / "0/U").write_text("corrected input")
        return dict(error_logs=[], rewrite_plan=None)

    def runner(current):
        runs.append((Path(current["case_dir"]) / "0/U").read_text())
        return dict(solver_execution=dict(executed=True, error_logs=[]), error_logs=[], workflow_status="reviewing")

    monkeypatch.setattr(app, "input_writer_node", writer)
    monkeypatch.setattr(app, "local_runner_node", runner)
    state.update(requires_hpc=False)
    result = app.create_foam_agent_graph().compile().invoke(state)
    assert runs == ["original input", "corrected input"]
    assert result["user_requirement"] == requirement
    assert result["visual_review_reruns"] == 1 and result["loop_count"] == 0
    assert result["workflow_status"] == "success" and workflow_exit_code(result) == 0
    assert len(result["visual_review_history"]) == 2
    decisions = [call for call in calls if "proposed_conclusion" not in call["context"]]
    audits = [call for call in calls if "proposed_conclusion" in call["context"]]
    assert not decisions[0]["images"] and not decisions[2]["images"]
    assert decisions[1]["images"] != decisions[3]["images"]
    assert "round-002" in decisions[3]["images"][0]
    assert len(audits) == 2 and audits[0]["images"] == decisions[1]["images"]
    assert audits[1]["images"] == decisions[3]["images"]
    assert all(review.VISUAL_REVIEW_PROMPT in call["system"] for call in calls)
    assert all(review.VISUAL_DECISION_AUDIT_PROMPT in call["system"] for call in audits)


@pytest.mark.parametrize('remote_writer', [False, True])
def test_interrupted_trial_restores_only_after_writers_stop(visual_case, monkeypatch, remote_writer):
    import main as app
    from langgraph.graph import START
    from services.case_workspace import prepare_case_workspace

    state = visual_case
    case = Path(state['case_dir'])
    workspace = prepare_case_workspace(str(case))
    state.update(case_input_source_dir=str(workspace.source_dir), requires_hpc=remote_writer)
    (case / '1').mkdir()
    (case / '1/U').write_text('completed baseline')
    _responses(state, [_inspect(), _repair()])

    def interrupted(current):
        (case / '1/U').write_text('partial candidate')
        (workspace.source_dir / '0/U').write_text('candidate input')
        if remote_writer:
            current['solver_jobs'].append({'job_id': '123', 'writer_stopped': False})
        raise RuntimeError('interrupted runner')

    create_graph = app.create_foam_agent_graph
    def build(report):
        graph = create_graph(report)
        graph.edges.remove((START, 'preparation'))
        graph.add_edge(START, 'visual_review')
        return graph

    monkeypatch.setattr(app, 'create_foam_agent_graph', build)
    monkeypatch.setattr(app, 'initialize_state', lambda *a, **kw: state)
    monkeypatch.setattr(app, 'input_writer_node', lambda _: {'error_logs': []})
    monkeypatch.setattr(app, 'hpc_runner_node' if remote_writer else 'local_runner_node', interrupted)
    with pytest.raises(RuntimeError, match='interrupted runner'):
        app.main(state['user_requirement'], state['config'])
    assert (case / '1/U').read_text() == ('partial candidate' if remote_writer else 'completed baseline')
    assert (workspace.source_dir / '0/U').read_text() == ('candidate input' if remote_writer else 'original input')
    metadata = case / '.foamagent/visual-review'
    assert (metadata / 'runs/run-001/result/1/U').read_text() == 'completed baseline'
    assert bool(list((metadata / 'runs').glob('failed-repair-*'))) == (not remote_writer)


@pytest.mark.parametrize("failure", ["no_images", "render", "model", "rerun_limit"])
def test_visual_review_cannot_turn_missing_evidence_or_budget_into_success(visual_case, monkeypatch, failure):
    state = visual_case
    if failure == "no_images":
        _responses(state, [_step("pass")] * 7)
    elif failure == "render":
        monkeypatch.setattr(review, "observe_results", lambda *a, **kw: dict(error=["Empty slice"], artifacts=[]))
        _responses(state, [_inspect()] * 7)
    elif failure == "model":
        state["llm_service"] = SimpleNamespace(invoke=lambda *a, **kw: (_ for _ in ()).throw(ValueError("Bad response")))
    else:
        state["visual_review_reruns"] = state["config"].max_visual_review_reruns
        _responses(state, [_inspect(), _repair()])
    result = review.review_visual_results(state)
    assert result["workflow_status"] == "partial_success"
    assert result["visual_review_report"]["action"] == "unresolved"
    assert workflow_exit_code(result) != 0
    assert state["solver_execution"]["executed"] and not state["error_logs"]
    assert (Path(state["case_dir"]) / ".foamagent/visual-review/round-001/report.json").is_file()


def test_images_reach_codex_transport_with_native_structured_output(tmp_path, monkeypatch):
    """Actual PNG bytes survive LLMService and Responses translation alongside JSON schemas."""
    from utils import LLMService, _CodexResponsesWrapper

    path = tmp_path / "field.png"
    Image.new("RGB", (16, 16), "blue").save(path)
    wrapper = _CodexResponsesWrapper("unused", "test")
    payloads = []
    def invoke(messages, **kwargs):
        payloads.append(wrapper._to_responses_input(messages))
        assert kwargs["response_format"]["type"] == "json_schema"
        return SimpleNamespace(content=json.dumps(_step("pass")))
    monkeypatch.setattr(wrapper, "invoke", invoke)
    service = LLMService.__new__(LLMService)
    service.llm = wrapper
    service._config = Config()
    service.model_provider = "openai-codex"
    for name in ("total_calls", "failed_calls", "retry_count", "total_prompt_tokens", "total_completion_tokens", "total_tokens"):
        setattr(service, name, 0)
    result = service.invoke("Inspect this field", review.VISUAL_REVIEW_PROMPT,
                            pydantic_obj=review.VisualReviewStep, image_paths=[path])
    assert result.action == "pass"
    blocks = payloads[0][-1]["content"]
    assert blocks[0] == dict(type="input_text", text="Inspect this field")
    assert blocks[1]["type"] == "input_image"
    assert blocks[1]["image_url"].startswith("data:image/png;base64,")


def _experiment():
    observation = _inspect()['observation']
    observation['plots'][0].update(time=1, origin=[0.5, 0.5, 0.5])
    return dict(kind='controlled_comparison', question='Does the declared edit affect the conclusion?',
                hypothesis='Spatial truncation error affects the measured response',
                prediction='Systematic refinement reduces successive changes',
                falsifying_observation='Changes grow or depend on unrelated input changes',
                controlled_change='Refine spatial discretization', invariants=['Physics', 'Physical endpoint'],
                constraint_basis='The requirement allows a bounded mesh study', measurements=observation)


def _assess(selected='current'):
    return dict(interpretation='Compared the predeclared measurements',
                supporting_evidence=['Matched measurements'], contradicting_evidence=[],
                remaining_uncertainty='No claim of experimental validation',
                selected_run=selected, selection_reason='Retain the result supported within task scope')


@pytest.mark.parametrize('confounded', [False, True])
def test_trial_selection_rejects_an_undeclared_change_and_preserves_both_results(visual_case, confounded):
    state = visual_case
    case = Path(state['case_dir'])
    (case / '1').mkdir()
    (case / '1/U').write_text('completed baseline')
    poly_mesh = case / 'constant/polyMesh'
    poly_mesh.mkdir(parents=True)
    (poly_mesh / 'points').write_text('original mesh points')
    (case / 'system/blockMeshDict').write_text('original subdivisions')
    state['mesh_info'] = {'poly_mesh_path': str(poly_mesh)}
    solver = dict(stage='solver', command='icoFoam', executor='script', purpose='Run the existing solver',
                  generated_inputs=[], required_inputs=[])
    state['solver_operations'] = [solver]
    plan = _repair('mesh')
    plan['experiment'] = _experiment()
    plan['experiment']['kind'] = 'grid_refinement'
    _responses(state, [_inspect(), plan])
    state.update(review.review_visual_results(state))
    baseline = Path(state['visual_review_checkpoint']['directory'])
    assert (baseline / 'result/1/U').read_text() == 'completed baseline'
    assert state['visual_review_study']['pending'] == 0
    (case / '1/U').write_text('completed candidate')
    (poly_mesh / 'points').write_text('refined mesh points')
    (case / 'system/blockMeshDict').write_text('refined subdivisions')
    state['solver_operations'] = [{**solver, 'purpose': 'Run the same solver on the refined mesh',
                                  'required_inputs': [{'path': '0/U', 'evidence': 'The unchanged initial field'}]}]
    if confounded:
        # The complete tree comparison must also see binary assets omitted from prompts.
        (case / 'constant/physical-data').write_bytes(b'\x00modified physical data')
    decision = _step('pass', experiment_assessment=_assess())
    fallback = _step('unresolved', experiment_assessment=_assess('run-001'))
    # A new repair proposal cannot silently adopt the trial it has not assessed.
    calls = _responses(state, [decision, fallback] if confounded else [_repair(), decision])
    result = review.review_visual_results(state)
    assert calls[0]['context']['current_image_count'] == 1
    assert len(calls[0]['images']) == 2
    experiment = result['visual_review_study']['experiments'][0]
    assert 'system/blockMeshDict' in {entry['path'] for entry in experiment['actual_input_changes']['changes']}
    assert len(experiment['comparison']['runs']) == 2
    assert result['visual_review_study']['pending'] is None
    assert (baseline / 'result/1/U').read_text() == 'completed baseline'
    if not confounded:
        errors = calls[1]['context']['structured_response_correction']['validation_errors']
        assert 'Assess the pending experiment' in errors[0]['msg']
        assert experiment['input_check']['passed']
        assert (case / '1/U').read_text() == 'completed candidate'
        assert result['visual_review_report']['action'] == 'pass'
    else:
        assert (case / '1/U').read_text() == 'completed baseline'
        assert (case / '0/U').read_text() == 'original input'
        candidate = result['visual_review_study']['runs'][-1]['checkpoint']['directory']
        assert (Path(candidate) / 'result/1/U').read_text() == 'completed candidate'
        assert result['visual_review_report']['action'] == 'unresolved'
        assert not experiment['input_check']['passed']
        assert 'constant/physical-data' in experiment['input_check']['issues'][0]
    assert state['user_requirement'] == 'Preserve this original physical problem'


@pytest.mark.parametrize('selected', ['current', 'run-001'])
def test_experiment_with_incomplete_field_support_cannot_pass(visual_case, monkeypatch, selected):
    state = visual_case
    clause = 'Verify grid independence before accepting results.'
    state['user_requirement'] += ' ' + clause
    case = Path(state['case_dir'])
    (case / '1').mkdir()
    (case / '1/U').write_text('completed baseline')
    repair = _repair()
    repair['required_verification'] = clause
    repair['experiment'] = _experiment()
    repair['experiment']['measurements']['field_comparison'] = dict(field='U', region='internalMesh', time=1)
    _responses(state, [_inspect(), repair])
    state.update(review.review_visual_results(state))
    (case / '1/U').write_text('completed candidate')
    (case / '0/U').write_text('updated input')
    monkeypatch.setattr('services.visual_study.compare_completed_fields',
                        lambda *args: dict(complete_support=False, pairs=[]))
    calls = _responses(state, [_step('pass', experiment_assessment=_assess(selected)),
                               _step('unresolved', experiment_assessment=_assess('run-001'))])
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == 'unresolved'
    delivery = review.finalize_visual_delivery({**state, **result})
    assert delivery['workflow_status'] == 'partial_success'
    correction = calls[1]['context']['structured_response_correction']
    assert 'complete paired evidence' in correction['validation_errors'][0]['msg']
    assert calls[0]['images'] == calls[1]['images']
    assert result['visual_review_report']['selected_run'] == 'run-001'
    assert (case / '1/U').read_text() == 'completed baseline'
    candidate = Path(result['visual_review_study']['runs'][-1]['checkpoint']['directory'])
    assert (candidate / 'result/1/U').read_text() == 'completed candidate'


@pytest.mark.parametrize('required', [False, True])
def test_main_delivers_requested_plot_for_unresolved_visual_review(visual_case, monkeypatch, required):
    import main as app

    state = visual_case
    clause = 'Verify grid independence before accepting results.'
    state['user_requirement'] = 'Run and plot the cavity.' + (' ' + clause if required else '')
    state['requires_visualization'] = True
    _responses(state, [_inspect(), _step('unresolved', required_verification=clause if required else None)])

    from langgraph.graph import START
    create_graph = app.create_foam_agent_graph
    def build(report):
        graph = create_graph(report)
        graph.edges.remove((START, 'preparation'))
        graph.add_edge(START, 'visual_review')
        return graph
    monkeypatch.setattr(app, 'create_foam_agent_graph', build)
    monkeypatch.setattr(app, 'initialize_state', lambda *a, **kw: state)
    state['llm_service'].print_statistics = lambda: None
    monkeypatch.setattr(app, 'visualization_node', lambda current: {
        **current, 'pyvista_visualization': {'success': True}})
    result = app.main(state['user_requirement'], state['config'])
    assert result['pyvista_visualization']['success']
    assert result['solver_execution']['executed']
    assert result['visual_review_report']['action'] == 'unresolved'
    assert result['visual_review_report']['review_reason'] == 'visual_review_unresolved'
    assert result['workflow_status'] == ('partial_success' if required else 'success')
    assert workflow_exit_code(result) == (2 if required else 0)


@pytest.mark.parametrize("corrected", [True, False])
def test_unmatched_verification_clause_keeps_delivery_incomplete(visual_case, corrected):
    from main import deliver_result
    state = visual_case
    clause = "Verify time convergence before delivery."
    state["user_requirement"] = "Run the simulation. " + clause
    mismatch = _step("unresolved", required_verification=clause.lower())
    final = _step("unresolved", required_verification=clause) if corrected else mismatch
    calls = _responses(state, [_inspect(), mismatch, final])
    result = deliver_result({**state, **review.review_visual_results(state)})
    assert any("structured_response_correction" in call["context"] for call in calls)
    assert result["workflow_status"] == "partial_success" and workflow_exit_code(result) != 0
    if corrected:
        assert result["visual_review_report"]["required_verification"] == clause


def test_grid_study_uses_measured_values_and_rejects_unsupported_estimates():
    from services.visual_study import GridAnalysisRequest, grid_convergence
    request = GridAnalysisRequest(plot_index=0, dimension=2, systematic_family=True, temporal_and_iterative_controlled=True,
        spatial_family_evidence='Uniform two-dimensional refinement',
        temporal_and_iterative_evidence='Steady converged manufactured field')
    # Manufactured second-order error f(h)=3+2h^2, with h=1/sqrt(N).
    runs = [dict(run_id=f'run-{i}', artifacts=[dict(value=3 + 2/n, cells=n, reader_error_bound=0.0,
        domain_volume=1, region_bounds=[[0, 1, 0, 1, 0, 1]], actual_time=1,
        evidence_id=f'run-{i}/volume')]) for i, n in enumerate([16, 64, 256])]
    observed = dict(runs=runs, error=None)
    trials = [dict(baseline=f'run-{i}', candidate=f'run-{i+1}', plan={'kind': 'grid_refinement'},
                   input_check={'passed': True}) for i in range(2)]
    result = grid_convergence(observed, request, experiments=trials)
    assert result['status'] == 'conditional_estimate'
    assert result['observed_order'] == pytest.approx(2)
    assert result['extrapolated_value'] == pytest.approx(3)
    assert result['fine_grid_absolute_gci'] == pytest.approx(1.25 * 2/256)
    assert grid_convergence(observed, request)['status'] == 'sensitivity_only'
    uncontrolled = request.model_copy(update={'temporal_and_iterative_controlled': False})
    assert 'have not been controlled' in grid_convergence(observed, uncontrolled, experiments=trials)['reason']
    assert grid_convergence(dict(runs=runs[:2]), request)['status'] == 'sensitivity_only'
    for run in runs:
        run['artifacts'][0]['reader_error_bound'] = 0.1
    unresolved = grid_convergence(observed, request, experiments=trials)
    assert unresolved['status'] == 'sensitivity_only' and unresolved['successive_absolute_changes'] == [None, None]
    for run in runs:
        run['artifacts'][0]['reader_error_bound'] = 0.0
    request.systematic_family = False
    assert grid_convergence(observed, request, experiments=trials)['status'] == 'sensitivity_only'
    request.systematic_family = True
    runs[-1]['artifacts'][0]['actual_time'] = 2
    assert 'time' in grid_convergence(observed, request, experiments=trials)['reason']
    runs[-1]['artifacts'][0]['actual_time'] = 1
    runs[-1]['artifacts'][0]['value'] = 4
    assert grid_convergence(observed, request, experiments=trials)['status'] == 'sensitivity_only'

    runs[-1]['artifacts'][0]['value'] = 3 + 2 / 256
    for run, volume in zip(runs, [0.1, 0.5, 0.95]):
        run['artifacts'][0].update(
            sampled_volume=volume, request={'volume_selection': {
                'mask_field': 'alpha', 'mask_range': [0.5, 1.0]}})
    masked = grid_convergence(observed, request, experiments=trials)
    assert masked['status'] == 'sensitivity_only'
    assert 'whole-region' in masked['reason']
    assert [level['sampled_volume'] for level in masked['levels']] == [0.1, 0.5, 0.95]


def test_time_trial_checks_executed_clock_and_private_inputs(tmp_path):
    from services.case_inputs import read_case_inputs
    from services.visual_checkpoint import save_visual_checkpoint
    from services.visual_study import check_experiment_inputs

    work, source = tmp_path / 'work', tmp_path / 'inputs'
    (work / 'system').mkdir(parents=True)
    (work / 'system/controlDict').write_text('application icoFoam; deltaT 0.01;')
    private = work / '.settings'
    private.write_text('original private value')
    shutil.copytree(work, source)
    clock = work / '1/uniform/time'
    clock.parent.mkdir(parents=True)
    clock.write_text('index 100; deltaT 0.01;')
    state = dict(case_dir=str(work), case_input_source_dir=str(source), solver_operations=[])
    baseline = {'checkpoint': save_visual_checkpoint(state, 1)}
    experiment = dict(declared_inputs=['system/controlDict'], plan={'kind': 'time_refinement'},
                      comparison={'runs': [{'artifacts': [{'actual_time': 1}]}] * 2})
    def check():
        return check_experiment_inputs(state, baseline, experiment, [])

    (source / 'system/controlDict').write_text('application icoFoam; deltaT 0.005;')
    assert not check()['passed']
    shutil.copy2(source / 'system/controlDict', work / 'system/controlDict')
    assert not check()['passed']
    clock.write_text('index 200; deltaT 0.005;')
    assert check()['passed']
    private.write_text('different private value')
    result = check()
    assert not result['passed'] and '.settings' in result['changed_paths']['executed']
    inputs, _ = read_case_inputs(str(work))
    assert all(file.file_name != '.settings' for file in inputs.list_foamfile)


def test_saved_pressure_comparison_resolves_changes_below_vtk_precision(tmp_path, monkeypatch):
    from services.field_comparison import compare_completed_fields
    from services.visual_observation import FieldComparison, ObservationRequest, observe_results

    tutorial = Path(os.environ.get('FOAM_TUTORIALS', '')) / 'incompressible/icoFoam/cavity/cavity'
    if not (os.environ.get('WM_PROJECT_VERSION') == '10' and os.environ.get('WM_PRECISION_OPTION') == 'DP'
            and tutorial.is_dir() and shutil.which('blockMesh')):
        pytest.skip('requires the native double-precision Foundation v10 tutorial')
    baseline, candidate = tmp_path / 'baseline', tmp_path / 'candidate'
    shutil.copytree(tutorial, baseline)
    subprocess.run(['blockMesh'], cwd=baseline, capture_output=True, check=True, timeout=30)
    shutil.copytree(baseline, candidate)
    pressure = (baseline / '0/p').read_text()
    (baseline / '0/p').write_text(pressure.replace('uniform 0;', 'uniform 100000;'))
    with gzip.open(candidate / '0/p.gz', 'wt') as stream:
        stream.write(pressure.replace('uniform 0;', 'uniform 100000.001;'))
    (candidate / '0/p').unlink()
    spec = FieldComparison(field='p', region='internalMesh', time=0)
    runs = [('baseline', str(baseline)), ('candidate', str(candidate))]
    def compare():
        result = compare_completed_fields(str(tmp_path), runs, spec, 'foundation-v10')
        assert result['complete_support']
        return result['pairs'][0]

    pair = compare()
    for side in ('on_baseline_centers', 'on_candidate_centers'):
        assert pair[side]['signed_mean_change'] == pytest.approx(0.001, abs=1e-10)
        assert pair[side]['absolute_rms_change'] == pytest.approx(0.001, abs=1e-10)
    plot = dict(field='p', region='internalMesh', time=0, component=None, description='Measure saved pressure')
    request = ObservationRequest(question='Measure pressure over the volume and a line within one cell',
        plots=[dict(plot, kind=kind) for kind in ('volume_mean', 'volume_integral', 'volume_rms')]
              + [dict(plot, kind='profile', profile_sampling='cell',
                      line_start=[0.001, 0.001, 0.001], line_end=[0.004, 0.001, 0.001])])
    observed = observe_results(str(candidate), request, '.foamagent/visual-review/measure',
                               openfoam_target='foundation-v10')
    assert not observed['error']
    mean, integral, rms, profile = observed['artifacts']
    for value in (mean['value'], integral['value'] / integral['domain_volume'], rms['value']):
        assert value == pytest.approx(100000.001, abs=1e-9)
    assert profile['samples']['distance'] == pytest.approx([0.0, 0.003])
    assert all(Path(record['output_path']).is_file() for record in observed['artifacts'])
    monkeypatch.delenv('WM_PRECISION_OPTION')
    interval_only = compare()['on_baseline_centers']
    if interval_only['reader_dtypes']['baseline'] == 'float32':
        assert interval_only['absolute_rms_change'] is None
        low, high = interval_only['absolute_rms_interval']
        assert low <= 0.001 <= high


def test_killed_visual_candidate_keeps_previous_delivery(visual_case):
    import os
    import signal
    import subprocess
    import sys

    from services.result_delivery import selected_result

    case = Path(visual_case['case_dir'])
    time_dir = case / '1'
    time_dir.mkdir()
    (time_dir / 'U').write_text('completed velocity')
    _responses(visual_case, [_inspect(), _repair()])
    reviewed = review.review_visual_results(visual_case)
    assert reviewed['visual_review_checkpoint']
    # Terminate the writer after it has begun replacing the live solution.
    child = subprocess.Popen([sys.executable, '-c',
        "from pathlib import Path; import time; Path('1/U').unlink(); print('ready',flush=True); time.sleep(60)"],
        cwd=case, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'ready'
        os.kill(child.pid, signal.SIGKILL)
    finally:
        child.kill()
        child.wait()
    published = selected_result(case, visual_case['workflow_id'])
    assert (published / '1/U').read_text() == 'completed velocity'
    assert selected_result(case, 'different-workflow') is None


def test_interrupted_study_after_unverified_edit_restores_last_delivery(visual_case, monkeypatch):
    from services.result_delivery import selected_result

    state = visual_case
    field = Path(state['case_dir']) / '1/U'
    field.parent.mkdir()
    field.write_text('selected simulation')
    _responses(state, [_inspect(), _repair()])
    state.update(review.review_visual_results(state))
    field.write_text('unverified correction')
    plan = _repair()
    plan['experiment'] = _experiment()
    _responses(state, [_inspect(), plan])
    state.update(review.review_visual_results(state))
    field.write_text('candidate for controlled comparison')

    def interrupted(_):
        raise TimeoutError("Catalog timed out")

    monkeypatch.setattr(review, 'result_catalog', interrupted)
    state.update(review.review_visual_results(state))
    selected = selected_result(state['case_dir'], state['workflow_id'])
    assert (selected / '1/U').read_text() == 'selected simulation'
    study = state['visual_review_study']
    assert study['experiments'][-1]['baseline'] == 'run-002'
    assert study['experiments'][-1]['selected_run'] == state['visual_review_report']['selected_run'] == 'run-001'


def test_next_trial_starts_from_selected_baseline_after_rejecting_candidate(visual_case):
    from services.result_delivery import selected_result

    state = visual_case
    case = Path(state['case_dir'])
    (case / '1').mkdir()
    (case / '1/U').write_text('baseline output')
    plan = {**_repair(), 'experiment': _experiment()}
    _responses(state, [_inspect(), plan])
    state.update(review.review_visual_results(state))
    (case / '0/U').write_text('rejected initial field')
    (case / '1/U').write_text('rejected output')
    _responses(state, [{**plan, 'experiment_assessment': _assess('run-001')}])
    state.update(review.review_visual_results(state))
    previous, pending = state['visual_review_study']['experiments']
    assert previous['selected_run'] == pending['baseline'] == 'run-001'
    assert state['visual_review_report']['selected_run'] == 'run-001'
    assert (case / '0/U').read_text() == 'original input'
    assert (case / '1/U').read_text() == 'baseline output'
    delivery = selected_result(case, state['workflow_id'])
    assert (delivery / '0/U').read_text() == 'original input'
    (case / '0/U').write_text('second trial input')
    (case / '1/U').write_text('second trial output')
    _responses(state, [_step('pass', experiment_assessment=_assess('current'))])
    state.update(review.review_visual_results(state))
    assert state['visual_review_report']['selected_run'] == 'run-003'
    assert state['workflow_status'] == 'success'


def test_predeclared_preprocessing_output_applies_only_to_executed_inputs(tmp_path):
    from services.visual_checkpoint import save_visual_checkpoint
    from services.visual_study import check_experiment_inputs

    case, source = tmp_path / 'work', tmp_path / 'inputs'
    (case / '0').mkdir(parents=True)
    (case / '0/U').write_text('initial velocity')
    (case / 'system').mkdir()
    (case / 'system/setFieldsDict').write_text('baseline region')
    shutil.copytree(case, source)
    state = dict(case_dir=str(case), case_input_source_dir=str(source), solver_operations=[])
    baseline = {'checkpoint': save_visual_checkpoint(state, 1)}
    plan = {'kind': 'controlled_comparison', 'preprocessing_outputs': [{'path': '0/U', 'producer': 'setFields'}]}
    trial = {'declared_inputs': ['system/setFieldsDict'], 'plan': plan}
    for directory in (case, source):
        (directory / 'system/setFieldsDict').write_text('test region')
    (case / '0/U').write_text('generated velocity')
    result = check_experiment_inputs(state, baseline, trial, [])
    assert result['passed'] and '0/U' in result['changed_paths']['executed']
    (source / '0/U').write_text('undeclared canonical modification')
    assert not check_experiment_inputs(state, baseline, trial, [])['passed']


@pytest.mark.parametrize('target', ['0/U', 'system/fvSolution'])
def test_runtime_repair_respects_the_pending_experiment(visual_case, target):
    from services.review import review_solver
    from services.visual_checkpoint import restore_visual_checkpoint

    state = visual_case
    trial = {**_repair(), 'experiment': _experiment()}
    _responses(state, [_inspect(), trial])
    state.update(review.review_visual_results(state))
    errors = [{'file': 'Allrun', 'error_content': 'Solver exceeded the time limit'}]
    state.update(error_logs=errors, solver_execution={'executed': True, 'error_logs': errors})
    decision = _repair()['repair']
    decision['target_files'][0]['file'] = target

    def respond(prompt, system, **kwargs):
        assert '<active_experiment>' in prompt
        return decision

    state['llm_service'] = SimpleNamespace(invoke=respond)
    outcome = review_solver(state)
    if target == '0/U':
        assert outcome['rewrite_plan']['target_files'][0]['file'] == target
    else:
        assert outcome['termination_reason'] == 'experiment_repair_outside_plan'
        delivered = restore_visual_checkpoint({**state, **outcome})
        assert delivered['visual_review_report']['selected_run'] == 'run-001'
        assert delivered['solver_execution']['executed'] and not delivered['error_logs']


def test_standalone_visual_advice_cannot_commit_repairs_or_replace_delivery(visual_case):
    state = visual_case
    root = Path(state["case_dir"])
    delivery = root / ".foamagent/visual-review/delivery.json"
    delivery.parent.mkdir(parents=True)
    delivery.write_text("previous graph result")
    _responses(state, [_inspect(), _repair()])
    result = review.review_visual_results(state, advisory=True)
    assert result["visual_review_report"]["action"] == "repair"
    assert "rewrite_plan" not in result and "visual_review_checkpoint" not in result
    assert (root / "0/U").read_text() == "original input"
    assert delivery.read_text() == "previous graph result"
    assert (root / ".foamagent/mcp-review/report.json").is_file()


@pytest.mark.parametrize("review_images", [False, True])
def test_visualization_reviews_only_verified_images_in_manifest_order(tmp_path, monkeypatch, review_images):
    from services import visualization as plots

    names = ["pressure.png", "mach.png"]
    calls = []

    def invoke(prompt, system, *, pydantic_obj, **kwargs):
        calls.append((json.loads(prompt), system, kwargs))
        if pydantic_obj is plots.VisualizationScript:
            return dict(script="render()", plots=[
                dict(output_png=name, field_name=Path(name).stem, time_step="latest", description=name)
                for name in names
            ])
        return dict(meets_requirements=True, feedback="Both plots match")

    def render(case, script, *, expected_pngs, **kwargs):
        assert expected_pngs == names
        for name in names:
            Image.new("RGB", (120, 60)).save(tmp_path / name)
        return True, str(tmp_path / names[0]), []

    monkeypatch.setattr(plots, "run_pyvista_script", render)
    result = plots.visualize_case(str(tmp_path), "Plot pressure and Mach", llm_service=SimpleNamespace(invoke=invoke),
                                  review_images=review_images)
    payload, system, options = calls[-1]
    assert len(calls) == 2 and calls[0][2] == {}
    assert [item["width"] for item in payload["artifacts"]] == [120, 120]
    if review_images:
        assert options["image_paths"] == [str(tmp_path / name) for name in names]
        assert "text evidence only" not in system
        assert result["pyvista_visualization"]["review_basis"] == "script_and_rendered_images"
    else:
        assert not options and "text evidence only" in system
        assert result["pyvista_visualization"]["review_basis"] == "script_and_artifact_metadata"
