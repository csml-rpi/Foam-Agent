"""User-visible visual assessment, repair, and image transport workflows."""
# ruff: noqa: E402 -- Local modules require the source-path bootstrap below.

import importlib
import json
import locale
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from config import Config
from main import initialize_state, workflow_exit_code
from services import visual_review as review
from services.visual_observation import ObservationRequest


@pytest.fixture(autouse=True)
def restore_native_locale():
    # VTK writers in native-tool test doubles change the process locale. The
    # production observation/catalog tools run in owned subprocesses instead.
    previous = locale.setlocale(locale.LC_ALL)
    yield
    locale.setlocale(locale.LC_ALL, previous)


@pytest.fixture
def native_display():
    from services.visualization import _headless_display
    with _headless_display():
        yield


def _step(action, **payload):
    if action == 'unresolved':
        payload.setdefault('unresolved_reason', 'no_supported_resolution')
    return dict(action=action, summary="Observed the current result", evidence=["Current field image"],
                uncertainty="", observation=None, repair=None, **payload)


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


@pytest.mark.parametrize('expression, expected', [
    ('1e3 * 1e-2', 10), ('(3 - -1) / 2', 2), ('9 ** 0.5', 3),
    ('__import__("os").getcwd()', None), ('1 / 0', None),
    ('2 ** 1000000', None), ('1e100 * 1e100', None), ('(-1) ** 0.5', None),
])
def test_numerical_evidence_evaluates_arithmetic_without_executing_code(expression, expected):
    from services.visual_study import NumericalCheck, calculate_evidence
    request = NumericalCheck(expression=expression, basis="Original input values", units="dimensionless")
    record, = calculate_evidence([request], 'round-001')
    if expected is None:
        assert 'error' in record and 'value' not in record
    else:
        assert record['value'] == pytest.approx(expected)
    assert record['expression'] == expression
    assert record['evidence_id'] == 'round-001/calculation-00'


def test_audit_can_check_arithmetic_before_accepting_a_numerical_claim(visual_case):
    state = visual_case
    calculate = _step('inspect', calculations=[dict(
        expression='1e3 * 1e-2', basis='Two supplied quantities used by the proposed relation', units='dimensionless')])
    calls = _responses(state, [_inspect(), _step('pass'), _step('unresolved')],
                       audits=[calculate, _step('unresolved')])
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == 'unresolved'
    observation = result['visual_review_history'][-1]['observations'][1]['observation']
    assert observation['artifacts'] == []
    assert observation['calculations'][0]['value'] == 10
    following = calls[-1]['context']['current_observations']
    assert following[1]['observation']['calculations'][0]['value'] == 10
    assert calls[-1]['images'] == calls[1]['images']
    assert 'arithmetic only' in observation['calculations'][0]['scope']


def test_calculations_cannot_replace_images_or_extend_observation_budget(visual_case):
    state = visual_case
    state['config'].max_visual_review_observations = 1
    calculate = _step('inspect', calculations=[dict(
        expression='4 / 2', basis='Input relation', units='dimensionless')])
    calls = _responses(state, [calculate, _step('unresolved')])
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == 'unresolved'
    assert len(calls) == 2
    assert calls[-1]['images'] == []
    assert calls[-1]['context']['allowed_actions'] == ['unresolved']
    assert calls[-1]['context']['remaining_observations'] == 0


def test_visual_audit_rejects_an_unknown_evidence_id_and_keeps_images(visual_case):
    state = visual_case
    calls = []
    def invoke(prompt, system, *, pydantic_obj, image_paths):
        context = json.loads(prompt)
        calls.append((context, list(image_paths)))
        if len(calls) == 1:
            return _respond(pydantic_obj, context, _inspect())
        if 'structured_response_correction' in context:
            return _respond(pydantic_obj, context, _step('pass'))
        if 'proposed_conclusion' in context:
            invalid = {**_step('pass'), 'evidence': ['invented-evidence']}
            return _respond(pydantic_obj, context, invalid)
        return _respond(pydantic_obj, context, _step('pass'))
    state['llm_service'] = SimpleNamespace(invoke=invoke)
    requirement = state['user_requirement']
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == 'pass'
    assert len(calls) == 4
    corrected = next(i for i, (data, _) in enumerate(calls) if 'structured_response_correction' in data)
    assert calls[corrected][1] == calls[corrected-1][1] and calls[corrected][1]
    before = calls[corrected-1][0]
    after = {k: v for k, v in calls[corrected][0].items() if k != 'structured_response_correction'}
    assert before == after
    record = result['visual_review_history'][-1]
    assert len(record['response_validation_errors']) == 1
    assert 'Unknown evidence IDs' in record['response_validation_errors'][0]['validation_errors'][0]['msg']
    assert record['observations'][-1]['proposed_decision']
    assert record['observations'][-1]['decision']['action'] == 'pass'
    assert not result.get('visual_review_reruns')
    assert state['user_requirement'] == requirement
    assert (Path(state['case_dir'])/'0/U').read_text() == 'original input'


@pytest.mark.parametrize("unavailable_action", ["inspect", "pass"])
def test_exhausted_observations_without_images_can_only_remain_unresolved(visual_case, monkeypatch, unavailable_action):
    state = visual_case
    state["config"].max_visual_review_observations = 1
    monkeypatch.setattr(review, "observe_results", lambda *a, **kw: dict(error=["No usable image"], artifacts=[]))
    calls = []

    def invoke(prompt, system, *, pydantic_obj, image_paths):
        context = json.loads(prompt)
        calls.append(context)
        assert not image_paths
        if context["remaining_observations"]:
            return _respond(pydantic_obj, context, _inspect())
        assert context["allowed_actions"] == ["unresolved"]
        if "structured_response_correction" in context:
            return _respond(pydantic_obj, context, _step("unresolved"))
        return _respond(pydantic_obj, context, _inspect() if unavailable_action == "inspect" else _step("pass"))

    state["llm_service"] = SimpleNamespace(invoke=invoke)
    result = review.review_visual_results(state)
    assert result["visual_review_report"]["action"] == "unresolved"
    assert result["termination_reason"] == "visual_review_unresolved"
    assert len(calls) == 3 and not result.get("visual_review_reruns")
    assert not result["visual_review_history"][-1]["artifacts"]
    assert state["solver_execution"]["executed"]


def test_persistently_invalid_visual_audit_stops_after_one_schema_correction(visual_case):
    state = visual_case
    calls = []
    def invoke(prompt, system, *, pydantic_obj, image_paths):
        context = json.loads(prompt)
        calls.append((context, list(image_paths)))
        if len(calls) == 1:
            return _respond(pydantic_obj, context, _inspect())
        if 'proposed_conclusion' not in context:
            return _respond(pydantic_obj, context, _step('pass'))
        malformed = _repair('mesh')
        malformed['repair']['operation_request'] = None
        return _respond(pydantic_obj, context, malformed)
    state['llm_service'] = SimpleNamespace(invoke=invoke)
    result = review.review_visual_results(state)
    assert len(calls) == 4 and calls[-1][1] == calls[-2][1]
    assert result['visual_review_report']['action'] == 'unresolved'
    assert result['termination_reason'] == 'visual_review_failed'
    assert len(result['visual_review_history'][-1]['response_validation_errors']) == 2
    assert not result.get('rewrite_plan') and not result.get('visual_review_reruns')
    assert state['solver_execution']['executed']


@pytest.mark.parametrize('provider_error', [RuntimeError('invalid_prompt'), ValueError('authentication_error')])
def test_visual_provider_failures_are_not_rephrased_as_schema_corrections(visual_case, provider_error):
    state = visual_case
    calls = []
    def invoke(prompt, system, *, pydantic_obj, image_paths):
        context = json.loads(prompt)
        calls.append(context)
        if 'proposed_conclusion' in context:
            raise provider_error
        return _respond(pydantic_obj, context, _inspect() if len(calls) == 1 else _step('pass'))
    state['llm_service'] = SimpleNamespace(invoke=invoke)
    result = review.review_visual_results(state)
    assert len(calls) == 3
    assert result['visual_review_report']['action'] == 'unresolved'
    assert str(provider_error) in result['visual_review_report']['summary']
    assert not result['visual_review_history'][-1]['response_validation_errors']


@pytest.mark.parametrize(('serial_time', 'parallel_time', 'expected_storage', 'expected_temperature'), [
    (0.0, 0.5, 'decomposed', 1800.0),
    (0.5, 0.0, 'reconstructed', 1200.0),
    (0.5, 0.5, 'reconstructed', 1200.0),
    (0.5, None, 'reconstructed', 1200.0),
])
def test_catalog_uses_latest_serial_or_parallel_result(tmp_path, monkeypatch,
        serial_time, parallel_time, expected_storage, expected_temperature):
    """Initial partitions and time-zero fields cannot hide the later computed result."""
    pv = pytest.importorskip('pyvista')
    from services.visual_observation import result_catalog

    class Reader:
        def __init__(self, time, temperature):
            self.time_values = sorted({0.0, time})
            self.temperature = temperature
        def enable_all_cell_arrays(self):
            pass
        def set_active_time_value(self, value):
            self.time = value
        def read(self):
            mesh = pv.ImageData(dimensions=(2, 2, 2))
            mesh.cell_data['T'] = [self.temperature if self.time else 293.0]
            return pv.MultiBlock({'internalMesh': mesh})

    serial = Reader(serial_time, 1200.0)
    monkeypatch.setattr(pv, 'OpenFOAMReader', lambda _: serial)
    if parallel_time is not None:
        (tmp_path / 'processor0').mkdir()
        parallel = Reader(parallel_time, 1800.0)
        monkeypatch.setattr(pv, 'POpenFOAMReader', lambda _: parallel)
    else:
        monkeypatch.setattr(pv, 'POpenFOAMReader', lambda _: pytest.fail('No decomposed output exists'))
    result = result_catalog(str(tmp_path))
    assert result['catalog_time'] == 0.5
    assert result['storage'] == expected_storage
    assert result['regions']['internalMesh']['fields']['T']['max'] == expected_temperature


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


def test_visual_mesh_correction_and_noop_solver_repair_use_existing_handoffs(visual_case):
    from router_func import route_after_visual_review
    from services.case_inputs import case_input_fingerprint
    from services.solver_attempts import prepare_solver_attempt

    state = visual_case
    _responses(state, [_inspect(), _repair("mesh")])
    result = review.review_visual_results(state)
    assert route_after_visual_review({**state, **result}) == "meshing_planner"
    assert result["cross_stage_request"]["request"] == "Correct the requested domain"
    assert not result["error_logs"]

    state["last_run_input_fingerprint"] = case_input_fingerprint(state["case_dir"])
    state["visual_review_history"] = [{"input_fingerprint": state["last_run_input_fingerprint"],
                                      "report": {"action": "repair"}}]
    stopped, skipped = prepare_solver_attempt(state, "local")
    assert skipped and stopped["termination_reason"] == "visual_review_no_progress"
    assert stopped["visual_review_report"]["action"] == "unresolved"
    assert (Path(state["case_dir"]) / "0/U").read_text() == "original input"


def test_review_receives_native_convergence_evidence_alongside_current_images(visual_case):
    """A short steady iteration count is assessed with the actual completion evidence."""
    state = visual_case
    state["case_solver"] = "stale_reference_solver"
    (Path(state["case_dir"]) / "system/controlDict").write_text("application rhoSimpleFoam;")
    log = Path(state["case_dir"]) / "log.rhoSimpleFoam"
    log.write_text("Build : test\nExec : rhoSimpleFoam\nTime = 150\n"
                   "SIMPLE solution converged in 150 iterations\n\nEnd\n")
    from services.review_history import ReviewHistory
    journal = ReviewHistory(state['case_dir'])
    journal.append('runtime_review', stage='solver', review_analysis='An unverified old diagnosis')
    journal.append('run_result', stage='solver', error_logs=['Observed native trial failure'])
    journal.append('file_repair', stage='solver', file_diffs=['Actual applied control change'])
    journal.append('runtime_review', stage='solver', review_analysis='Another proposal' * 3000)
    calls = _responses(state, [_inspect(), _step("pass")])
    result = review.review_visual_results(state)
    assert result["visual_review_report"]["action"] == "pass"
    assert "SIMPLE solution converged in 150 iterations" in calls[-1]["context"]["native_completion_evidence"]
    assert calls[-1]["context"]["application"] == "rhoSimpleFoam"
    contract = calls[-1]["context"]["solver_attempt_contract"]
    assert contract['restart'] == 'fresh_from_canonical_initial_inputs'
    assert contract['previous_computed_times'] == 'removed_before_each_attempt'
    assert contract['wall_time_limit_seconds'] == state['config'].max_time_limit
    runtime = calls[-1]['context']['runtime_evidence']
    assert 'Observed native trial failure' in runtime and 'Actual applied control change' in runtime
    assert 'An unverified old diagnosis' not in runtime and 'Another proposal' not in runtime
    assert calls[-1]["images"] and state["user_requirement"] == "Preserve this original physical problem"


def test_solver_attempt_preserves_prepared_controls_with_actual_outcome(visual_case):
    from services.review_history import ReviewHistory
    from services.solver_attempts import prepare_solver_attempt, record_solver_attempt

    case = Path(visual_case['case_dir'])
    control = case / 'system/controlDict'
    control.write_text('application icoFoam;\ndeltaT 0.05;\nwriteInterval 2;\n')
    state, skipped = prepare_solver_attempt(visual_case, 'local')
    assert not skipped
    control.write_text('application icoFoam;\ndeltaT 0.025;\n')
    errors = [{'file': 'log.icoFoam', 'error_content': 'Native solve failed'}]
    record_solver_attempt(state, {'solver_execution': {'executed': True, 'error_logs': errors},
                                  'error_logs': errors}, 'local')
    records = ReviewHistory(str(case)).context(events={'run_started', 'run_result'}, stage='solver')
    prepared, outcome = [json.loads(line) for line in records.splitlines()]
    assert prepared['input_fingerprint'] == outcome['input_fingerprint']
    assert 'deltaT 0.05;' in prepared['prepared_control_dict']['excerpt']
    assert '0.025' not in prepared['prepared_control_dict']['excerpt']
    assert outcome['executed'] and outcome['error_logs'] == errors


def test_declined_visual_edit_keeps_completed_results_and_stops_before_rerun(visual_case):
    """Missing repair data is a visual limitation, not a synthetic solver failure."""
    from nodes.input_writer_node import input_writer_node
    from router_func import route_after_input_writer
    from utils import FoamPydantic, load_case_files

    state = visual_case
    case = Path(state['case_dir'])
    script = '#!/bin/bash\ntrue\n'
    (case / 'Allrun').write_text(script)
    state['solver_operations'] = [dict(stage='solver', executor='script', command=script,
                                       purpose='Retain existing execution', required_inputs=[], generated_inputs=[])]
    state['allrun_reference'] = script
    # Completed evidence must exist before Visual Review snapshots the result.
    (case / '1').mkdir()
    (case / '1/U').write_text('retained computed result')
    _responses(state, [_inspect(), _repair()])
    state.update(review.review_visual_results(state))
    state.update(load_case_files(state))
    state['llm_service'] = SimpleNamespace(invoke=lambda *a, **kw: FoamPydantic(list_foamfile=[]))
    completed = dict(state['solver_execution'])
    result = input_writer_node(state)
    assert result['workflow_status'] == 'partial_success'
    assert result['termination_reason'] == 'visual_review_repair_unavailable'
    assert result['solver_execution'] == completed and not result['error_logs']
    assert result['visual_review_report']['action'] == 'unresolved'
    assert result['visual_review_reruns'] == 0
    assert route_after_input_writer({**state, **result}) == 'delivery'
    assert (case / '0/U').read_text() == 'original input'
    assert (case / '1/U').read_text() == 'retained computed result'
    assert json.loads((case / '.foamagent/visual-review/final.json').read_text())['action'] == 'unresolved'


def test_declined_writer_after_visual_remeshing_restores_matching_mesh_and_fields(visual_case):
    """No writer edits does not mean no transaction edits: the mesh already changed."""
    state = visual_case
    case = Path(state['case_dir'])
    (case/'constant/polyMesh').mkdir(parents=True)
    (case/'constant/polyMesh/points').write_text('completed mesh')
    (case/'1').mkdir()
    (case/'1/U').write_text('completed field on completed mesh')
    inputs = case/'.foamagent/inputs/source'
    (inputs/'constant/polyMesh').mkdir(parents=True)
    (inputs/'constant/polyMesh/points').write_text('completed canonical mesh')
    state['case_input_source_dir'] = str(inputs)
    _responses(state, [_inspect(), _repair('mesh')])
    state.update(review.review_visual_results(state))
    (case/'constant/polyMesh/points').write_text('replacement mesh with different cells')
    (inputs/'constant/polyMesh/points').write_text('replacement canonical mesh')
    rejected = {'error_logs':[{'file':'constant/polyMesh','error_content':'Directory is not an input-file task'}],
                'solver_execution':{'executed':False,'error_logs':['Declined task']}}
    result = review.finish_unapplied_visual_repair(state, rejected)
    assert result['workflow_status'] == 'partial_success'
    assert result['termination_reason'] == 'visual_review_repair_unavailable'
    assert result['visual_review_report']['action'] == 'unresolved'
    assert result['solver_execution'] == {'executed':True,'error_logs':[]}
    assert (case/'constant/polyMesh/points').read_text() == 'completed mesh'
    assert (case/'1/U').read_text() == 'completed field on completed mesh'
    assert (inputs/'constant/polyMesh/points').read_text() == 'completed canonical mesh'
    archive = Path(result['visual_review_report']['failed_candidate'])
    assert (archive/'result/constant/polyMesh/points').read_text() == 'replacement mesh with different cells'


@pytest.mark.parametrize('reason',['hpc_job_state_unconfirmed','hpc_submission_unconfirmed'])
@pytest.mark.parametrize('where',['state','result'])
def test_unapplied_visual_repair_does_not_restore_while_remote_writer_is_unconfirmed(visual_case, reason, where):
    state = visual_case
    _responses(state, [_inspect(), _repair()])
    state.update(review.review_visual_results(state))
    result = {'error_logs':[{'file':'Allrun','error_content':'Declined edit'}]}
    (state if where == 'state' else result)['termination_reason'] = reason
    case = Path(state['case_dir'])
    (case/'0/U').write_text('possibly written by a live remote job')
    assert review.finish_unapplied_visual_repair(state, result) == result
    assert (case/'0/U').read_text() == 'possibly written by a live remote job'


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


def test_reobserving_an_imported_case_replaces_stale_images(tmp_path, monkeypatch):
    """Inherited review directories work, and old PNGs cannot satisfy a new observation."""
    from services import visual_observation as observer, visualization

    directory = tmp_path / '.foamagent/visual-review/round-001/observation-00'
    directory.mkdir(parents=True)
    image_path = directory / 'plot-00.png'
    Image.new('RGB', (16, 16), 'red').save(image_path)
    metadata = directory / 'metadata.json'
    metadata.write_text(json.dumps([dict(output_path=str(image_path), actual_time=0)]))

    def render(command, **kwargs):
        assert not image_path.exists()
        Image.new('RGB', (16, 16), 'blue').save(image_path)
        metadata.write_text(json.dumps([dict(output_path=str(image_path), actual_time=1)]))

    monkeypatch.setattr(visualization, 'run_owned_process', render)
    request = ObservationRequest(question='Inspect the current result', plots=[dict(
        kind='geometry', field=None, time=1, region=None, component=None, description='Current mesh')])
    result = observer.observe_results(str(tmp_path), request,
                                     '.foamagent/visual-review/round-001/observation-00')
    assert not result['error'] and result['artifacts'][0]['actual_time'] == 1
    with Image.open(image_path) as image:
        assert image.getpixel((0, 0)) == (0, 0, 255)


def test_native_field_reader_uses_private_export_and_selects_volume_not_patches(tmp_path, monkeypatch):
    """Native field expansion cannot edit original inputs or substitute boundary surfaces."""
    import pyvista as pv
    from services import visual_observation as observer

    source = tmp_path / 'case'
    (source / '0').mkdir(parents=True)
    original = 'internalField uniform 333;\n#includeEtc "caseDicts/setConstraintTypes"\n'
    (source / '0/T').write_text(original)
    output = source / '.foamagent/observation'
    output.mkdir(parents=True)

    def export(command, *, working_dir, **kwargs):
        work = Path(working_dir)
        assert work != source and (work / '0/T').read_text() == original
        (work / '0/T').write_text('expanded only in private export workspace')
        vtk = work / 'VTK'
        vtk.mkdir()
        volume = pv.ImageData(dimensions=(3, 3, 2)).cast_to_unstructured_grid()
        volume.cell_data['T'] = [333.] * volume.n_cells
        volume.save(vtk / 'internal.vtu')
        pv.Sphere().save(vtk / 'boundary.vtk')
        return SimpleNamespace(stdout='Native export completed', stderr='')

    monkeypatch.setattr(observer, 'run_openfoam_utility', export)
    spec = observer.ObservationPlot(kind='surface', field='T', time=0, region=None,
                                    component=None, description='Initial temperature')
    result = observer._native_volume(str(source), output, spec, 0, 'foundation-v10')
    assert (source / '0/T').read_text() == original
    assert list(result) == ['internalMesh']
    assert set(result['internalMesh']['T']) == {333.}
    assert {path.name for path in output.iterdir()} == {'export.log'}


@pytest.mark.parametrize('component,expected', [(None, [5., 13.]), (0, [3., 5.])])
def test_original_cell_profile_keeps_discontinuities_and_void_gaps(component, expected):
    """Interpolated probes cannot conceal a missing fluid interval or add resolution."""
    import numpy as np
    import pyvista as pv
    from services.visual_observation import ObservationPlot, _cell_profile_data

    left = pv.ImageData(dimensions=(2, 2, 2), origin=(0, 0, 0)).cast_to_unstructured_grid()
    right = pv.ImageData(dimensions=(2, 2, 2), origin=(2, 0, 0)).cast_to_unstructured_grid()
    left.cell_data['U'] = [[3., 4., 0.]]
    right.cell_data['U'] = [[5., 12., 0.]]
    combined = left.merge(right)
    request = ObservationPlot(kind='profile', field='U', time=1, region=None,
        component=component, line_start=[.1, .5, .5], line_end=[2.9, .5, .5],
        profile_sampling='cell', description='Test source cells and the unsolved gap')
    result = _cell_profile_data({'internalMesh': combined}, request)
    samples = result['samples']
    assert result['distinct_source_cells'] == 2
    assert samples['values'] == [expected[0], None, expected[1]]
    assert samples['cell_ids'][1] == -1
    assert samples['coordinates'][0] == [.1, .5, .5]
    assert samples['cell_centers'][0] == [.5, .5, .5]
    assert samples['cell_centers'][1] is None
    assert samples['coordinates'][-1][0] > 2
    assert result['probe_count'] > result['distinct_source_cells']
    assert np.isfinite(result['field_range']['min'])


def test_original_cell_profile_scalar_rejects_empty_or_degenerate_probes():
    import pyvista as pv
    from services.visual_observation import ObservationPlot, _cell_profile_data

    mesh = pv.ImageData(dimensions=(3, 2, 2))
    mesh.cell_data['p'] = [1., 7.]
    request = ObservationPlot(kind='profile', field='p', time=None, region=None,
        component=None, line_start=[.1, .5, .5], line_end=[1.9, .5, .5],
        profile_sampling='cell', description='Inspect the original pressure jump')
    result = _cell_profile_data({'internalMesh': mesh}, request)
    assert result['samples']['values'] == [1., 7.]
    request.line_start, request.line_end = [4, 4, 4], [5, 4, 4]
    with pytest.raises(ValueError, match='does not intersect'):
        _cell_profile_data({'internalMesh': mesh}, request)
    request.line_end = request.line_start
    with pytest.raises(ValueError, match='distinct endpoints'):
        _cell_profile_data({'internalMesh': mesh}, request)


def test_selected_reference_inputs_reach_review_and_audit_without_replacing_requirement(visual_case):
    state = visual_case
    reference = '<tutorials>Selected native numerical inputs; planning advice may be wrong.</tutorials>'
    state['tutorial_reference'] = reference
    original = state['user_requirement']
    calls = _responses(state, [_inspect(), _step('pass')])
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == 'pass'
    assert len(calls) == 3
    for call in calls:
        context = call['context']
        assert context['original_requirement'] == original
        assert context['implementation_reference']['content'] == reference
        assert context['implementation_reference']['status'] == 'available'
        assert 'not a validated solution' in context['implementation_reference']['scope']


def test_reference_context_is_byte_bounded_and_never_reads_result_directories(tmp_path):
    (tmp_path/'GT').mkdir()
    (tmp_path/'GT/result').write_text('held-out result must not enter the reviewer')
    unavailable = review._implementation_reference_context({'case_dir':str(tmp_path)})
    assert unavailable['status'] == 'unavailable' and 'content' not in unavailable
    bounded = review._implementation_reference_context(
        {'case_dir':str(tmp_path), 'tutorial_reference':'输入数据'*30}, max_bytes=7)
    assert bounded['status'] == 'truncated' and len(bounded['content'].encode()) <= 7
    assert 'excerpts' in bounded['scope'] and 'held-out' not in str(bounded)


def test_catalog_spatial_support_locates_an_entire_extremum_plateau():
    from services.visual_observation import _spatial_extrema
    positions = [[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]]
    support = _spatial_extrema([0., 0., 1., 1.], positions, 'cell_centers')
    assert support['quantity'] == 'scalar'
    assert support['maximum']['center'] == [2.5, 1., 0.]
    assert support['maximum']['bounds'] == [2., 3., 1., 1., 0., 0.]
    assert support['maximum']['samples'] == 2
    assert support['minimum']['center'] == [.5, 0., 0.]


def _selected_input_reference():
    return ('<tutorials>\n<directory_begin>directory name: system\n'
            '<file_begin>file name: fvSchemes\n<file_content>ABCDE</file_content>\n'
            '</file_end>\n</directory_end>\n</tutorials>')


def test_reference_input_index_and_chunks_remain_available_beyond_initial_excerpt():
    from services.reference_inputs import reference_input_catalog, read_reference_inputs
    reference = _selected_input_reference()
    catalog = reference_input_catalog(reference, max_bytes=12)
    assert catalog['status'] == 'truncated'
    assert catalog['files'] == [{'path':'system/fvSchemes','bytes':5}]
    chunk = read_reference_inputs(reference, [{'path':'system/fvSchemes','offset':2,'max_bytes':2}])['files'][0]
    assert chunk['content'] == 'CD' and chunk['next_offset'] == 4 and chunk['status'] == 'truncated'
    final = read_reference_inputs(reference, [{'path':'system/fvSchemes','offset':4,'max_bytes':2}])['files'][0]
    assert final['content'] == 'E' and final['status'] == 'available'


def test_reference_input_reads_never_open_case_or_external_result_paths(tmp_path):
    from services.reference_inputs import read_reference_inputs
    (tmp_path/'GT').mkdir()
    secret = tmp_path/'GT/result'
    secret.write_text('held-out result must stay offline')
    response = read_reference_inputs(_selected_input_reference(), [
        {'path':str(secret)}, {'path':'../GT/result'}, {'path':'system/fvSchemes','max_bytes':2}])
    assert [p['status'] for p in response['files']] == ['unavailable','unavailable','truncated']
    assert response['files'][-1]['content'] == 'AB'
    assert 'held-out result' not in str(response)


def test_reference_only_observation_cannot_replace_current_image_evidence(visual_case):
    state = visual_case
    state['tutorial_reference'] = _selected_input_reference()
    reference = _step('inspect')
    reference['observation'] = dict(question='Read the selected numerical input before deciding.',
        reference_files=[dict(path='system/fvSchemes')], plots=[])
    calls = _responses(state, [reference, _step('pass'), _inspect(), _step('pass')])
    result = review.review_visual_results(state)
    turns = result['visual_review_history'][-1]['observations']
    assert turns[0]['observation']['reference_inputs']['files'][0]['content'] == 'ABCDE'
    assert turns[0]['observation']['artifacts'] == []
    assert turns[1]['decision']['action'] == 'inspect'
    assert turns[1]['observation']['artifacts']
    assert calls[1]['context']['allowed_actions'] == ['inspect','unresolved']
    assert 'structured_response_correction' in calls[2]['context']
    assert result['visual_review_history'][-1]['response_validation_errors']
    assert not calls[0]['images'] and calls[-1]['images']
    assert result['visual_review_report']['action'] == 'pass'


def test_completed_rerun_requires_new_observation_instead_of_repeating_prepared_repair(visual_case):
    state = visual_case
    state['last_repair'] = {'updated_files':['constant/numericalControl']}
    state['visual_review_reruns'] = 1
    state['visual_review_history'] = [{'round':1,'report':_repair(),
                                     'observations':[],'artifacts':[]}]
    # The stale repair narrative cannot dispatch another edit before new images.
    calls = _responses(state, [_repair(), _inspect(), _step('pass')])
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == 'pass'
    assert calls[0]['context']['allowed_actions'] == ['inspect','unresolved']
    assert 'completed after the last applied changes' in calls[0]['context']['current_result_status']
    assert 'structured_response_correction' in calls[1]['context']
    assert calls[-1]['images']
    assert not result.get('rewrite_plan') and not result.get('visual_review_checkpoint')
    assert len(result['visual_review_history']) == 2


def test_slice_metadata_measures_the_cut_instead_of_the_whole_domain(tmp_path, monkeypatch, native_display):
    import numpy as np
    import pyvista as pv
    from services import visual_observation as observer

    mesh = pv.ImageData(dimensions=(4, 3, 2)).cast_to_unstructured_grid()
    centers = mesh.cell_centers().points
    mesh = mesh.extract_cells((centers[:, 0] < 1) | (centers[:, 1] > 1))
    mesh.cell_data['U'] = np.tile([-2., 0., 0.], (mesh.n_cells, 1))
    reader = SimpleNamespace(time_values=[1.], cell_array_names=['U'],
        set_active_time_value=lambda _: None, disable_all_cell_arrays=lambda: None,
        enable_cell_array=lambda _: None, read=lambda: pv.MultiBlock({'internalMesh': mesh}))
    monkeypatch.setattr(observer, '_reader', lambda _: reader)
    request = ObservationRequest(question='How does the signed flow traverse the cut?', plots=[
        dict(kind='slice', field=field, time=1, region=None, component=component,
             origin=[x, 1.5, .5], normal=[2, 0, 0], view='yz', description='Measure section')
        for x, field, component in [(.5, None, None), (2.5, 'U', 0)]])
    observer._render(tmp_path, tmp_path, request.model_dump())
    upstream, downstream = json.loads((tmp_path / 'metadata.json').read_text())
    assert upstream['bounds'] == downstream['bounds'] == [0., 3., 0., 2., 0., 1.]
    assert upstream['section']['area'] == pytest.approx(2.)
    assert downstream['section']['area'] == pytest.approx(1.)
    assert downstream['section']['bounds'] == pytest.approx([2.5, 2.5, 1., 2., 0., 1.])
    assert downstream['section']['normal'] == [1., 0., 0.]
    assert upstream['section']['field_range'] is None
    assert downstream['section']['field_range'] == {'min': -2., 'max': -2., 'nonfinite_values': 0}


@pytest.mark.parametrize('condition', ['zero', 'mixed', 'nonzero', 'nonfinite'])
def test_vector_observation_never_invents_directions_for_zero_vectors(tmp_path, monkeypatch, condition, native_display):
    import numpy as np
    import pyvista as pv
    from services import visual_observation as observer

    mesh = pv.ImageData(dimensions=(3, 3, 2))
    vectors = np.zeros((mesh.n_points, 3))
    if condition == 'nonzero':
        vectors[:, 1] = -2.
    elif condition == 'mixed':
        vectors[::2, 1] = -2.
    elif condition == 'nonfinite':
        vectors[:, 1] = -2.
        vectors[::2, 0] = np.nan
    mesh.point_data['U'] = vectors
    class Reader:
        time_values = [1.]
        cell_array_names = ['U']
        def set_active_time_value(self, value):
            pass
        def disable_all_cell_arrays(self):
            pass
        def enable_cell_array(self, field):
            pass
        def read(self):
            return pv.MultiBlock({'internalMesh': mesh})
    monkeypatch.setattr(observer, '_reader', lambda _: Reader())
    glyph_sources = []
    actual_glyph = pv.DataSetFilters.glyph
    def capture(self, *args, **kwargs):
        glyph_sources.append(np.asarray(self.point_data[kwargs['orient']]).copy())
        return actual_glyph(self, *args, **kwargs)
    monkeypatch.setattr(pv.DataSetFilters, 'glyph', capture)
    request = ObservationRequest(question='Which measured vectors have a direction?', plots=[dict(
        kind='vectors', field='U', component=None, time=1, region='internalMesh', view='xy', show_mesh=True,
        description='Inspect measured direction without inventing motion at stationary points')])
    observer._render(tmp_path, tmp_path, request.model_dump())
    record = json.loads((tmp_path/'metadata.json').read_text())[0]
    finite = np.isfinite(vectors).all(axis=1)
    nonzero = np.any(vectors != 0, axis=1)
    expected = vectors[finite & nonzero]
    assert record['vector_glyphs']['displayed_vectors'] == len(expected)
    assert record['vector_glyphs']['zero_vectors_omitted'] == int((finite & ~nonzero).sum())
    assert record['vector_glyphs']['nonfinite_vectors_omitted'] == int((~finite).sum())
    if len(expected):
        assert len(glyph_sources) == 1
        np.testing.assert_array_equal(glyph_sources[0], expected)
    else:
        assert not glyph_sources
    with Image.open(record['output_path']) as image:
        assert image.width == 1000 and image.height == 750


def test_failed_visual_trial_restores_completed_case_and_preserves_failed_candidate(visual_case, monkeypatch):
    """Replacing a working case is transactional; a failed trial is retained as evidence."""
    from services.visual_checkpoint import restore_visual_checkpoint

    state = visual_case
    case = Path(state['case_dir'])
    (case / '1').mkdir()
    (case / '1/U').write_text('completed field')
    (case / 'log.icoFoam').write_text('Exec : icoFoam\nEnd\n')
    inputs = case / '.foamagent/inputs/source'
    (inputs / '0').mkdir(parents=True)
    (inputs / '0/U').write_text('original input')
    state['case_input_source_dir'] = str(inputs)
    active_log = case / 'workflow.log'
    active_log.write_text('current diagnostics')
    monkeypatch.setattr('services.visual_checkpoint.active_log_paths', lambda: (active_log,))
    _responses(state, [_inspect(), _repair()])
    state.update(review.review_visual_results(state))
    assert state['visual_review_checkpoint']
    state['solver_operations'].append(dict(command='failed replacement'))
    (inputs / '0/U').write_text('failed trial input')
    (case / '0/U').write_text('failed trial input')
    (case / '1/U').write_text('incomplete field')
    (case / 'log.icoFoam').write_text('FOAM FATAL ERROR')
    state.update(workflow_status='failed', termination_reason='max_review_loop_reached',
                 error_logs=[dict(file='Allrun', error_content='Trial failed')],
                 solver_execution=dict(executed=True, error_logs=['Trial failed']))
    result = restore_visual_checkpoint(state)
    assert result['workflow_status'] == 'partial_success' and workflow_exit_code(result) != 0
    assert result['visual_review_report']['action'] == 'unresolved'
    assert result['solver_execution'] == dict(executed=True, error_logs=[])
    assert result['solver_operations'] == []
    assert (case / '0/U').read_text() == 'original input'
    assert (inputs / '0/U').read_text() == 'original input'
    assert (case / '1/U').read_text() == 'completed field'
    assert (case / 'log.icoFoam').read_text().endswith('End\n')
    assert active_log.read_text() == 'current diagnostics'
    failed = Path(result['visual_review_report']['failed_candidate'])
    assert (failed / 'result/1/U').read_text() == 'incomplete field'
    assert (failed / 'inputs/0/U').read_text() == 'failed trial input'


@pytest.mark.parametrize('failure', ['staging', 'publishing'])
def test_result_switch_keeps_current_case_and_inputs_on_failure(tmp_path, monkeypatch, failure):
    from services import visual_checkpoint

    case = tmp_path / 'work'
    inputs = case / '.foamagent/inputs/source'
    inputs.mkdir(parents=True)
    field, source = case / 'field', inputs / 'input'
    field.write_text('baseline field')
    source.write_text('baseline input')
    state = {'case_dir': str(case), 'case_input_source_dir': str(inputs)}
    checkpoint = visual_checkpoint.save_visual_checkpoint(state, 1)
    snapshot = Path(checkpoint['directory'])
    field.write_text('candidate field')
    source.write_text('candidate input')

    copytree = visual_checkpoint.shutil.copytree
    rename = Path.rename

    def fail_copy(origin, destination, *args, **kwargs):
        if failure == 'staging' and origin == snapshot / 'inputs':
            raise OSError('Simulated staging failure')
        return copytree(origin, destination, *args, **kwargs)

    def fail_rename(origin, destination):
        if failure == 'publishing' and destination == inputs and origin.name == 'new':
            assert field.read_text() == 'baseline field'
            raise OSError('Simulated publishing failure')
        return rename(origin, destination)

    monkeypatch.setattr(visual_checkpoint.shutil, 'copytree', fail_copy)
    monkeypatch.setattr(Path, 'rename', fail_rename)
    with pytest.raises(OSError, match=f'Simulated {failure} failure'):
        visual_checkpoint.select_visual_checkpoint(state, checkpoint)
    assert field.read_text() == 'candidate field'
    assert source.read_text() == 'candidate input'
    assert (snapshot / 'result/field').read_text() == 'baseline field'
    assert (snapshot / 'inputs/input').read_text() == 'baseline input'


@pytest.mark.parametrize('reason', ['hpc_submission_unconfirmed', 'hpc_job_state_unconfirmed'])
def test_visual_rollback_never_changes_a_case_with_an_unconfirmed_remote_writer(visual_case, reason):
    from services.visual_checkpoint import restore_visual_checkpoint

    state = visual_case
    _responses(state, [_inspect(), _repair()])
    state.update(review.review_visual_results(state))
    state.update(workflow_status='failed', termination_reason=reason)
    path = Path(state['case_dir']) / '0/U'
    path.write_text('possibly still owned by the submitted job')
    assert restore_visual_checkpoint(state) is state
    assert path.read_text() == 'possibly still owned by the submitted job'


@pytest.mark.parametrize("proposed_action", ["repair", "unresolved"])
def test_decision_audit_revises_unsupported_conclusion_without_changing_case(visual_case, proposed_action):
    state = visual_case
    draft = _repair() if proposed_action == "repair" else _step("unresolved")
    calls = _responses(state, [_inspect(), draft], audits=[_step("pass")])
    result = review.review_visual_results(state)
    assert result["workflow_status"] == "success"
    assert not result.get("rewrite_plan") and not result.get("visual_review_checkpoint")
    assert Path(state["case_dir"], "0/U").read_text() == "original input"
    turn = result["visual_review_history"][0]["observations"][-1]
    assert turn["proposed_decision"]["action"] == proposed_action and turn["decision"]["action"] == "pass"
    assert calls[-1]["images"] == calls[-2]["images"]
    assert calls[-1]["context"]["original_requirement"] == state["user_requirement"]


def test_decision_audit_can_withhold_acceptance_or_request_more_evidence(visual_case):
    state = visual_case
    _responses(state, [_inspect(), _step("pass")], audits=[_step("unresolved")])
    result = review.review_visual_results(state)
    assert result["workflow_status"] == "partial_success"
    assert result["visual_review_report"]["action"] == "unresolved"

    state["visual_review_history"] = result["visual_review_history"]
    _responses(state, [_inspect(), _step("pass"), _step("pass")],
               audits=[_inspect(), _step("pass")])
    result = review.review_visual_results(state)
    assert result["workflow_status"] == "success"
    assert len(result["visual_review_history"][-1]["artifacts"]) == 2


def test_decision_audit_failure_cannot_fall_back_to_an_unaudited_pass(visual_case):
    state = visual_case
    _responses(state, [_inspect(), _step("pass")], audits=[])
    result = review.review_visual_results(state)
    assert result["workflow_status"] == "partial_success"
    assert result["termination_reason"] == "visual_review_failed"
    assert result["visual_review_report"]["action"] == "unresolved"
    turn = result["visual_review_history"][-1]["observations"][-1]
    assert turn["proposed_decision"]["action"] == "pass" and turn["decision"] is None


def _codex_test_service(wrapper):
    from utils import LLMService
    service = LLMService.__new__(LLMService)
    service.llm = wrapper
    service._config = Config()
    service.model_provider = "openai-codex"
    for name in ("total_calls", "failed_calls", "retry_count", "total_prompt_tokens", "total_completion_tokens", "total_tokens"):
        setattr(service, name, 0)
    return service


def _fake_codex_response(data, stream):
    if stream:
        event = {"type": "response.failed" if data.get("error") else "response.completed", "response": data}
        return SimpleNamespace(ok=True, iter_lines=lambda **kw: iter(["data: " + json.dumps(event)]))
    return SimpleNamespace(ok=True, json=lambda: data)


@pytest.mark.parametrize("persistent", [False, True])
def test_truncated_stream_retries_identical_evidence_without_accepting_partial_text(tmp_path, monkeypatch, persistent):
    import utils
    service = _codex_test_service(utils._CodexResponsesWrapper("unused", "test", stream=True))
    path = tmp_path / "field.png"
    Image.new("RGB", (16, 16), "blue").save(path)
    payloads = []

    def interrupted(**kwargs):
        # Even syntactically complete text is not a completed provider response.
        yield "data: " + json.dumps({"type": "response.output_text.delta", "delta": json.dumps(_step("pass"))})
        raise utils.requests.exceptions.ChunkedEncodingError("Response ended prematurely")

    def post(*args, **kwargs):
        payloads.append(kwargs["json"])
        if persistent or len(payloads) == 1:
            return SimpleNamespace(ok=True, iter_lines=interrupted)
        return _fake_codex_response({"status": "completed", "output_text": json.dumps(_step("unresolved"))}, True)

    monkeypatch.setattr(utils.requests, "post", post)
    monkeypatch.setattr(utils.time, "sleep", lambda _: None)
    args = dict(pydantic_obj=review.VisualReviewStep, image_paths=[path])
    if persistent:
        with pytest.raises(utils.requests.exceptions.ChunkedEncodingError, match="ended prematurely"):
            service.invoke("Inspect the saved result", review.VISUAL_REVIEW_PROMPT, **args)
        assert len(payloads) == 4 and service.failed_calls == 1
    else:
        result = service.invoke("Inspect the saved result", review.VISUAL_REVIEW_PROMPT, **args)
        assert result.action == "unresolved" and len(payloads) == 2 and service.failed_calls == 0
    assert all(payload == payloads[0] for payload in payloads)
    assert payloads[0]["input"][-1]["content"][1]["type"] == "input_image"
    assert payloads[0]["text"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize("code", ["invalid_prompt", "authentication_error"])
def test_nontransient_response_errors_are_not_retried(monkeypatch, code):
    import utils
    service = _codex_test_service(utils._CodexResponsesWrapper("unused", "test", stream=True))
    calls = []
    def post(*args, **kwargs):
        calls.append(kwargs["json"])
        return _fake_codex_response({"status": "failed", "error": {"code": code}}, True)
    monkeypatch.setattr(utils.requests, "post", post)
    with pytest.raises(RuntimeError, match=code):
        service.invoke("Inspect", pydantic_obj=review.VisualReviewStep)
    assert len(calls) == 1


def test_codex_subscription_uses_current_cache_for_each_request(monkeypatch):
    import utils

    cache = ['initial', 'test-account']
    monkeypatch.setattr(utils.LLMService, '_load_codex_oauth', lambda _: tuple(cache))
    service = utils.LLMService(SimpleNamespace(model_provider='openai-codex', model_version='test'))
    sent = []

    def post(url, **kwargs):
        sent.append((kwargs['headers']['Authorization'], kwargs['headers']['ChatGPT-Account-Id']))
        return _fake_codex_response({'status': 'completed', 'output_text': 'OK'}, True)

    monkeypatch.setattr(utils.requests, 'post', post)
    assert service.invoke('Inspect') == 'OK'
    cache[0] = 'rotated'
    assert service.invoke('Inspect again') == 'OK'
    assert sent == [('Bearer initial', 'test-account'), ('Bearer rotated', 'test-account')]
    cache[1] = 'different-account'
    with pytest.raises(ValueError, match='account in the credential cache changed'):
        service.invoke('Inspect again')
    assert len(sent) == 2


@pytest.fixture
def native_flux_case(tmp_path):
    import pyvista as pv
    from services.visual_observation import ObservationPlot

    case = tmp_path / "case"
    (case / "1").mkdir(parents=True)
    (case / "system").mkdir()
    (case / "system/controlDict").write_text("application icoFoam;")
    (case / "1/phi").write_text("FoamFile { class surfaceScalarField; }\ndimensions [1 0 -1 0 0 0 0];\n")
    (case / "1/U").write_text("FoamFile { class volVectorField; }\ndimensions [0 1 -1 0 0 0 0];\n")
    grid = pv.ImageData(dimensions=(3, 3, 2)).cast_to_unstructured_grid()
    data = pv.MultiBlock({"internalMesh": grid, "boundary": pv.MultiBlock({"inlet": grid, "outlet": grid})})
    spec = ObservationPlot(kind="patch_sum", field="phi", time=1, region=None, component=None,
                           patches=["inlet", "outlet"], description="Measure signed boundary flux and mass balance")
    output = tmp_path / "observations"
    output.mkdir()
    return case, output, data, spec


def test_native_patch_sums_return_current_values_units_and_image_without_editing_case(native_flux_case, monkeypatch):
    from services import visual_observation as observer

    case, output, data, spec = native_flux_case
    stale = case / "postProcessing/foamagentPatch0/1/surfaceFieldValue.dat"
    stale.parent.mkdir(parents=True)
    stale.write_text("1 999\n")
    original = {str(p.relative_to(case)): p.read_bytes() for p in case.rglob("*") if p.is_file()}
    def run(command, *, working_dir, **kwargs):
        clone = Path(working_dir)
        assert clone != case and not (clone / "postProcessing").exists()
        assert command[0] == "postProcess" and command[-2] == "-time" and float(command[-1]) == 1
        assert 'fields ("phi");' in (clone / "system/foamagentPatchSums").read_text()
        for index, value in enumerate([-0.5, 0.500042]):
            path = clone / f"postProcessing/foamagentPatch{index}/1/surfaceFieldValue.dat"
            path.parent.mkdir(parents=True)
            path.write_text(f"# Native output\n1 {value}\n")
        return SimpleNamespace(returncode=0, stdout="Native post-processing End", stderr="")
    reader = SimpleNamespace(time_values=[0, 1], set_active_time_value=lambda _: None,
                             disable_all_cell_arrays=lambda: None, read=lambda: data)
    monkeypatch.setattr(observer, "_reader", lambda _: reader)
    monkeypatch.setattr(observer, "run_openfoam_utility", run)
    request = ObservationRequest(question="Does the native patch flux conserve mass?", plots=[spec])
    observer._render(str(case), output, request.model_dump(), "foundation-v10")
    record = json.loads((output / "metadata.json").read_text())[0]
    assert record["patch_sums"] == {"inlet": -0.5, "outlet": 0.500042}
    assert record["dimensions"] == [1, 0, -1, 0, 0, 0, 0] and record["actual_time"] == 1
    assert "saved native face values" in record["sampling_basis"]
    Image.open(record["output_path"]).verify()
    assert {item.name for item in (output / 'native-00').iterdir()} == {'postprocess.log'}
    assert original == {str(p.relative_to(case)): p.read_bytes() for p in case.rglob("*") if p.is_file()}


@pytest.mark.parametrize("invalid", ["patch", "volume_field", "region"])
def test_patch_sum_never_guesses_missing_patches_fields_or_region(native_flux_case, monkeypatch, invalid):
    from services import visual_observation as observer
    case, output, data, spec = native_flux_case
    def forbidden(*args, **kwargs):
        pytest.fail("An unavailable native measurement must not execute or reconstruct fields")
    monkeypatch.setattr(observer, "run_openfoam_utility", forbidden)
    if invalid == "patch":
        spec.patches = ["missing"]
    elif invalid == "volume_field":
        spec.field = "U"
    else:
        spec.region = "missing/internalMesh"
    with pytest.raises(ValueError):
        observer._native_patch_sum(str(case), output, spec, 1, data, "foundation-v10")


@pytest.mark.parametrize("returned", ["missing", "old_time"])
def test_patch_measurement_success_requires_current_native_scalar_output(native_flux_case, monkeypatch, returned):
    from services import visual_observation as observer
    case, output, data, spec = native_flux_case
    def run(command, *, working_dir, **kwargs):
        if returned == "old_time":
            path = Path(working_dir) / "postProcessing/foamagentPatch0/0/surfaceFieldValue.dat"
            path.parent.mkdir(parents=True)
            path.write_text("0 -0.5\n")
        return SimpleNamespace(returncode=0, stdout="End", stderr="")
    monkeypatch.setattr(observer, "run_openfoam_utility", run)
    with pytest.raises(ValueError):
        observer._native_patch_sum(str(case), output, spec, 1, data, "foundation-v10")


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


@pytest.mark.parametrize('corrected_action', ['repair', 'unresolved'])
def test_experiment_selection_conflict_is_corrected_before_changing_results(visual_case, corrected_action):
    state = visual_case
    case = Path(state['case_dir'])
    (case / '1').mkdir()
    (case / '1/U').write_text('completed baseline')
    plan = _repair()
    plan['experiment'] = _experiment()
    _responses(state, [_inspect(), plan])
    state.update(review.review_visual_results(state))
    baseline = Path(state['visual_review_checkpoint']['directory'])
    (case / '1/U').write_text('completed candidate')
    (case / '0/U').write_text('candidate input')
    calls = []

    def invoke(prompt, system, *, pydantic_obj, image_paths):
        context = json.loads(prompt)
        calls.append((context, list(image_paths)))
        assert (case / '1/U').read_text() == 'completed candidate'
        if 'structured_response_correction' in context:
            decision = _repair() if corrected_action == 'repair' else _step('unresolved')
            decision['experiment_assessment'] = _assess(
                'current' if corrected_action == 'repair' else 'run-001')
        elif 'proposed_conclusion' in context:
            decision = _repair()
            decision['experiment_assessment'] = _assess('run-001')
        else:
            decision = _step('unresolved')
            decision['experiment_assessment'] = _assess('run-001')
        return _respond(pydantic_obj, context, decision)

    state['llm_service'] = SimpleNamespace(invoke=invoke)
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == corrected_action
    assert result['termination_reason'] != 'visual_review_failed'
    assert len(calls) == 3 and calls[1][1] == calls[2][1] and calls[2][1]
    assert calls[1][0] == {k: v for k, v in calls[2][0].items()
                          if k != 'structured_response_correction'}
    assert len(result['visual_review_history'][-1]['response_validation_errors']) == 1
    assert result['visual_review_study']['pending'] is None
    assert (baseline / 'result/1/U').read_text() == 'completed baseline'
    candidate = Path(result['visual_review_study']['runs'][-1]['checkpoint']['directory'])
    assert (candidate / 'result/1/U').read_text() == 'completed candidate'
    assert (case / '1/U').read_text() == (
        'completed candidate' if corrected_action == 'repair' else 'completed baseline')
    assert result.get('visual_review_reruns', state['visual_review_reruns']) == (
        state['visual_review_reruns'] + (corrected_action == 'repair'))
    assert state['user_requirement'] == 'Preserve this original physical problem'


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
    calls = _responses(state, [decision, fallback] if confounded else [decision])
    result = review.review_visual_results(state)
    assert calls[0]['context']['current_image_count'] == 1
    assert len(calls[0]['images']) == 2
    experiment = result['visual_review_study']['experiments'][0]
    assert 'system/blockMeshDict' in {entry['path'] for entry in experiment['actual_input_changes']['changes']}
    assert len(experiment['comparison']['runs']) == 2
    assert result['visual_review_study']['pending'] is None
    assert (baseline / 'result/1/U').read_text() == 'completed baseline'
    if not confounded:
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


def test_old_run_images_cannot_authorize_current_result(visual_case):
    state = visual_case
    _responses(state, [_inspect(), _repair()])
    state.update(review.review_visual_results(state))
    previous = _inspect()
    previous['observation'].update(run_ids=['run-001'])
    previous['observation']['plots'][0].update(time=1, origin=[0.5, 0.5, 0.5])
    calls = _responses(state, [previous, _step('unresolved')])
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == 'unresolved'
    assert calls[-1]['context']['current_image_count'] == 0
    assert calls[-1]['context']['allowed_actions'] == ['inspect', 'unresolved']
    assert calls[-1]['images']


def test_cross_run_observation_pins_scales_and_reads_snapshot(visual_case):
    from services.visual_study import start_run, retain_run, observe_runs
    state = visual_case
    study, baseline_id = start_run(None, 1, {'times': [0, 1]})
    retain_run(state, study, baseline_id)
    study, current_id = start_run(study, 2, {'times': [0, 1]})
    request = ObservationRequest.model_validate(_experiment()['measurements'])
    request.run_ids = [baseline_id, 'current']
    calls = []
    def observer(case, request, output, **kwargs):
        calls.append((request.model_dump(), kwargs))
        return dict(error=None, artifacts=[dict(actual_time=1, output_path='image.png',
                    camera=[[0, 0, 5], [0.5, 0.5, 0.5], [0, 1, 0]], color_limits=[0, 2])])
    result = observe_runs(state, study, current_id, request, 'comparison', observer)
    assert calls[0][1]['result_source'].endswith('run-001/result')
    assert 'result_source' not in calls[1][1]
    assert calls[1][0]['plots'][0]['color_limits'] == [0, 2]
    assert calls[1][0]['plots'][0]['camera_position'] == [0, 0, 5]
    assert request.plots[0].color_limits is None  # Caller definition remains unchanged.
    assert {a['run_id'] for a in result['artifacts']} == {'run-001', 'run-002'}
    request.run_ids = ['../../outside']
    with pytest.raises(ValueError, match='Unknown'):
        observe_runs(state, study, current_id, request, 'comparison', observer)


def test_cross_run_auto_scales_show_values_outside_baseline_range(visual_case):
    from services.visual_study import start_run, retain_run, observe_runs

    state = visual_case
    study, baseline = start_run(None, 1, {'times': [1]})
    retain_run(state, study, baseline)
    study, current = start_run(study, 2, {'times': [1]})
    payload = _experiment()['measurements']
    payload['plots'].append({**payload['plots'][0], 'color_limits': [4, 6]})
    request = ObservationRequest.model_validate({**payload, 'run_ids': [baseline, 'current']})
    calls = []

    def observer(case, plan, destination, **kwargs):
        derived = [5, 5] if kwargs.get('result_source') else [3, 9]
        calls.append((destination, [spec.color_limits for spec in plan.plots]))
        return dict(error=None, artifacts=[dict(
            output_path=f'{destination}/plot-{i:02d}.png', color_limits=spec.color_limits or derived,
            plotted_range=dict(min=derived[0], max=derived[1])) for i, spec in enumerate(plan.plots)])

    observed = observe_runs(state, study, current, request, 'comparison', observer)
    assert observed['error'] is None and observed['expanded_plot_scales'] == {0: [3, 9]}
    assert [values for _, values in calls] == [[None, [4, 6]], [[5, 5], [4, 6]], [[3, 9]], [[3, 9]]]
    for run in observed['runs']:
        first, second = run['artifacts']
        assert first['color_limits'] == [3, 9] and '/matched-scales/' in first['evidence_id']
        assert second['color_limits'] == [4, 6] and '/matched-scales/' not in second['evidence_id']
    assert request.plots[0].color_limits is None


def test_time_window_resolves_one_exact_time_for_every_measurement(visual_case, monkeypatch):
    from services import visual_study as study_service

    state = visual_case
    baseline_catalog = {'times': [0, .2, .4, .6, .8]}
    study, baseline_id = study_service.start_run(None, 1, baseline_catalog)
    study_service.retain_run(state, study, baseline_id)
    study, current_id = study_service.start_run(study, 2, {'times': [0, .2, .4, .7, .800001]})
    plan = _experiment()
    plan['measurements'].update(alignment=dict(basis='physical_time', time_window=[.2, .9],
        rationale='The comparison applies anywhere in the specified window'),
        field_comparison=dict(field='U', component=0, region='internalMesh', time=None))
    plan['measurements']['plots'][0]['time'] = None
    validated = study_service.VerificationPlan.model_validate(plan)
    study_service.validate_baseline_times(validated, baseline_catalog)
    with pytest.raises(ValueError, match='No shared saved time'):
        study_service.validate_baseline_times(validated, {'times': [0]})

    request = ObservationRequest.model_validate({**plan['measurements'], 'run_ids': [baseline_id, 'current']})
    rendered = []

    def observer(case_dir, request, relative_dir, **kwargs):
        time = request.plots[0].time
        assert request.alignment is None
        rendered.append(time)
        return dict(error=None, artifacts=[dict(actual_time=time, output_path='image.png')])

    def compare(case_dir, sources, field_request):
        assert field_request.time == .4
        return {'complete_support': True}

    monkeypatch.setattr(study_service, 'compare_completed_fields', compare)
    observed = study_service.observe_runs(state, study, current_id, request, 'comparison', observer)
    assert rendered == [.4, .4]
    assert observed['resolved_time'] == observed['field_comparison']['request']['time'] == .4
    assert request.plots[0].time is None
    assert request.field_comparison.time is None

    # Values that are close, or match only outside the declared interval, supply no pair.
    request.alignment.time_window = [.5, .9]
    observed = study_service.observe_runs(state, study, current_id, request, 'unmatched', observer)
    assert 'No shared saved time' in observed['error'] and not observed['artifacts']
    assert rendered == [.4, .4]
    request.plots[0].time = .6
    with pytest.raises(ValueError, match='time=null'):
        study_service.validate_comparison(request)


def test_unreachable_experiment_time_skips_solver_and_restores_baseline(visual_case, monkeypatch):
    from services.case_workspace import prepare_case_workspace
    from services.solver_attempts import prepare_solver_attempt
    from services.visual_checkpoint import restore_visual_checkpoint
    from services.visual_study import candidate_time_conflict

    state = visual_case
    case = Path(state['case_dir'])
    control = case / 'system/controlDict'
    original = control.read_text()
    workspace = prepare_case_workspace(str(case))
    state['case_input_source_dir'] = str(workspace.source_dir)
    (case / '0.73').mkdir()
    (case / '0.73/U').write_text('completed field')
    monkeypatch.setattr(review, 'result_catalog', lambda _: {'times': [0, .4, .73, 1], 'regions': {}})
    plan = _repair()
    plan['experiment'] = _experiment()
    plan['experiment'].update(kind='time_refinement', candidate_clock='fixed_step')
    plan['experiment']['measurements']['plots'][0]['time'] = .73
    _responses(state, [_inspect(), plan])
    state.update(review.review_visual_results(state))
    study = state['visual_review_study']

    fixed = 'application icoFoam; startFrom startTime; startTime 0; endTime 1; deltaT .2; writeControl timeStep;'
    control.write_text(fixed + ' adjustTimeStep yes;')
    assert candidate_time_conflict(case, workspace.source_dir, study) is None
    control.write_text(fixed + '\n#include "time-controls"\nadjustTimeStep no;')
    assert candidate_time_conflict(case, workspace.source_dir, study) is None
    candidate = fixed + ' adjustTimeStep no;'
    control.write_text(candidate)
    workspace.update_inputs(['system/controlDict'])

    # An alternative predeclared interval contains a reachable baseline output.
    experiment = study['experiments'][study['pending']]
    measurements = experiment['plan']['measurements']
    measurements.update(alignment=dict(basis='physical_time', time_window=[.3, .8], rationale='Known interval'))
    measurements['plots'][0]['time'] = None
    assert candidate_time_conflict(case, workspace.source_dir, study) is None
    measurements.update(alignment=None)
    measurements['plots'][0]['time'] = .73

    stopped, skipped = prepare_solver_attempt(state, 'local')
    assert skipped and not stopped['solver_execution']['executed']
    assert stopped['termination_reason'] == 'visual_review_repair_unverified'
    assert '0.73' in stopped['workflow_message']
    restored = restore_visual_checkpoint(stopped)
    assert restored['visual_review_report']['action'] == 'unresolved'
    assert '0.73' in restored['workflow_message']
    assert not restored['visual_review_reruns']
    assert restored['solver_execution']['executed']
    assert restored['visual_review_study']['pending'] is None
    assert (case / '0.73/U').read_text() == 'completed field'
    assert control.read_text() == original
    archive = Path(restored['visual_review_report']['failed_candidate'])
    assert (archive / 'inputs/system/controlDict').read_text() == candidate
    assert not json.loads((archive / 'failure.json').read_text())['solver_execution']['executed']


def test_matched_field_change_preserves_direction_and_exposes_missing_support(monkeypatch):
    import numpy as np
    import pyvista as pv
    from services import visual_observation as observer

    def frame(nx, dx, ux):
        mesh = pv.ImageData(dimensions=(nx + 1, 2, 2), spacing=(dx, 1, 1))
        vectors = np.array([[value, 0., 0.] for value in ux])
        return mesh, vectors, 1., [0, 1, -1, 0, 0, 0, 0]

    frames = {'baseline': frame(2, 1., [-1, 1]), 'refined': frame(4, .5, [1, 1, -1, -1]),
              'truncated': frame(2, .5, [-1, -1])}
    monkeypatch.setattr(observer, '_field_frame', lambda path, spec: frames[path])
    request = dict(field='U', region='internalMesh', time=1)
    swapped = observer._compare_completed_fields([('old', 'baseline'), ('new', 'refined')], request)
    assert swapped['complete_support']
    pair, = swapped['pairs']
    assert pair['on_baseline_centers']['absolute_rms_change'] == pytest.approx(2.)
    assert pair['on_candidate_centers']['relative_rms_change'] == pytest.approx(2.)
    truncated = observer._compare_completed_fields([('old', 'baseline'), ('new', 'truncated')], request)
    assert not truncated['complete_support']
    sample = truncated['pairs'][0]['on_baseline_centers']
    assert sample['sampled_volume_fraction'] == pytest.approx(.5)
    assert sample['outside_other_mesh_cells'] == 1
    assert sample['absolute_rms_change'] == 0.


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
    _responses(state, [_inspect(), _step('unresolved', required_verification=clause)])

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


def test_grid_study_uses_measured_values_and_rejects_unsupported_estimates():
    from services.visual_study import GridAnalysisRequest, grid_convergence
    request = GridAnalysisRequest(plot_index=0, dimension=2, systematic_family=True, temporal_and_iterative_controlled=True,
        spatial_family_evidence='Uniform two-dimensional refinement',
        temporal_and_iterative_evidence='Steady converged manufactured field')
    # Manufactured second-order error f(h)=3+2h^2, with h=1/sqrt(N).
    runs = [dict(run_id=f'run-{i}', artifacts=[dict(value=3 + 2/n, cells=n,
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


def test_volume_measurement_weights_native_cells_and_preserves_sign():
    import numpy as np
    pv = pytest.importorskip('pyvista')
    from services.visual_observation import ObservationPlot, _volume_measurement
    # Unequal volumes detect arithmetic means and point-interpolation mistakes.
    mesh = pv.RectilinearGrid(np.array([0., 1., 3.]), np.array([0., 1.]), np.array([0., 1.]))
    mesh.cell_data['U'] = np.array([[-2., 0., 0.], [4., 0., 0.]])
    spec = ObservationPlot(kind='volume_mean', field='U', time=1, region=None,
                           component=0, description='Mean signed x velocity')
    result = _volume_measurement({'internalMesh': mesh}, spec)
    assert result['value'] == pytest.approx(2)
    assert result['domain_volume'] == pytest.approx(3)
    spec.kind = 'volume_integral'
    assert _volume_measurement({'internalMesh': mesh}, spec)['value'] == pytest.approx(6)
    mesh.cell_data['U'][0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        _volume_measurement({'internalMesh': mesh}, spec)


def test_volume_measurement_reports_native_box_and_mask_support():
    import numpy as np
    pv = pytest.importorskip('pyvista')
    from services.visual_observation import ObservationPlot, _volume_measurement

    mesh = pv.RectilinearGrid(np.array([0., 1., 3., 6., 10.]), np.array([0., 1.]), np.array([0., 1.]))
    mesh.cell_data['U'] = np.array([[-4., 0., 0.], [-2., 0., 0.], [3., 0., 0.], [7., 0., 0.]])
    mesh.cell_data['alpha.liquid'] = [.99, .2, .95, 1.]
    spec = ObservationPlot(kind='volume_rms', field='U', time=1, region=None, component=0,
        volume_selection=dict(bounds=[0, 6, 0, 1, 0, 1], mask_field='alpha.liquid', mask_range=[.9, 1]),
        description='Measure flow amplitude within the liquid in the observation box')
    regions = {'internalMesh': mesh}
    result = _volume_measurement(regions, spec)
    assert result['value'] == pytest.approx(np.sqrt((16 + 27) / 4))
    assert result['sampled_volume'] == pytest.approx(4)
    assert result['spatial_volume'] == pytest.approx(6)
    assert result['domain_volume'] == pytest.approx(10)
    assert result['selected_cells'] == 2
    spec.kind = 'volume_mean'
    assert _volume_measurement(regions, spec)['value'] == pytest.approx(5 / 4)
    spec.volume_selection.mask_range = [0, .1]
    with pytest.raises(ValueError, match='empty support'):
        _volume_measurement(regions, spec)
    spec.kind = 'volume_integral'
    result = _volume_measurement(regions, spec)
    assert result['selected_cells'] == result['sampled_volume'] == result['value'] == 0
    spec.volume_selection.bounds = [11, 13, 0, 1, 0, 1]
    with pytest.raises(ValueError, match='No original cell centers'):
        _volume_measurement(regions, spec)


def test_unreadable_candidate_catalog_restores_experiment_baseline(visual_case, monkeypatch):
    state = visual_case
    case = Path(state['case_dir'])
    (case / '1').mkdir()
    (case / '1/U').write_text('baseline')
    plan = _repair()
    plan['experiment'] = _experiment()
    _responses(state, [_inspect(), plan])
    state.update(review.review_visual_results(state))
    (case / '1/U').write_text('candidate')
    def unreadable(_):
        raise ValueError('Cannot inspect result catalog')
    monkeypatch.setattr(review, 'result_catalog', unreadable)
    result = review.review_visual_results(state)
    assert result['visual_review_report']['action'] == 'unresolved'
    assert result['visual_review_study']['pending'] is None
    assert (case / '1/U').read_text() == 'baseline'
    snapshot = result['visual_review_study']['runs'][-1]['checkpoint']['directory']
    assert (Path(snapshot) / 'result/1/U').read_text() == 'candidate'


def test_successive_trials_retain_earlier_levels_and_memory(visual_case):
    state = visual_case
    case = Path(state['case_dir'])
    plan = _repair()
    plan['experiment'] = _experiment()
    plan['evidence_record'] = dict(question='Is the spatial response resolved?',
        hypotheses_and_predictions=['Successive differences decrease'], supporting_evidence=[],
        contradicting_evidence=['No sensitivity measurement yet'], remaining_uncertainty='Spatial error',
        next_action_rationale='Measure the response to systematic refinement')
    _responses(state, [_inspect(), plan])
    state.update(review.review_visual_results(state))
    prior_image = state['visual_review_history'][0]['artifacts'][0]['evidence_id']
    (case / '0/U').write_text('second-level input')
    second = _repair()
    second['experiment'] = _experiment()
    second['evidence'].append(prior_image)
    exhausted = _step('unresolved', unresolved_reason='rerun_budget_exhausted', experiment_assessment=_assess())
    second_calls = _responses(state, [exhausted, second])
    state.update(review.review_visual_results(state))
    correction = second_calls[1]['context']['structured_response_correction']
    assert 'still allows 2 rerun' in correction['validation_errors'][0]['msg']
    assert prior_image in state['visual_review_study']['experiments'][0]['assessment']['supporting_evidence']
    assert second_calls[0]['images'] == second_calls[1]['images']
    assert second_calls[0]['context'] == {k: v for k, v in second_calls[1]['context'].items()
                                         if k != 'structured_response_correction'}
    assert all(r['checkpoint'] for r in state['visual_review_study']['runs'])
    (case / '0/U').write_text('third-level input')
    last = _step('pass')
    last['experiment_assessment'] = _assess()
    calls = _responses(state, [{**last, 'evidence': [prior_image]}, last])
    result = review.review_visual_results(state)
    context = calls[0]['context']
    assert [r['id'] for r in context['completed_runs']] == ['run-001', 'run-002', 'run-003']
    assert context['rerun_budget'] == {'limit': 3, 'used': 2, 'remaining': 1}
    assert all(call['context']['rerun_budget'] == context['rerun_budget'] for call in calls)
    rejected = calls[1]['context']['structured_response_correction']
    assert 'Cite fresh visual evidence' in rejected['validation_errors'][0]['msg']
    assert calls[0]['images'] == calls[1]['images'] == calls[2]['images']
    assert result['visual_review_history'][-1]['rerun_budget'] == context['rerun_budget']
    assert context['evidence_memory'][0]['contradicting_evidence']
    assert len(result['visual_review_study']['experiments']) == 2
    assert result['visual_review_report']['selected_run'] == 'run-003'
    assert result['visual_review_report']['action'] == 'pass'
    assert state['visual_review_reruns'] == 2


def test_failed_experiment_restoration_cannot_certify_mixed_results(visual_case, monkeypatch):
    from services import visual_study
    state = visual_case
    plan = _repair()
    plan['experiment'] = _experiment()
    _responses(state, [_inspect(), plan])
    state.update(review.review_visual_results(state))
    def failed_restore(*args):
        raise OSError('Cannot finish restoring canonical results')
    monkeypatch.setattr(visual_study, 'select_visual_checkpoint', failed_restore)
    final = _step('unresolved')
    final['experiment_assessment'] = _assess('run-001')
    _responses(state, [final])
    result = review.review_visual_results(state)
    assert result['termination_reason'] == 'visual_review_restore_failed'
    assert result['workflow_status'] == 'failed'
    assert result['solver_execution']['executed'] is False
    assert result['error_logs']
    assert all(r['checkpoint'] for r in result['visual_review_study']['runs'])


def test_steady_alignment_handles_different_iteration_labels_without_relaxing_transient_matching(visual_case):
    from services.visual_study import start_run, retain_run, observe_runs, validate_comparison
    state = visual_case
    study, baseline = start_run(None, 1, {'times': [0, 500]})
    retain_run(state, study, baseline)
    study, current = start_run(study, 2, {'times': [0, 128]})
    payload = _experiment()['measurements']
    payload['plots'][0]['time'] = None
    payload.update(run_ids=[baseline, 'current'], alignment=dict(
        basis='steady_state', rationale='Steady equations with independent iteration convergence checks'))
    request = ObservationRequest.model_validate(payload)
    def observer(case, request, output, **kwargs):
        assert request.plots[0].time is None
        return dict(error=None, artifacts=[dict(output_path='image.png',
                    actual_time=500 if kwargs.get('result_source') else 128)])
    result = observe_runs(state, study, current, request, 'steady-comparison', observer)
    assert [r['artifacts'][0]['actual_time'] for r in result['runs']] == [500, 128]
    assert all('native_completion_evidence' in r for r in result['runs'])
    assert result['alignment']['basis'] == 'steady_state'
    request.alignment = None
    with pytest.raises(ValueError, match='explicit physical times'):
        validate_comparison(request)
    request = ObservationRequest.model_validate(payload)
    request.plots[0].time = 100
    with pytest.raises(ValueError, match='time=null'):
        validate_comparison(request)
