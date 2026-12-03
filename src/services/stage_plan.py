"""Declared stage dependencies; no inferred commands or generated defaults."""
import json
import os
import shlex
import subprocess
from copy import deepcopy
from pathlib import Path

from pydantic import ValidationError

from models import StageOperation
from utils import case_file_key, resolve_case_file
from .case_paths import safe_case_relative_from_text, safe_case_relative_path, safe_case_path
from .execution_logs import check_diagnostic_outputs


OPERATION_CONTRACT = (
    "Return ordered operations together with file tasks. Each operation declares its command, "
    "stage, purpose, executor (script or backend), required_inputs (case-relative file path and evidence), and "
    "generated_inputs (inputs produced by earlier operations, described with their producer). "
    "Only list inputs needed BEFORE stage execution in required_inputs. Do not require an "
    "intermediate output to exist before its producer runs. Declare bootstrap dictionaries "
    "needed by native mesh backends too. Plan file creates/edits for missing required inputs. "
    "Solver operations always use executor script: there is no separate solver backend executor. "
    "For parallel solver execution, retain physical initialization and reconstruct computed "
    "fields into the case's regular time directories before delivery. "
    "Standard mesh utilities and operations on an existing polyMesh also use script. "
    "Executor backend only describes the native generation/conversion/checking already performed "
    "by gmsh_mesh or custom_mesh with a selected .msh source; it cannot run arbitrary commands. "
    "Select build_and_run or run_existing for declared mesh script operations; none declares "
    "that there are no script operations to execute. "
    "Preserve imported scripts unless an explicit change is required. Resolve old and new "
    "instructions for each file into one final task; retain all still-pending work. "
    "For executor script, command is literal executable Bash, including exact arguments, "
    "required shell setup, helper definitions and retained script content. Put explanations "
    "only in purpose; do not put action labels or prose instructions in command. "
    "The writer renders these commands in order without another command-selection call. "
    "During workflow execution the stage runner already activates the selected native "
    "OpenFOAM runtime and runs Bash from the case directory with errexit and pipefail. "
    "Use these actual execution facts when planning required shell setup. "
    "Choose one script representation per stage: either one operation containing the complete "
    "approved script, or ordered shell fragments without shebangs. Never copy the complete "
    "script into each individual operation. Preserve retained setup and helpers exactly once. "
    "RunFunctions manages its own logs: do not redirect a helper to the same log it creates, "
    "and declare distinct log suffixes for deliberately repeated helper invocations. "
    "Allrun edits require the updated "
    "solver operation plan, including all retained shell content. "
    "Do not invent default physical conditions."
)


MESH_STAGE_CONTRACT = (
    "Mesh operations construct, transform or inspect the geometric mesh. Physical field "
    "initialization, physical boundary conditions, solver-parallel preparation and solving "
    "belong to stage solver, even when a tutorial runs them next to mesh commands. Classify "
    "each operation by its purpose and effect, never by command, filename or patch name. "
    "A missing physical input is a reason to reconsider operation ownership, not to create "
    "physical fields in the mesh stage. Defer physical operations with stage solver and "
    "physical file tasks with stage solver for Solver Planner to reconcile after handoff. "
    "Keep mesh startup dictionaries distinct from the eventual physical configuration. "
    "A dictionary required to start a mesh utility must have a mesh-stage bootstrap task "
    "before execution, even when the same path also has pending solver-stage changes. "
    "Retain those later physical instructions separately. A required startup setting is "
    "not forbidden merely because the solver later uses it too. Never wait for Solver "
    "Planner to supply an input that is needed to complete the earlier mesh stage. "
    "When an existing Allmesh contains deferred operations, explicitly edit it or select "
    "build_and_run for the mesh-only operations; run_existing must not retain those operations. "
)


def operation_script_errors(operations):
    """A complete program has one owner; fragments may still repeat commands."""
    errors = []
    programs = {"mesh": [], "solver": []}
    for raw in operations:
        operation = StageOperation.model_validate(raw)
        if operation.executor == "script":
            programs[operation.stage].append(operation.command)
    for stage in ("mesh", "solver"):
        commands = programs[stage]
        if len(commands) > 1 and any(command.lstrip().startswith("#!") for command in commands):
            errors.append(f"{stage} mixes complete scripts with multiple operations. "
                          "Declare the complete retained program once as one operation, or split "
                          "it into ordered fragments without shebangs. Do not repeat the whole "
                          "program under different operation purposes.")
    return errors


def invoke_stage_model(client, user, system, schema, *, validate=None, record=None):
    """Keep structured output strict and allow one evidence-preserving correction."""
    original = user
    for attempt in range(2):
        raw = None
        try:
            raw = client.invoke(user, system, pydantic_obj=schema)
            response = schema.model_validate(raw)
            errors = validate(response) if validate is not None else []
            if errors:
                raise ValueError("\n".join(errors))
        except (ValidationError, ValueError) as error:
            details = (error.errors(include_input=True, include_url=False)
                       if isinstance(error, ValidationError) else str(error))
            rejected = {
                "schema": schema.__name__, "attempt": attempt + 1,
                "response": raw.model_dump() if hasattr(raw, "model_dump") else raw,
                "validation_errors": details,
            }
            # Validation contexts may contain exception objects, not just JSON values.
            rejected = json.loads(json.dumps(rejected, ensure_ascii=False, default=str))
            if record is not None:
                record("stage_response_rejected", **rejected)
            if attempt:
                raise
            user = (original + "\n<rejected_stage_response>"
                    + json.dumps(rejected, ensure_ascii=False)
                    + "</rejected_stage_response>\nCorrect the supplied plan or decision to satisfy "
                      "the schema and execution dependencies. Preserve all original requirements "
                      "and still-pending work; do not invent replacement physics or new issues. "
                      "For a stop decision, use no file tasks, operations=null and "
                      "operation_request=null. Return one complete corrected response.")
            continue
        if record is not None:
            record("stage_response_accepted", schema=schema.__name__, attempt=attempt + 1,
                   response=response.model_dump())
        return response


def mesh_operation_updates(state, operations):
    """Only declared mesh operations execute now; physical requests await solver planning."""
    deferred = list(state["pending_solver_operations"])
    for operation in operations:
        if operation["stage"] == "solver" and operation not in deferred:
            deferred.append(operation)
    return {"mesh_operations": [op for op in operations if op["stage"] == "mesh"],
            "pending_solver_operations": deferred}


def check_stage_operations(operations, stage, *, allow_backend=False):
    """Validate execution ownership without guessing from commands or filenames."""
    errors = []
    errors.extend({"file": "stage_plan", "error_content": message}
                  for message in operation_script_errors(operations))
    if stage == "solver" and not operations:
        errors.append({"file": "stage_plan", "error_content": "solver requires an ordered script operation plan."})
    for raw in operations:
        operation = StageOperation.model_validate(raw)
        if operation.stage != stage:
            errors.append({"file": "stage_plan", "error_content":
                f"{stage} cannot execute a declared {operation.stage} operation: "
                f"{operation.command}; purpose: {operation.purpose}"})
            continue
        if operation.executor == "backend" and not allow_backend:
            errors.append({"file": "stage_plan", "error_content":
                f"{stage} has no backend executor for this plan: {operation.command}. "
                "Declare a script operation and its execution intent."})
    return errors


def check_mesh_plan(state):
    backend = state["mesh_type"]
    action = state["mesh_script_action"]
    if backend not in ("standard_mesh", "gmsh_mesh", "custom_mesh"):
        raise ValueError(f"Unknown mesh_type: {backend}")
    if action not in ("none", "run_existing", "build_and_run"):
        raise ValueError(f"Unknown mesh_script_action: {action}")
    operations = state["mesh_operations"]
    errors = check_stage_operations(operations, "mesh", allow_backend=(
        backend == "gmsh_mesh" or backend == "custom_mesh" and bool(state["mesh_source"])
    ))
    commands = script_commands(operations)
    if action == "none" and commands:
        errors.append({"file": "stage_plan", "error_content":
            "mesh_script_action none cannot execute the declared script operations. "
            "Select run_existing or build_and_run, or remove operations not requested to run."})
    if action in ("build_and_run", "run_existing") and not commands:
        errors.append({"file": "stage_plan", "error_content":
            f"mesh_script_action {action} requires declared script operations."})
    return errors


def check_stage_inputs(case_dir, operations, stage):
    errors = check_stage_operations(operations, stage, allow_backend=stage == "mesh")
    for raw in operations:
        operation = StageOperation.model_validate(raw)
        if operation.stage != stage:
            continue
        for required in operation.required_inputs:
            relative = safe_case_relative_from_text(required.path)
            path = safe_case_path(case_dir, str(relative.parent), relative.name)
            if not resolve_case_file(path).is_file():
                errors.append({"file": relative.as_posix(), "error_content":
                    f"{stage} dependency missing before execution: {relative}; "
                    f"operation: {operation.command}; evidence: {required.evidence}"})
    return errors


def script_commands(operations):
    return [operation['command'] for operation in operations if operation['executor'] == 'script']


def render_stage_script(operations):
    """Render the approved shell fragments without interpreting their meaning."""
    errors = operation_script_errors(operations)
    if errors:
        raise ValueError("\n".join(errors))
    commands = script_commands(operations)
    if not commands or any(not command.strip() for command in commands):
        raise ValueError('An execution script requires nonempty literal script operations.')
    if len(commands) == 1 and commands[0].lstrip().startswith('#!'):
        return commands[0]
    return '#!/bin/bash\nset -e\nset -o pipefail\n' + '\n'.join(commands) + '\n'


def _same_script_program(actual, approved):
    if actual == approved:
        return True
    program = approved.rstrip('\n')
    if actual.rstrip('\n') != program or not program or program.endswith('\\'):
        return False
    first = program.splitlines()[0]
    if first.startswith('#!'):
        try:
            interpreter = shlex.split(first[2:])
        except ValueError:
            return False
        if interpreter and Path(interpreter[0]).name == 'env':
            interpreter = interpreter[1:]
        if not interpreter or Path(interpreter[0]).name not in {'bash', 'sh'}:
            return False
    # Parse only, with no user startup files/functions. An unterminated here-doc
    # may parse successfully but warn, and its final newline is payload data.
    try:
        parsed = subprocess.run(
            ['bash', '--noprofile', '--norc', '-n'], input=program,
            text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env={'PATH': os.defpath, 'BASH_ENV': '/dev/null', 'ENV': '/dev/null'},
            timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return parsed.returncode == 0 and not parsed.stderr


def check_stage_script(case_dir, operations, stage):
    """Require the executed file to contain the approved program or its wrapper."""
    name = {'mesh': 'Allmesh', 'solver': 'Allrun'}[stage]
    path = safe_case_path(case_dir, '', name)
    if not path.is_file():
        return [{'file': name, 'error_content': f'The declared {stage} execution script is missing.'}]
    expected = render_stage_script(operations)
    body = '\n'.join(script_commands(operations))
    with path.open(encoding='utf-8', newline='') as stream:
        actual = stream.read()
    if not any(_same_script_program(actual, approved) for approved in (expected, body)):
        return [{'file': 'stage_plan', 'error_content':
                 f'{name} differs from the approved {stage} operations. Reconcile the complete '
                 'literal script plan, including retained setup and content, before execution.'}]
    return []


def intervention_paths(decision, stage, existing_operations=()):
    """Canonical inputs a proposed file or program edit would touch."""
    paths = {case_file_key(task.file) for task in decision.target_files if task.task_action == "write"}
    if decision.action == "repair_mesh" or (stage == "mesh" and decision.operation_request):
        paths.add("Allmesh")
    if decision.operations is not None:
        proposed = [(op.executor, op.command) for op in decision.operations]
        existing = [(op["executor"], op["command"]) for op in existing_operations]
        if proposed != existing:
            paths.add("Allmesh" if stage == "mesh" else "Allrun")
    return paths


def stage_outcome(state, stage, result):
    """Attach the native outcome to this stage's latest diagnostic attempt."""
    history = list(state[stage + '_review_history'])
    if history and history[-1]['outcome'] is None:
        # This result follows the review's proposed repair. Keep its actual
        # inputs separate from those that produced the error before that review.
        outcome = deepcopy({**result, 'input_changes': state.get('last_repair'),
                            'operations': state.get(stage + '_operations', [])})
        history[-1] = {**history[-1], 'outcome': outcome}
    return {stage + '_review_history': history}


def replace_pending_tasks(pending, replacements):
    """A new planner instruction replaces the old instruction for that stage/path."""
    resolved = {(case_file_key(safe_case_relative_from_text(t['file'])), t['stage']): t for t in pending}
    for task in replacements:
        key = (case_file_key(safe_case_relative_from_text(task['file'])), task['stage'])
        resolved[key] = task
    return list(resolved.values())


def resolve_file_tasks(creates, changes, replacements=()):
    """Reconcile declared actions before separating creates from modifications.

    Pending edits include the latest Reviewer instructions. A new planner task
    replaces either action for its explicit stage/path, without joining prose.
    A shared startup file may still have separate mesh and later solver tasks.
    """
    resolved = {}
    for task in creates:
        path = safe_case_relative_path(task['folder_name'], task['file_name'])
        resolved[(case_file_key(path), task['stage'])] = dict(task)
    for task in changes:
        path = safe_case_relative_from_text(task['file'])
        resolved[(case_file_key(path), task['stage'])] = dict(task,
            folder_name='' if path.parent.as_posix() == '.' else path.parent.as_posix(),
            file_name=path.name, action='modify')
    seen = set()
    for task in replacements:
        path = safe_case_relative_path(task['folder_name'], task['file_name'])
        key = (case_file_key(path), task['stage'])
        if key in seen:
            raise ValueError(f'Duplicate planned file task: {task["stage"]} {path}')
        seen.add(key)
        resolved[key] = dict(task)
    creates, changes = [], []
    for (_, stage), task in resolved.items():
        path = safe_case_relative_path(task['folder_name'], task['file_name']).as_posix()
        if task['action'] == 'create':
            creates.append(task)
        elif task['action'] == 'modify':
            change = dict(file=path, stage=stage, changes=task['changes'])
            if task.get('reference_file') is not None:
                change['reference_file'] = task['reference_file']
            changes.append(change)
        else:
            raise ValueError(f'Unknown file task action: {task["action"]}')
    return creates, changes


def check_file_targets(case_dir, targets):
    """Check target conflicts; omit case_dir before replacing an old output tree."""
    paths = [safe_case_relative_from_text(target) for target in targets]
    errors = check_diagnostic_outputs(case_dir, [path.as_posix() for path in paths]) if case_dir is not None else []
    for path in paths:
        target = safe_case_path(case_dir, str(path.parent), path.name) if case_dir is not None else None
        if (target is not None and target.is_dir()) or any(path in other.parents for other in paths):
            errors.append({'file': path.as_posix(), 'error_content':
                           ('Declared path is a directory; file tasks and operation required_inputs require individual file paths. '
                           'Correct the owning file task or operation required_inputs. '
                           'Cancelling a pending file task does not change an operation dependency.')})
        elif target is not None:
            from utils import validate_case_text_target
            validate_case_text_target(target)
    return errors


def pending_file_creates(tasks, written_files):
    written = {case_file_key(path) for path in written_files}
    return [task for task in tasks if
            case_file_key(safe_case_relative_path(task['folder_name'], task['file_name'])) not in written]


def unwritten_file_errors(paths):
    return [{'file': path, 'error_content':
             'Requested file output was not written; its file task remains pending.'} for path in paths]
