"""Single-stage operations on a live OpenFOAM case. The MCP client owns routing."""

import hashlib
import json
import re
import tempfile
from copy import deepcopy
from pathlib import Path

from pydantic import BaseModel, Field

from openfoam_target import runtime_openfoam_target
from utils import load_agent_resources, load_case_files
from . import meshing
from .case_import import _resolve_platform, build_case_context
from .case_inputs import case_input_digests, dictionary_entries
from .case_paths import safe_case_path
from .execution_logs import declared_startup_inputs
from .output_safety import OUTPUT_MARKER_NAME, prepare_output_directory, validate_output_path
from .solver_execution import snapshot_result_fields


class CaseRecord(BaseModel):
    """Only carry facts that cannot be recovered from the case files themselves."""

    user_requirement: str = ""
    target: str = ""
    mesh_boundary_plan: list[dict] = Field(default_factory=list)
    pending_solver_subtasks: list[dict] = Field(default_factory=list)
    pending_solver_operations: list[dict] = Field(default_factory=list)
    pending_changes: list[dict] = Field(default_factory=list)
    solver_operations: list[dict] = Field(default_factory=list)
    last_run: str | None = None
    last_errors: list[str] = Field(default_factory=list)
    result_signature: str | None = None

    @classmethod
    def read(cls, case, config):
        path = safe_case_path(case, ".foamagent", "mcp.json")
        target = runtime_openfoam_target(config)
        if not path.exists():
            return cls(target=target)
        record = cls.model_validate_json(path.read_text())
        if record.target != target:
            raise ValueError(f"case_target_mismatch: recorded {record.target}, server uses {target}")
        return record

    def save(self, case):
        path = safe_case_path(case, ".foamagent", "mcp.json")
        path.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            f.write(self.model_dump_json(indent=2))
        Path(f.name).replace(path)

    def result_status(self, case):
        if self.last_run != "success":
            return self.last_run or "unknown"
        if self.result_signature and self.result_signature == self.signature_for(case):
            return "success"
        return "stale"

    def signature_for(self, case):
        # Rendering adds PNGs and a reader marker. Neither changes the CFD problem.
        protected = declared_startup_inputs(self.solver_operations)
        inputs, omitted = case_input_digests(case, protected_inputs=protected)
        if omitted:
            return None
        inputs = {k: v for k, v in inputs.items() if k in protected or not k.lower().endswith((".foam", ".png"))}
        payload = json.dumps([inputs, snapshot_result_fields(case)], sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


def _stage_state(case, config, record, requirement):
    from main import initialize_state

    config = deepcopy(config)
    state = initialize_state(requirement, config, requires_visualization=False)
    state.update(case_dir=str(case), case_name=case.name, requires_hpc=False,
                 case_context=build_case_context(case), mesh_boundary_plan=record.mesh_boundary_plan,
                 pending_solver_subtasks=record.pending_solver_subtasks,
                 pending_solver_operations=record.pending_solver_operations,
                 rewrite_plan={"target_files": record.pending_changes} if record.pending_changes else None,
                 solver_operations=record.solver_operations)
    detected = state["case_context"]["detected_platform"]
    if record.target and _resolve_platform(detected, record.target)[1]:
        raise ValueError(f"case_target_mismatch: detected {detected}, server uses {record.target}")
    # Standalone tools read the live directory, never restore a graph workspace.
    state.update(load_case_files(state))
    state["llm_service"], state["case_stats"] = load_agent_resources(config)
    return state


def prepare_stage(case_dir, requirement, config, *, stage):
    """Plan and execute one mesh or solver-input stage, without following graph edges."""
    from nodes.input_writer_node import input_writer_node
    from nodes.solver_planner_node import solver_planner_node

    case = validate_output_path(case_dir)
    record = CaseRecord.read(case, config)
    requirement = requirement or record.user_requirement
    if not requirement:
        raise ValueError("Provide user_requirement for the first call on this case.")
    if stage == "setup" and not (case / "constant").is_dir():
        raise ValueError("Run mesh first. setup_case requires a generated mesh in constant/.")
    if stage == "mesh" and (not case.exists() or (case.is_dir() and not any(case.iterdir()))):
        prepare_output_directory(case, overwrite=False)
    if not case.is_dir() or not any((case / name).exists() for name in
                                   (OUTPUT_MARKER_NAME, "system", "constant", "Allmesh")):
        raise ValueError("Use an empty directory for a new mesh or an existing OpenFOAM case.")
    state = _stage_state(case, config, record, requirement)
    if not record.user_requirement:
        record.user_requirement = requirement
        record.save(case)
    if stage == "mesh":
        # An explicit static_review call is the client's choice.
        state["static_review_complete"] = {"mesh": True}
        state["user_requirement"] += (
            "\nPlan for standalone mesh execution before solver setup. Ensure the native time "
            "database can start, including a valid system/controlDict before any mesh utility."
        )
        state.update(meshing.plan_meshing(state))
        backends = {"standard_mesh": meshing.standard_meshing, "gmsh_mesh": meshing.gmsh_meshing,
                    "custom_mesh": meshing.custom_meshing}
        state.update(meshing.execute_meshing(state, backends[state["mesh_type"]]))
    else:
        state["mesh_info"], _ = _checked_mesh(case, config)
        state["user_requirement"] += (
            "\nThis call prepares solver inputs on the already generated, checked mesh. "
            "Earlier instructions to stop at meshing applied to the previous call. "
            "Do not list tasks to retain or recheck existing mesh files. Only request mesh "
            "work for a concrete incompatibility with the physical setup. Do not run any solver."
        )
        if (case / "Allrun").is_file():
            state["case_origin"] = "imported"
        state.update(solver_planner_node(state))
        if state.get("workflow_status") == "running":
            if state.get("requires_meshing"):
                return {"case_dir": str(case), "status": "mesh_required",
                        "reason": state.get("review_analysis"), "plan": state.get("rewrite_plan"),
                        "mesh_tasks": state.get("mesh_subtasks", [])}
            state.update(input_writer_node(state))

    errors = state.get("error_logs") or []
    if errors or state.get("termination_reason") or state.get("workflow_status") == "failed":
        return {"case_dir": str(case), "status": "failed", "errors": errors,
                "reason": state.get("workflow_message") or state.get("termination_reason")}
    record.user_requirement = requirement
    record.mesh_boundary_plan = state.get("mesh_boundary_plan") or []
    record.pending_solver_subtasks = state.get("pending_solver_subtasks") or []
    record.pending_solver_operations = state.get("pending_solver_operations") or []
    record.pending_changes = (state.get("rewrite_plan") or {}).get("target_files", [])
    record.solver_operations = state["solver_operations"]
    record.save(case)
    return {"case_dir": str(case), "status": "success",
            "updated_files": state.get("updated_files", []),
            "patches": list(state["mesh_info"]["patch_bounds"]), "solver": state.get("case_solver")}


def _checked_mesh(case, config):
    directories = meshing._active_mesh_directories(case, config)
    errors = meshing.validate_mesh_handoff(case, mesh_directories=directories)
    if errors:
        raise ValueError(f"Mesh required: {errors}")
    checks = []
    meshing._check_delivered_meshes({"case_dir": str(case), "config": config}, directories, checks)
    info = meshing._mesh_boundary_info(case, directories)
    return {**info, "check_mesh_passed": True}, checks


def _entries(content, depth=0):
    """Show literal dictionary values, without executing directives or expanding macros."""
    entries = {}
    for key, start, end in dictionary_entries(content):
        if key[0] == "FoamFile" or not end:
            continue
        name = key[0]
        value = content[start:end].rstrip(";").strip()
        # Native scheme names such as div(phi,U) have no space before the arguments.
        if start == key.end() and (args := re.match(r"(\(\S+\))\s+", value)):
            name += args[1]
            value = value[args.end():]
        if depth < 3 and value.startswith("{") and value.endswith("}"):
            entries[name] = _entries(value[1:-1], depth + 1)
        else:
            entries[name] = value if len(value) < 512 else value[:500] + "…"
    return entries


def inspect_case(case_dir, config):
    case = Path(case_dir).expanduser().absolute()
    if not case.is_dir():
        raise FileNotFoundError(f"No case at {case}. Start a new case with mesh.")
    record = CaseRecord.read(case, config)
    context = build_case_context(case)
    current = load_case_files({"case_dir": str(case)})
    fields, settings = {}, {}
    for file in current["foamfiles"].list_foamfile:
        name = (Path(file.folder_name) / file.file_name).as_posix()
        if "polyMesh" in Path(name).parts or not file.folder_name:
            continue
        if file.folder_name.startswith(("constant", "system")):
            if file.file_name.removesuffix(".gz") in (
                "controlDict", "fvSchemes", "fvSolution", "physicalProperties", "transportProperties",
                "thermophysicalProperties", "momentumTransport", "turbulenceProperties", "g"
            ):
                settings[name] = _entries(file.content)
        else:
            fields[name] = _entries(file.content)
    return {"case_dir": str(case), "user_requirement": record.user_requirement,
            "application": context["application"], "has_allrun": context["has_allrun"],
            "time_directories": context["time_directories"], "run_status": record.result_status(case),
            "last_errors": record.last_errors,
            "png_files": [p for p in context["files"] if p.lower().endswith(".png")],
            "mesh_boundaries": [p for p in context["files"] if p.endswith(("/polyMesh/boundary", "/polyMesh/boundary.gz"))],
            "fields": fields, "settings": settings, "omitted_files": current["input_omissions"]}


def inspect_mesh(case_dir, config, view):
    """Use native checks and the same fixed, headless renderer as Visual Review."""
    from .visual_observation import ObservationPlot, ObservationRequest, observe_results

    case = Path(case_dir).expanduser().absolute()
    CaseRecord.read(case, config)  # Reject a mismatched target before invoking native tools.
    info, checks = _checked_mesh(case, config)
    quality = {}
    for check in checks:
        argv = check["argv"]
        region = argv[argv.index("-region") + 1] if "-region" in argv else "default"
        metrics = {}
        for key, pattern in {
            "cells": r"cells:\s+(\d+)", "points": r"points:\s+(\d+)", "faces": r"faces:\s+(\d+)",
            "max_aspect_ratio": r"Max aspect ratio\s*=\s*([\d.e+-]+)",
            "max_skewness": r"Max skewness\s*=\s*([\d.e+-]+)",
            "max_non_orthogonality": r"Mesh non-orthogonality Max:\s*([\d.e+-]+)",
        }.items():
            if match := re.search(pattern, check["stdout"], re.I):
                value = match[1]
                metrics[key] = int(value) if value.isdigit() else float(value)
        metrics["patch_faces"] = {name: int(count) for name, count in re.findall(
            r"^\s*(\S+)\s+(\d+)\s+\d+\s+(?:ok|non-closed|multiply connected)\b", check["stdout"], re.M)}
        quality[region] = metrics
    plot = ObservationPlot(kind="geometry", field=None, time=None, component=None, region=None,
                           view=view, show_mesh=True, description="Actual mesh with cell edges")
    images = observe_results(str(case), ObservationRequest(question="Inspect mesh", plots=[plot]),
                             ".foamagent/mesh-preview")
    return {"case_dir": str(case), "check_mesh": "passed", "quality": quality,
            "patch_bounds": info["patch_bounds"],
            "artifacts": [item["output_path"] for item in images["artifacts"]],
            "preview_error": images["error"]}


def visual_review(case_dir, config, requirement):
    from main import initialize_state
    from .visual_review import review_visual_results

    case = Path(case_dir).expanduser().absolute()
    record = CaseRecord.read(case, config)
    if record.result_status(case) != "success":
        raise ValueError("Run this case with run first. A current successful result is required.")
    requirement = requirement or record.user_requirement
    if not requirement:
        raise ValueError("Specify user_requirement to review this result.")
    if not config.enable_visual_review:
        raise ValueError("Visual Review is disabled in the server configuration.")
    state = initialize_state(requirement, deepcopy(config))
    state.update(case_dir=str(case), solver_operations=record.solver_operations,
                 mesh_boundary_plan=record.mesh_boundary_plan,
                 solver_execution={"executed": True, "error_logs": []})
    result = review_visual_results(state, advisory=True)
    review = result["visual_review_history"][-1]
    return {"report": review["report"], "artifacts": [a["output_path"] for a in review["artifacts"]]}
