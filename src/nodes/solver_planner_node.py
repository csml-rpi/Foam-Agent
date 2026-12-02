"""Plan physical and solver files after Meshing has prepared the actual mesh."""
from logger import print

from services.plan import build_reference_advice, decompose_to_subtasks, plan_imported_case, prepare_solver_context, solver_handoff_context
from openfoam_target import generation_convention
from services.stage_plan import replace_pending_tasks, resolve_file_tasks, script_commands
from router_func import llm_requires_hpc, llm_requires_visualization


def solver_planner_node(state):
    print("<solver_planner>")
    pending = list((state.get("rewrite_plan") or {}).get("target_files", []))
    deferred = list(state.get("pending_solver_subtasks") or [])
    preparation = prepare_solver_context(state)
    dir_counts_str = preparation.pop("dir_counts_str")
    state = {**state, **preparation}
    if state.get("case_origin") == "imported":
        result = plan_imported_case(state)
        if result.get("workflow_status") == "running":
            changes = replace_pending_tasks(pending, (result.get("rewrite_plan") or {}).get("target_files", []))
            creates, changes = resolve_file_tasks(
                [*(state.get("mesh_subtasks") or []), *deferred], changes)
    else:
        plan = decompose_to_subtasks(
            state["user_requirement"],
            state["dir_structure_reference"],
            dir_counts_str,
            llm_service=state.get("llm_service"),
            openfoam_target=generation_convention(state["config"]),
            case_dir=state["case_dir"],
            case_context={**solver_handoff_context(state), "solver_reference": state["tutorial_reference"],
                          "solver_script_reference": state["allrun_reference"]},
        )
        subtasks = [task.model_dump() for task in plan.subtasks]
        creates, changes = resolve_file_tasks(
            [*(state.get("mesh_subtasks") or []), *deferred], pending, subtasks)
        # Replanning may retain physical files and only reconcile execution.
        if not creates and not changes and (
            not state.get("solver_planned") or not plan.operations
        ):
            raise ValueError("Failed to generate subtasks.")
        advice = build_reference_advice(
            state["user_requirement"],
            f"{state['case_info']}; OpenFOAM target: {generation_convention(state['config'])}",
            state["tutorial_reference"],
            [task for task in creates if task["stage"] == "solver"],
            state.get("llm_service"),
        )
        result = {
            "similar_case_advice": advice.model_dump(),
            "solver_operations": [operation.model_dump() for operation in plan.operations],
            "workflow_status": "running",
            "requires_input_writer": True, "rewrite_plan": {"target_files": changes},
            "review_analysis": "Apply the solver planner's explicit file changes.",
        }
    if result.get("workflow_status") == "running":
        solver_creates = [t for t in creates if t['stage'] == 'solver']
        mesh_creates = [t for t in creates if t['stage'] == 'mesh']
        needs_mesh = bool(result.get("requires_meshing")) or bool(mesh_creates) or any(t["stage"] == "mesh" for t in changes)
        result.update(
            rewrite_plan={"target_files": changes} if changes else None,
            subtasks=solver_creates, mesh_subtasks=mesh_creates,
            input_writer_mode='initial' if solver_creates else 'rewrite',
            repairing_mesh=needs_mesh, requires_meshing=needs_mesh,
            replan_solver=needs_mesh,
            pending_solver_subtasks=solver_creates if needs_mesh else [],
        )
        if changes or creates:
            result["requires_input_writer"] = True
        if needs_mesh:
            # Planner-requested mesh corrections consume the same budget as reviews.
            result["loop_count"] = state["loop_count"] + 1
            if result["loop_count"] >= state["config"].max_loop:
                result.update(workflow_status="failed", termination_reason="max_review_loop_reached")
    if result.get("workflow_status") == "running":
        context = {**state, **result}
        if context.get("requires_hpc") is None:
            result["requires_hpc"] = llm_requires_hpc(context)
        if context.get("requires_visualization") is None:
            result["requires_visualization"] = llm_requires_visualization(context)
        result["solver_planned"] = True
        # This plan has not reached the solver writer yet. Mesh detours must
        # retain its current instructions for the next solver planning pass.
        result["pending_solver_operations"] = result["solver_operations"]
        result['solver_script_dirty'] = (state['solver_script_dirty'] or
                                         script_commands(result['solver_operations']) != script_commands(state['solver_operations']))
    print("</solver_planner>")
    return {**preparation, **result}
