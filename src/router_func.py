from logger import print
from typing import Literal

from langgraph.graph import END

from utils import GraphState


def llm_requires_hpc(state: GraphState) -> bool:
    """
    Use LLM to determine if user requires HPC/cluster execution based on their requirement.
    
    Args:
        state: Current graph state containing user requirement and LLM service
        
    Returns:
        bool: True if HPC execution is required, False otherwise
    """
    user_requirement = state["user_requirement"]
    
    system_prompt = (
        "You are an expert in OpenFOAM workflow analysis. "
        "Analyze the user requirement to determine if they want to run the simulation on HPC (High Performance Computing) or locally. "
        "Look for keywords like: HPC, cluster, supercomputer, SLURM, PBS, job queue, "
        "parallel computing, distributed computing, or any mention of running on remote systems. "
        "If the user explicitly mentions or implies they want to run on HPC/cluster, return 'hpc_run'. "
        "If they want to run locally or don't specify, return 'local_run'. "
        "Be conservative - if unsure, assume local run unless clearly specified otherwise."
        "Only return 'hpc_run' or 'local_run'. Don't return anything else."
    )
    
    user_prompt = (
        f"User requirement: {user_requirement}\n\n"
        "return 'hpc_run' or 'local_run'"
    )
    
    response = state["llm_service"].invoke(user_prompt, system_prompt)
    return "hpc_run" in response.lower()


def llm_requires_visualization(state: GraphState) -> bool:
    """Use LLM to decide whether to run the visualization node.

    Policy: ONLY visualize when the user explicitly asks for it.
    If uncertain, default to NO visualization (avoid expensive/flaky post-processing).
    """
    user_requirement = state["user_requirement"]

    system_prompt = (
        "You are an expert in OpenFOAM workflow analysis. "
        "Analyze the user requirement to determine if they explicitly want visualization/post-processing of results. "
        "Signals include requests to: visualize/plot/render results, create images/figures, contours, vectors, streamlines, "
        "Paraview/PyVista, post-processing, screenshots, or animations. "
        "Return 'yes_visualization' ONLY if the user explicitly requests visualization. "
        "If they do not mention visualization, or you are unsure, return 'no_visualization'. "
        "Only return 'yes_visualization' or 'no_visualization'."
    )

    user_prompt = (
        f"User requirement: {user_requirement}\n\n"
        "Return exactly: 'yes_visualization' or 'no_visualization'."
    )

    response = state["llm_service"].invoke(user_prompt, system_prompt)
    return "yes_visualization" in response.lower()


def route_after_meshing_planner(state: GraphState) -> Literal["standard_meshing", "gmsh_meshing", "custom_meshing"]:
    """Execute the backend explicitly selected by Meshing Planner."""
    mesh_type = state["mesh_type"]
    nodes = {"standard_mesh": "standard_meshing", "gmsh_mesh": "gmsh_meshing",
             "custom_mesh": "custom_meshing"}
    if mesh_type not in nodes:
        raise ValueError(f"Unknown mesh_type: {mesh_type!r}")
    return nodes[mesh_type]


def route_after_solver_planner(state: GraphState):
    """Successful solver planning hands physical files to the writer."""
    if state.get("workflow_status") == "failed":
        return _route_stop(state)
    return "meshing_planner" if state.get("repairing_mesh") else "input_writer"


def route_after_meshing(state: GraphState):
    """Plan the solver after initial meshing; preserve pending repairs on retries."""
    if state.get("termination_reason"):
        return _route_stop(state)
    if state.get("error_logs"):
        return "mesh_reviewer"
    if state.get("repair_source") == "static_review" and state.get("static_review_stage") == "mesh":
        return "meshing_planner"
    return "solver_planner" if not state.get("solver_planned") or state.get("replan_solver") else "input_writer"


def route_after_input_writer(state: GraphState):
    """
    Route after input_writer node based on whether user wants to run on HPC.
    Prefer solver-planner-cached decisions to avoid repeated LLM routing jitter.
    """
    if state.get("termination_reason"):
        return _route_stop(state)

    if state.get("error_logs"):
        return "solver_reviewer"

    if state.get("repairing_mesh"):
        return "meshing_planner"

    return _route_execution(state)


def _route_execution(state: GraphState):
    if (getattr(state.get("config"), "static_review_enabled", False)
            and not state.get("static_review_complete", {}).get("solver")):
        return "static_review"
    return _route_runner(state)


def route_after_static_review(state: GraphState):
    if state.get("termination_reason") or state.get("workflow_status") == "failed":
        return _route_stop(state)
    if state.get("repair_source") == "static_review":
        return "meshing_planner" if state.get("repairing_mesh") else "input_writer"
    return _route_runner(state)


def _route_runner(state: GraphState):
    """Select the shared local or HPC runner."""
    requires_hpc = state.get("requires_hpc")
    if requires_hpc is None:
        requires_hpc = llm_requires_hpc(state)
        state["requires_hpc"] = requires_hpc

    if requires_hpc:
        print("<router>HPC run requested. Routing to hpc_runner node.</router>")
        return "hpc_runner"
    else:
        print("<router>Local run requested. Routing to local_runner node.</router>")
        return "local_runner"

def route_after_runner(state: GraphState):
    if state.get("termination_reason"):
        return _route_stop(state)
    if state.get("error_logs") and len(state["error_logs"]) > 0:
        return "solver_reviewer"

    if state["config"].enable_visual_review:
        return "visual_review"
    return "delivery"


def route_final_visualization(state):
    requires_visualization = state.get("requires_visualization")
    if requires_visualization is None:
        requires_visualization = llm_requires_visualization(state)
        state["requires_visualization"] = requires_visualization

    if requires_visualization:
        return "visualization"
    return END


def route_after_visual_review(state):
    action = (state.get("visual_review_report") or {}).get("action")
    if action == "repair" and not state.get("termination_reason"):
        return "meshing_planner" if state.get("repairing_mesh") else "input_writer"
    return "delivery"


def _route_stop(state):
    return "delivery" if state.get("visual_review_checkpoint") or state.get("visual_review_report") else END


def route_after_delivery(state):
    execution = state.get("solver_execution") or {}
    if (state.get("workflow_status") in {"success", "partial_success"}
            and execution.get("executed") and not execution.get("error_logs") and not state.get("error_logs")):
        return route_final_visualization(state)
    return END

def route_after_preparation(state: GraphState):
    """Prepared inputs enter mesh planning before solver selection."""
    if state.get("workflow_status") == "failed":
        return END
    return "meshing_planner"


def route_after_reviewer(state: GraphState):
    """Use the same file-rewrite loop for generated and imported cases."""
    if state.get("termination_reason"):
        return _route_stop(state)
    loop_count = state.get("loop_count", 0)
    if loop_count >= state["config"].max_loop:
        print(f"<router>Maximum loop count ({state['config'].max_loop}) reached.</router>")
        return _route_stop(state)

    print(f"<router>Loop {loop_count}: Continuing to fix errors.</router>")
    if state.get("repairing_mesh"):
        return "meshing_planner"
    if state.get('requires_input_writer') is False:
        return _route_runner(state)
    return "input_writer"
