from logger import print
from typing import Optional
from uuid import uuid4
from langgraph.graph import StateGraph, START, END
import argparse
from pathlib import Path
from utils import GraphState

from config import Config
from openfoam_target import (
    normalise_openfoam_target,
)
from nodes.solver_planner_node import solver_planner_node
from nodes.meshing_planner_node import meshing_planner_node
from nodes.standard_meshing_node import standard_meshing_node
from nodes.gmsh_meshing_node import gmsh_meshing_node
from nodes.custom_meshing_node import custom_meshing_node
from nodes.input_writer_node import input_writer_node
from nodes.local_runner_node import local_runner_node
from nodes.mesh_reviewer_node import mesh_reviewer_node
from nodes.solver_reviewer_node import solver_reviewer_node
from nodes.static_review_node import static_review_node
from nodes.visualization_node import visualization_node
from nodes.visual_review_node import visual_review_node
from nodes.hpc_runner_node import hpc_runner_node
from nodes.preparation_node import preparation_node
from router_func import (
    route_after_preparation,
    route_after_meshing_planner,
    route_after_meshing,
    route_after_solver_planner,
    route_after_input_writer,
    route_after_runner,
    route_after_reviewer,
    route_after_static_review,
    route_after_visual_review,
    route_after_delivery,
)
from logger import close_logging, logging_context
from services.plan import DEFAULT_IMPORTED_REQUIREMENT
from services.workflow_report import WorkflowReport
from services.result_delivery import selected_result
from services.visual_checkpoint import restore_visual_checkpoint, restore_interrupted_visual_trial
from services.visual_review import finalize_visual_delivery


def workflow_exit_code(state: GraphState) -> int:
    """Return a non-zero process status for any terminal workflow failure."""
    status = state.get("workflow_status")
    return 2 if status in {"failed", "partial_success"} or state.get("termination_reason") else 0


def create_foam_agent_graph(report: Optional[WorkflowReport] = None) -> StateGraph:
    """Create the OpenFOAM agent workflow graph."""
    
    # Create the graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    for name, node in {
        "meshing_planner": meshing_planner_node, "solver_planner": solver_planner_node,
        "standard_meshing": standard_meshing_node, "gmsh_meshing": gmsh_meshing_node,
        "custom_meshing": custom_meshing_node, "input_writer": input_writer_node,
        "local_runner": local_runner_node, "hpc_runner": hpc_runner_node,
        "mesh_reviewer": mesh_reviewer_node, "solver_reviewer": solver_reviewer_node,
        "static_review": static_review_node, "visualization": visualization_node,
        "visual_review": visual_review_node,
        "delivery": deliver_result,
        "preparation": preparation_node,
    }.items():
        workflow.add_node(name, report.observe(name, node) if report else node)
    
    # Add edges
    workflow.add_edge(START, "preparation")
    workflow.add_conditional_edges("meshing_planner", route_after_meshing_planner)
    workflow.add_conditional_edges("solver_planner", route_after_solver_planner)
    for node in ("standard_meshing", "gmsh_meshing", "custom_meshing"):
        workflow.add_conditional_edges(node, route_after_meshing)
    workflow.add_conditional_edges("input_writer", route_after_input_writer)
    workflow.add_conditional_edges("hpc_runner", route_after_runner)
    workflow.add_conditional_edges("local_runner", route_after_runner)
    workflow.add_conditional_edges("mesh_reviewer", route_after_reviewer)
    workflow.add_conditional_edges("solver_reviewer", route_after_reviewer)
    workflow.add_conditional_edges("static_review", route_after_static_review)
    workflow.add_conditional_edges("visual_review", route_after_visual_review)
    workflow.add_conditional_edges("delivery", route_after_delivery)
    workflow.add_conditional_edges("preparation", route_after_preparation)
    workflow.add_edge("visualization", END)
    
    return workflow


def deliver_result(state):
    """Resolve the final selected case before any user-requested visualization."""
    return finalize_visual_delivery(restore_visual_checkpoint(state))


def initialize_state(
    user_requirement: str,
    config: Config,
    custom_mesh_path: Optional[str] = None,
    *,
    workflow_mode: str = "prompt",
    case_import_path: Optional[str] = None,
    case_import_subdir: Optional[str] = None,
    requires_visualization: Optional[bool] = None,
    user_requirement_explicit: bool = True,
) -> GraphState:
    """Build state for generated or imported agent workflows."""
    case_stats = None
    llm_service = None
    state = GraphState(
        user_requirement=user_requirement,
        workflow_id=uuid4().hex,
        config=config,
        case_dir="",
        case_name="",
        subtasks=[],
        solver_planned=False,
        loop_count=0,
        llm_service=llm_service,
        case_stats=case_stats,
        tutorial_reference=None,
        mesh_script_action=None,
        mesh_reference=None,
        mesh_boundary_plan=None,
        case_path_reference=None,
        dir_structure_reference=None,
        case_info=None,
        allrun_reference=None,
        dir_structure=None,
        commands=None,
        foamfiles=None,
        error_logs=None,
        history_text=None,
        mesh_review_history=[], solver_review_history=[],
        mesh_operations=[], solver_operations=[], pending_solver_operations=[], solver_execution=None,
        cross_stage_request=None, solver_script_dirty=False,
        case_domain=None,
        case_category=None,
        case_solver=None,
        mesh_info=None,
        mesh_commands=None,
        custom_mesh_used=None,
        mesh_type=None,
        custom_mesh_path=custom_mesh_path,
        review_analysis=None,
        rewrite_plan=None,
        input_writer_mode="initial",
        repair_source=None,
        input_omissions=None,
        last_repair=None,
        failed_run_inputs={},
        case_input_source_dir=None,
        static_review_report=None,
        static_review_retries=0,
        static_review_complete={},
        static_review_reports={},
        static_review_repair=None,
        static_review_stage=None,
        requires_hpc=None,
        requires_visualization=requires_visualization,
        visual_review_report=None,
        visual_review_history=[],
        visual_review_reruns=0,
        visual_review_checkpoint=None,
        visual_review_study=None,
        job_id=None,
        mesh_jobs=[],
        solver_jobs=[],
        cluster_info=None,
        slurm_script_path=None,
        termination_reason=None,
        workflow_mode=workflow_mode,
        case_origin="generated" if workflow_mode == "prompt" else "imported",
        user_requirement_explicit=user_requirement_explicit,
        case_import_path=case_import_path,
        case_import_subdir=case_import_subdir,
        case_import_manifest=None,
        case_import_report_dir=None,
        case_context=None,
        workflow_status="planning",
        target_mismatch=False,
        requires_meshing=False,
        requires_input_writer=False,
    )
    if custom_mesh_path:
        print(f"<custom_mesh_path>{custom_mesh_path}</custom_mesh_path>")
    else:
        print("<custom_mesh_path>None</custom_mesh_path>")
    return state

@logging_context()
def main(
    user_requirement: str,
    config: Config,
    custom_mesh_path: Optional[str] = None,
    *,
    case_path: Optional[str] = None,
    case_subdir: Optional[str] = None,
) -> GraphState:
    """Run the shared workflow for a prompt or an existing case."""
    if case_path and not config.case_dir:
        raise ValueError("--output_dir is required when --case_path is used.")
    report = WorkflowReport(user_requirement)
    result = None
    failure = None
    try:
        # Create and compile the graph
        workflow = create_foam_agent_graph(report)
        app = workflow.compile()

        # Initialize the state
        initial_state = initialize_state(
            (user_requirement.strip() or DEFAULT_IMPORTED_REQUIREMENT) if case_path else user_requirement,
            config,
            custom_mesh_path,
            workflow_mode="imported_case" if case_path else "prompt",
            case_import_path=case_path,
            case_import_subdir=case_subdir,
            user_requirement_explicit=bool(user_requirement.strip() or custom_mesh_path) if case_path else True,
        )

        print("<workflow_start>Starting Foam-Agent...</workflow_start>")

        # Invoke the graph
        result = app.invoke(initial_state, config={"recursion_limit": config.workflow_recursion_limit})

        if result.get("case_dir") and result.get("workflow_id"):
            selected = selected_result(result["case_dir"], result["workflow_id"])
            if selected is not None:
                result["delivered_case_dir"] = str(selected)
                print(f"<delivered_case>{selected}</delivered_case>")
        termination_reason = result.get("termination_reason")
        if result.get("workflow_status") == "partial_success":
            print(f"<workflow_end>Simulation executed; workflow incomplete: {result.get('workflow_message') or termination_reason}</workflow_end>")
        elif termination_reason:
            print(
                "<workflow_end>Workflow stopped without completing successfully: "
                f"{termination_reason}</workflow_end>"
            )
        else:
            print("<workflow_end>Workflow completed successfully!</workflow_end>")

        # Print final statistics
        if result.get("llm_service"):
            result["llm_service"].print_statistics()

        return result

    except BaseException as e:
        failure = e
        if result is None:
            result = restore_interrupted_visual_trial(report.state, e)
        print(f"<workflow_error>{e}</workflow_error>")
        raise
    finally:
        report.finish(result, error=failure)
        close_logging()


if __name__ == "__main__":
    # python main.py
    parser = argparse.ArgumentParser(
        description="Run the OpenFOAM workflow"
    )
    parser.add_argument(
        "--execution_mode", choices=["careful", "fast"], default="careful",
        help="careful (default): dependency-aware generation and initial mesh/solver static review; fast: parallel generation without static review.",
    )
    parser.add_argument(
        "--input_writer_generation_mode",
        choices=["sequential_dependency", "parallel_no_context"], default=None,
        help="Override file generation independently of static review.",
    )
    parser.add_argument(
        "--max_static_review_retries", type=int, default=10,
        help="Static repair rounds shared by initial mesh/solver reviews (default: 10), independent of max_loop.",
    )
    parser.add_argument(
        "--visual_review", action=argparse.BooleanOptionalAction, default=True,
        help="Review actual result images after successful execution (default: enabled).",
    )
    parser.add_argument(
        "--prompt_path",
        type=str,
        default=None,
        help="User requirement file path for the workflow.",
    )
    parser.add_argument(
        "--case_path",
        type=str,
        default=None,
        help=(
            "Existing OpenFOAM case directory or ZIP archive. Uses the explicitly "
            "configured target; otherwise attempts to detect Foundation v10 or ESI "
            "v2006 from case headers. Specify --openfoam_target if detection is inconclusive."
        ),
    )
    parser.add_argument(
        "--case_subdir",
        type=str,
        default=None,
        help=(
            "Relative case directory inside --case_path when an archive or "
            "directory contains more than one system/controlDict."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Output directory for the workflow.",
    )
    parser.add_argument(
        "--openfoam_target",
        type=str,
        default=None,
        help=(
            "Explicit native OpenFOAM target. Use esi-v2006 for ESI/OpenCFD "
            "v2006; omit it to preserve the existing Foundation/generic-ESI path."
        ),
    )
    parser.add_argument(
        "--custom_mesh_path",
        type=str,
        default=None,
        help="Path to a Gmsh .msh file (ASCII 2.2 format).",
    )
    parser.add_argument(
        "--reuse_generated_dir",
        type=str,
        default="",
        help=(
            "Path to a directory containing previously generated OpenFOAM files. "
            "If a file exists at <reuse_generated_dir>/<folder>/<file>, Foam-Agent will copy it into the current output and skip generation for that file."
        ),
    )
    parser.add_argument(
        "--overwrite_output",
        action="store_true",
        help="Explicitly allow replacing an existing non-empty output directory.",
    )
    
    args = parser.parse_args()
    print(f"args: {args}")
    
    # Initialize configuration.
    try:
        config = Config(
            execution_mode=args.execution_mode,
            input_writer_generation_mode=args.input_writer_generation_mode,
            max_static_review_retries=args.max_static_review_retries,
            enable_visual_review=args.visual_review,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.openfoam_target is not None:
        try:
            config.openfoam_target = normalise_openfoam_target(args.openfoam_target)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"<config>openfoam_target={config.openfoam_target} (cli)</config>")

    print(f"config: {config}")

    if args.output_dir != "":
        config.case_dir = args.output_dir

    if args.reuse_generated_dir:
        config.reuse_generated_dir = args.reuse_generated_dir
    
    config.overwrite_case_dir = args.overwrite_output
    prompt_path = args.prompt_path

    if args.case_path:
        if args.reuse_generated_dir:
            parser.error("--reuse_generated_dir is not available with --case_path.")
        if not args.output_dir:
            parser.error("--output_dir is required with --case_path.")
        user_requirement = (
            Path(args.prompt_path).read_text(encoding="utf-8")
            if args.prompt_path
            else ""
        )
    else:
        if args.case_subdir:
            parser.error("--case_subdir requires --case_path.")
        prompt_path = args.prompt_path or f"{Path(__file__).parent.parent}/user_requirement.txt"
        with open(prompt_path, 'r', encoding="utf-8") as f:
            user_requirement = f.read()

    if (prompt_path and config.case_dir
            and Path(prompt_path).resolve().is_relative_to(Path(config.case_dir).expanduser().resolve())):
        parser.error("Keep the prompt file outside the output directory.")
    
    final_state = main(
        user_requirement,
        config,
        args.custom_mesh_path,
        case_path=args.case_path,
        case_subdir=args.case_subdir,
    )
    if exit_code := workflow_exit_code(final_state):
        raise SystemExit(exit_code)
