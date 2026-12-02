"""Locate the completed simulation selected by this workflow, including after interruption."""

import json
import os
from pathlib import Path
import tempfile


def _record_path(case_dir):
    case = Path(case_dir).resolve()
    path = case / ".foamagent" / "visual-review" / "delivery.json"
    if path.resolve() != path:
        raise ValueError("Invalid delivery record path")
    return path


def publish_result(state, run_id, *, checkpoint=None, review_status):
    case = Path(state["case_dir"]).resolve()
    path = _record_path(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    retained = state
    inputs = state.get("case_input_source_dir")
    if checkpoint:
        directory = path.parent / "runs" / run_id
        if (directory.resolve() != directory or directory != Path(checkpoint["directory"])
                or not (directory / "checkpoint.json").is_file()):
            raise ValueError("Cannot publish an incomplete checkpoint")
        retained = checkpoint["state"]
        inputs = str(directory / "inputs") if retained.get("case_input_source_dir") else None
    record = {"workflow_id": state["workflow_id"], "run": run_id,
              "storage": "checkpoint" if checkpoint else "work", "review_status": review_status,
              "canonical_inputs": inputs, "input_fingerprint": retained.get("last_run_input_fingerprint"),
              "solver_execution": retained.get("solver_execution")}
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(record, stream)
            stream.flush()
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def selected_result(case_dir, workflow_id=None):
    """Return the published case path, or None for a run without a matching publication."""
    path = _record_path(case_dir)
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if workflow_id is not None and record["workflow_id"] != workflow_id:
        return None
    if record["storage"] == "work":
        return Path(case_dir).resolve()
    run = record["run"]
    if record["storage"] != "checkpoint" or not isinstance(run, str) or not (
            run.startswith("run-") and run[4:].isascii() and run[4:].isdigit()):
        raise ValueError("Invalid delivery selection")
    result = path.parent / "runs" / run / "result"
    if result.resolve() != result or not result.is_dir():
        raise ValueError("Published checkpoint unavailable")
    return result
