# MCP Guide

Foam-Agent exposes planning, file generation, execution, repair, and visualization as MCP tools. Complete [local installation](usage.md#local-installation) and [authentication](usage.md#authentication) before starting the server. Select an [OpenFOAM target](usage.md#openfoam-targets-and-corpora) with its matching runtime and corpus.

## Client Setup

Register with your preferred client.

```bash
# Codex
codex mcp add foamagent -- foamagent-mcp

# Claude Code
claude mcp add foamagent -- foamagent-mcp
```

For Cursor, use `.cursor/mcp.json`; other MCP clients accept the same server configuration:

```json
{
  "mcpServers": {
    "foamagent": { "command": "foamagent-mcp" }
  }
}
```

The console command defaults to stdio. To serve HTTP:

```bash
foamagent-mcp --transport http --host 0.0.0.0 --port 7860
```

For Docker, first [build the runtime image](usage.md#docker-builds):

```bash
docker build --platform linux/amd64 -f docker/Dockerfile -t foamagent:local .
mkdir -p runs
docker run -it \
  -e FOAMAGENT_MODEL_PROVIDER=openai \
  -e FOAMAGENT_MODEL_VERSION=gpt-5-mini \
  -e OPENAI_API_KEY=your-key-here \
  -v "$PWD/runs:/home/openfoam/Foam-Agent/runs" \
  -p 7860:7860 \
  foamagent:local \
  python -m src.mcp.fastmcp_server --transport http --host 0.0.0.0 --port 7860
```

Point the HTTP client at the server:

```json
{
  "mcpServers": {
    "foamagent": { "url": "http://localhost:7860/mcp" }
  }
}
```

For a remote host, use a reachable address or SSH port forwarding. The module entry point `python -m src.mcp.fastmcp_server` retains its HTTP/localhost defaults. The compatibility entry point `python -m src.mcp.start_mcp` reads `MCP_TRANSPORT`, `MCP_HOST`, and `MCP_PORT` (defaults: stdio, `0.0.0.0`, 7860).

## Step-by-step simulation

Use the [Codex skill](../.agents/skills/foam-agent/SKILL.md) or ask any MCP client to
stop after each requested operation. The client decides when to continue.
Each tool runs synchronously on the server. For long model calls and CFD runs, set
a client tool timeout longer than the operation. In Codex this is
`tool_timeout_sec` under `[mcp_servers.foamagent]`.

For example, start a small cylinder case with `mesh`.

```json
{
  "request": {
    "case_dir": "/work/cylinder",
    "user_requirement": "2D inviscid Mach 2 flow over a cylinder of radius 0.05 m at the origin. Use rhoCentralFoam, perfect air, p=101325 Pa, T=300 K, U=(694.38 0 0) m/s initially and upstream. Use a slip wall and an annular blockMesh O-grid with 96 circumferential and 48 radial cells graded toward the body. Split the outer circle of radius 1 m at x=0 into upstream and downstream halves. One cell thick with empty front and back. Run serially to 0.003 s with maxCo 0.4."
  }
}
```

Keep the physical specification in `user_requirement`. Give turn-specific
instructions such as “stop here” to the client. Use a new directory or a working
copy you intend to edit. Existing case files are edited in place.

| Next action | Tool | Extra fields inside `request`, alongside the same `case_dir` |
|---|---|---|
| Check the mesh and view the PNG | `inspect_mesh` | Optional `view` is `xy` (default), `xz`, `yz` or `isometric` |
| Refine and rebuild | `mesh` | Updated full `user_requirement` |
| Write physics on the current mesh | `setup_case` | Optional replacement `user_requirement` |
| Read actual initial and boundary conditions | `inspect_case` | None |
| Edit files without running scripts | `revise` | `"instruction": "Change inlet and initial static pressure to 100000 Pa. Preserve Mach number and temperature."` |
| Check inputs | `static_review` | Current `user_requirement` |
| Solve once | `run` | Optional `timeout` in seconds |
| Inspect the solution without changing it | `visual_review` | Optional `user_requirement` to evaluate |
| Plot the saved result | `visualization` | `"quantity": "Plot Mach number near the body at the last saved time."` |

After a restart, call `inspect_case` with only `case_dir`. The server reloads
the files and a small `.foamagent/mcp.json` record. The response includes
`run_status` and the last attempt’s `last_errors` for diagnosis. Direct edits are visible on
the next call. Dictionary values are literal, so check includes and macros in
the original files. Keep one writer per case. A pause is a gap between calls.
There is no background job or solver restart from a saved time.

Check the status after every stage. If setup reports `mesh_required`, review
the requested changes before calling `mesh` again. Rebuild a mesh after editing
its generator. A failed `run` returns diagnostics. Use `review` and
`apply_fixes` for one correction, then explicitly call `run` to try again.
`visual_review` needs a successful standalone `run` whose inputs and results
are still current. A stale run cannot establish the accuracy of edited inputs.
Review images and advice are under `.foamagent/mcp-review/`. Ask for a fresh
PNG name when revising a plot. After a recorded run, `visualization` also checks
that the result is current. With `openai-codex` and visual review enabled, the
reviewer sees the new PNGs alongside the script. The renderer protects earlier
PNG paths in step-by-step cases. `inspect_case.png_files` lists
files on disk, including drafts. Use the successful visualization response to
identify accepted plots.

Try the [bow shock lab](../examples/mach2-cylinder/README.md) for a complete
sequence with a mesh decision, a pause, an inlet edit and a pressure comparison.

## Tools and Arguments

| Tool | Purpose |
|---|---|
| `mesh` | Plan, generate or revise a mesh and check its handoff |
| `inspect_mesh` | Check actual mesh quality and render a preview |
| `setup_case` | Plan and write solver inputs against the current mesh |
| `inspect_case` | Read live settings, fields and result status |
| `revise` | Make one file-scoped edit pass |
| `visual_review` | Inspect a completed standalone run and recommend changes |
| `plan` | Analyze requirements and select case metadata and files |
| `input_writer` | Generate input files and `Allrun` using the selected target |
| `static_review` | Read current inputs and report syntax, consistency, and requirement issues without running or editing |
| `run` | Execute a local case and return errors and log paths |
| `review` | Diagnose supplied errors using case files and references |
| `apply_fixes` | Build a file-scoped repair plan and rewrite files |
| `run_case` | Run or modify an existing case/ZIP through the shared workflow graph |
| `visualization` | Generate PyVista plots |

Every tool takes its payload under `request`. For example:

```json
{
  "request": {
    "user_requirement": "Simulate lid-driven cavity flow at Re=1000"
  }
}
```

For an existing case, call `run_case` with:

```json
{
  "request": {
    "case_path": "/path/to/case",
    "output_dir": "/path/to/new-output",
    "user_requirement": "Set the final time to 5"
  }
}
```

`user_requirement`, `case_subdir`, `custom_mesh_path`, `openfoam_target`, and
`overwrite_output` are optional for `run_case`. It also accepts `execution_mode`
(default `careful`), `input_writer_generation_mode`, `max_static_review_retries`
(default `10`), and `enable_visual_review` (default `true`). These overrides apply
to that invocation; individual tools use the server's target configuration.
Standalone `input_writer` accepts the mode and
generation override. See [execution modes](usage.md#execution-modes-and-static-review)
and [existing cases](usage.md#existing-cases).

All paths refer to the server's filesystem. Generated `input_writer` cases default to `runs/<case_name>/` in the repository; the Docker mount above exposes those results on the host. For `run_case`, mount its inputs and use an `output_dir` inside a mounted writable directory to retain the results.

## Workflows

For legacy one-shot generation, the client calls `plan` → `input_writer` → `static_review` → `run`, then `review` → `apply_fixes` → `run` as needed, with optional visualization. Static review and its fixes happen only before the first run in the recommended workflow. Fast workflows may skip `static_review`. The client controls the repair limit. `apply_fixes` requires `case_dir`, `error_logs`, `review_analysis`, and `user_requirement`; `no_changes` indicates that no files were updated.

Pass the Planner's dependency-ordered subtasks to sequential `input_writer`.

`static_review` requires `case_dir` and the original `user_requirement`, and accepts
optional `tutorial_reference` and `allrun_reference` from `plan`. It returns
`summary`, `findings`, `inspected_files`, and `omitted_files`. Each finding has
`severity` (`error` or `warning`), `file`, `location`, `evidence`, `message`, and
`suggestion`. Only errors request necessary repairs; uncertain claims are warnings.
To apply corrections, format error findings as `review_analysis` text and pass
`error_logs=[]` to `apply_fixes`. Clients control review/repair rounds; standalone review is
read-only and leaves history persistence to the client.

Full `run_case` uses the [static review policy and reports](usage.md#execution-modes-and-static-review)
for mesh and solver inputs in careful mode, sharing one static
repair budget. It retains canonical inputs under `report/inputs/workflow-*/`.
Writer edits and successful mesh handoffs update these sources; execution restores
them into `work/`. Standalone `run` executes the supplied case directly.

Standalone stages execute locally. Use the CLI graph for automatic HPC routing or `run_case` for the complete imported-case graph with automatic static review in careful mode and its configured repair limits. [HPC monitoring limits](usage.md#hpc-execution-and-monitoring) apply to that graph.

Standalone `run` executes Allrun directly. Success requires zero exit, normal native
solver completion and a result field created or rewritten during this attempt,
including time zero.

Standalone `review` retrieves references using the current `system/controlDict`
application and directory basename. Simple literal applications work without a
native runtime; preprocessing requires the native parser. If unresolved, review
continues with the files/errors and reports the missing solver reference.

Structured execution errors keep `file` and `error_content`; an optional
`diagnostic_context` carries recent process logs. Preserve it when forwarding
errors so review has the complete execution evidence. Standalone `run` keeps its
string-based error list and includes this context in each corresponding string.

`run_case` returns `status`, `message`, `visualization_error`, `case_dir`, `report_dir`,
`errors`, `termination_reason`, the aggregated initial mesh/solver `static_review`,
and the final `visual_review` summary (or `null` when unavailable). The summary
contains `action`, `summary`, `uncertainty`, `evidence` IDs and `required_verification`.
The static review
report is not refreshed after runtime repairs; static findings are separate from runtime `errors`.

[Visual Review](usage.md#visual-review) runs after successful native execution by
default. It inspects current result images and uses the existing repair workflow
when a correction is needed. An unresolved advisory review keeps a completed
workflow and records the limit in `visual_review`. When verification is required
or its scope could not be established, the retained native result is delivered
with `partial_success`. Failed presentation plots also produce
`partial_success`. Standalone `visualization` raises an error on failure.

## Claude Code Skill

Cloned repositories include the [`/foam` skill](../.claude/skills/foam.md):

```text
/foam Simulate lid-driven cavity flow at Re=1000
```

The skill orchestrates individual tools with up to five repair attempts and optional visualization. It uses the server's selected target; it follows the original plan and file generation workflow.
