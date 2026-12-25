---
name: foam-agent
description: Build, inspect, revise and run OpenFOAM cases step by step through Foam-Agent MCP, including resuming an existing case and plotting saved fields.
---

Use the Foam-Agent MCP tools with a top-level `request`. Keep user_requirement focused on the complete enduring physical specification without temporary stage limits or pause instructions. Keep the same absolute server-side `case_dir` throughout. Perform only the requested stages. When the user asks to review a stage, show the evidence and wait for their decision. Never infer approval from successful execution.

- For a new simulation, start with `mesh` using a new directory and the full `user_requirement`. For an existing case, start with `inspect_case` to recover the current settings. If the directory is missing, start with `mesh`.
- Use `inspect_mesh` to show the PNG, cell count, quality and patch bounds. Check model advice against native counts and patch data. To change the mesh call `mesh` with the updated full requirement, then inspect again.
- After the mesh is accepted, use `setup_case` to write solver inputs on that mesh. Show `inspect_case` fields, boundary and initial conditions, physical properties and controls. Use `revise` with an `instruction` for targeted file edits. Check the new values.
- Use `static_review` for input checks. Call `run` only when ready to execute. On failure, describe the evidence. Use `review` and `apply_fixes` for one correction when requested. A rerun is a separate decision.
- Use `visual_review` for physical diagnostics after a successful run. Use `visualization` with `quantity` for requested plots. Specify a fresh PNG filename for each new plot to keep earlier figures. Show the returned artifacts and check that each requested view and label is present. Reuse current results for additional plots. If inputs changed since the run, explain that earlier results belong to the previous inputs.

Avoid the legacy `plan` + `input_writer` and the end-to-end `run_case` when working step by step. They have different output ownership and execution behavior.
