# Where does the bow shock form?

Ask students to predict what happens to the gap between a cylinder and its bow
shock when the incoming Mach number drops from 2.0 to 1.7. Keep the geometry,
temperature, pressure and mesh fixed for each comparison.

Use a [Foam-Agent MCP](../../docs/mcp.md) client with Foundation OpenFOAM v10.
Give the client a new working directory. Send the following requests one at a
time and wait for the student at each stop.

## 1. Choose the mesh

> Use `mesh` and `inspect_mesh` only. Model 2D inviscid Mach 2 flow in +x past
> a cylinder of radius 0.05 m at the origin. Use rhoCentralFoam and perfect air
> with γ = 1.4, R = 287 J/(kg K), Cp = 1004.5 J/(kg K), p = 101325 Pa,
> T = 300 K and U = (694.37742 0 0) m/s initially and upstream. Use a four-block
> annular O-grid from radius 0.05 to 1 m, 24 cells per quadrant, 48 radially,
> outer-to-inner cell width ratio 20, and one cell through the empty direction.
> Split the outer arc at x = 0. The upstream half must be at x ≤ 0. Use a slip
> cylinder. Show the mesh, patch bounds and checkMesh metrics. Stop.

Does the upstream patch face the incoming flow? If the mesh needs refinement,
ask for 64 radial cells, keeping the full specification and all other counts
unchanged. Inspect it again. A passing quality check says little about shock
resolution.

## 2. Approve the inputs and pause

> Keep the accepted mesh. Use `setup_case`, then `inspect_case`. Set upstream
> U, p and T to the uniform initial values. Use zeroGradient downstream, slip
> velocity and zeroGradient p and T on the cylinder, and empty front and back.
> Use zero viscosity, laminar momentumTransport, Kurganov flux, vanLeer
> reconstruction for rho and T and vanLeerV for U. Run serially from zero to
> 0.003 s with adaptive time stepping, initial deltaT 1e-7 s, maxCo 0.30,
> maxDeltaT 1e-6 s and adjustableRunTime writes every 0.0005 s. Show the field
> values and controlDict. Do not solve yet.

Close the client. In a new session supply the same absolute case directory and
ask for `inspect_case`. Have the student check the velocity against
M√(γRT). Review the actual dictionaries before approving one `run`. If it
fails, inspect the logs with `review`, discuss one proposed `apply_fixes`
pass and request another run only when ready.

## 3. Request a specific view

> Inspect the successful result at 0.003 s. Plot Mach from |U|/√(1.4 × 287 × T)
> in the xy plane, using equal axes, a labelled colorbar and a white cylinder.
> Zoom to x = −0.20 to 0.15 m and y = −0.15 to 0.15 m. Add the M = 1 contour.
> Save a new PNG using `visualization`. Do not edit inputs or rerun.

Ask where the flow becomes subsonic and where the pressure rises fastest.
The sonic contour alone does not locate the shock. Use `visual_review` to
ask for evidence and limitations without triggering edits.

## 4. Change one physical variable

> Keep the Mach 2 result. In a separate working copy change only the initial
> and upstream velocity in 0/U to (590.22081 0 0) m/s for Mach 1.7. Show the
> diff and `inspect_case` status. Stop before solving.

Direct edits and `revise` are both supported. A copied successful record should
become stale after the edit. Ask for one `run` in the copy once approved.
Rerunning replaces the prior time directories in that working case.

Compare p/p∞ along the upstream axis at the same saved time. Average the two
adjacent rows straddling y = 0, find the largest positive Δp/Δx and use the
midpoint of that pair of cell centres for the shock. Subtract the nose radius
from the absolute x coordinate. Quote the bracketing cells and repeat with a
finer radial mesh. Is the shift larger than the variation across meshes?
Check the last few saved times before claiming a steady result.
