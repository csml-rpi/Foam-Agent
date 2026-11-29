"""Read-only, parameterized observations of actual OpenFOAM results."""

from contextlib import contextmanager
import json
import gzip
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator

from .case_paths import safe_case_path
from .visualization import ensure_foam_file, run_pyvista_script
from utils import run_openfoam_utility, run_owned_process, is_processor_dir


VOLUME_MEASUREMENTS = {"volume_mean", "volume_integral", "volume_rms"}


class VolumeSelection(BaseModel):
    bounds: list[FiniteFloat] | None = Field(default=None, min_length=6, max_length=6,
        description="Optional physical box [xmin,xmax,ymin,ymax,zmin,zmax] containing the original cell centers")
    mask_field: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.:-]+$",
        description="Optional saved scalar volume field for selecting a phase or other material; use with mask_range")
    mask_range: list[FiniteFloat] | None = Field(default=None, min_length=2, max_length=2,
        description="Inclusive range of original scalar cell values; requires mask_field")

    @model_validator(mode="after")
    def usable_selection(self):
        if (self.mask_field is None) != (self.mask_range is None):
            raise ValueError("Volume selection requires mask_field and mask_range together")
        if self.mask_range is not None and self.mask_range[0] > self.mask_range[1]:
            raise ValueError("Volume mask range must be increasing")
        if self.bounds is not None and any(lo >= hi for lo, hi in zip(self.bounds[::2], self.bounds[1::2])):
            raise ValueError("Volume selection needs increasing bounds in all three dimensions")
        if self.bounds is None and self.mask_field is None:
            raise ValueError("Use null for a whole-volume measurement")
        return self


class ObservationPlot(BaseModel):
    kind: Literal["geometry", "surface", "slice", "isosurface", "streamlines", "vectors", "profile", "patch_sum", "volume_mean", "volume_integral", "volume_rms"] = Field(
        description="patch_sum measures a saved surface-scalar field on named patches using native OpenFOAM, e.g. phi for signed boundary flux; other kinds visualize volume fields")
    field: str | None = Field(description="Actual volume or saved surface-scalar field name; null for geometry or an uncolored mesh slice")
    patches: list[str] | None = Field(default=None, min_length=1, max_length=20,
                                     description="For patch_sum only: actual patch names listed in the selected region catalog")
    time: FiniteFloat | None = Field(description="A saved physical time; null uses the observation's alignment or latest for a single run")
    region: str | None = Field(description="Region path from the result catalog, or null for all regions")
    component: int | None = Field(description="Vector component index; null uses magnitude")
    derivative: Literal["none", "vorticity", "divergence"] = "none"
    origin: list[float] | None = Field(default=None, min_length=3, max_length=3,
                                     description="Slice origin or streamline seed center; null uses mesh center")
    normal: list[float] | None = Field(default=None, min_length=3, max_length=3)
    value: float | None = Field(default=None, description="Isosurface value")
    line_start: list[float] | None = Field(default=None, min_length=3, max_length=3)
    line_end: list[float] | None = Field(default=None, min_length=3, max_length=3)
    seed_radius: float | None = Field(default=None, gt=0,
                                     description="Streamline seed radius in mesh coordinate units; line_start/end can instead define a seed line")
    view: Literal["xy", "xz", "yz", "isometric"] = "isometric"
    camera_position: list[float] | None = Field(default=None, min_length=3, max_length=3)
    focal_point: list[float] | None = Field(default=None, min_length=3, max_length=3)
    view_up: list[float] | None = Field(default=None, min_length=3, max_length=3)
    color_limits: list[float] | None = Field(default=None, min_length=2, max_length=2)
    show_mesh: bool = Field(default=False,
                           description="Overlay actual computational cell edges in spatial plots; glyph/streamline/contour primitives are not mesh cells. Not used for profiles")
    profile_sampling: Literal["interpolated", "cell"] = Field(default="interpolated",
        description="For profile only: cell reads original volume-cell values without point interpolation and reports source cell IDs; interpolated uses a smooth point-interpolated profile")
    volume_selection: VolumeSelection | None = Field(default=None,
        description="For volume_mean, volume_integral or volume_rms: restrict original cell support by coordinates and/or a scalar field range")
    description: str = Field(min_length=1, description="Physical question this observation will answer")

    @model_validator(mode="after")
    def valid_volume_measurement(self):
        if self.volume_selection is not None and self.kind not in VOLUME_MEASUREMENTS:
            raise ValueError("volume_selection is only used for volume measurements")
        if self.kind in VOLUME_MEASUREMENTS and (not self.field or self.derivative != "none"):
            raise ValueError("Volume measurements require a saved field")
        return self

    @property
    def saved_fields(self):
        mask = self.volume_selection.mask_field if self.volume_selection else None
        return [field for field in dict.fromkeys((self.field, mask)) if field]


class ReferenceInputRequest(BaseModel):
    path: str = Field(min_length=1, description="Exact case-relative path from implementation_reference.files; never an external filesystem or result path")
    offset: int = Field(default=0, ge=0, description="Byte offset; use next_offset to continue a truncated reference input")
    max_bytes: int = Field(default=16_000, ge=1, le=64_000)


class ComparisonAlignment(BaseModel):
    basis: Literal["physical_time", "steady_state"]
    rationale: str = Field(min_length=1,
        description="Justify the time semantics from the governing problem. Steady-state alignment requires separately assessing convergence in each run; it cannot relabel a transient calculation.")
    time_window: list[FiniteFloat] | None = Field(default=None, min_length=2, max_length=2,
        description="For physical_time only: acceptable inclusive interval for a shared saved time. Chooses the latest time saved by every run in the interval. All measurement times must be null.")

    @model_validator(mode="after")
    def ordered_window(self):
        if self.time_window is not None and (self.basis != "physical_time" or self.time_window[0] >= self.time_window[1]):
            raise ValueError("A time window requires physical_time and increasing endpoints")
        return self


class FieldComparison(BaseModel):
    """Read the same native cell field from completed runs in physical coordinates."""

    field: str = Field(min_length=1, description="A saved volume-cell field common to both runs")
    region: str = Field(min_length=1, description="One exact internal mesh region from the result catalog")
    time: FiniteFloat | None = Field(description="The same saved physical time, or null when the comparison declares a physical time window or steady-state alignment")
    component: int | None = Field(default=None, ge=0, description="A signed component, or null to compare the whole scalar or vector including direction")
    bounds: list[FiniteFloat] | None = Field(default=None, min_length=6, max_length=6,
        description="Physical cell-center selection [xmin,xmax,ymin,ymax,zmin,zmax]; null uses the entire region")

    @model_validator(mode="after")
    def ordered_bounds(self):
        if self.bounds is not None and any(lo >= hi for lo, hi in zip(self.bounds[::2], self.bounds[1::2])):
            raise ValueError("Field comparison needs increasing bounds in all three dimensions")
        return self


class ObservationRequest(BaseModel):
    question: str = Field(min_length=1)
    alignment: ComparisonAlignment | None = Field(default=None,
        description="Null defaults to matching explicit saved physical times. Or declare an acceptable physical time window or justified steady_state alignment.")
    run_ids: list[str] = Field(default_factory=list, max_length=3,
        description="[] observes current. For matched comparisons select current and/or saved run IDs from completed_runs. Declare physical-time or steady-state alignment and identical physical sampling; never cell IDs across meshes.")
    plots: list[ObservationPlot] = Field(default_factory=list, max_length=6,
        description="Current-result plots; [] is allowed for a reference-only observation, but final acceptance still requires current images")
    field_comparison: FieldComparison | None = Field(default=None,
        description="Optional volume-weighted local field change across two or three selected runs. Use null when no cross-run field comparison is needed.")
    reference_files: list[ReferenceInputRequest] = Field(default_factory=list, max_length=6,
        description="Selected reference INPUT chunks to inspect alongside plots, or []; use these to resolve missing/truncated configuration before proposing changes")

    @model_validator(mode="after")
    def has_observation(self):
        if not self.plots and not self.reference_files and self.field_comparison is None:
            raise ValueError("An observation requires plots or selected reference input requests")
        if self.field_comparison is not None and len(self.run_ids) < 2:
            raise ValueError("A field comparison requires at least two completed run IDs")
        if self.alignment and self.alignment.time_window is not None and not self.run_ids:
            raise ValueError("A time window requires selecting completed run IDs")
        return self


def _reader(case_dir):
    import pyvista as pv

    marker = ensure_foam_file(str(case_dir))
    reader = pv.OpenFOAMReader(str(Path(case_dir) / marker))
    reader.skip_zero_time = False
    if any(path.is_dir() and is_processor_dir(path.name) for path in Path(case_dir).iterdir()):
        parallel = pv.POpenFOAMReader(str(Path(case_dir) / marker))
        parallel.case_type = "decomposed"
        parallel.skip_zero_time = False
        # Prefer reconstructed output on a tie; initial processor partitions
        # must not hide a later serial result, or vice versa.
        if max(parallel.time_values, default=float('-inf')) > max(reader.time_values, default=float('-inf')):
            reader = parallel
    reader.enable_all_cell_arrays()
    return reader


def _regions(data, prefix=""):
    import pyvista as pv

    if isinstance(data, pv.MultiBlock):
        found = {}
        for index, block in enumerate(data):
            name = data.get_block_name(index) or str(index)
            path = f"{prefix}/{name}".strip("/")
            if name == "internalMesh" and isinstance(block, pv.DataSet) and block.n_cells:
                found[path] = block
            elif isinstance(block, pv.MultiBlock):
                found.update(_regions(block, path))
        return found
    return {prefix or "internalMesh": data} if data is not None and data.n_cells else {}


def _boundary_patches(data, prefix=""):
    import pyvista as pv

    found = {}
    if isinstance(data, pv.MultiBlock):
        for index, block in enumerate(data):
            name = data.get_block_name(index) or str(index)
            if name == "boundary" and isinstance(block, pv.MultiBlock):
                found[f"{prefix}/internalMesh".strip("/")] = list(block.keys())
            elif isinstance(block, pv.MultiBlock):
                found.update(_boundary_patches(block, f"{prefix}/{name}".strip("/")))
    return found


def _surface_fields(case_dir, time, region):
    root = Path(case_dir)
    time_dir = next((p for p in root.iterdir() if p.is_dir() and _same_time(p.name, time)), None)
    if time_dir is None:
        return {}
    suffix = "" if region == "internalMesh" else region.removesuffix("/internalMesh")
    directory = safe_case_path(root, str(time_dir.relative_to(root)) + "/" + suffix, "placeholder").parent
    found = {}
    if not directory.is_dir():
        return found
    for path in directory.iterdir():
        if not path.is_file():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        try:
            with opener(path, "rb") as handle:
                header = handle.read(8192).decode("utf-8", errors="replace")
        except (OSError, EOFError):
            continue  # An unrelated unreadable file does not invalidate volume observations.
        if not re.search(r"\bclass\s+surfaceScalarField\s*;", header):
            continue
        dimensions = re.search(r"\bdimensions\s*\[([^]]+)\]", header)
        if dimensions:
            found[path.name.removesuffix(".gz")] = {
                "dimensions": [float(value) for value in dimensions.group(1).split()],
                "source_file": str(path)}
    return found


def _same_time(name, time):
    try:
        return float(name) == time
    except ValueError:
        return False


def _range(values):
    import numpy as np

    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return {"min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "nonfinite_values": int(values.size - finite.size)}


def _spatial_extrema(values, positions, association):
    """Locate actual field extrema/support, without choosing a view or judging physics."""
    import numpy as np

    values, positions = np.asarray(values), np.asarray(positions)
    quantity = "scalar"
    if values.ndim > 1:
        values = np.linalg.norm(values, axis=1)
        quantity = "stored_component_tuple_magnitude"
    if values.ndim != 1 or len(values) != len(positions):
        return None
    valid = np.isfinite(values) & np.isfinite(positions).all(axis=1)
    if not valid.any():
        return None
    values, positions = values[valid], positions[valid]
    def support(value):
        selected = positions[values == value]
        bounds = np.column_stack((selected.min(axis=0), selected.max(axis=0))).ravel()
        return {"value": float(value), "center": selected.mean(axis=0).tolist(),
                "bounds": bounds.tolist(), "samples": len(selected)}
    return {"quantity": quantity, "association": association,
            "minimum": support(values.min()), "maximum": support(values.max()),
            "scope": "Locations of sampled extrema, not a defect or error estimate. Bounds enclose sample positions, not cell faces; uniform fields span the whole sampled domain."}


def result_catalog(case_dir):
    """Discover actual output times, region geometry, and available field ranges."""
    reader = _reader(case_dir)
    times = list(reader.time_values)
    if not times:
        raise ValueError("No readable result times")
    reader.set_active_time_value(times[-1])
    data = reader.read()
    regions = _regions(data)
    patches = _boundary_patches(data)
    if not regions:
        raise ValueError("No readable internal volume mesh")
    descriptions = {}
    for name, mesh in regions.items():
        centers = mesh.cell_centers().points
        fields = {}
        for field in mesh.array_names:
            values = mesh[field]
            cell_based = field in mesh.cell_data
            fields[field] = {**_range(values),
                "range_quantity": "scalar" if values.ndim == 1 else "stored_components",
                "components": 1 if values.ndim == 1 else values.shape[1],
                "spatial_support": _spatial_extrema(values, centers if cell_based else mesh.points,
                                                     "cell_centers" if cell_based else "mesh_points")}
        descriptions[name] = {"bounds": list(mesh.bounds), "cells": mesh.n_cells,
               "patches": patches.get(name, []),
               "saved_surface_fields": _surface_fields(case_dir, times[-1], name),
               "fields": fields}
    return {"times": times, "catalog_time": times[-1],
            "storage": getattr(reader, "case_type", "reconstructed"), "regions": descriptions}


def inspect_result_catalog(case_dir):
    """Keep VTK native state and failures outside the workflow/model process."""
    module_root = str(Path(__file__).resolve().parents[1])
    script = (f"import sys, json\nsys.path.insert(0, {module_root!r})\n"
              "from services.visual_observation import result_catalog\n"
              "print(json.dumps(result_catalog(sys.argv[1]), allow_nan=False))\n")
    root = str(Path(case_dir).expanduser().resolve())
    result = run_owned_process([sys.executable, "-c", script, root],
                               cwd=root, timeout=60, check=True, text=True)
    return json.loads(result.stdout)


@contextmanager
def _native_case_copy(case_dir, output_dir, *, exclude):
    source = Path(case_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-", dir=output_dir) as scratch:
        clone = Path(scratch) / "case"
        shutil.copytree(source, clone, symlinks=False,
                        ignore=lambda directory, names: exclude.intersection(names)
                        if Path(directory) == source else ())
        yield clone


def _native_volume(case_dir, output_dir, spec, time, openfoam_target):
    """Let OpenFOAM expand native field syntax in a private export copy."""
    import pyvista as pv

    fields = " ".join(spec.saved_fields)
    command = ["foamToVTK", "-time", str(time), "-fields", f"({fields})", "-ascii", "-noFunctionObjects"]
    if spec.region and spec.region != "internalMesh":
        command.extend(["-region", spec.region.removesuffix("/internalMesh")])
    with _native_case_copy(case_dir, output_dir, exclude={".foamagent", "VTK"}) as export_case:
        result = run_openfoam_utility(command, working_dir=str(export_case), timeout=60,
                                     openfoam_target=openfoam_target)
        (output_dir / "export.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        candidates = []
        for path in (export_case / "VTK").rglob("*"):
            if path.suffix in {".vtk", ".vtu"}:
                mesh = pv.read(path)
                if isinstance(mesh, pv.UnstructuredGrid) and mesh.n_cells:
                    candidates.append(mesh)
    if len(candidates) != 1:
        raise ValueError(f"Native field export did not identify one internal volume (found {len(candidates)})")
    mesh = candidates[0]
    if any(field not in mesh.array_names for field in spec.saved_fields):
        raise ValueError(f"Native export did not contain all requested fields: {fields}")
    return {spec.region or "internalMesh": mesh}


def _native_patch_sum(case_dir, output_dir, spec, time, data, openfoam_target):
    """Sum actual saved face values; never reconstruct flux or evolve the case."""
    regions = _regions(data)
    region = spec.region
    if region is None:
        if len(regions) != 1:
            raise ValueError("Choose one region explicitly for patch_sum")
        region = next(iter(regions))
    if region not in regions:
        raise ValueError(f"Unknown region {region}; available: {list(regions)}")
    patches = _boundary_patches(data).get(region, [])
    if not spec.patches or any(patch not in patches for patch in spec.patches):
        raise ValueError(f"patch_sum requires actual patch names; available: {patches}")
    fields = _surface_fields(case_dir, time, region)
    if spec.field not in fields:
        raise ValueError(f"No saved surface-scalar field {spec.field} at {time}; available: {list(fields)}")
    functions = []
    for index, patch in enumerate(spec.patches):
        functions.append(f"""foamagentPatch{index}
{{
 type surfaceFieldValue;
 libs ("libfieldFunctionObjects.so");
 writeControl timeStep;
 writeInterval 1;
 writePrecision 12;
 writeFields false;
 regionType patch;
 name {json.dumps(patch)};
 operation sum;
 fields ({json.dumps(spec.field)});
}}
""")
    command = ["postProcess", "-dict", "system/foamagentPatchSums", "-fields", f"({json.dumps(spec.field)})", "-time", str(time)]
    if region != "internalMesh":
        command.extend(["-region", region.removesuffix("/internalMesh")])
    values = {}
    with _native_case_copy(case_dir, output_dir, exclude={".foamagent", "VTK", "postProcessing"}) as clone:
        (clone / "system/foamagentPatchSums").write_text(
            'FoamFile { format ascii; class dictionary; object foamagentPatchSums; }\nfunctions\n{\n'
            + ''.join(functions) + '}\n', encoding="utf-8")
        result = run_openfoam_utility(command, working_dir=str(clone), timeout=60, openfoam_target=openfoam_target)
        (output_dir / "postprocess.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise ValueError(f"Native patch measurement failed: {(result.stdout + result.stderr)[-4000:]}")
        for index, patch in enumerate(spec.patches):
            files = [path for path in (clone / "postProcessing").rglob("surfaceFieldValue.dat")
                     if f"foamagentPatch{index}" in path.parts]
            if len(files) != 1:
                raise ValueError(f"Native measurement did not return one current output for {patch}")
            lines = [line.split() for line in files[0].read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
            if not lines or len(lines[-1]) != 2 or not _same_time(lines[-1][0], time):
                raise ValueError(f"Invalid current native scalar measurement for {patch}")
            values[patch] = float(lines[-1][1])
    return {"request": spec.model_dump(), "actual_time": time, "region": region,
            "field": spec.field, **fields[spec.field], "patch_sums": values,
            "reader": "OpenFOAM postProcess surfaceFieldValue in a private case copy",
            "sampling_basis": "Sum of saved native face values, limited by stored field precision; no reconstructed or interpolated flux",
            "sign_convention": "Stored field signs are retained; boundary phi is outward-positive"}


def _cell_profile_data(regions, spec):
    """Probe original volume values; retain gaps and expose repeated-cell support."""
    import numpy as np
    import pyvista as pv

    if spec.line_start is None or spec.line_end is None:
        raise ValueError("A profile requires line_start and line_end")
    start, end = np.asarray(spec.line_start), np.asarray(spec.line_end)
    length = np.linalg.norm(end - start)
    if not length:
        raise ValueError("A profile requires distinct endpoints")
    mesh = pv.MultiBlock(list(regions.values())).combine()
    field = spec.field
    if spec.derivative != "none":
        mesh = mesh.compute_derivative(scalars=field, preference="cell", gradient=False,
                                      **{spec.derivative: True})
        field = spec.derivative
    if field not in mesh.cell_data:
        raise ValueError(f"No original volume-cell values for {field}")
    values = np.asarray(mesh.cell_data[field])
    label = field
    if values.ndim > 1:
        if spec.component is None:
            values = np.linalg.norm(values, axis=1)
            label = f"|{field}|"
        else:
            values = values[:, spec.component]
            label = f"{field}[{spec.component}]"
    elif spec.component is not None:
        raise ValueError("A scalar field has no vector component")
    fractions = np.linspace(0, 1, 201)
    points = start + fractions[:, None] * (end - start)
    cells = mesh.find_containing_cell(points)
    if not np.any(cells >= 0):
        raise ValueError("The requested profile does not intersect the volume")
    # Keep one transition marker per source cell or gap. A dense probe is not
    # additional computational resolution, and gaps must not be bridged.
    keep = np.r_[True, cells[1:] != cells[:-1]]
    cells, points, distance = cells[keep], points[keep], fractions[keep] * length
    centers = mesh.cell_centers().points
    sampled = [float(values[cell]) if cell >= 0 else None for cell in cells]
    return {"sampling_basis": "Original volume-cell values at containing cells; no point interpolation. Repeated probes in a cell are reduced; null values are outside the solved volume. Probe transitions approximate cell boundaries, not an error estimate.",
            "field_range": _range(values), "scalar_label": label,
            "distinct_source_cells": len(set(int(cell) for cell in cells if cell >= 0)),
            "probe_count": len(fractions),
            "samples": {"distance": distance.tolist(), "coordinates": points.tolist(),
                        "cell_centers": [centers[cell].tolist() if cell >= 0 else None for cell in cells],
                        "cell_ids": cells.tolist(), "values": sampled}}


def _volume_measurement(regions, spec):
    """Integrate original volume-cell values, without point interpolation."""
    import numpy as np

    if spec.derivative != "none":
        raise ValueError("Volume measurements require a saved field, not a derived point field")
    integral, domain_volume, spatial_volume, sampled_volume = 0.0, 0.0, 0.0, 0.0
    cells, selected_cells = 0, 0
    bounds = []
    selection = spec.volume_selection
    for mesh in regions.values():
        if spec.field not in mesh.cell_data:
            raise ValueError(f"No original volume-cell values for {spec.field}")
        values = np.asarray(mesh.cell_data[spec.field], dtype=float)
        if values.ndim > 1:
            if spec.component is not None and not 0 <= spec.component < values.shape[1]:
                raise ValueError(f"Invalid component for {spec.field}: {spec.component}")
            values = np.linalg.norm(values, axis=1) if spec.component is None else values[:, spec.component]
        elif spec.component is not None:
            raise ValueError("A scalar field has no vector component")
        weights = np.asarray(mesh.compute_cell_sizes(length=False, area=False)["Volume"])
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Volume measurement requires finite positive cell volumes")
        selected = np.ones(mesh.n_cells, dtype=bool)
        if selection and selection.bounds is not None:
            centers = mesh.cell_centers().points
            lower, upper = selection.bounds[::2], selection.bounds[1::2]
            selected &= ((centers >= lower) & (centers <= upper)).all(axis=1)
        domain_volume += float(weights.sum())
        spatial_volume += float(weights[selected].sum())
        if selection and selection.mask_field is not None:
            mask = mesh.cell_data.get(selection.mask_field)
            if mask is None or mask.ndim != 1 or not np.isfinite(mask[selected]).all():
                raise ValueError(f"Volume selection requires finite saved scalar cells for {selection.mask_field}")
            lower, upper = selection.mask_range
            selected &= (mask >= lower) & (mask <= upper)
        sampled_values = values[selected]
        if not np.isfinite(sampled_values).all():
            raise ValueError("Volume measurement requires finite selected field values")
        if spec.kind == "volume_rms":
            sampled_values = sampled_values ** 2
        integral += float(np.dot(sampled_values, weights[selected]))
        sampled_volume += float(weights[selected].sum())
        selected_cells += int(selected.sum())
        cells += mesh.n_cells
        bounds.append(list(mesh.bounds))
    if not spatial_volume:
        raise ValueError("No original cell centers in the requested spatial volume")
    if not sampled_volume and spec.kind != "volume_integral":
        raise ValueError("No cells match the scalar selection; mean and RMS are undefined on empty support")
    value = integral
    if spec.kind != "volume_integral":
        value /= sampled_volume
        if spec.kind == "volume_rms":
            value = value ** 0.5
    if not np.isfinite(value):
        raise ValueError("Volume measurement did not produce a finite value")
    return {"value": value, "domain_volume": domain_volume, "cells": cells, "region_bounds": bounds,
            "spatial_volume": spatial_volume, "sampled_volume": sampled_volume, "selected_cells": selected_cells,
            "sampling_basis": "Original cells weighted by full cell volume. A box selects by cell center; a scalar mask uses saved cell values and can select different support in each run. Integral units are field units times mesh-coordinate units cubed."}


def _volume_field_dimensions(case_dir, reader, time, spec):
    root = Path(case_dir)
    if getattr(reader, "case_type", None) == "decomposed":
        root = root / "processor0"
    directory = next((path for path in root.iterdir()
                      if path.is_dir() and _same_time(path.name, time)), None)
    if directory is None:
        raise ValueError(f"No native field directory at time {time:g}")
    region = "" if spec.region == "internalMesh" else spec.region.removesuffix("/internalMesh")
    for suffix in ("", ".gz"):
        path = safe_case_path(root, str(Path(directory.name) / region), spec.field + suffix)
        if path.is_file():
            opener = gzip.open if suffix else open
            with opener(path, "rb") as stream:
                header = stream.read(8192).decode("utf-8", errors="replace")
            match = re.search(r"\bdimensions\s*\[([^]]+)\]\s*;", header)
            if match:
                dimensions = [float(value) for value in match[1].split()]
                if len(dimensions) == 7 and all(abs(value) < float("inf") for value in dimensions):
                    return dimensions
    raise ValueError(f"Could not verify native dimensions of {spec.field} in {spec.region} at time {time:g}")


def _field_frame(case_dir, spec):
    import numpy as np

    reader = _reader(case_dir)
    time = reader.time_values[-1] if spec.time is None else spec.time
    if time not in reader.time_values:
        raise ValueError(f"Field comparison time {time:g} is not saved")
    if spec.field not in reader.cell_array_names:
        raise ValueError(f"No saved volume-cell field {spec.field}")
    reader.set_active_time_value(time)
    reader.disable_all_cell_arrays()
    reader.enable_cell_array(spec.field)
    mesh = _regions(reader.read()).get(spec.region)
    if mesh is None or spec.field not in mesh.cell_data:
        raise ValueError(f"No readable native cell values for {spec.field} in {spec.region}")
    values = np.asarray(mesh.cell_data[spec.field], dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if spec.component is not None:
        if values.shape[1] == 1 or spec.component >= values.shape[1]:
            raise ValueError(f"Invalid component for {spec.field}")
        values = values[:, [spec.component]]
    return mesh, values, time, _volume_field_dimensions(case_dir, reader, time, spec)


def _matched_cell_change(sample, other, bounds, *, sample_is_baseline):
    """Measure on one native mesh's cell centers, with a containment mask."""
    import numpy as np

    mesh, values = sample[:2]
    other_mesh, other_values = other[:2]
    points = mesh.cell_centers().points
    weights = np.asarray(mesh.compute_cell_sizes(length=False, area=False)["Volume"])
    if bounds is not None:
        box = np.asarray(bounds).reshape(3, 2)
        selected = np.all((points >= box[:, 0]) & (points <= box[:, 1]), axis=1)
        points, values, weights = points[selected], values[selected], weights[selected]
    if not len(points) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Comparison region needs selected centers with finite, positive cell volumes")
    indices = other_mesh.find_containing_cell(points)
    contained = indices >= 0
    matched = contained & np.isfinite(values).all(axis=1)
    matched[contained] &= np.isfinite(other_values[indices[contained]]).all(axis=1)
    result = {"selected_cells": len(points), "matched_cells": int(matched.sum()),
              "outside_other_mesh_cells": int((~contained).sum()),
              "nonfinite_pair_cells": int((contained & ~matched).sum()),
              "sampled_volume_fraction": float(weights[matched].sum() / weights.sum())}
    if not matched.any():
        return result
    left, right = values[matched], other_values[indices[matched]]
    baseline, candidate = (left, right) if sample_is_baseline else (right, left)
    w = weights[matched]
    difference = candidate - baseline
    def rms(data):
        return float(np.sqrt(np.average(np.einsum("ij,ij->i", data, data), weights=w)))

    delta, scale = rms(difference), max(rms(baseline), rms(candidate))
    magnitudes = np.linalg.norm(difference, axis=1)
    peak = int(magnitudes.argmax())
    result.update(absolute_rms_change=delta, relative_rms_change=delta / scale if scale else None,
                  normalization_rms=scale, maximum_change=float(magnitudes[peak]),
                  maximum_change_location=points[matched][peak].tolist())
    if difference.shape[1] == 1:
        result["signed_mean_change"] = float(np.average(difference[:, 0], weights=w))
    return result


def _compare_completed_fields(sources, request):
    spec = FieldComparison.model_validate(request)
    frames = [(name, _field_frame(path, spec)) for name, path in sources]
    pairs = []
    complete = True
    for (baseline_id, baseline), (candidate_id, candidate) in zip(frames, frames[1:]):
        if baseline[3] != candidate[3] or baseline[1].shape[1] != candidate[1].shape[1]:
            raise ValueError("Compared native fields have different dimensions or component shapes")
        forward = _matched_cell_change(baseline, candidate, spec.bounds, sample_is_baseline=True)
        reverse = _matched_cell_change(candidate, baseline, spec.bounds, sample_is_baseline=False)
        complete &= all(item["selected_cells"] == item["matched_cells"] for item in (forward, reverse))
        pairs.append({"baseline": baseline_id, "candidate": candidate_id,
                      "times": [baseline[2], candidate[2]], "dimensions": baseline[3],
                      "on_baseline_centers": forward, "on_candidate_centers": reverse})
    return {"pairs": pairs, "complete_support": complete,
            "basis": "On each mesh's selected native cell centers, sample the other mesh's containing cell. "
                     "Use the sampling cells' original volume weights. The fraction measures sampled support, not exact "
                     "overlap volume. Relative change divides by the larger paired RMS; null means both sampled fields are zero. "
                     "Signed changes are candidate minus baseline. Mapping and spatial discretization can both affect the result."}


def compare_completed_fields(case_dir, sources, spec):
    """Isolate native readers and spatial lookup in the existing owned process runner."""
    module_root = str(Path(__file__).resolve().parents[1])
    script = (f"import sys, json\nsys.path.insert(0, {module_root!r})\n"
              "from services.visual_observation import _compare_completed_fields\n"
              "try:\n"
              "    result = _compare_completed_fields(json.loads(sys.argv[1]), json.loads(sys.argv[2]))\n"
              "except (OSError, ValueError, RuntimeError) as error:\n"
              "    result = {'error': str(error)}\n"
              "print(json.dumps(result, allow_nan=False))\n")
    try:
        result = run_owned_process([sys.executable, "-c", script, json.dumps(sources), spec.model_dump_json()],
                                   cwd=case_dir, timeout=60, check=False, text=True)
        if result.returncode:
            return {"error": f"Native field comparison failed (exit {result.returncode}): {result.stderr[-1200:]}"}
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {"error": "Native field comparison timed out"}
    except (OSError, json.JSONDecodeError) as error:
        return {"error": f"Native field comparison unavailable: {error}"}


def _render(case_dir, output_dir, request, openfoam_target=""):
    """Subprocess entry; fixed plotting code never writes simulation data."""
    import numpy as np
    import pyvista as pv

    request = ObservationRequest.model_validate(request)
    reader = _reader(case_dir)
    records = []
    output_dir = Path(output_dir)
    for index, spec in enumerate(request.plots):
        time = reader.time_values[-1] if spec.time is None else spec.time
        if time not in reader.time_values:
            raise ValueError(f"Unavailable time {time}; available: {reader.time_values}")
        reader.set_active_time_value(time)
        reader.disable_all_cell_arrays()
        native_logs = output_dir / f"native-{index:02d}"
        if spec.kind == "patch_sum":
            metadata = _native_patch_sum(case_dir, native_logs, spec, time, reader.read(), openfoam_target)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 4.5))
            values = metadata["patch_sums"]
            bars = ax.bar(list(values), list(values.values()))
            ax.bar_label(bars, labels=[f"{value:.9g}" for value in values.values()])
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set(title=f"Output {time:g}: native boundary sums of {spec.field}",
                   ylabel=f"Native sum; dimensions {metadata['dimensions']}")
            image = output_dir / f"plot-{index:02d}.png"
            fig.savefig(image, dpi=150, bbox_inches="tight")
            plt.close(fig)
            metadata["output_path"] = str(image)
            records.append(metadata)
            continue
        reader_basis = "PyVista OpenFOAMReader"
        try:
            for field in spec.saved_fields:
                if field not in reader.cell_array_names:
                    raise ValueError(f"Unavailable field {field}; available: {reader.cell_array_names}")
                reader.enable_cell_array(field)
            regions = _regions(reader.read())
            if spec.region in regions:
                regions = {spec.region: regions[spec.region]}
            if not regions:
                raise ValueError("The direct reader could not load an internal mesh")
            if spec.kind in VOLUME_MEASUREMENTS and any(
                    field not in mesh.cell_data for mesh in regions.values() for field in spec.saved_fields):
                raise ValueError("The direct reader could not load the requested original volume cells")
            if spec.field and not any(spec.field in mesh.array_names for mesh in regions.values()):
                raise ValueError("The direct reader could not load the requested native field")
        except (RuntimeError, ValueError):
            if not spec.field:
                raise
            regions = _native_volume(case_dir, native_logs, spec, time, openfoam_target)
            reader_basis = "OpenFOAM foamToVTK in a private case copy"
        if spec.region is not None:
            if spec.region not in regions:
                raise ValueError(f"Unknown region {spec.region}; available: {list(regions)}")
            regions = {spec.region: regions[spec.region]}
        if spec.kind in VOLUME_MEASUREMENTS:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            metadata = _volume_measurement(regions, spec)
            metadata.update(request=spec.model_dump(), actual_time=time,
                            regions=list(regions), reader=reader_basis)
            image = output_dir / f"plot-{index:02d}.png"
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.axis("off")
            ax.text(0.05, 0.6, f"{spec.kind}: {spec.field}, component={spec.component}\n"
                    f"value={metadata['value']:.12g}, t={time:g}\n"
                    f"sampled cells={metadata['selected_cells']}/{metadata['cells']}, "
                    f"sampled volume={metadata['sampled_volume']:.9g}")
            fig.savefig(image, dpi=150, bbox_inches="tight")
            plt.close(fig)
            metadata["output_path"] = str(image)
            records.append(metadata)
            continue
        if spec.kind == "profile" and spec.profile_sampling == "cell":
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            metadata = _cell_profile_data(regions, spec)
            metadata.update(request=spec.model_dump(), actual_time=time,
                            regions=list(regions), reader=reader_basis)
            fig, ax = plt.subplots()
            ax.step(metadata["samples"]["distance"], metadata["samples"]["values"], where="post")
            if spec.color_limits is not None:
                ax.set_ylim(spec.color_limits)
            metadata["color_limits"] = list(ax.get_ylim())
            metadata["plotted_range"] = _range([value for value in metadata["samples"]["values"] if value is not None])
            ax.set(xlabel="Distance along requested line", ylabel=metadata["scalar_label"],
                   title=f"Original cell values | t={time:g} | {metadata['distinct_source_cells']} cells")
            image = output_dir / f"plot-{index:02d}.png"
            fig.savefig(image, dpi=150, bbox_inches="tight")
            plt.close(fig)
            metadata["output_path"] = str(image)
            records.append(metadata)
            continue
        mesh = pv.MultiBlock(list(regions.values())).combine().cell_data_to_point_data()
        metadata = {"request": spec.model_dump(), "actual_time": time,
                    "regions": list(regions), "bounds": list(mesh.bounds), "cells": mesh.n_cells,
                    "reader": reader_basis,
                    "mesh_edges_displayed": spec.show_mesh,
                    "mesh_edge_basis": "Edges of the computational mesh surface or requested slice, separate from glyph, contour and streamline geometry",
                    "sampling_basis": "Internal volume fields interpolated to points; boundary values are not imposed by this observation",
                    "rendered_entity": "Colored geometry is computational cells, not automatically a solid obstacle. Unmeshed voids are not displayed."}
        scalar = None
        vectors = spec.field
        scalar_label = spec.field
        if spec.kind != "geometry" and (spec.kind != "slice" or spec.field is not None):
            if not spec.field or spec.field not in mesh.array_names:
                raise ValueError(f"Unavailable field {spec.field}; available: {mesh.array_names}")
            if spec.derivative != "none":
                mesh = mesh.compute_derivative(scalars=spec.field, gradient=False,
                                              **{spec.derivative: True})
                vectors = spec.derivative
            scalar_label = vectors
            values = np.asarray(mesh[vectors])
            if values.ndim > 1:
                if spec.component is None:
                    values = np.linalg.norm(values, axis=1)
                    scalar_label = f"|{vectors}|"
                else:
                    values = values[:, spec.component]
                    scalar_label = f"{vectors}[{spec.component}]"
            elif spec.component is not None:
                raise ValueError("A scalar field has no vector component")
            mesh["review_scalar"] = values
            scalar = "review_scalar"
            metadata["field_range"] = _range(values)
        image = output_dir / f"plot-{index:02d}.png"
        if spec.kind == "profile":
            if spec.line_start is None or spec.line_end is None:
                raise ValueError("A profile requires line_start and line_end")
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            profile = mesh.sample_over_line(spec.line_start, spec.line_end, resolution=200)
            valid = profile["vtkValidPointMask"].astype(bool)
            if not valid.any():
                raise ValueError("The requested profile does not intersect the volume")
            fig, ax = plt.subplots()
            ax.plot(profile["Distance"][valid], profile[scalar][valid])
            if spec.color_limits is not None:
                ax.set_ylim(spec.color_limits)
            metadata["color_limits"] = list(ax.get_ylim())
            ax.set(xlabel="Distance", ylabel=scalar_label, title=f"t={time:g}")
            fig.savefig(image, dpi=150, bbox_inches="tight")
            plt.close(fig)
            metadata["samples"] = {"distance": profile["Distance"][valid].tolist(),
                                   "values": profile[scalar][valid].tolist()}
            metadata["plotted_range"] = _range(profile[scalar][valid])
        else:
            displayed = mesh
            if spec.kind == "slice":
                if spec.normal is None or not np.linalg.norm(spec.normal):
                    raise ValueError("A slice requires a nonzero normal")
                displayed = mesh.slice(normal=spec.normal, origin=spec.origin)
            elif spec.kind == "isosurface":
                if spec.value is None:
                    raise ValueError("An isosurface requires value")
                displayed = mesh.contour([spec.value], scalars=scalar)
            elif spec.kind == "streamlines":
                if spec.normal is not None:
                    mesh = mesh.slice(normal=spec.normal, origin=spec.origin)
                displayed = mesh.streamlines(vectors=vectors, source_center=spec.origin,
                                             source_radius=spec.seed_radius or mesh.length / 50,
                                             pointa=spec.line_start, pointb=spec.line_end,
                                             n_points=80, integration_direction="both")
            elif spec.kind == "vectors":
                if spec.normal is not None:
                    mesh = mesh.slice(normal=spec.normal, origin=spec.origin)
                seeds = mesh.extract_points(np.arange(0, mesh.n_points, max(1, mesh.n_points // 500)),
                                            include_cells=False)
                directions = np.asarray(seeds.point_data[vectors])
                if directions.ndim != 2 or directions.shape[1] != 3:
                    raise ValueError("Vector glyphs require a three-component vector field")
                finite = np.isfinite(directions).all(axis=1)
                nonzero = np.any(directions != 0, axis=1)
                valid = finite & nonzero
                metadata['vector_glyphs'] = {
                    'sampled_points': seeds.n_points,
                    'displayed_vectors': int(valid.sum()),
                    'zero_vectors_omitted': int((finite & ~nonzero).sum()),
                    'nonfinite_vectors_omitted': int((~finite).sum()),
                    'encoding': 'Fixed-length arrows show direction only; color shows the selected scalar. Zero and nonfinite vectors have no direction arrow.',
                }
                if valid.any():
                    seeds = seeds.extract_points(valid, include_cells=False)
                    displayed = seeds.glyph(orient=vectors, scale=False, factor=mesh.length / 40)
                else:
                    # Zero is valid field evidence, not an empty observation.
                    displayed = mesh
            if not displayed.n_points:
                raise ValueError("The requested observation is empty; choose another view or sampling location")
            if scalar is not None:
                metadata["plotted_range"] = _range(displayed[scalar])
            if spec.kind == "slice":
                metadata["section"] = {
                    "origin": list(spec.origin if spec.origin is not None else mesh.center),
                    "normal": (np.asarray(spec.normal) / np.linalg.norm(spec.normal)).tolist(),
                    "bounds": list(displayed.bounds),
                    "area": float(displayed.area),
                    "field_range": metadata.get("plotted_range"),
                    "basis": "Cut through computational cells. Area is in squared mesh coordinate units; field range uses interpolated slice points.",
                }
            plotter = pv.Plotter(off_screen=True, window_size=(1000, 750))
            try:
                plotter.set_background("white")
                if spec.kind in {"streamlines", "vectors"}:
                    plotter.add_mesh(mesh.outline(), color="gray", line_width=1)
                if spec.show_mesh:
                    cell_geometry = displayed if spec.kind == "slice" else mesh
                    plotter.add_mesh(cell_geometry.extract_surface().extract_all_edges(),
                                     color="gray", opacity=0.35)
                actor = plotter.add_mesh(displayed, scalars=scalar, color="lightgray" if scalar is None else None,
                                 cmap="viridis", clim=spec.color_limits,
                                 scalar_bar_args={"title": scalar_label or "Geometry", "fmt": "%.3g",
                                                  "position_x": 0.2, "width": 0.6,
                                                  "label_font_size": 16, "title_font_size": 18})
                plotter.show_bounds(location="outer", all_edges=True, fmt="%.3g", font_size=16)
                plotter.add_axes()
                plotter.add_text(f"{spec.kind}: {scalar_label or 'computational cells'} | t={time:g}", font_size=10)
                if spec.kind == 'vectors':
                    label = ('Fixed-length direction arrows; color shows selected scalar'
                             if metadata['vector_glyphs']['displayed_vectors']
                             else 'No nonzero finite sampled vectors; no arrows shown')
                    plotter.add_text(label, position='lower_left', font_size=9)
                getattr(plotter, "view_" + spec.view)()
                if spec.camera_position is not None:
                    plotter.camera.position = spec.camera_position
                if spec.focal_point is not None:
                    plotter.camera.focal_point = spec.focal_point
                if spec.view_up is not None:
                    plotter.camera.up = spec.view_up
                plotter.enable_parallel_projection()
                metadata["camera"] = [list(item) for item in plotter.camera_position]
                metadata["color_limits"] = list(actor.mapper.scalar_range) if scalar else None
                plotter.screenshot(str(image))
            finally:
                plotter.close()
        metadata["output_path"] = str(image)
        records.append(metadata)
    (output_dir / "metadata.json").write_text(json.dumps(records, allow_nan=False), encoding="utf-8")


def observe_results(case_dir, request, relative_dir, *, protected_inputs=(), source_input_dir=None,
                    openfoam_target="", result_source=None):
    """Render one LLM-selected observation through the existing owned process runner."""
    if not request.plots:
        return {"artifacts": [], "error": None}  # Reference reads are resolved by the review service.
    case_dir = str(Path(case_dir).expanduser().resolve())
    output_dir = safe_case_path(case_dir, relative_dir, "metadata.json").parent
    # Imported cases may contain earlier review artifacts. The shared executor
    # removes every declared PNG before running, so only fresh images can pass.
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = repr(json.dumps(request.model_dump()))
    module_root = str(Path(__file__).resolve().parents[1])
    script = (f"import sys, json\nsys.path.insert(0, {module_root!r})\n"
              f"from services.visual_observation import _render\n"
              f"_render({str(result_source or case_dir)!r}, {str(output_dir)!r}, json.loads({payload}), {openfoam_target!r})\n")
    expected = [f"{relative_dir}/plot-{index:02d}.png" for index in range(len(request.plots))]
    success, _, errors = run_pyvista_script(
        str(case_dir), script, filename=f"{relative_dir}/render.py", expected_pngs=expected,
        protected_inputs=protected_inputs, source_input_dir=source_input_dir)
    if not success:
        return {"error": errors, "artifacts": []}
    records = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    return {"artifacts": records, "error": None}
