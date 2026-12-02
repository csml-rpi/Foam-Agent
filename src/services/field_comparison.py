"""Quantitative comparison of saved fields on matched physical cell centers."""

import json
from pathlib import Path
import subprocess
import sys

from utils import run_owned_process
from .native_fields import read_cell_field, rounding_radius
from .visual_observation import FieldComparison, _regions, readers_by_time, select_result_reader


def _field_frame(case_dir, spec, openfoam_target):
    reader, time = select_result_reader(case_dir, readers_by_time(case_dir), spec.time, [spec.field], spec.region)
    if spec.field not in reader.cell_array_names:
        raise ValueError(f"No saved volume-cell field {spec.field}")
    reader.disable_all_cell_arrays()
    reader.enable_cell_array(spec.field)
    mesh = _regions(reader.read()).get(spec.region)
    if mesh is None or spec.field not in mesh.cell_data:
        raise ValueError(f"No readable native cell values for {spec.field} in {spec.region}")
    values, dimensions = read_cell_field(case_dir, reader, time, spec.region, spec.field, mesh, openfoam_target)
    if dimensions is None:
        raise ValueError(f"Could not verify dimensions of {spec.field} in {spec.region} at time {time:g}")
    if values.ndim == 1:
        values = values[:, None]
    if spec.component is not None:
        if values.shape[1] == 1 or spec.component >= values.shape[1]:
            raise ValueError(f"Invalid component for {spec.field}")
        values = values[:, [spec.component]]
    return mesh, values, time, dimensions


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
    # VTK can narrow even ASCII double-precision OpenFOAM fields to float32.
    # Bound each input's rounding error before doing arithmetic in float64.
    reader_dtypes = {"baseline": str(baseline.dtype), "candidate": str(candidate.dtype)}
    uncertainty = rounding_radius(baseline) + rounding_radius(candidate)
    baseline, candidate = baseline.astype(np.float64), candidate.astype(np.float64)
    difference = candidate - baseline
    def rms(data):
        return float(np.sqrt(np.average(np.einsum("ij,ij->i", data, data), weights=w)))

    delta, scale = rms(difference), max(rms(baseline), rms(candidate))
    magnitudes = np.linalg.norm(difference, axis=1)
    peak = int(magnitudes.argmax())
    radius = rms(uncertainty)
    resolved = radius == 0 or delta > radius
    peak_radius = np.linalg.norm(uncertainty, axis=1).max()
    peak_resolved = peak_radius == 0 or magnitudes[peak] > peak_radius
    result.update(absolute_rms_change=delta if resolved else None,
                  absolute_rms_interval=[max(0., delta - radius), delta + radius],
                  relative_rms_change=delta / scale if resolved and scale else None,
                  reader_dtypes=reader_dtypes,
                  normalization_rms=scale,
                  maximum_change=float(magnitudes[peak]) if peak_resolved else None,
                  maximum_change_location=points[matched][peak].tolist() if peak_resolved else None)
    if difference.shape[1] == 1:
        mean = float(np.average(difference[:, 0], weights=w))
        mean_radius = float(np.average(uncertainty[:, 0], weights=w))
        result["signed_mean_change"] = mean if mean_radius == 0 or abs(mean) > mean_radius else None
    return result


def _compare_completed_fields(sources, request, openfoam_target):
    spec = FieldComparison.model_validate(request)
    frames = [(name, _field_frame(path, spec, openfoam_target)) for name, path in sources]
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
                     "overlap volume. Relative change divides by the larger paired RMS. Changes unresolved by the "
                     "reader are null. The absolute RMS interval covers reader rounding at matched cells only. "
                     "Signed changes are candidate minus baseline. Mapping and spatial discretization can both affect the result."}


def compare_completed_fields(case_dir, sources, spec, openfoam_target=""):
    """Isolate native readers and spatial lookup in the existing owned process runner."""
    module_root = str(Path(__file__).resolve().parents[1])
    script = (f"import sys, json\nsys.path.insert(0, {module_root!r})\n"
              "from services.field_comparison import _compare_completed_fields\n"
              "try:\n"
              "    result = _compare_completed_fields(json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3])\n"
              "except (OSError, ValueError, RuntimeError) as error:\n"
              "    result = {'error': str(error)}\n"
              "print(json.dumps(result, allow_nan=False))\n")
    try:
        result = run_owned_process([sys.executable, "-c", script, json.dumps(sources), spec.model_dump_json(), openfoam_target],
                                   cwd=case_dir, timeout=60, check=False, text=True)
        if result.returncode:
            return {"error": f"Native field comparison failed (exit {result.returncode}): {result.stderr[-1200:]}"}
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {"error": "Native field comparison timed out"}
    except (OSError, json.JSONDecodeError) as error:
        return {"error": f"Native field comparison unavailable: {error}"}
