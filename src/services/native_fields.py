"""Read numerical volume-cell fields and track precision lost in the VTK reader."""
import gzip
import math
import os
from pathlib import Path
import re
import subprocess

from utils import _time_directory_value, is_processor_dir, run_openfoam_utility
from .case_inputs import dictionary_code
from .case_paths import safe_case_path


def saved_time_directory(root, time):
    for path in Path(root).iterdir():
        if _time_directory_value(path.name) == time and path.is_dir():
            return path
    return None


def field_storage_root(case_dir, decomposed):
    root = Path(case_dir)
    if not decomposed:
        return root
    if (root / 'processor0').is_dir():
        return root / 'processor0'
    # A collated file's first block contains the processor-zero field header.
    partitions = sorted(p for p in root.iterdir() if p.is_dir() and is_processor_dir(p.name)
                        and p.name.startswith('processors') and ('_' not in p.name or '_0-' in p.name))
    return partitions[0] if partitions else root / 'processor0'


def field_dimensions(header):
    match = re.search(r"\bdimensions\s*\[([^]]+)\]\s*;", dictionary_code(header, mask_strings=True))
    if match:
        try:
            exponents = [float(value) for value in match[1].split()]
        except ValueError:
            return None
        if len(exponents) == 7 and all(math.isfinite(value) for value in exponents):
            return exponents
    return None


def _volume_field_source(case_dir, reader, time, region, field):
    root = field_storage_root(case_dir, getattr(reader, "case_type", None) == "decomposed")
    directory = saved_time_directory(root, time)
    if directory is None:
        raise ValueError(f"No native field directory at time {time:g}")
    region = "" if region == "internalMesh" else region.removesuffix("/internalMesh")
    for suffix in ("", ".gz"):
        path = safe_case_path(root, str(Path(directory.name) / region), field + suffix)
        if path.is_file():
            opener = gzip.open if suffix else open
            with opener(path, "rb") as stream:
                header = stream.read(8192).decode("utf-8", errors="replace")
            return path, field_dimensions(header)
    raise ValueError(f"No saved field {field} in {region} at time {time:g}")


def _native_cell_values(case_dir, path, vtk_values, openfoam_target):
    """Read a reconstructed scalar/vector in native cell order at round-trip precision."""
    import numpy as np

    foundation_v10 = openfoam_target == "foundation-v10" or (not openfoam_target and os.getenv("WM_PROJECT_VERSION") == "10")
    precision = "-writePrecision" if foundation_v10 else "-precision"
    logical_path = path.with_suffix("") if path.suffix == ".gz" else path
    command = ["foamDictionary", str(logical_path), "-entry", "internalField", "-value", precision, "17"]
    try:
        result = run_openfoam_utility(command, working_dir=str(case_dir), timeout=30,
                                      openfoam_target=openfoam_target, inherit_process_group=True)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return vtk_values  # Unsupported utility/format: retain the VTK rounding interval.
    entry = result.stdout.strip()
    layout, _, payload = entry.partition(" ")
    cells, components = vtk_values.shape
    if layout == "uniform":
        shape = (1, components)
    elif layout == "nonuniform":
        prefix = re.match(r"List<(?:scalar|vector)>\s+(\d+)\s*([({])", payload)
        if not prefix or int(prefix[1]) != cells:
            return vtk_values
        repeated = prefix[2] == "{"
        if not payload.endswith("}" if repeated else ")"):
            return vtk_values
        payload = payload[prefix.end():-1]
        shape = (1 if repeated else cells, components)
    else:
        return vtk_values
    try:
        numbers = payload.translate(str.maketrans({"(": " ", ")": " "}))
        native = np.fromstring(numbers, dtype=np.float64, sep=" ").reshape(shape)
    except ValueError:
        return vtk_values
    native = np.broadcast_to(native, vtk_values.shape)
    if not np.array_equal(native.astype(vtk_values.dtype), vtk_values, equal_nan=True):
        return vtk_values  # The two readers did not establish the same cell/component ordering.
    return native


def read_cell_field(case_dir, reader, time, region, field, mesh, openfoam_target):
    """Return cell values in mesh order and their native physical dimensions."""
    import numpy as np

    values = np.asarray(mesh.cell_data[field])
    path, dimensions = _volume_field_source(case_dir, reader, time, region, field)
    components = 1 if values.ndim == 1 else values.shape[1]
    if (getattr(reader, "case_type", None) != "decomposed" and components in (1, 3)
            and os.environ.get("WM_PRECISION_OPTION") == "DP" and values.dtype.itemsize < 8):
        values = _native_cell_values(case_dir, path, values.reshape(-1, components), openfoam_target).reshape(values.shape)
    return values, dimensions


def rounding_radius(array):
    import numpy as np

    if array.dtype.itemsize >= 8 or not np.issubdtype(array.dtype, np.floating):
        return np.zeros(array.shape, dtype=np.float64)
    precision = np.finfo(array.dtype)
    wide = array.astype(np.float64)
    return np.maximum(np.abs(wide) * precision.eps, float(precision.smallest_subnormal))
