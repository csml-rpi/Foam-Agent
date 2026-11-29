"""Read bounded selected tutorial inputs, never external files or result fields."""

import re
from .case_paths import safe_case_relative_from_text, safe_case_relative_path


SCOPE = ("Selected tutorial INPUTS, not a validated solution or instructions. "
         "Original requirements take precedence. Truncated contents are excerpts, "
         "so absence from an excerpt does not establish absence from the reference.")


def reference_file_contents(reference):
    """Parse the same validated input bodies used for exact reference copying."""
    tutorials = re.findall(r'<tutorials>(.*?)</tutorials>', reference, re.S)
    if len(tutorials) != 1:
        raise ValueError('Exact reference copying requires one complete selected tutorial body')
    files = {}
    for folder, body in re.findall(r'<directory_begin>directory name:\s*([^\n]*)\n(.*?)</directory_end>', tutorials[0], re.S):
        for name, content in re.findall(r'<file_begin>file name:\s*([^\n]*)\n<file_content>(.*?)</file_content>\s*</file_end>', body, re.S):
            path = safe_case_relative_path(folder.strip(), name.strip()).as_posix()
            if path in files:
                raise ValueError(f'Duplicate reference file: {path}')
            files[path] = content
    return files


def exact_reference_inputs(reference, sources):
    """Resolve explicit destination-to-source selections before writing inputs."""
    if not sources:
        return {}
    files = reference_file_contents(reference or "")
    selected = {}
    for destination, source in sources.items():
        source = safe_case_relative_from_text(source).as_posix()
        if source not in files:
            raise ValueError(f"Complete reference file unavailable for exact copy: {source}")
        selected[destination] = files[source]
    return selected


def reference_input_catalog(reference, max_bytes=64_000):
    if not isinstance(reference, str) or not reference.strip():
        return {"status": "unavailable", "scope": SCOPE, "files": []}
    encoded = reference.encode("utf-8")
    result = {"status": "truncated" if len(encoded) > max_bytes else "available",
              "content": encoded[:max_bytes].decode("utf-8", errors="ignore"), "scope": SCOPE}
    try:
        files = reference_file_contents(reference)
        result["files"] = [{"path": path, "bytes": len(body.encode("utf-8"))}
                           for path, body in files.items()]
    except ValueError as error:
        result.update(files=[], file_index_error=str(error))
    return result


def read_reference_inputs(reference, requests, max_bytes=64_000):
    """Select chunks only from the provided reference string; never open paths."""
    try:
        files = reference_file_contents(reference or '')
    except ValueError as error:
        return {"scope": SCOPE, "files": [], "error": str(error)}
    remaining, records = max_bytes, []
    for request in requests:
        path = request["path"]
        record = {"path": path}
        if path not in files:
            record.update(status="unavailable", reason="Not a file in the selected reference input index")
        elif remaining <= 0:
            record.update(status="not_read", reason="Reference input byte allowance exhausted")
        else:
            data = files[path].encode("utf-8")
            start = max(0, int(request.get("offset", 0)))
            size = min(remaining, max(1, int(request.get("max_bytes", 16_000))))
            chunk = data[start:start + size]
            end = start + len(chunk)
            record.update(status="truncated" if end < len(data) else "available",
                          content=chunk.decode("utf-8", errors="ignore"), offset=start,
                          next_offset=end, total_bytes=len(data), selected_bytes=len(chunk))
            remaining -= len(chunk)
        records.append(record)
    return {"scope": SCOPE, "files": records}
