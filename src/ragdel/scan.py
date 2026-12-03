"""Raw byte scan of a store's on-disk files."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path


def scan_files(root: Path, needles: Mapping[str, Iterable[bytes]]) -> dict[str, list[str]]:
    """
    Return, for each needle key, the relative paths of files containing any of its byte patterns.

    Only file names are reported, never the surrounding bytes.
    """
    found: dict[str, list[str]] = {key: [] for key in needles}
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and not p.is_symlink()]
    for path in files:
        try:
            blob = path.read_bytes()
        except OSError:
            continue
        rel = str(path.relative_to(root))
        for key, patterns in needles.items():
            if any(pattern in blob for pattern in patterns):
                found[key].append(rel)
    return found
