"""Filesystem boundaries shared by the benchmark analysis tools."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


class WorkspacePathError(ValueError):
    """A requested path resolves outside the workspace."""


def workspace_path(value, workspace=None):
    """Resolve a path under a trusted root, following existing symlinks."""
    root = Path.cwd() if workspace is None else Path(workspace).resolve(strict=True)
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise WorkspacePathError(f"Path must be inside the workspace: {value}")
    return path


@contextmanager
def report_file(directory, filename):
    """Publish a complete report without following an existing report link."""
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=directory, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(temporary, directory / filename)
    finally:
        temporary.unlink(missing_ok=True)
