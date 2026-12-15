"""Package version lookup helpers for Kesoku."""

import tomllib
from importlib import metadata as importlib_metadata
from pathlib import Path

_SOURCE_PYPROJECT = Path(__file__).resolve().parents[3] / "pyproject.toml"


def _read_source_tree_version(pyproject_path: Path) -> str | None:
    """Read ``[project].version`` from a kesoku source-tree ``pyproject.toml``, if valid."""
    if not pyproject_path.is_file():
        return None
    try:
        with pyproject_path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    project = data.get("project")
    if not isinstance(project, dict) or project.get("name") != "kesoku":
        return None
    version = project.get("version")
    return version.strip() if isinstance(version, str) and version.strip() else None


def get_kesoku_version() -> str:
    """Return the kesoku version from source-tree ``pyproject.toml``, else installed metadata, else ``0.0.0``."""
    source_version = _read_source_tree_version(_SOURCE_PYPROJECT)
    if source_version:
        return source_version
    try:
        return importlib_metadata.version("kesoku")
    except importlib_metadata.PackageNotFoundError:
        return "0.0.0"
