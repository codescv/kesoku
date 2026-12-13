"""Package version lookup helpers for Kesoku."""

from importlib import metadata as importlib_metadata


def get_kesoku_version() -> str:
    """Return the installed kesoku distribution version, falling back to ``0.0.0``."""
    try:
        return importlib_metadata.version("kesoku")
    except importlib_metadata.PackageNotFoundError:
        return "0.0.0"
