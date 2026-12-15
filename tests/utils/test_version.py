"""Unit tests for ``kesoku.utils.version.get_kesoku_version``."""

import tomllib
from importlib import metadata as importlib_metadata
from pathlib import Path

import pytest

from kesoku.utils import version as version_mod


def test_get_kesoku_version_reads_real_repo_pyproject(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unpatched `_SOURCE_PYPROJECT` resolves to the repo's real `pyproject.toml` and beats stale dist metadata."""
    repo_pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    assert version_mod._SOURCE_PYPROJECT == repo_pyproject
    assert repo_pyproject.is_file()
    expected = tomllib.loads(repo_pyproject.read_text(encoding="utf-8"))["project"]["version"]
    monkeypatch.setattr(importlib_metadata, "version", lambda _pkg: "0.0.1-stale")
    assert version_mod.get_kesoku_version() == expected


def test_get_kesoku_version_prefers_source_tree_pyproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a valid kesoku ``pyproject.toml`` exists in the source tree, its version wins over dist metadata."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "kesoku"\nversion = "9.8.7"\n', encoding="utf-8")
    monkeypatch.setattr(version_mod, "_SOURCE_PYPROJECT", pyproject)
    monkeypatch.setattr(importlib_metadata, "version", lambda _pkg: "0.1.0")
    assert version_mod.get_kesoku_version() == "9.8.7"


def test_get_kesoku_version_falls_back_when_pyproject_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When source-tree ``pyproject.toml`` is absent, fall back to installed metadata and then ``0.0.0``."""
    monkeypatch.setattr(version_mod, "_SOURCE_PYPROJECT", tmp_path / "missing.toml")
    monkeypatch.setattr(importlib_metadata, "version", lambda _pkg: "1.2.3")
    assert version_mod.get_kesoku_version() == "1.2.3"

    def _not_found(_pkg: str) -> str:
        raise importlib_metadata.PackageNotFoundError("kesoku")

    monkeypatch.setattr(importlib_metadata, "version", _not_found)
    assert version_mod.get_kesoku_version() == "0.0.0"


def test_get_kesoku_version_ignores_non_kesoku_pyproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``pyproject.toml`` whose ``[project].name`` is not ``kesoku`` is ignored."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "other-pkg"\nversion = "9.9.9"\n', encoding="utf-8")
    monkeypatch.setattr(version_mod, "_SOURCE_PYPROJECT", pyproject)
    monkeypatch.setattr(importlib_metadata, "version", lambda _pkg: "2.3.4")
    assert version_mod.get_kesoku_version() == "2.3.4"


def test_get_kesoku_version_ignores_corrupt_pyproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A syntactically broken ``pyproject.toml`` falls back cleanly without raising."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[project\nname = 'kesoku'\nversion = broken\n", encoding="utf-8")
    monkeypatch.setattr(version_mod, "_SOURCE_PYPROJECT", pyproject)
    monkeypatch.setattr(importlib_metadata, "version", lambda _pkg: "3.4.5")
    assert version_mod.get_kesoku_version() == "3.4.5"
