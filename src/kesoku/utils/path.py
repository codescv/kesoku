"""Unified path resolution utility for Kesoku AI Agent."""

import os

from kesoku.config import get_config


def realpath_within(root: str, candidate: str) -> bool:
    """Return True when `candidate` resolves (symlinks followed) strictly inside `root`.

    Uses `os.path.realpath` on both paths plus a trailing `os.sep` prefix check, so `/a/bc` is not inside `/a/b`.
    """
    real_root = os.path.realpath(root)
    real_cand = os.path.realpath(candidate)
    return real_cand.startswith(real_root.rstrip(os.sep) + os.sep)


class PathResolver:
    """Unified helper to resolve relative and absolute paths against Agent Working Directory (AWD)."""

    @classmethod
    def get_awd(cls) -> str:
        """Get the active Agent Working Directory (AWD).

        Returns:
            Absolute path to the AWD.
        """
        cfg = get_config()
        return os.path.abspath(cfg.agent_working_dir or os.getcwd())

    @classmethod
    def resolve(cls, path: str | None) -> str:
        """Resolve a relative or absolute path against the active AWD.

        Args:
            path: Target path to resolve. If None, returns the AWD root.

        Returns:
            Fully resolved absolute path.
        """
        if not path:
            return cls.get_awd()

        # Check if path is absolute
        if os.path.isabs(path):
            return os.path.abspath(path)

        # Resolve relative to AWD
        return os.path.abspath(os.path.join(cls.get_awd(), path))

    @classmethod
    def get_session_staging_dir(cls, workspace_name: str, *, create: bool = True) -> str:
        """Resolve (and optionally create) the staging directory for a session workspace.

        Args:
            workspace_name: The escaped workspace folder name of the session.
            create: When True (default), create the directory if it does not exist.

        Returns:
            Absolute path to the staging directory.
        """
        cfg = get_config()
        sessions_base = cls.resolve(cfg.workspace.sessions_dir)
        staging_dir = os.path.join(sessions_base, workspace_name)
        if create:
            os.makedirs(staging_dir, exist_ok=True)
        return os.path.abspath(staging_dir)

    @classmethod
    def get_role_memories_dir(cls, role_name: str = "default") -> str:
        """Resolve the memories directory for a given role (`$AWD/roles/<role>/memories`).

        Args:
            role_name: Role persona identifier (defaults to 'default').

        Returns:
            Absolute path to the role's memories directory.
        """
        cfg = get_config()
        roles_base = cls.resolve(cfg.workspace.roles_dir)
        safe_role = role_name or "default"
        return os.path.abspath(os.path.join(roles_base, safe_role, "memories"))

