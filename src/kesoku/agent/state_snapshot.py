"""Deterministic per-turn state snapshots injected as `<context>` blocks.

Two snapshots are rendered next to the session notes in the latest user message:

- `running_jobs`: background shell jobs of the session (from `ActiveJobsRegistry.snapshot`), naming each job's
  process group and the exact command that stops the whole group.
- `staging_artifacts`: a deterministic listing of the files the agent created in `$STAGING_DIR` (internal logs
  omitted), rendered by the caller only once the session has summary nodes; folded to the most recently modified
  entries plus a per-extension summary when there are many entries.

Cache rule: the rendered text must be byte-identical across all LLM calls of one turn, so it never contains
wall-clock-relative fields (no "elapsed"), timestamps are absolute, and staging mtimes are truncated to the minute.
The caller computes both snapshots once per turn.

This module has no dependency on the tools package (the shell tool imports the dataclasses from here).
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, tzinfo

RUNNING_JOBS_BLOCK_NAME = "running_jobs"
STAGING_ARTIFACTS_BLOCK_NAME = "staging_artifacts"

# Maximum stored/rendered command length per job.
JOB_COMMAND_MAX_CHARS = 160

RUNNING_JOBS_HEADER = (
    "Background jobs of this session (snapshot at the start of this turn; "
    "jobs you started or stopped during this turn are not reflected)."
)
RUNNING_JOBS_FOOTER = "Use the log paths to inspect output; stop a job only when the user asks."
STAGING_ARTIFACTS_HEADER = (
    "Files you created in $STAGING_DIR earlier in this session (deterministic listing; internal logs omitted):"
)

# Name prefixes of files written by kesoku itself into the staging directory.
STAGING_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "llm-turn-",
    "cmd_output_",
    "hist_",
    "background_",
    "error_",
    "turn_",
    "subagent_",
)
# Exact names excluded from the staging listing (engine-managed context/game dirs and repo rules state).
STAGING_EXCLUDED_NAMES: frozenset[str] = frozenset({"context", "game", "repo_rules.json"})
# Suffixes of deferred-media sidecar and temporary partial files omitted from staging listings.
STAGING_EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".pending.json",
    ".error.json",
    ".job.json",
    ".meta.json",
    ".part",
)
# Upper bound on files counted inside one first-level directory (keeps huge trees cheap to list).
DIR_FILE_COUNT_CAP = 1000
# Number of most recently modified entries listed when `staging_artifacts` folds a large directory.
STAGING_RECENT_ENTRIES = 8
_SUMMARY_TOP_GROUPS = 4

_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
_MINUTE_FORMAT = "%Y-%m-%d %H:%M"


@dataclass(frozen=True)
class JobInfo:
    """A running background job, as captured at registration time."""

    job_id: str
    command: str
    pid: int
    pgid: int
    started_at: float
    stdout_path: str
    stderr_path: str = ""


@dataclass(frozen=True)
class FinishedJob:
    """A background job that finished (or was stopped) earlier in the session."""

    job_id: str
    command: str
    return_code: int | None
    finished_at: float
    stdout_path: str = ""
    stderr_path: str = ""
    reason: str = "exited"  # "exited" (process ended on its own) or "stopped" (terminated by kesoku)


@dataclass(frozen=True)
class JobsSnapshot:
    """Point-in-time view of a session's background jobs."""

    running: list[JobInfo] = field(default_factory=list)
    finished: list[FinishedJob] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        """True when there is neither a running nor a finished job."""
        return not self.running and not self.finished


def _format_ts(ts: float, tz: tzinfo | None, fmt: str = _TIMESTAMP_FORMAT) -> str:
    """Format an epoch timestamp in `tz` (local time when None)."""
    return datetime.fromtimestamp(ts, tz).strftime(fmt)


def _one_line(command: str) -> str:
    """Collapse all whitespace (including newlines) so a command renders on a single line."""
    collapsed = " ".join(command.split())
    return collapsed or "(unknown)"


def _finished_status(job: FinishedJob) -> str:
    """Render the outcome of a finished job ("exit 0", "stopped", "killed", ...)."""
    if job.reason == "stopped":
        return "stopped"
    if job.reason == "killed":
        return f"killed (exit {job.return_code})" if job.return_code is not None else "killed"
    if job.return_code is None:
        return "exit unknown"
    return f"exit {job.return_code}"


def render_running_jobs(
    snapshot: JobsSnapshot, tz: tzinfo | None = None, manage_job_enabled: bool = True
) -> str | None:
    """Render the `running_jobs` context block content.

    Jobs run under `setsid` through `sh -c`, so the recorded pid is only the shell leader; the block therefore
    names the process group and tells the model to stop the whole group (`manage_job(action="kill", ...)` or
    `kill -TERM -- -<pgid>`).

    Args:
        snapshot: Jobs snapshot of the session, taken once at the start of the turn.
        tz: Timezone for absolute timestamps; local time when None.
        manage_job_enabled: Whether to hint at manage_job in addition to kill -TERM.

    Returns:
        The block content, or None when there are neither running nor finished jobs.
    """
    if snapshot.is_empty:
        return None

    lines = [RUNNING_JOBS_HEADER]
    if snapshot.running:
        lines.append("Running:")
        for job in snapshot.running:
            lines.append(
                f"- {job.job_id} | pgid {job.pgid} | started {_format_ts(job.started_at, tz)} | "
                f"command: {_one_line(job.command)}"
            )
            log_line = f"  stdout: {job.stdout_path}"
            if job.stderr_path:
                log_line += f" | stderr: {job.stderr_path}"
            lines.append(log_line)
            if manage_job_enabled:
                lines.append(
                    f'  stop it with: manage_job(action="kill", job_id="{job.job_id}") '
                    f"(or kill -TERM -- -{job.pgid}; never kill only the pid: child processes would be orphaned)"
                )
            else:
                lines.append(
                    f"  stop the whole job with: kill -TERM -- -{job.pgid}   "
                    "(never kill only the pid: child processes would be orphaned)"
                )
    if snapshot.finished:
        lines.append("Finished earlier in this session:")
        for fin in snapshot.finished:
            lines.append(
                f"- {fin.job_id} | {_finished_status(fin)} | finished {_format_ts(fin.finished_at, tz)} | "
                f"command: {_one_line(fin.command)}"
            )
    lines.append(RUNNING_JOBS_FOOTER)
    return "\n".join(lines)


def human_readable_size(num_bytes: int) -> str:
    """Format a byte count as `412 B`, `1.3 KB`, `2.0 MB`, ... (1024-based)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    size = float(num_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024.0
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
    return f"{size:.1f} TB"  # pragma: no cover - loop always returns


def is_internal_staging_name(name: str) -> bool:
    """Return True for staging entries that kesoku writes itself (or that are hidden) and must not be listed."""
    if name.startswith(".") or name in STAGING_EXCLUDED_NAMES:
        return True
    if name.endswith(STAGING_EXCLUDED_SUFFIXES):
        return True
    return name.startswith(STAGING_EXCLUDED_PREFIXES)


def _count_files(path: str, cap: int | None = None) -> tuple[int, bool]:
    """Count regular files under `path` recursively (dot-directories skipped), stopping at `cap`.

    Args:
        path: Directory to count.
        cap: Maximum count; defaults to `DIR_FILE_COUNT_CAP`.

    Returns:
        `(count, capped)` where `capped` is True when counting stopped at the cap.
    """
    limit = DIR_FILE_COUNT_CAP if cap is None else cap
    count = 0
    for root, dirs, files in os.walk(path):
        # Deterministic, and skip hidden directories such as .git / .venv.
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in files:
            if name.endswith(STAGING_EXCLUDED_SUFFIXES):
                continue
            if os.path.isfile(os.path.join(root, name)):
                count += 1
                if count >= limit:
                    return count, True
    return count, False


def _plural_files(count: int, capped: bool) -> str:
    """Render a file count such as `1 file`, `3 files`, `1000+ files`."""
    if capped:
        return f"{count}+ files"
    return "1 file" if count == 1 else f"{count} files"


def _summarize_hidden_entries(hidden: Sequence[tuple[int, str, str, bool, str]]) -> str:
    """Summarize folded entries by lowercase extension (or `dir`/`no-ext`), top groups then `+N other`."""
    counts: dict[str, int] = {}
    for _, _, name, is_dir, _ in hidden:
        if is_dir:
            key = "__dir__"
        else:
            ext = os.path.splitext(name)[1].lower()
            key = ext if ext else "no-ext"
        counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], "dirs" if kv[0] == "__dir__" else kv[0]))
    parts: list[str] = []
    for key, cnt in ranked[:_SUMMARY_TOP_GROUPS]:
        if key == "__dir__":
            label = "dir" if cnt == 1 else "dirs"
        else:
            label = key
        parts.append(f"{cnt} {label}")
    other = sum(cnt for _, cnt in ranked[_SUMMARY_TOP_GROUPS:])
    if other > 0:
        parts.append(f"+{other} other")
    return ", ".join(parts)


def render_staging_artifacts(
    staging_dir: str,
    *,
    max_entries: int = 30,
    recent_entries: int = STAGING_RECENT_ENTRIES,
) -> str | None:
    """Render the `staging_artifacts` context block content (synchronous filesystem access).

    Lists top-level files (size + mtime to the minute) and first-level directories (`dir/ (N files)`),
    excluding kesoku's internal files (`llm-turn-*`, `cmd_output_*`, `hist_*`, `background_*`, `error_*`,
    `turn_*`), `context/`, `game/` and dotfiles.

    When the number of listable entries is `<= max_entries`, all entries are listed in case-insensitive
    name order with no trailing line. When it exceeds `max_entries`, only the
    `min(recent_entries, max_entries)` most recently modified entries (by minute-truncated mtime, ties
    broken by name) are listed, followed by `… and N more (<ext summary>; most recent K shown)`.

    Args:
        staging_dir: Absolute path of the session staging directory.
        max_entries: Threshold above which the listing folds to recent entries plus a summary.
        recent_entries: Maximum entries shown in folded mode.

    Returns:
        The block content, or None when the directory is missing or has no listable entries.
    """
    if not staging_dir or not os.path.isdir(staging_dir):
        return None
    try:
        with os.scandir(staging_dir) as it:
            candidates = [e for e in it if not is_internal_staging_name(e.name)]
    except OSError:
        return None

    items: list[tuple[int, str, str, bool, str]] = []
    for entry in candidates:
        try:
            if entry.is_dir(follow_symlinks=False):
                st = entry.stat(follow_symlinks=False)
                mtime_min = (int(st.st_mtime) // 60) * 60
                count, capped = _count_files(entry.path)
                line = f"- {entry.name}/ ({_plural_files(count, capped)})"
                items.append((mtime_min, entry.name.lower(), entry.name, True, line))
            elif entry.is_file():
                st = entry.stat()
                mtime_min = (int(st.st_mtime) // 60) * 60
                mtime = _format_ts(st.st_mtime, None, _MINUTE_FORMAT)
                line = f"- {entry.name} ({human_readable_size(st.st_size)}, modified {mtime})"
                items.append((mtime_min, entry.name.lower(), entry.name, False, line))
        except OSError:
            # Entry vanished or is unreadable between listing and stat; skip it.
            continue

    if not items:
        return None
    cap = max(max_entries, 0)
    if len(items) <= cap:
        items.sort(key=lambda it: (it[1], it[2]))
        return "\n".join([STAGING_ARTIFACTS_HEADER, *(it[4] for it in items)])

    keep_n = max(0, min(recent_entries, cap))
    items.sort(key=lambda it: (-it[0], it[1], it[2]))
    shown = items[:keep_n]
    hidden = items[keep_n:]
    summary = _summarize_hidden_entries(hidden)
    lines = [
        STAGING_ARTIFACTS_HEADER,
        *(it[4] for it in shown),
        f"… and {len(hidden)} more ({summary}; most recent {keep_n} shown)",
    ]
    return "\n".join(lines)


def sorted_running(jobs: Sequence[JobInfo]) -> list[JobInfo]:
    """Order running jobs deterministically (start time, then job id)."""
    return sorted(jobs, key=lambda j: (j.started_at, j.job_id))

def render_repo_rules(discovered_files: list[str], max_chars: int, agent_working_dir: str) -> str:
    """Render the rules block for the LLM context.

    Args:
        discovered_files: Ordered list of discovered rule file paths.
        max_chars: Per-file character cap.
        agent_working_dir: Root workspace directory for relative path rendering.

    Returns:
        Rendered markdown string, or empty string when no rules are discovered.
    """
    if not discovered_files:
        return ""

    lines = [
        "Repository rules discovered in this session (read them before editing; they override general habits):"
    ]
    for abs_path in discovered_files:
        try:
            rel_path = os.path.relpath(abs_path, agent_working_dir) if agent_working_dir else abs_path
        except ValueError:
            rel_path = abs_path
        rel_path = rel_path.replace("\\", "/")

        lines.append(f"### {rel_path}")
        try:
            with open(abs_path, encoding="utf-8") as f:
                content = f.read()

            if len(content) > max_chars:
                content = content[:max_chars] + "\n[truncated]"
            lines.append(content)
        except Exception as e:
            lines.append(f"[Error reading file: {e}]")

    return "\n".join(lines)
