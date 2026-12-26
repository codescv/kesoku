"""Per-turn context directory injection.

Every turn, the agent injects every Markdown file in `$STAGING_DIR/context/` into the latest user message,
each wrapped as `<context name="NAME">...</context>` (including `<context name="rules">` from `50-rules.md`).
Files in `context/` are maintained by engine/external tools; the agent reads them but does not edit them directly.
System-generated snapshot blocks (`running_jobs`, `staging_artifacts`; see `kesoku.agent.state_snapshot`) can be
passed as extra entries and are placed before `context/*.md`.
"""

import asyncio
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass

from kesoku.logger import setup_logger
from kesoku.utils.async_fs import async_isdir, async_read_text_file

logger = setup_logger(__name__)

CONTEXT_DIR_NAME = "context"
CONTEXT_FILE_MAX_CHARS = 6000
DEFAULT_CONTEXT_TOTAL_MAX_CHARS = 20000
TRUNCATED_MARKER = "[truncated]"
# Frontmatter key a mode/skill may set in `context/*.md` to name the session, and its maximum length.
SESSION_TITLE_KEY = "session_title"
SESSION_TITLE_MAX_CHARS = 40

# Structural parsing of filenames: optional leading numeric ordering prefix such as "20-" or "05_".
_NUMERIC_PREFIX_RE = re.compile(r"^\d+[-_]")
# Strict key-value line check for safe YAML frontmatter stripping in `context/*.md` (R2-4).
_FRONTMATTER_KV_LINE_RE = re.compile(r"^([a-zA-Z0-9_-]+)\s*:(.*)$")
_VALID_MEMORY_POLICIES = frozenset({"full", "real_facts_only", "confirm_only", "isolated"})
# Frontmatter key a mode/skill may set in `context/*.md` to cap inline ```media blocks per kind (e.g. `image=1`).
INLINE_MEDIA_LIMITS_KEY = "inline_media_limits"
_INLINE_MEDIA_LIMIT_KIND_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
# Frontmatter key a mode/skill may set in `context/*.md` to declare whether the session runs on the real-world clock
# (`realtime`, the default) or inside a fictional timeline (`fictional`: real-world clock prompts and timestamps are
# withheld from the model).
CLOCK_POLICY_KEY = "clock_policy"
CLOCK_POLICY_REALTIME = "realtime"
CLOCK_POLICY_FICTIONAL = "fictional"
_VALID_CLOCK_POLICIES = frozenset({CLOCK_POLICY_REALTIME, CLOCK_POLICY_FICTIONAL})
# `<!-- clock_prompt -->` ... `<!-- /clock_prompt -->` marked prompt regions (case-insensitive, whitespace-tolerant).
_CLOCK_PROMPT_OPEN = r"<!--\s*clock_prompt\s*-->"
_CLOCK_PROMPT_CLOSE = r"<!--\s*/\s*clock_prompt\s*-->"
_CLOCK_PROMPT_BODY = rf"(?:(?!{_CLOCK_PROMPT_CLOSE}).)*?"
# A marked block that occupies whole lines (optionally opened right after a list bullet): the lines are dropped.
_CLOCK_PROMPT_LINE_BLOCK_RE = re.compile(
    rf"^[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?{_CLOCK_PROMPT_OPEN}{_CLOCK_PROMPT_BODY}{_CLOCK_PROMPT_CLOSE}"
    r"[ \t]*(?:\r?\n|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
# Any other (inline) marked block.
_CLOCK_PROMPT_INLINE_BLOCK_RE = re.compile(
    rf"{_CLOCK_PROMPT_OPEN}{_CLOCK_PROMPT_BODY}{_CLOCK_PROMPT_CLOSE}",
    re.IGNORECASE | re.DOTALL,
)
# A marker standing alone on its own line (the line, including its newline, is dropped).
_CLOCK_PROMPT_MARKER_LINE_RE = re.compile(
    rf"^[ \t]*(?:{_CLOCK_PROMPT_OPEN}|{_CLOCK_PROMPT_CLOSE})[ \t]*(?:\r?\n|$)",
    re.IGNORECASE | re.MULTILINE,
)
# Any remaining inline marker.
_CLOCK_PROMPT_MARKER_RE = re.compile(rf"{_CLOCK_PROMPT_OPEN}|{_CLOCK_PROMPT_CLOSE}", re.IGNORECASE)
_EXCESS_BLANK_LINES_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")


@dataclass(frozen=True)
class ContextEntry:
    """A single named context block."""

    name: str
    content: str
    memory_policy: str | None = None
    clock_policy: str | None = None
    inline_media_limits: tuple[tuple[str, int], ...] = ()


def _parse_inline_media_limits(fm: dict[str, str], filename: str) -> tuple[tuple[str, int], ...]:
    """Parse validated `inline_media_limits` (`kind=N[,kind2=M]`) frontmatter entries of one context file."""
    raw = fm.get(INLINE_MEDIA_LIMITS_KEY, "").strip()
    if not raw:
        return ()
    limits: dict[str, int] = {}
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        if "=" not in part:
            logger.warning(f"Context file '{filename}' has malformed inline_media_limits entry '{part}'; ignoring")
            continue
        raw_kind, raw_val = part.split("=", 1)
        kind = raw_kind.strip().lower()
        val_str = raw_val.strip()
        if not _INLINE_MEDIA_LIMIT_KIND_RE.match(kind) or not (val_str.isascii() and val_str.isdigit()):
            logger.warning(f"Context file '{filename}' has invalid inline_media_limits entry '{part}'; ignoring")
            continue
        val = int(val_str)
        limits[kind] = min(limits[kind], val) if kind in limits else val
    return tuple(sorted(limits.items()))


def resolve_inline_media_limits(entries: Sequence[ContextEntry]) -> dict[str, int]:
    """Resolve per-kind inline media limits across context entries (strictest/minimum limit per kind wins)."""
    merged: dict[str, int] = {}
    for entry in entries:
        for kind, cap in entry.inline_media_limits:
            merged[kind] = min(merged[kind], cap) if kind in merged else cap
    return merged


def resolve_session_inline_media_limits(staging_dir: str | None) -> dict[str, int]:
    """Resolve per-kind inline media limits declared by a session's `context/*.md` files (`{}` on failure)."""
    if not staging_dir:
        return {}
    try:
        return resolve_inline_media_limits(collect_context_entries_sync(staging_dir, include_policy_only=True))
    except Exception as e:  # noqa: BLE001 - inline media must never fail because of context files
        logger.warning(f"Failed to resolve inline_media_limits from '{staging_dir}': {e}")
        return {}


def _parse_clock_policy(fm: dict[str, str], filename: str) -> str | None:
    """Return the validated `clock_policy` frontmatter value of one context file (None when absent or unknown)."""
    raw = fm.get(CLOCK_POLICY_KEY, "").strip().lower()
    if not raw:
        return None
    if raw in _VALID_CLOCK_POLICIES:
        return raw
    logger.warning(f"Context file '{filename}' has unknown clock_policy '{raw}'; ignoring")
    return None


def resolve_clock_policy(entries: Sequence[ContextEntry]) -> str:
    """Resolve the session clock policy from context entries: the last declared `clock_policy` wins.

    Context files are collected in filename order, so a later file (e.g. the active scene) overrides earlier ones.

    Args:
        entries: Ordered context entries.

    Returns:
        `"fictional"` or `"realtime"` (the default when no entry declares a policy).
    """
    policy = CLOCK_POLICY_REALTIME
    for entry in entries:
        if entry.clock_policy is not None:
            policy = entry.clock_policy
    return policy


def filter_clock_prompt_blocks(text: str, clock_policy: str | None) -> str:
    """Apply a clock policy to `<!-- clock_prompt -->` ... `<!-- /clock_prompt -->` marked prompt regions.

    - `fictional`: every marked block is removed entirely and the blank lines left behind are collapsed.
    - otherwise (`realtime`): only the marker comments are removed; the inner text is kept verbatim.

    Text without markers is returned unchanged (byte-identical).

    Args:
        text: Prompt text that may contain marked clock regions.
        clock_policy: Active clock policy.

    Returns:
        The filtered text.
    """
    if not text or not _CLOCK_PROMPT_MARKER_RE.search(text):
        return text
    if clock_policy == CLOCK_POLICY_FICTIONAL:
        result = _CLOCK_PROMPT_LINE_BLOCK_RE.sub("", text)
        result = _CLOCK_PROMPT_INLINE_BLOCK_RE.sub("", result)
        # An unmatched (unclosed / stray) marker is dropped so no HTML comment leaks to the model.
        result = _CLOCK_PROMPT_MARKER_LINE_RE.sub("", result)
        result = _CLOCK_PROMPT_MARKER_RE.sub("", result)
        result = _EXCESS_BLANK_LINES_RE.sub("\n\n", result)
        # Do not introduce leading/trailing blank lines that the original text did not have.
        if not text[:1].isspace():
            result = result.lstrip("\r\n")
        if not text[-1:].isspace():
            result = result.rstrip("\r\n")
        return result
    result = _CLOCK_PROMPT_MARKER_LINE_RE.sub("", text)
    result = _CLOCK_PROMPT_MARKER_RE.sub("", result)
    if not text[-1:].isspace():
        result = result.rstrip("\r\n")
    return result


def parse_context_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Strip a leading `--- ... ---` frontmatter block only when every active line is `key: value`.

    Prevents Markdown horizontal rules (`---`) from swallowing body lines (`R2-4`).

    Args:
        text: Raw stripped content of a `context/*.md` file.

    Returns:
        Tuple of `(frontmatter_dict, remaining_body)`.
    """
    if not text:
        return {}, ""
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return {}, text

    closing_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break
    if closing_idx is None:
        return {}, text

    parsed: dict[str, str] = {}
    for line in lines[1:closing_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        kv_match = _FRONTMATTER_KV_LINE_RE.match(stripped)
        if not kv_match:
            return {}, text
        key = kv_match.group(1).strip()
        val = kv_match.group(2).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1].strip()
        parsed[key] = val

    if not parsed:
        return {}, text

    body = "\n".join(lines[closing_idx + 1 :]).strip()
    return parsed, body


def context_block_name(filename: str) -> str:
    """Derive a context block name from a filename (drop a leading numeric prefix and the `.md` suffix).

    Examples: `20-scene.md` -> `scene`, `50-rules.md` -> `rules`, `99-test.md` -> `test`.
    """
    base = filename[:-3] if filename.lower().endswith(".md") else filename
    stripped = _NUMERIC_PREFIX_RE.sub("", base, count=1)
    name = stripped or base
    # Keep the attribute value well-formed.
    return name.replace('"', "'")


def truncate_context_content(content: str, max_chars: int = CONTEXT_FILE_MAX_CHARS) -> str:
    """Truncate the tail of a context file to `max_chars` and append a truncation marker."""
    if len(content) <= max_chars:
        return content
    return content[:max_chars].rstrip() + f"\n{TRUNCATED_MARKER}"


def _list_context_files(context_dir: str) -> list[str]:
    """Return sorted Markdown filenames inside the context directory."""
    return sorted(
        name
        for name in os.listdir(context_dir)
        if name.lower().endswith(".md") and os.path.isfile(os.path.join(context_dir, name))
    )


def _read_stripped_sync(path: str) -> str:
    """Read a text file synchronously and strip surrounding whitespace."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except Exception as e:
        logger.warning(f"Failed to read context file '{path}': {e}")
        return ""


def collect_context_entries_sync(
    staging_dir: str,
    *,
    include_policy_only: bool = False,
) -> list[ContextEntry]:
    """Collect context entries synchronously for offline backfill/consolidation paths."""
    entries: list[ContextEntry] = []
    if not staging_dir:
        return entries

    context_dir = os.path.join(staging_dir, CONTEXT_DIR_NAME)
    if not os.path.isdir(context_dir):
        return entries
    try:
        filenames = _list_context_files(context_dir)
    except Exception as e:
        logger.warning(f"Failed to list context directory '{context_dir}': {e}")
        return entries

    for filename in filenames:
        raw_content = _read_stripped_sync(os.path.join(context_dir, filename))
        if not raw_content:
            continue
        fm, content = parse_context_frontmatter(raw_content)
        raw_policy = fm.get("memory_policy", "").strip().lower()
        policy: str | None = None
        if raw_policy:
            if raw_policy in _VALID_MEMORY_POLICIES:
                policy = raw_policy
            else:
                logger.warning(f"Context file '{filename}' has unknown memory_policy '{raw_policy}'; ignoring")
        clock_policy = _parse_clock_policy(fm, filename)
        inline_media_limits = _parse_inline_media_limits(fm, filename)
        has_policy = policy is not None or clock_policy is not None or bool(inline_media_limits)
        if content or (include_policy_only and has_policy):
            name = context_block_name(filename)
            entries.append(
                ContextEntry(
                    name,
                    truncate_context_content(content) if content else "",
                    memory_policy=policy,
                    clock_policy=clock_policy,
                    inline_media_limits=inline_media_limits,
                )
            )
    return entries


async def _read_stripped(path: str) -> str:
    """Read a text file and strip surrounding whitespace; returns an empty string on failure."""
    try:
        return (await async_read_text_file(path)).strip()
    except Exception as e:
        logger.warning(f"Failed to read context file '{path}': {e}")
        return ""


async def collect_context_entries(
    staging_dir: str,
    *,
    include_policy_only: bool = False,
) -> list[ContextEntry]:
    """Collect context entries for a session staging directory.

    Reads every non-empty `context/*.md` file in filename order (with validated leading YAML frontmatter
    stripped and `memory_policy` / `clock_policy` extracted). Each entry is capped at `CONTEXT_FILE_MAX_CHARS`.

    Args:
        staging_dir: Absolute path of the session staging directory.
        include_policy_only: When True, retain `context/*.md` entries that become empty after stripping
            frontmatter if they declare a valid `memory_policy` or `clock_policy`.

    Returns:
        Ordered list of context entries.
    """
    entries: list[ContextEntry] = []
    if not staging_dir:
        return entries

    context_dir = os.path.join(staging_dir, CONTEXT_DIR_NAME)
    if not await async_isdir(context_dir):
        return entries
    try:
        filenames = await asyncio.to_thread(_list_context_files, context_dir)
    except Exception as e:
        logger.warning(f"Failed to list context directory '{context_dir}': {e}")
        return entries

    for filename in filenames:
        raw_content = await _read_stripped(os.path.join(context_dir, filename))
        if not raw_content:
            continue
        fm, content = parse_context_frontmatter(raw_content)
        raw_policy = fm.get("memory_policy", "").strip().lower()
        policy: str | None = None
        if raw_policy:
            if raw_policy in _VALID_MEMORY_POLICIES:
                policy = raw_policy
            else:
                logger.warning(f"Context file '{filename}' has unknown memory_policy '{raw_policy}'; ignoring")
        clock_policy = _parse_clock_policy(fm, filename)
        inline_media_limits = _parse_inline_media_limits(fm, filename)
        has_policy = policy is not None or clock_policy is not None or bool(inline_media_limits)
        if content or (include_policy_only and has_policy):
            name = context_block_name(filename)
            entries.append(
                ContextEntry(
                    name,
                    truncate_context_content(content) if content else "",
                    memory_policy=policy,
                    clock_policy=clock_policy,
                    inline_media_limits=inline_media_limits,
                )
            )
    return entries


def apply_total_budget(entries: list[ContextEntry], max_total_chars: int) -> list[ContextEntry]:
    """Drop entries from the end of the list until the total content length fits `max_total_chars`.

    Args:
        entries: Ordered context entries.
        max_total_chars: Maximum total characters across all entry contents.

    Returns:
        The kept prefix of entries.
    """
    kept = list(entries)
    dropped: list[str] = []
    while kept and sum(len(e.content) for e in kept) > max_total_chars:
        dropped.append(kept.pop().name)
    if dropped:
        logger.warning(
            f"Context blocks exceed {max_total_chars} chars; dropped (from the end): {', '.join(reversed(dropped))}"
        )
    return kept


def render_context_blocks(entries: list[ContextEntry]) -> str:
    """Render entries as consecutive `<context name="...">` blocks (empty string if none)."""
    return "".join(f'<context name="{e.name}">\n{e.content}\n</context>\n' for e in entries if e.content)


def insert_extra_entries(entries: list[ContextEntry], extra_entries: Sequence[ContextEntry]) -> list[ContextEntry]:
    """Prepend system-generated entries at index 0 before `context/*.md` blocks.

    Placing them before `context/*.md` means the total budget (which drops from the end) sacrifices
    trailing files before system snapshots.

    Args:
        entries: Collected `context/*.md` entries.
        extra_entries: Entries to prepend, in order; entries with empty content are skipped.

    Returns:
        A new ordered list of entries.
    """
    extras = [e for e in extra_entries if e.content]
    if not extras:
        return list(entries)
    return [*extras, *entries]


async def build_context_prefix(
    staging_dir: str,
    max_total_chars: int = DEFAULT_CONTEXT_TOTAL_MAX_CHARS,
    extra_entries: Sequence[ContextEntry] = (),
) -> str:
    """Collect, budget and render all context blocks for a session staging directory.

    Args:
        staging_dir: Absolute path of the session staging directory.
        max_total_chars: Maximum total characters across all block contents.
        extra_entries: System-generated entries (e.g. `running_jobs`, `staging_artifacts`) prepended
            before the `context/*.md` blocks.

    Returns:
        The rendered `<context>` blocks (empty string if none).
    """
    entries = insert_extra_entries(await collect_context_entries(staging_dir), extra_entries)
    return render_context_blocks(apply_total_budget(entries, max_total_chars))


def _normalize_session_title(raw: str) -> str:
    """Return the first non-empty line of `raw`, stripped and capped at `SESSION_TITLE_MAX_CHARS`."""
    for line in raw.splitlines():
        line = line.strip()
        if line:
            return line[:SESSION_TITLE_MAX_CHARS].strip()
    return ""


def _session_title_from_text(raw_content: str) -> str:
    """Extract a normalized `session_title` from the frontmatter of one context file ("" when absent)."""
    if not raw_content:
        return ""
    fm, _ = parse_context_frontmatter(raw_content)
    return _normalize_session_title(fm.get(SESSION_TITLE_KEY, "").strip())


def extract_context_session_title_sync(staging_dir: str) -> str | None:
    """Return the first non-empty `session_title` frontmatter value across sorted `context/*.md` files.

    Args:
        staging_dir: Session staging directory.

    Returns:
        The single-line title (capped at `SESSION_TITLE_MAX_CHARS`), or None when no file declares one.
    """
    if not staging_dir:
        return None
    context_dir = os.path.join(staging_dir, CONTEXT_DIR_NAME)
    if not os.path.isdir(context_dir):
        return None
    try:
        filenames = _list_context_files(context_dir)
    except Exception as e:
        logger.warning(f"Failed to list context directory '{context_dir}': {e}")
        return None
    for filename in filenames:
        title = _session_title_from_text(_read_stripped_sync(os.path.join(context_dir, filename)))
        if title:
            return title
    return None


async def extract_context_session_title(staging_dir: str) -> str | None:
    """Async variant of `extract_context_session_title_sync` (file IO runs off the event loop)."""
    if not staging_dir:
        return None
    context_dir = os.path.join(staging_dir, CONTEXT_DIR_NAME)
    if not await async_isdir(context_dir):
        return None
    try:
        filenames = await asyncio.to_thread(_list_context_files, context_dir)
    except Exception as e:
        logger.warning(f"Failed to list context directory '{context_dir}': {e}")
        return None
    for filename in filenames:
        title = _session_title_from_text(await _read_stripped(os.path.join(context_dir, filename)))
        if title:
            return title
    return None
