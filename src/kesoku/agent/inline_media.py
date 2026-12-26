"""Config-driven inline media blocks: dispatch media generation while the final reply is still streaming.

The model writes a fenced block in its final reply::

    ```media
    kind: image
    prompt: a lighthouse at dusk
    output: lighthouse.png      # optional safe file name (saved in the session staging directory)
    attach: false               # optional: the file is already referenced elsewhere in the reply
    ```

Every `kind` maps to an `[[agent.inline_media]]` rule in `config.toml` (`kesoku.config.InlineMediaRule`). As soon
as a block is complete in the streamed text, its handler argv is executed in the background (never through a
shell), so slow producers (image generation, speech synthesis, ...) overlap with the rest of the generation instead
of blocking a tool round before the first token. When the reply is final, each block is rewritten in place into a
`[file: <name>]` / `[voice: <name>]` tag, which every chatbot adapter already understands, and the handler's
two-phase deferred sidecars (`<target>.pending.json` / `<target>.error.json`) keep delivery text-first.

Nothing here knows about any specific handler: kinds, tags, extensions and commands all come from configuration.
"""

import asyncio
import dataclasses
import hashlib
import json
import os
import re
import signal
import string
import tempfile
import textwrap
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import yaml

from kesoku.config import InlineMediaRule, inline_media_placeholders
from kesoku.gateway.chatbot.deferred_media import (
    DEFERRED_EXCLUDED_SUFFIXES,
    format_deferred_failure_message,
    read_json_dict,
    safe_unlink,
    sanitize_error_reason,
)
from kesoku.logger import setup_logger

logger = setup_logger(__name__)

MEDIA_FENCE_INFO = "media"
# Keys of a media block with engine meaning (never forwarded as handler placeholders).
RESERVED_SPEC_KEYS = frozenset({"kind", "output", "attach", "context_before"})
MAX_OUTPUT_NAME_CHARS = 120
MAX_CONTEXT_BEFORE_CHARS = 800
MAX_CAPTURED_OUTPUT_BYTES = 16384
PROCESS_TERM_GRACE_SEC = 2.0
FRESH_MTIME_EPSILON_SEC = 0.05

_INLINE_TAG_RE = re.compile(r"\[(?:file|voice):[^\]]*\]", re.IGNORECASE)
_DETAILS_BLOCK_RE = re.compile(r"<details\b[^>]*>.*?</details>", re.IGNORECASE | re.DOTALL)
_SPOILER_TAG_RE = re.compile(r"</?spoiler\b[^>]*>", re.IGNORECASE)
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?:\n\n|\n|[。！？!?]\s*|\.\s+)")
_CLEAN_BEFORE_TAIL_CHARS = frozenset("\n。！？!?.")

_FENCE_OPEN_RE = re.compile(r"^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^\r\n]*?)[ \t]*\r?$")
_BRACKET_OPEN_RE = re.compile(r"^[ \t]*\[media\][ \t]*\r?$", re.IGNORECASE)
_BRACKET_CLOSE_RE = re.compile(r"^[ \t]*\[/media\][ \t]*\r?$", re.IGNORECASE)
_BRACKET_FENCE = "[media]"
_PARTIAL_MEDIA_OPENER_RE = re.compile(
    r"`{1,2}|`{3,}(?:m(?:e(?:d(?:i(?:a)?)?)?)?)?|\[(?:m(?:e(?:d(?:i(?:a(?:\])?)?)?)?)?)?",
    re.IGNORECASE,
)
_PARTIAL_KEY_PREFIX_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_LENIENT_KEY_RE = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_-]*)[ \t]*:(?:[ \t]+(?P<value>.*)|[ \t]*)$")
_BLOCK_SCALAR_RE = re.compile(r"^[|>][-+]?[1-9]?(?:[ \t]+#.*)?$")
_UNSAFE_NAME_CHARS_RE = re.compile(r"[^\w.\-]+", re.UNICODE)
_FALSE_WORDS = frozenset({"false", "no", "off", "0", "n"})
_COMMENT_RE = re.compile(r"[ \t]{2,}#|[ \t]+#(?=[ \t]|$)")
_LIST_ITEM_RE = re.compile(r"^[ \t]*-(?:[ \t]+(?P<item>.*)|$)")
_YAML_NODE_PROPERTY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*[ \t]*:[ \t]+[&*!]", re.MULTILINE)


class _MediaYamlLoader(yaml.SafeLoader):
    """Safe YAML loader with conservative implicit typing for media block values.

    YAML 1.1 would turn `aspect: 16:9` into the sexagesimal int 969, `text: no` into False, `0755` into an octal
    int and `2026-01-02` into a date. Media fields are mostly free text passed to handlers, so only plain decimal
    ints/floats and `true` / `false` are typed; everything else stays a string.
    """


_LOOSE_TAGS = {
    "tag:yaml.org,2002:bool",
    "tag:yaml.org,2002:int",
    "tag:yaml.org,2002:float",
    "tag:yaml.org,2002:timestamp",
}
_MediaYamlLoader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag not in _LOOSE_TAGS]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_MediaYamlLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)
_MediaYamlLoader.add_implicit_resolver(
    "tag:yaml.org,2002:int", re.compile(r"^[-+]?(?:0|[1-9][0-9]*)$"), list("-+0123456789")
)
_MediaYamlLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:(?:0|[1-9][0-9]*)\.[0-9]+|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$"),
    list("-+0123456789."),
)


# ---------------------------------------------------------------------------------------------------------------
# Fence scanning
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MediaBlock:
    """One complete ```media fenced block found in a text."""

    index: int
    """Position among the complete media blocks of the text (0-based)."""
    body: str
    """Raw text between the opening and closing fence lines."""
    first_line: int
    """Line index (0-based) of the opening fence line."""
    last_line: int
    """Line index (0-based) of the closing fence line."""
    start: int
    """Character offset of the opening fence line."""
    end: int
    """Character offset just past the closing fence (excluding its line break)."""

    @property
    def key(self) -> tuple[int, str]:
        """Stable identity of the block within one reply: `(index, body)`."""
        return (self.index, self.body)


@dataclasses.dataclass(frozen=True)
class _ScanResult:
    blocks: list[MediaBlock]
    unclosed_start_line: int | None
    """Opening line of a trailing media block without a closing fence (still streaming)."""
    partial_opener_line: int | None
    """Last line when it is a partial media opener (e.g. "```me" or "[me") outside any other code block."""
    orphan_lines: tuple[int, ...] = ()
    """Standalone `[media]` lines preceding a ```media fence that should be removed without producing a block."""
    unclosed_is_bracket: bool = False
    """True when `unclosed_start_line` was opened by `[media]` instead of a backtick fence."""


def _closes(line: str, fence: str) -> bool:
    """Return True when `line` is a closing fence for an opening `fence` (same char, at least as long)."""
    if fence == _BRACKET_FENCE:
        return bool(_BRACKET_CLOSE_RE.match(line))
    stripped = line.strip()
    return len(stripped) >= len(fence) and set(stripped) == {fence[0]}


def _scan(text: str) -> _ScanResult:
    """Scan `text` line by line for ```media and `[media]...[/media]` blocks, skipping nested code blocks."""
    lines = text.splitlines(keepends=True)
    blocks: list[MediaBlock] = []
    orphan_lines: list[int] = []
    offset = 0
    other_fence: str | None = None
    media_fence: str | None = None
    media_line = 0
    media_start = 0
    media_body_start = 0
    bracket_seen_body = False
    partial: int | None = None
    for idx, line in enumerate(lines):
        content = line.rstrip("\r\n")
        if media_fence is not None:
            if _closes(content, media_fence):
                blocks.append(
                    MediaBlock(
                        index=len(blocks),
                        body=text[media_body_start:offset],
                        first_line=media_line,
                        last_line=idx,
                        start=media_start,
                        end=offset + len(content),
                    )
                )
                media_fence = None
                bracket_seen_body = False
            elif media_fence == _BRACKET_FENCE and not bracket_seen_body:
                if content.strip():
                    match = _FENCE_OPEN_RE.match(content)
                    if (
                        match
                        and match.group("fence")[0] == "`"
                        and match.group("info").strip().lower() == MEDIA_FENCE_INFO
                    ):
                        orphan_lines.append(media_line)
                        media_fence = match.group("fence")
                        media_line = idx
                        media_start = offset
                        media_body_start = offset + len(line)
                    else:
                        bracket_seen_body = True
        elif other_fence is not None:
            if _closes(content, other_fence):
                other_fence = None
        else:
            is_last_open_line = idx == len(lines) - 1 and not line.endswith(("\n", "\r"))
            if is_last_open_line and _PARTIAL_MEDIA_OPENER_RE.fullmatch(content.strip()):
                # Still streaming: "```" / "```me" / "[me" may become a media opener; complete openers open below.
                if content.strip().lower() not in ("```" + MEDIA_FENCE_INFO, _BRACKET_FENCE):
                    partial = idx
                    offset += len(line)
                    continue
            match = _FENCE_OPEN_RE.match(content)
            if match:
                fence = match.group("fence")
                info = match.group("info").strip().lower()
                if fence[0] == "`" and info == MEDIA_FENCE_INFO:
                    media_fence = fence
                    media_line = idx
                    media_start = offset
                    media_body_start = offset + len(line)
                elif not (fence[0] == "`" and "`" in info):
                    other_fence = fence
            elif _BRACKET_OPEN_RE.match(content):
                media_fence = _BRACKET_FENCE
                media_line = idx
                media_start = offset
                media_body_start = offset + len(line)
                bracket_seen_body = False
        offset += len(line)
    unclosed = media_line if media_fence is not None else None
    return _ScanResult(
        blocks=blocks,
        unclosed_start_line=unclosed,
        partial_opener_line=partial,
        orphan_lines=tuple(orphan_lines),
        unclosed_is_bracket=media_fence == _BRACKET_FENCE,
    )


def find_media_blocks(text: str | None) -> list[MediaBlock]:
    """Return every complete ```media block of `text` in order (fences inside other code blocks are ignored)."""
    if not text or MEDIA_FENCE_INFO not in text.lower():
        return []
    return _scan(text).blocks


_REMOVED = object()


def _is_blank(item: object) -> bool:
    return isinstance(item, str) and not item.strip()


def _rewrite_lines(text: str, edits: list[tuple[int, int, str]], truncate_from: int | None = None) -> str:
    """Replace whole-line ranges of `text` and collapse the blank lines left around removed ranges.

    Args:
        text: Source text.
        edits: Sorted, non-overlapping `(first_line, last_line, replacement)`; an empty replacement removes the
            lines, a non-empty one replaces them with a single line keeping the first line's indentation.
        truncate_from: Optional line index from which everything is dropped (an unfinished trailing block).

    Returns:
        The rewritten text. Lines outside the edited ranges are kept byte-for-byte, except that a removed range
        never leaves more than one blank line behind (and none at the start or end of the text).
    """
    lines = text.splitlines(keepends=True)
    if truncate_from is not None:
        lines = lines[:truncate_from]
    out: list[Any] = []
    cursor = 0
    for first, last, replacement in edits:
        if first < cursor or first >= len(lines):
            continue
        out.extend(lines[cursor:first])
        if replacement:
            source = lines[first]
            indent = source[: len(source) - len(source.lstrip(" \t"))]
            last_line = lines[min(last, len(lines) - 1)]
            newline = last_line[len(last_line.rstrip("\r\n")) :]
            out.append(f"{indent}{replacement}{newline}")
        else:
            out.append(_REMOVED)
        cursor = last + 1
    out.extend(lines[cursor:])
    if truncate_from is not None:
        out.append(_REMOVED)

    while _REMOVED in out:
        k = out.index(_REMOVED)
        before = 0
        while k - before - 1 >= 0 and _is_blank(out[k - before - 1]):
            before += 1
        after = 0
        while k + after + 1 < len(out) and _is_blank(out[k + after + 1]):
            after += 1
        at_start = k - before == 0
        at_end = k + after + 1 == len(out)
        if at_start or at_end:
            del out[k - before : k + after + 1]
        else:
            keep_before = 1 if before else 0
            keep_after = 0 if before else min(after, 1)
            del out[k + 1 + keep_after : k + 1 + after]
            del out[k]
            del out[k - before + keep_before : k]
    result = "".join(out)
    if not text.endswith(("\n", "\r")) or truncate_from is not None:
        result = result.rstrip("\r\n")
    return result


def strip_inline_media_for_preview(text: str) -> str:
    """Hide ```media and `[media]...[/media]` blocks from a streamed preview so raw YAML never flashes to the user.

    Removes complete media blocks, stray `[media]` tags preceding a fence, a trailing media block that is still
    streaming (unclosed `[media]` hides at most until the first blank or non-`key: value` line so prose is never
    swallowed), and a trailing partial media opener ("`", "```", "```m" ... "```media", "[", "[m" ... "[media]").
    Other code blocks are left untouched, and removed blocks never leave runs of blank lines behind.
    """
    if not text or ("`" not in text and "[" not in text):
        return text
    scan = _scan(text)
    if (
        not scan.blocks
        and not scan.orphan_lines
        and scan.unclosed_start_line is None
        and scan.partial_opener_line is None
    ):
        return text
    edits = [(b.first_line, b.last_line, "") for b in scan.blocks]
    edits.extend((ln, ln, "") for ln in scan.orphan_lines)
    truncate: int | None
    if scan.unclosed_start_line is not None and scan.unclosed_is_bracket:
        lines = text.splitlines(keepends=True)
        u = scan.unclosed_start_line
        prose_line: int | None = None
        for k in range(u + 1, len(lines)):
            raw_ln = lines[k].rstrip("\r\n")
            is_streaming_tail = k == len(lines) - 1 and not lines[k].endswith(("\n", "\r"))
            if not raw_ln.strip():
                if not is_streaming_tail:
                    prose_line = k
                    break
            elif _LENIENT_KEY_RE.match(raw_ln) or raw_ln.startswith((" ", "\t")) or _LIST_ITEM_RE.match(raw_ln):
                continue
            elif is_streaming_tail and _PARTIAL_KEY_PREFIX_RE.fullmatch(raw_ln.strip()):
                continue
            else:
                prose_line = k
                break
        if prose_line is not None:
            edits.append((u, prose_line - 1, ""))
            truncate = scan.partial_opener_line
        else:
            truncate = u
    else:
        truncate = scan.unclosed_start_line if scan.unclosed_start_line is not None else scan.partial_opener_line
    edits.sort(key=lambda e: e[0])
    return _rewrite_lines(text, edits, truncate_from=truncate)


# ---------------------------------------------------------------------------------------------------------------
# Block parsing
# ---------------------------------------------------------------------------------------------------------------


def _is_quoted_scalar(value: str) -> bool:
    """Whether `value` is exactly one quoted scalar (single-quoted with `''` escapes, or double-quoted)."""
    if len(value) < 2 or value[0] != value[-1] or value[0] not in ("'", '"'):
        return False
    inner = value[1:-1]
    if value[0] == "'":
        return "'" not in inner.replace("''", "")
    i = 0
    while i < len(inner):
        if inner[i] == "\\":
            if i == len(inner) - 1:
                return False  # the closing quote is escaped
            i += 2
            continue
        if inner[i] == '"':
            return False
        i += 1
    return True


def _strip_scalar_quotes(value: str) -> str:
    """Remove the surrounding quotes of a lenient scalar only when they enclose the whole value."""
    value = value.strip()
    if not _is_quoted_scalar(value):
        return value
    if value[0] == "'":
        return value[1:-1].replace("''", "'")
    try:
        decoded = json.loads(value)
    except ValueError:
        return value[1:-1]
    return decoded if isinstance(decoded, str) else value[1:-1]


def _strip_comment(value: str) -> str:
    """Drop a trailing YAML-style comment from a lenient scalar.

    Only `#` followed by whitespace (or the end) after a space, or `#` after two or more spaces, starts a comment;
    `#1`, `#FF00AA` and `#hashtag` after a single space are content that models write in free-text prompts.
    """
    if _is_quoted_scalar(value.strip()):
        return value
    match = _COMMENT_RE.search(value)
    return value[: match.start()].rstrip() if match else value


def _lenient_parse(body: str) -> dict[str, Any]:
    """Parse `key: value` lines when strict YAML fails (e.g. an unquoted `: ` inside a prompt).

    Top-level keys start at column 0 (the body is dedented first); deeper-indented lines continue the previous
    value (joined with a space, or with newlines for `|` block scalars). A key with an empty value followed by
    `- item` lines becomes a list of strings. Values are kept verbatim apart from comments and one pair of quotes
    enclosing the whole value.
    """
    data: dict[str, Any] = {}
    key: str | None = None
    parts: list[str] = []
    items: list[str] | None = None
    literal = False

    def _flush() -> None:
        if key is None:
            return
        if items is not None:
            data[key] = items
            return
        joined = ("\n" if literal else " ").join(p for p in parts if p).strip()
        data[key] = joined if literal else _strip_scalar_quotes(joined)

    for raw in textwrap.dedent(body).splitlines():
        line = raw.rstrip()
        if not line.strip() or line.startswith("#"):
            if literal and key is not None and not line.strip():
                parts.append("")
            continue
        match = _LENIENT_KEY_RE.match(line) if not line[:1].isspace() else None
        if match:
            _flush()
            key = match.group("key").lower()
            value = (match.group("value") or "").strip()
            literal = False
            parts = []
            items = None
            if _BLOCK_SCALAR_RE.match(value):
                literal = value.startswith("|")
            elif value:
                parts.append(_strip_comment(value))
            continue
        if key is None:
            continue
        item = _LIST_ITEM_RE.match(line)
        if item is not None and (items is not None or (not parts and not literal)):
            items = items if items is not None else []
            items.append(_strip_scalar_quotes(_strip_comment((item.group("item") or "").strip())))
        elif items is None:
            parts.append(line.strip() if literal else _strip_comment(line.strip()))
    _flush()
    return data


def parse_media_body(body: str) -> dict[str, Any] | None:
    """Parse a media block body into a mapping with lowercase keys (strict YAML first, then lenient lines).

    The body is dedented first (blocks are often indented inside list items). Strict YAML is skipped when a
    top-level value starts with a YAML anchor/alias/tag indicator (`&`, `*`, `!`), which would silently eat words.

    Returns:
        The mapping, or None when the body is not a mapping at all.
    """
    body = textwrap.dedent(body)
    data: Any = None
    if not _YAML_NODE_PROPERTY_RE.search(body):
        try:
            data = yaml.load(body, Loader=_MediaYamlLoader)  # noqa: S506 - a SafeLoader subclass
        except yaml.YAMLError:
            data = None
    if not isinstance(data, dict):
        data = _lenient_parse(body)
    else:
        # A plain scalar loses everything after ` #` (YAML comment). The lenient reading only drops genuine
        # comments, so when it extends the strict value, the extra text is content (`#1`, `#FF00AA`, `#tag`).
        lenient = _lenient_parse(body)
        for key, value in list(data.items()):
            raw = lenient.get(str(key).strip().lower())
            if isinstance(value, str) and isinstance(raw, str) and raw != value and raw.startswith(value):
                data[key] = raw
    if not data:
        return None
    return {str(k).strip().lower(): v for k, v in data.items()}


def _strip_fenced_code_blocks(text: str) -> str:
    """Remove line-anchored fenced code blocks (backticks or tildes) without breaking inline code spans."""
    out: list[str] = []
    open_fence: str | None = None
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        if open_fence is not None:
            if _closes(content, open_fence):
                open_fence = None
                out.append("\n")
            continue
        match = _FENCE_OPEN_RE.match(content)
        if match:
            fence = match.group("fence")
            info = match.group("info").strip()
            # Inline backtick spans on one line (e.g. ```cmd```) are not block fences.
            if not (fence[0] == "`" and "`" in info):
                open_fence = fence
                continue
        out.append(line)
    return "".join(out)


def _extract_context_before(
    text: str,
    blocks: list[MediaBlock],
    block: MediaBlock,
    *,
    since_offset: int = 0,
    orphan_lines: Iterable[int] = (),
    max_chars: int = MAX_CONTEXT_BEFORE_CHARS,
) -> str:
    """Return cleaned narrative prose immediately preceding `block` (since `since_offset`, bounded to `max_chars`).

    Intervening media blocks, orphan `[media]` lines, `<details>` receipts, line-anchored fenced code blocks, and
    `[file:]`/`[voice:]` tags are stripped so handlers receive only the fresh narrative context grounding this beat.
    """
    start = max(0, min(since_offset, block.start))
    orphan_set = set(orphan_lines)
    if orphan_set:
        # Blank out stray `[media]` lines inside the raw text while preserving character offsets.
        raw_lines = text.splitlines(keepends=True)
        src = "".join(
            (" " * len(ln.rstrip("\r\n")) + ln[len(ln.rstrip("\r\n")) :]) if i in orphan_set else ln
            for i, ln in enumerate(raw_lines)
        )
    else:
        src = text
    pieces: list[str] = []
    cursor = start
    for prior in blocks:
        if prior.index >= block.index or prior.end <= start:
            continue
        if prior.start > cursor:
            pieces.append(src[cursor : prior.start])
        pieces.append("\n")
        cursor = max(cursor, prior.end)
    if block.start > cursor:
        pieces.append(src[cursor : block.start])
    raw = "".join(pieces)
    if not raw.strip():
        return ""
    cleaned = _DETAILS_BLOCK_RE.sub("\n", raw)
    cleaned = _strip_fenced_code_blocks(cleaned)
    cleaned = _INLINE_TAG_RE.sub("", cleaned)
    cleaned = _SPOILER_TAG_RE.sub("", cleaned)
    cleaned = "\n".join(ln.rstrip() for ln in cleaned.splitlines())
    cleaned = _MULTI_BLANK_RE.sub("\n\n", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = len(cleaned) - max_chars
    tail = cleaned[cut:]
    # Already starts right after a clean newline/sentence boundary: keep full tail without dropping the first sentence.
    if cut > 0 and cleaned[cut - 1] in _CLEAN_BEFORE_TAIL_CHARS:
        return tail.lstrip()
    # Snap forward to a clean paragraph/line/sentence boundary while preserving at least half the budget.
    max_trim = max_chars // 2
    for match in _SENTENCE_BOUNDARY_RE.finditer(tail):
        if match.end() <= max_trim:
            snapped = tail[match.end() :].lstrip()
            if snapped:
                return snapped
    return tail.lstrip()


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool))


def _scalar_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _placeholder_text(value: Any) -> str | None:
    """Text for an argv placeholder: scalars as-is, lists of scalars joined with ", " (None otherwise)."""
    if _is_scalar(value):
        return _scalar_text(value)
    if isinstance(value, list) and value and all(_is_scalar(v) for v in value):
        return ", ".join(_scalar_text(v) for v in value)
    return None


def _is_blank_value(value: Any) -> bool:
    """Whether a required field is effectively missing (None, empty/blank string, empty collection)."""
    if value is None:
        return True
    if isinstance(value, (list, dict, tuple)):
        return not value
    return not _scalar_text(value).strip()


def _parse_attach(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in _FALSE_WORDS


# ---------------------------------------------------------------------------------------------------------------
# Rule resolution & output jailing
# ---------------------------------------------------------------------------------------------------------------


def resolve_active_inline_media_rules(
    rules: Iterable[InlineMediaRule] | None, role: str | None
) -> list[InlineMediaRule]:
    """Return the rules active for `role`: per kind, a role-scoped rule wins over the global (`roles=[]`) one.

    Kinds keep the order of their first appearance in the configuration.
    """
    chosen: dict[str, InlineMediaRule] = {}
    for rule in rules or []:
        if not rule.applies_to(role):
            continue
        current = chosen.get(rule.kind)
        if current is None or (rule.roles and not current.roles):
            chosen[rule.kind] = rule
    return list(chosen.values())


def sanitize_output_name(raw: Any, rule: InlineMediaRule, seed: str) -> str:
    """Jail a requested output name to one safe basename with the rule's extension.

    Directory parts, `..`, back/forward slashes, NUL bytes, leading dots and unsafe characters are removed; the
    rule's `ext` replaces a missing or different extension. An empty or unusable name falls back to the
    deterministic `media_<kind>_<sha256[:8]><ext>` derived from `seed`.
    """
    name = ""
    if isinstance(raw, (str, int, float)) and not isinstance(raw, bool):
        text = str(raw).replace("\x00", "").strip()
        text = text.replace("\\", "/").rsplit("/", 1)[-1]
        text = text.replace("..", ".")
        text = _UNSAFE_NAME_CHARS_RE.sub("_", text)
        text = text.lstrip("._-").strip()
        name = text[:MAX_OUTPUT_NAME_CHARS]
    if name and rule.ext:
        stem, cur_ext = os.path.splitext(name)
        if cur_ext.lower() != rule.ext and not name.lower().endswith(rule.ext):
            name = f"{stem if cur_ext else name}{rule.ext}"
    stem_only = os.path.splitext(name)[0].strip("._-")
    if not name or not stem_only or name.endswith(DEFERRED_EXCLUDED_SUFFIXES):
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
        name = f"media_{rule.kind}_{digest}{rule.ext}"
    return name


class _SafeFormatter(string.Formatter):
    """`str.format` restricted to plain `{name}` lookups in an explicit mapping."""

    def get_field(self, field_name: str, args: Any, kwargs: Any) -> Any:  # noqa: D102
        if field_name in kwargs:
            return kwargs[field_name], field_name
        return kwargs[field_name.lower()], field_name


@dataclasses.dataclass
class _Job:
    """A media block resolved against its rule (or the reason it cannot run)."""

    block: MediaBlock
    rule: InlineMediaRule | None
    attach: bool
    output_name: str = ""
    target: str = ""
    argv: list[str] = dataclasses.field(default_factory=list)
    spec: dict[str, Any] = dataclasses.field(default_factory=dict)
    error: str = ""
    duplicate: bool = False
    """Another block of the reply already produces the same output file."""

    @property
    def runnable(self) -> bool:
        return self.rule is not None and bool(self.target) and not self.error


@dataclasses.dataclass(frozen=True)
class MediaOutcome:
    """Result of one handler run."""

    ok: bool
    reason: str = ""


# ---------------------------------------------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------------------------------------------


class InlineMediaDispatcher:
    """Per-turn dispatcher running ```media block handlers in parallel with the streamed reply.

    - `on_stream_text` starts handlers for media blocks as soon as they are complete in the visible stream text.
    - `cancel_round` drops speculative runs of a round that turned out not to be final (tool calls, retries).
    - `finalize` awaits / starts the handler of every block of the final reply and rewrites the blocks into
      attachment tags. It never raises: failures become `<target>.error.json` sidecars and log warnings.
    """

    def __init__(
        self,
        rules: list[InlineMediaRule],
        *,
        role: str | None,
        awd: str,
        staging_dir: str,
        user_turn: int | None = None,
        supports_deferred_media: bool = False,
        max_per_turn: int = 6,
        max_per_kind: dict[str, int] | None = None,
        max_per_kind_resolver: Callable[[], dict[str, int]] | None = None,
        extra_env: dict[str, str] | None = None,
        all_rules: list[InlineMediaRule] | None = None,
    ) -> None:
        """Create a dispatcher.

        Args:
            rules: Rules active for `role` (see `resolve_active_inline_media_rules`).
            role: Session role (exposed as `{role}`).
            awd: Agent working directory (handler cwd, `$AWD`).
            staging_dir: Session staging directory receiving every output file (`$STAGING_DIR`).
            user_turn: Session user-turn counter (`$USER_TURN`), when known.
            supports_deferred_media: Whether the chatbot delivers two-phase deferred media
                (`KESOKU_DEFERRED_MEDIA=1`, short `timeout_seconds`) or needs the file before delivery.
            max_per_turn: Maximum number of blocks executed per reply.
            max_per_kind: Optional static per-kind maximum block counts (e.g. `{"image": 1}`).
            max_per_kind_resolver: Optional callback returning dynamic per-kind maximum counts (merged via `min`).
            extra_env: Extra environment variables applied before the engine variables (e.g. `[shell].env`).
            all_rules: Every configured rule (only used to tell "kind configured for another role" apart in logs).
        """
        self.rules = {r.kind: r for r in rules}
        self.role = role or ""
        self.awd = awd
        self.staging_dir = staging_dir
        self.user_turn = user_turn
        self.supports_deferred_media = supports_deferred_media
        self.max_per_turn = max(0, int(max_per_turn))
        self.max_per_kind: dict[str, int] = {}
        self._merge_max_per_kind(self.max_per_kind, max_per_kind)
        self._max_per_kind_resolver = max_per_kind_resolver
        self._round_max_per_kind: dict[str, int] | None = None
        self.extra_env = dict(extra_env or {})
        self._all_kinds = {r.kind for r in (all_rules or rules)}
        self._tasks: dict[tuple[int, str], asyncio.Task[MediaOutcome]] = {}
        self._task_kinds: dict[tuple[int, str], str] = {}
        self._task_targets: dict[str, tuple[int, str]] = {}
        self._round_targets_by_body: dict[str, tuple[str, str]] = {}
        self._claimed_targets: set[str] = set()

    @staticmethod
    def _merge_max_per_kind(target: dict[str, int], raw: Any) -> None:
        """Merge a `{kind: limit}` mapping into `target` using `min`, safely ignoring invalid entries."""
        if not isinstance(raw, Mapping):
            if raw is not None:
                logger.warning(f"Ignoring non-mapping inline media limits: {type(raw).__name__}")
            return
        for raw_k, raw_v in raw.items():
            kind = str(raw_k or "").strip().lower()
            if not kind or isinstance(raw_v, bool):
                continue
            try:
                cap = max(0, int(raw_v))
            except (TypeError, ValueError):
                logger.warning(f"Ignoring invalid inline media limit for kind {kind!r}: {raw_v!r}")
                continue
            target[kind] = min(target[kind], cap) if kind in target else cap

    def _resolve_max_per_kind(self) -> dict[str, int]:
        """Return effective per-kind caps by merging static caps with any dynamic resolver (strictest cap wins)."""
        limits = dict(self.max_per_kind)
        if self._max_per_kind_resolver is not None:
            try:
                dynamic = self._max_per_kind_resolver()
            except Exception as e:  # noqa: BLE001 - dynamic limit lookup must never break media dispatch
                logger.warning(f"Failed to resolve dynamic inline media limits: {e}")
                dynamic = None
            self._merge_max_per_kind(limits, dynamic)
        return limits

    def _get_round_max_per_kind(self) -> dict[str, int]:
        """Return per-kind caps cached for the current streaming round."""
        if self._round_max_per_kind is None:
            self._round_max_per_kind = self._resolve_max_per_kind()
        return self._round_max_per_kind

    @property
    def active(self) -> bool:
        """Whether any rule is active."""
        return bool(self.rules)

    @property
    def inflight(self) -> int:
        """Number of speculative handler runs started in the current round."""
        return len(self._tasks)

    # -- preparation --------------------------------------------------------------------------------------------

    @staticmethod
    def _target_occupied(target: str) -> bool:
        """Return True when `target` or its `.pending.json` sidecar already exists on disk."""
        return os.path.exists(target) or os.path.exists(f"{target}.pending.json")

    def _disambiguate_existing_target(
        self, output_name: str, rule: InlineMediaRule, seed: str
    ) -> tuple[str, str]:
        """Avoid clobbering a prior turn's file or active pending job in `staging_dir`.

        A bare `.error.json` sidecar from an earlier failed attempt does not block reuse. When the
        target file (or `.pending.json`) already exists on disk, append a deterministic `seed`-derived
        suffix (`_<hex8>`) and increment if needed while respecting `MAX_OUTPUT_NAME_CHARS`.
        """
        target = os.path.join(self.staging_dir, output_name)
        if not self._target_occupied(target):
            return output_name, target
        stem, ext = os.path.splitext(output_name)
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
        for attempt in range(100):
            suffix = f"_{digest}" if attempt == 0 else f"_{digest}_{attempt + 1}"
            max_stem = max(1, MAX_OUTPUT_NAME_CHARS - len(ext) - len(suffix))
            cand_name = f"{stem[:max_stem]}{suffix}{ext}"
            cand_target = os.path.join(self.staging_dir, cand_name)
            if not self._target_occupied(cand_target) and cand_target not in self._claimed_targets:
                return cand_name, cand_target
        rand_suffix = f"_{uuid.uuid4().hex[:8]}"
        max_stem = max(1, MAX_OUTPUT_NAME_CHARS - len(ext) - len(rand_suffix))
        cand_name = f"{stem[:max_stem]}{rand_suffix}{ext}"
        return cand_name, os.path.join(self.staging_dir, cand_name)

    def _prepare(self, block: MediaBlock, *, context_before: str = "") -> _Job:
        """Resolve a block's rule, collision-safe output path and argv."""
        spec = parse_media_body(block.body)
        if spec is None:
            return _Job(block=block, rule=None, attach=True, error="media block is not a key/value mapping")
        attach = _parse_attach(spec.get("attach"))
        kind = str(spec.get("kind") or "").strip().lower()
        if not kind and len(self.rules) == 1:
            kind = next(iter(self.rules))
        rule = self.rules.get(kind)
        if rule is None:
            where = "configured for another role" if kind in self._all_kinds else "not configured"
            return _Job(block=block, rule=None, attach=attach, error=f"media kind {kind!r} is {where}")

        seed = f"{self.user_turn if self.user_turn is not None else ''}\n{block.body}"
        cached_target = self._round_targets_by_body.get(block.body)
        if cached_target is not None:
            output_name, target = cached_target
        else:
            output_name = sanitize_output_name(spec.get("output"), rule, seed)
            target = os.path.join(self.staging_dir, output_name)
            staging_real = os.path.realpath(self.staging_dir)
            if os.path.dirname(os.path.realpath(target)) != staging_real:
                output_name = sanitize_output_name(None, rule, seed)
                target = os.path.join(self.staging_dir, output_name)
            # Protect existing files / live pending jobs from earlier turns against accidental output reuse
            # (e.g. `shot1.png`), while keeping same-round reuse/dedup and explicit `attach: false` intact.
            if attach and target not in self._claimed_targets and self._target_occupied(target):
                output_name, target = self._disambiguate_existing_target(output_name, rule, seed)
            self._round_targets_by_body[block.body] = (output_name, target)
            self._claimed_targets.add(target)
        job = _Job(block=block, rule=rule, attach=attach, output_name=output_name, target=target)

        fields = {k: v for k, v in spec.items() if k not in RESERVED_SPEC_KEYS}
        missing = [f for f in rule.required_fields if _is_blank_value(fields.get(f))]
        if missing:
            job.error = f"missing required field(s): {', '.join(missing)}"
            return job

        job.spec = {
            **fields,
            "kind": rule.kind,
            "output": output_name,
            "output_path": target,
            "output_name": output_name,
            "staging_dir": self.staging_dir,
            "awd": self.awd,
            "role": self.role,
            "user_turn": self.user_turn,
            "deferred": self.supports_deferred_media,
        }
        if context_before:
            job.spec["context_before"] = context_before
        values = self._placeholder_values(job, spec_file="")
        unresolved = sorted(
            {
                name
                for element in rule.command
                for name in inline_media_placeholders(element)
                if name not in values and name.lower() not in values
            }
        )
        if unresolved:
            job.error = f"missing field(s) for command placeholders: {', '.join(unresolved)}"
            return job
        job.argv = list(rule.command)
        return job

    def _placeholder_values(self, job: _Job, spec_file: str) -> dict[str, str]:
        """Placeholder values: scalar spec fields, overridden by the engine-controlled builtins."""
        assert job.rule is not None
        values = {k: _placeholder_text(v) for k, v in job.spec.items() if _placeholder_text(v) is not None}
        values.update(
            {
                "spec_file": spec_file,
                "output_path": job.target,
                "output_name": job.output_name,
                "staging_dir": self.staging_dir,
                "awd": self.awd,
                "role": self.role,
                "kind": job.rule.kind,
            }
        )
        return values

    def _render_argv(self, job: _Job, spec_file: str) -> list[str]:
        """Render the argv template; every placeholder value is passed as one literal argument."""
        formatter = _SafeFormatter()
        values = self._placeholder_values(job, spec_file)
        return [formatter.vformat(element, (), values) for element in job.argv]

    def _build_env(self) -> dict[str, str]:
        """Environment identical to `run_shell_command`: inherited env plus AWD / STAGING_DIR / USER_TURN."""
        env = os.environ.copy()
        env.update(self.extra_env)
        env["AWD"] = self.awd
        env["STAGING_DIR"] = self.staging_dir
        if isinstance(self.user_turn, int) and not isinstance(self.user_turn, bool):
            env["USER_TURN"] = str(self.user_turn)
        else:
            env.pop("USER_TURN", None)
        if self.supports_deferred_media:
            env["KESOKU_DEFERRED_MEDIA"] = "1"
        else:
            env.pop("KESOKU_DEFERRED_MEDIA", None)
        return env

    # -- execution ----------------------------------------------------------------------------------------------

    @staticmethod
    def _mtime(path: str) -> float | None:
        try:
            return os.path.getmtime(path)
        except OSError:
            return None

    def _produced_since(self, target: str, started: float) -> bool:
        """Whether the handler produced the target or one of its deferred sidecars after `started`."""
        for path in (target, f"{target}.pending.json", f"{target}.error.json"):
            mtime = self._mtime(path)
            if mtime is not None and mtime >= started - FRESH_MTIME_EPSILON_SEC:
                return True
        return False

    def _handler_cwd(self) -> str:
        """Handler working directory: the AWD (like `run_shell_command`), or the staging dir when it is missing."""
        return self.awd if os.path.isdir(self.awd) else self.staging_dir

    def _target_fresh(self, target: str, started: float) -> bool:
        """Whether the target file itself exists and was written after `started`."""
        mtime = self._mtime(target)
        return mtime is not None and os.path.isfile(target) and mtime >= started - FRESH_MTIME_EPSILON_SEC

    def _write_error_sidecar(self, target: str, reason: str) -> None:
        """Write `<target>.error.json` (job id taken from a live `.pending.json` when present)."""
        pending = read_json_dict(f"{target}.pending.json") or {}
        job_id = str(pending.get("job_id") or "") or f"inline_{uuid.uuid4().hex[:12]}"
        payload = {
            "job_id": job_id,
            "error": sanitize_error_reason(reason, default="media generation failed"),
            "created_at": time.time(),
        }
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            tmp = f"{target}.error.json.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
            os.replace(tmp, f"{target}.error.json")
        except OSError as e:
            logger.warning(f"Failed to write inline media error sidecar for {target}: {e}")

    def _fail(self, job: _Job, reason: str) -> MediaOutcome:
        """Record a failed job: log it and write an error sidecar for its (jailed) target."""
        logger.warning(f"Inline media block {job.block.index} ({job.output_name or 'unresolved'}) failed: {reason}")
        if job.target:
            self._write_error_sidecar(job.target, reason)
        return MediaOutcome(ok=False, reason=sanitize_error_reason(reason, default="media generation failed"))

    @staticmethod
    def _stderr_tail(fh: Any) -> str:
        """Return the last non-empty line of the captured stderr file (bounded read)."""
        try:
            fh.flush()
            size = fh.seek(0, os.SEEK_END)
            fh.seek(max(0, size - MAX_CAPTURED_OUTPUT_BYTES))
            lines = fh.read().decode("utf-8", errors="replace").strip().splitlines()
        except (OSError, ValueError):
            return ""
        return lines[-1].strip() if lines else ""

    @staticmethod
    async def _terminate(proc: asyncio.subprocess.Process) -> None:
        """Terminate the handler's process group (SIGTERM, then SIGKILL after a grace period)."""
        if proc.returncode is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, sig)
                else:
                    proc.kill()
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=PROCESS_TERM_GRACE_SEC)
                return
            except TimeoutError:
                continue

    async def _run(self, job: _Job) -> MediaOutcome:
        """Run one prepared job's handler to completion (Phase 1 when deferred) and verify its output."""
        if not job.runnable:
            return await asyncio.to_thread(self._fail, job, job.error or "media block could not be resolved")
        assert job.rule is not None
        timeout = job.rule.timeout_seconds if self.supports_deferred_media else job.rule.sync_timeout_seconds
        spec_path = ""
        proc: asyncio.subprocess.Process | None = None
        # stderr goes to an anonymous temp file, never a pipe: asyncio's `Process.wait()` only returns once every
        # pipe reaches EOF, and a detached Phase-2 worker inheriting a pipe would keep the turn waiting.
        stderr_fh = tempfile.TemporaryFile(prefix="kesoku_media_err_")  # noqa: SIM115 - closed in `finally`
        try:
            await asyncio.to_thread(os.makedirs, self.staging_dir, exist_ok=True)
            # A stale failure marker from an earlier attempt must not shadow this run.
            await asyncio.to_thread(safe_unlink, f"{job.target}.error.json")
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", prefix="kesoku_media_", suffix=".json", delete=False
            ) as fh:
                spec_path = fh.name
                json.dump(job.spec, fh, ensure_ascii=False, default=str)
            argv = self._render_argv(job, spec_path)
            cwd = self._handler_cwd()
            started = time.time()
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=self._build_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=stderr_fh,
                start_new_session=os.name == "posix",
            )
            try:
                returncode = await asyncio.wait_for(proc.wait(), timeout=timeout)
            except TimeoutError:
                await self._terminate(proc)
                if self._target_fresh(job.target, started):
                    return MediaOutcome(ok=True)
                return await asyncio.to_thread(self._fail, job, f"timed out after {timeout:g}s")
            produced = self._produced_since(job.target, started)
            if returncode != 0:
                if produced:
                    logger.warning(
                        f"Inline media handler for {job.output_name} exited {returncode} after writing its output"
                    )
                    return MediaOutcome(ok=True)
                detail = await asyncio.to_thread(self._stderr_tail, stderr_fh)
                reason = f"handler exited with code {returncode}" + (f": {detail}" if detail else "")
                return await asyncio.to_thread(self._fail, job, reason)
            if not produced:
                return await asyncio.to_thread(self._fail, job, "handler produced no output file")
            return MediaOutcome(ok=True)
        except asyncio.CancelledError:
            if proc is not None:
                await self._terminate(proc)
            raise
        except Exception as e:  # noqa: BLE001 - a handler failure must never break the turn
            if proc is not None:
                await self._terminate(proc)
            return await asyncio.to_thread(self._fail, job, f"handler could not run: {e}")
        finally:
            stderr_fh.close()
            if spec_path:
                await asyncio.to_thread(safe_unlink, spec_path)

    def _spawn(self, job: _Job) -> asyncio.Task[MediaOutcome]:
        return asyncio.create_task(self._run(job), name=f"inline_media:{job.block.index}:{job.output_name}")

    # -- streaming ----------------------------------------------------------------------------------------------

    def on_stream_text(self, visible_text: str | None) -> int:
        """Start handlers for media blocks newly completed in the user-visible streamed text.

        Args:
            visible_text: Accumulated visible reply text (private pre-reply text already removed).

        Returns:
            Number of handlers started by this call.
        """
        if not self.rules or not visible_text:
            return 0
        started = 0
        scan = _scan(visible_text)
        blocks = scan.blocks
        if not blocks:
            return 0
        kind_limits = self._get_round_max_per_kind()
        last_end_by_kind: dict[str, int] = {}
        dispatched_by_kind: dict[str, int] = {}
        for block in blocks:
            if block.index >= self.max_per_turn:
                break
            if block.key in self._tasks:
                cached_kind = self._task_kinds.get(block.key, "")
                if cached_kind:
                    last_end_by_kind[cached_kind] = block.end
                    dispatched_by_kind[cached_kind] = dispatched_by_kind.get(cached_kind, 0) + 1
                continue
            parsed = parse_media_body(block.body) or {}
            kind_key = str(parsed.get("kind") or "").strip().lower()
            if not kind_key and len(self.rules) == 1:
                kind_key = next(iter(self.rules))
            if kind_key:
                kind_limit = kind_limits.get(kind_key)
                if kind_limit is not None and dispatched_by_kind.get(kind_key, 0) >= kind_limit:
                    continue
            since_offset = last_end_by_kind.get(kind_key, 0) if kind_key else 0
            ctx_before = _extract_context_before(
                visible_text, blocks, block, since_offset=since_offset, orphan_lines=scan.orphan_lines
            )
            job = self._prepare(block, context_before=ctx_before)
            if not job.runnable or job.target in self._task_targets:
                continue
            self._tasks[block.key] = self._spawn(job)
            if job.rule is not None:
                self._task_kinds[block.key] = job.rule.kind
                last_end_by_kind[job.rule.kind] = block.end
                dispatched_by_kind[job.rule.kind] = dispatched_by_kind.get(job.rule.kind, 0) + 1
            self._task_targets[job.target] = block.key
            started += 1
            logger.info(f"Inline media block {block.index} ({job.output_name}) dispatched while streaming")
        return started

    async def cancel_round(self) -> None:
        """Cancel speculative handler runs of the current round (terminating their processes) and reset."""
        tasks = list(self._tasks.values())
        self._tasks = {}
        self._task_kinds = {}
        self._task_targets = {}
        self._round_targets_by_body = {}
        self._claimed_targets = set()
        self._round_max_per_kind = None
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # -- finalization -------------------------------------------------------------------------------------------

    @staticmethod
    def _referenced_outside(text: str, blocks: list[MediaBlock], name: str) -> bool:
        """Whether `name` appears in `text` outside every media block (e.g. `[voice: name]`, `voice: name`)."""
        pieces: list[str] = []
        cursor = 0
        for block in blocks:
            pieces.append(text[cursor : block.start])
            cursor = block.end
        pieces.append(text[cursor:])
        outside = "\n".join(pieces)
        pattern = rf"(?<![\w.\-]){re.escape(name)}(?![\w\-]|\.\w)"
        return re.search(pattern, outside) is not None

    async def finalize(self, final_text: str) -> str:
        """Run (or await) every media block handler of the final reply and rewrite the blocks in place.

        Returns:
            The reply with each media block replaced by `[<tag>: <name>]`, removed when the file is referenced
            elsewhere (or `attach: false`), or replaced by a failure notice when a chatbot without deferred media
            support cannot receive the file. Never raises (except on cancellation).
        """
        try:
            return await self._finalize(final_text)
        except asyncio.CancelledError:
            await self.cancel_round()
            raise
        except Exception as e:  # noqa: BLE001 - never break the turn because of inline media
            logger.warning(f"Inline media finalization failed: {e}", exc_info=True)
            await self.cancel_round()
            scan = _scan(final_text)
            stray = list(scan.orphan_lines)
            if scan.unclosed_start_line is not None and scan.unclosed_is_bracket:
                stray.append(scan.unclosed_start_line)
            if not scan.blocks and not stray:
                return final_text
            edits = [(b.first_line, b.last_line, "") for b in scan.blocks] + [(ln, ln, "") for ln in sorted(set(stray))]
            edits.sort(key=lambda item: item[0])
            return _rewrite_lines(final_text, edits)

    async def _finalize(self, final_text: str) -> str:
        scan = _scan(final_text)
        blocks = scan.blocks
        stray_lines = list(scan.orphan_lines)
        if scan.unclosed_start_line is not None and scan.unclosed_is_bracket:
            # Unclosed `[media]` in a final reply must never swallow following prose: strip only the tag line.
            stray_lines.append(scan.unclosed_start_line)
        if not blocks:
            await self.cancel_round()
            if stray_lines:
                return _rewrite_lines(final_text, [(ln, ln, "") for ln in sorted(set(stray_lines))])
            return final_text

        jobs: list[_Job | None] = []
        waits: dict[int, asyncio.Task[MediaOutcome]] = {}
        unused = dict(self._tasks)
        seen_targets: set[str] = set()
        last_end_by_kind: dict[str, int] = {}
        kind_limits = self._resolve_max_per_kind()
        accepted_by_kind: dict[str, int] = {}
        for block in blocks:
            if block.index >= self.max_per_turn:
                logger.warning(f"Dropping inline media block {block.index}: over the per-turn limit")
                jobs.append(None)
                continue
            parsed = parse_media_body(block.body) or {}
            kind_key = str(parsed.get("kind") or "").strip().lower()
            if not kind_key and len(self.rules) == 1:
                kind_key = next(iter(self.rules))
            if kind_key:
                kind_limit = kind_limits.get(kind_key)
                if kind_limit is not None and accepted_by_kind.get(kind_key, 0) >= kind_limit:
                    logger.info(
                        f"Dropping inline media block {block.index} (kind={kind_key!r}): "
                        f"over the per-kind limit ({kind_limit})"
                    )
                    jobs.append(None)
                    continue
            since_offset = last_end_by_kind.get(kind_key, 0) if kind_key else 0
            ctx_before = _extract_context_before(
                final_text, blocks, block, since_offset=since_offset, orphan_lines=scan.orphan_lines
            )
            job = self._prepare(block, context_before=ctx_before)
            jobs.append(job)
            if job.rule is None:
                logger.warning(f"Removing inline media block {block.index}: {job.error}")
                continue
            if job.runnable:
                last_end_by_kind[job.rule.kind] = block.end
            if job.target in seen_targets:
                job.duplicate = True  # same output twice: one handler run, one attachment
                continue
            seen_targets.add(job.target)
            if job.runnable:
                accepted_by_kind[job.rule.kind] = accepted_by_kind.get(job.rule.kind, 0) + 1
            task = unused.pop(block.key, None)
            if task is None:
                match = next((k for k in unused if k[1] == block.body), None)
                task = unused.pop(match) if match is not None else None
            waits[block.index] = task if task is not None else self._spawn(job)

        # Speculative runs whose block did not survive into the final reply are stale.
        for task in unused.values():
            task.cancel()
        self._tasks = {}
        self._task_kinds = {}
        self._task_targets = {}
        self._round_targets_by_body = {}
        self._claimed_targets = set()
        self._round_max_per_kind = None
        results = await asyncio.gather(*waits.values(), *unused.values(), return_exceptions=True)
        outcomes: dict[int, MediaOutcome] = {}
        for idx, res in zip(waits.keys(), results[: len(waits)]):
            if isinstance(res, MediaOutcome):
                outcomes[idx] = res
            else:
                job = jobs[idx]
                assert job is not None
                outcomes[idx] = await asyncio.to_thread(self._fail, job, f"handler crashed: {res!r}")

        def _render(force_attach: bool) -> str:
            edits: list[tuple[int, int, str]] = []
            for block, job in zip(blocks, jobs):
                replacement = ""
                if job is not None and job.rule is not None and not job.duplicate:
                    outcome = outcomes.get(block.index)
                    attach = force_attach or (
                        job.attach and not self._referenced_outside(final_text, blocks, job.output_name)
                    )
                    if outcome is not None and not outcome.ok and not self.supports_deferred_media:
                        replacement = format_deferred_failure_message(job.output_name, outcome.reason)
                    elif attach:
                        replacement = f"[{job.rule.tag}: {job.output_name}]"
                edits.append((block.first_line, block.last_line, replacement))
            for ln in sorted(set(stray_lines)):
                edits.append((ln, ln, ""))
            edits.sort(key=lambda item: item[0])
            return _rewrite_lines(final_text, edits)

        rendered = _render(False)
        if not rendered.strip():
            # A reply made only of `attach: false` blocks would otherwise be empty.
            rendered = _render(True)
        return rendered


def build_inline_media_dispatcher(
    all_rules: list[InlineMediaRule],
    role: str | None,
    **kwargs: Any,
) -> InlineMediaDispatcher | None:
    """Return a dispatcher for `role`, or None when no inline media rule applies to it."""
    active = resolve_active_inline_media_rules(all_rules, role)
    if not active:
        return None
    return InlineMediaDispatcher(active, role=role, all_rules=list(all_rules), **kwargs)


__all__ = [
    "InlineMediaDispatcher",
    "MediaBlock",
    "MediaOutcome",
    "build_inline_media_dispatcher",
    "find_media_blocks",
    "parse_media_body",
    "resolve_active_inline_media_rules",
    "sanitize_output_name",
    "strip_inline_media_for_preview",
]
