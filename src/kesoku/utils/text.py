"""Text and markdown processing utility functions for Kesoku AI Agent."""

import re


def format_text(text: str) -> str:
    """Format/normalize markdown or lines before chunking.

    Cleans up headers, shifts header levels starting from level 1, clamps to
    maximum level 3, ensures blank line before headings, and collapses 3+
    consecutive newlines (outside code blocks).

    Args:
        text: The raw input markdown/text.

    Returns:
        The formatted and cleaned text.
    """
    if not text:
        return text

    # Split into lines preserving line endings
    lines = text.splitlines(keepends=True)

    # Pass 1: Identify all heading levels outside code blocks.
    in_code_block = False
    header_pattern = re.compile(r"^(#{1,6})\s+(.*)$")
    levels = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue

        match = header_pattern.match(line)
        if match:
            level = len(match.group(1))
            levels.append(level)

    # Determine shift amount to make the highest header level start at 1
    shift = 0
    if levels:
        min_level = min(levels)
        if min_level > 1:
            shift = min_level - 1

    # Pass 2: Rewrite headers with shift/clamp, collapse newlines and ensure spacing
    in_code_block = False
    formatted_lines = []
    consecutive_empty = 0

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            formatted_lines.append(line)
            consecutive_empty = 0
            continue

        if in_code_block:
            formatted_lines.append(line)
            continue

        # Collapse consecutive empty lines to at most one empty line (two newlines)
        if not stripped:
            consecutive_empty += 1
            if consecutive_empty < 2:
                formatted_lines.append(line)
            continue
        else:
            consecutive_empty = 0

        # Process headers outside code blocks
        match = header_pattern.match(line)
        if match:
            orig_level = len(match.group(1))
            new_level = orig_level - shift
            if new_level < 1:
                new_level = 1
            if new_level > 3:
                new_level = 3

            header_text = match.group(2)
            line_ending = "\n"
            if line.endswith("\r\n"):
                line_ending = "\r\n"

            # Optimization: Ensure exactly one blank line before a header if not at the start
            if formatted_lines and not formatted_lines[-1].strip():
                # Previous line is already empty, so spacing is correct
                pass
            elif formatted_lines:
                # Previous line is not empty, insert a blank line
                formatted_lines.append(line_ending)

            formatted_lines.append("#" * new_level + " " + header_text + line_ending)
        else:
            formatted_lines.append(line)

    return "".join(formatted_lines)


SPOILER_PATTERN = re.compile(r"<spoiler>(.*?)</spoiler>", re.DOTALL | re.IGNORECASE)
HTML_BR_PATTERN = re.compile(r"[ \t]*<br\s*/?>[ \t]*(?:\r?\n)?", re.IGNORECASE)
_HTML_BR_EOL_PATTERN = re.compile(r"[ \t]*<br\s*/?>[ \t]*\r?\n", re.IGNORECASE)
_SPOILER_TAG_RE = re.compile(r"</?spoiler>", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"[ \t]*(`{3,}|~{3,})([^\r\n]*)(?:\r?\n|$)")
_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n")
_BACKTICK_RUN_RE = re.compile(r"`+")
_LEAD_NL_RE = re.compile(r"[ \t]*\r?\n")
_AFTER_LEAD_BR_LINES_RE = re.compile(r"(?:[ \t]*\r?\n)+")
_BR_START_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_BR_FULL_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


def _scan_inline_code_in_plain(text: str, start: int, end: int) -> list[tuple[bool, int, int]]:
    """Split a non-fenced slice `text[start:end]` into `(is_code, s, e)` spans in O(N) time.

    Matches CommonMark inline code spans (equal-length backtick runs) within each paragraph
    without crossing blank lines; unmatched backticks remain plain text.
    """
    if "`" not in text[start:end]:
        return [(False, start, end)] if end > start else []

    spans: list[tuple[bool, int, int]] = []
    plain_start = start

    def _flush_plain(pos: int) -> None:
        nonlocal plain_start
        if pos > plain_start:
            spans.append((False, plain_start, pos))

    # Process each paragraph separately so unmatched backticks never swallow blocks across blank lines.
    para_bounds: list[tuple[int, int]] = []
    p_cursor = start
    for bm in _BLANK_LINE_RE.finditer(text, start, end):
        para_bounds.append((p_cursor, bm.start()))
        p_cursor = bm.end()
    para_bounds.append((p_cursor, end))

    for p_start, p_end in para_bounds:
        if p_end <= p_start or "`" not in text[p_start:p_end]:
            continue
        runs = [(m.start(), m.end(), m.end() - m.start()) for m in _BACKTICK_RUN_RE.finditer(text, p_start, p_end)]
        if len(runs) < 2:
            continue

        buckets: dict[int, list[int]] = {}
        for idx, (_, _, k) in enumerate(runs):
            buckets.setdefault(k, []).append(idx)
        cursors: dict[int, int] = {k: 0 for k in buckets}

        idx = 0
        total_runs = len(runs)
        while idx < total_runs:
            r_start, _, k = runs[idx]
            bucket = buckets[k]
            cur = cursors[k]
            while cur < len(bucket) and bucket[cur] <= idx:
                cur += 1
            cursors[k] = cur
            if cur < len(bucket):
                close_idx = bucket[cur]
                cursors[k] = cur + 1
                close_end = runs[close_idx][1]
                _flush_plain(r_start)
                spans.append((True, r_start, close_end))
                plain_start = close_end
                idx = close_idx + 1
            else:
                idx += 1

    _flush_plain(end)
    return spans


def _iter_markdown_code_segments(text: str) -> list[tuple[bool, int, int]]:
    """Split `text` into contiguous `(is_code, start, end)` spans in O(N) time.

    Fenced code blocks (` ``` ` or `~~~` at line start; backtick info strings cannot contain
    backticks) and CommonMark inline code spans (matching runs of N backticks within a paragraph)
    are emitted with `is_code=True`. Unmatched backticks stay plain text (`is_code=False`).
    """
    n = len(text)
    if not n:
        return []

    spans: list[tuple[bool, int, int]] = []
    plain_start = 0
    pos = 0

    while pos < n:
        fence_match = _FENCE_OPEN_RE.match(text, pos)
        if fence_match:
            fence = fence_match.group(1)
            info = fence_match.group(2)
            if fence[0] == "~" or "`" not in info:
                if pos > plain_start:
                    spans.extend(_scan_inline_code_in_plain(text, plain_start, pos))
                fence_start = pos
                scan = fence_match.end()
                close_re = re.compile(rf"[ \t]*{re.escape(fence[0])}{{{len(fence)},}}[ \t]*(?:\r?\n|$)")
                while scan < n:
                    close_match = close_re.match(text, scan)
                    if close_match:
                        scan = close_match.end()
                        break
                    nl = text.find("\n", scan)
                    if nl == -1:
                        scan = n
                        break
                    scan = nl + 1
                spans.append((True, fence_start, scan))
                pos = scan
                plain_start = pos
                continue

        nl = text.find("\n", pos)
        if nl == -1:
            break
        pos = nl + 1

    if plain_start < n:
        spans.extend(_scan_inline_code_in_plain(text, plain_start, n))
    return spans


def normalize_html_br(text: str) -> str:
    r"""Replace HTML `<br>` / `<br/>` / `<br />` tags with `\n`, preserving code blocks and inline code.

    Collapses optional horizontal whitespace around `<br>` and a single immediately following newline
    (`[ \t]*<br\s*/?>[ \t]*(?:\r?\n)?`, case-insensitive) into a single `\n` so `line1<br>\nline2`
    does not create doubled blank lines while `A<br><br>B` and `A<br>\n\nB` preserve blank lines.

    Args:
        text: Input string possibly containing HTML line-break tags.

    Returns:
        Text with HTML `<br>` tags outside code spans normalized to `\n`.
    """
    if not text or "<br" not in text.lower():
        return text

    parts: list[str] = []
    for is_code, start, end in _iter_markdown_code_segments(text):
        chunk = text[start:end]
        parts.append(chunk if is_code else HTML_BR_PATTERN.sub("\n", chunk))
    return "".join(parts)


def _iter_spoiler_matches(text: str) -> list[tuple[int, int, int, int]]:
    """Find non-overlapping `<spoiler>...</spoiler>` spans whose tags lie outside code blocks/spans."""
    matches: list[tuple[int, int, int, int]] = []
    open_span: tuple[int, int] | None = None
    for is_code, start, end in _iter_markdown_code_segments(text):
        if is_code:
            continue
        chunk = text[start:end]
        lower = chunk.lower()
        if "<spoiler" not in lower and "</spoiler" not in lower:
            continue
        for m in _SPOILER_TAG_RE.finditer(chunk):
            abs_start = start + m.start()
            abs_end = start + m.end()
            if m.group(0).lower() == "<spoiler>":
                if open_span is None:
                    open_span = (abs_start, abs_end)
            elif open_span is not None:
                matches.append((open_span[0], open_span[1], abs_start, abs_end))
                open_span = None
    return matches


def _is_standalone_spoiler(text: str, open_start: int, close_end: int) -> bool:
    """Return True when `<spoiler>` starts its line and `</spoiler>` ends its line (ignoring spaces/tabs)."""
    line_start = text.rfind("\n", 0, open_start) + 1
    if text[line_start:open_start].strip(" \t"):
        return False
    line_end = text.find("\n", close_end)
    if line_end == -1:
        line_end = len(text)
    return not text[close_end:line_end].strip(" \t\r")


def _strip_leading_spoiler_br(chunk: str) -> str:
    """Strip stray leading `<br>` tags at the start of a spoiler in O(N) time, preserving a leading newline."""
    if "<br" not in chunk.lower():
        return chunk
    n = len(chunk)
    lead_match = _LEAD_NL_RE.match(chunk)
    lead_nl = lead_match.group(0) if lead_match else ""
    pos = 0
    matched = False
    while pos < n:
        ws = pos
        while ws < n and chunk[ws] in " \t\r\n":
            ws += 1
        br_match = _BR_START_RE.match(chunk, ws)
        if not br_match:
            break
        matched = True
        pos = br_match.end()
    if not matched:
        return chunk
    after_lines = _AFTER_LEAD_BR_LINES_RE.match(chunk, pos)
    if after_lines:
        pos = after_lines.end()
    else:
        while pos < n and chunk[pos] in " \t":
            pos += 1
    return lead_nl + chunk[pos:]


def _strip_trailing_spoiler_br(chunk: str) -> str:
    """Strip stray trailing `<br>` tags at the end of a spoiler in O(N) time, preserving a trailing newline."""
    if "<br" not in chunk.lower():
        return chunk
    trimmed_end = len(chunk.rstrip(" \t\r\n"))
    trailing_ws = chunk[trimmed_end:]
    if "\r\n" in trailing_ws:
        trail_nl = "\r\n"
    elif "\n" in trailing_ws:
        trail_nl = "\n"
    else:
        trail_nl = ""

    pos = trimmed_end
    matched = False
    while pos > 0 and chunk[pos - 1] == ">":
        lt = chunk.rfind("<", 0, pos)
        if lt == -1 or not _BR_FULL_RE.fullmatch(chunk, lt, pos):
            break
        matched = True
        pos = lt
        while pos > 0 and chunk[pos - 1] in " \t\r\n":
            pos -= 1
    if not matched:
        return chunk
    return chunk[:pos] + trail_nl


def _normalize_spoiler_inner(inner: str, *, allow_inline_break: bool = True) -> str:
    """Normalize `<br>` inside a spoiler body, preserving code spans and paragraph breaks.

    Strips stray leading/trailing `<br>` tags right against `<spoiler>` / `</spoiler>` boundaries
    (outside code spans) while preserving block-spoiler opening/closing newlines. When
    `allow_inline_break` is False (inline spoilers embedded inside a Markdown line such as a list
    item, table cell, heading, blockquote, or paragraph), only `<br>` tags already followed by a
    newline are collapsed so no new line breaks are introduced to split the enclosing block.
    """
    if not inner or "<br" not in inner.lower():
        return inner

    raw_segments = [(is_code, inner[start:end]) for is_code, start, end in _iter_markdown_code_segments(inner)]
    if not raw_segments:
        return inner

    if not raw_segments[0][0]:
        raw_segments[0] = (False, _strip_leading_spoiler_br(raw_segments[0][1]))

    if not raw_segments[-1][0]:
        raw_segments[-1] = (False, _strip_trailing_spoiler_br(raw_segments[-1][1]))

    br_pattern = HTML_BR_PATTERN if allow_inline_break else _HTML_BR_EOL_PATTERN
    parts = [chunk if is_code else br_pattern.sub("\n", chunk) for is_code, chunk in raw_segments]
    if not any(is_code or part.strip() for (is_code, _), part in zip(raw_segments, parts)):
        return ""
    return "".join(parts)


def normalize_spoiler_html_br(text: str) -> str:
    """Normalize HTML `<br>` tags ONLY inside `<spoiler>...</spoiler>` blocks.

    Markdown outside spoilers (such as GFM table cells like `| a<br>b | c |`) and fenced/inline code
    (both outside and inside spoilers) are left untouched. For inline spoilers embedded inside a
    Markdown line (list items, headings, blockquotes, table cells, paragraphs with surrounding text),
    mid-line `<br>` tags without an existing newline are left intact so the enclosing Markdown block
    is never split.

    Args:
        text: Markdown text possibly containing `<spoiler>` blocks with HTML `<br>` tags.

    Returns:
        Text with `<br>` tags inside `<spoiler>...</spoiler>` normalized to plain newlines.
    """
    if not text or "<spoiler" not in text.lower() or "<br" not in text.lower():
        return text

    matches = _iter_spoiler_matches(text)
    if not matches:
        return text

    out: list[str] = []
    cursor = 0
    for open_start, open_end, close_start, close_end in matches:
        out.append(text[cursor:open_end])
        standalone = _is_standalone_spoiler(text, open_start, close_end)
        out.append(_normalize_spoiler_inner(text[open_end:close_start], allow_inline_break=standalone))
        out.append(text[close_start:close_end])
        cursor = close_end
    out.append(text[cursor:])
    return "".join(out)


def render_spoilers(text: str, open_tag: str = "", close_tag: str = "") -> str:
    """Render `<spoiler>...</spoiler>` hidden-text markup for a target platform.

    Platforms with native hidden text pass their own delimiters (Discord: `||`). Platforms
    without support call this with the default empty delimiters so the tags are stripped and
    the content stays visible. HTML `<br>` tags inside spoilers are normalized to newlines
    (preserving code spans), while tags inside code blocks/spans or unmatched tags are left
    untouched.

    Args:
        text: Text possibly containing `<spoiler>` markup.
        open_tag: Platform opening delimiter for hidden text.
        close_tag: Platform closing delimiter for hidden text.

    Returns:
        Text with spoiler markup replaced by platform delimiters.
    """
    if not text or "<spoiler" not in text.lower():
        return text

    matches = _iter_spoiler_matches(text)
    if not matches:
        return text

    out: list[str] = []
    cursor = 0
    for open_start, open_end, close_start, close_end in matches:
        out.append(text[cursor:open_start])
        inner = _normalize_spoiler_inner(text[open_end:close_start], allow_inline_break=True).strip()
        if inner:
            out.append(f"{open_tag}{inner}{close_tag}")
        cursor = close_end
    out.append(text[cursor:])
    return "".join(out)


def _close_chunk(chunk: str) -> str:
    """Append closing backticks to the chunk, ensuring proper newline.

    Args:
        chunk: The chunk text to close.

    Returns:
        The chunk closed with triple backticks.
    """
    if chunk.endswith("\n"):
        return chunk + "```"
    return chunk + "\n```"


def split_text_into_chunks(text: str, max_length: int) -> list[str]:
    """Split text into chunks of at most max_length.

    Avoids splitting in the middle of code blocks (triple backticks). If a
    chunk would exceed max_length, it closes the code block with triple
    backticks at the end of the current chunk, and prepends the matching
    opening tag at the beginning of the next chunk.

    Args:
        text: The formatted text to split.
        max_length: The maximum characters allowed in a single chunk.

    Returns:
        A list of message chunks.
    """
    if len(text) <= max_length:
        return [text]

    chunks = []
    lines = text.splitlines(keepends=True)
    current_chunk = ""
    in_code_block = False
    code_block_header = ""

    for line in lines:
        stripped = line.strip()

        # Check if this line starts or ends a code block
        is_code_block_toggle = stripped.startswith("```")

        next_in_code_block = in_code_block
        next_code_block_header = code_block_header
        if is_code_block_toggle:
            if not in_code_block:
                next_in_code_block = True
                next_code_block_header = stripped
            else:
                next_in_code_block = False
                next_code_block_header = ""

        # Estimate total length of the current chunk with this line
        len_added = len(line)
        if next_in_code_block:
            # Account for closing backticks at the end of the chunk if we split after this line
            close_tag_len = 3 if line.endswith("\n") else 4
            total_len_with_line = len(current_chunk) + len_added + close_tag_len
        else:
            total_len_with_line = len(current_chunk) + len_added

        # Handle extremely long lines that exceed max_length
        if len_added > max_length or (in_code_block and len_added + len(code_block_header) + 5 > max_length):
            # Flush current chunk
            if current_chunk:
                if in_code_block:
                    chunks.append(_close_chunk(current_chunk))
                else:
                    chunks.append(current_chunk)
                current_chunk = ""

            # Force split the extremely long line
            limit = max_length
            if in_code_block:
                limit = max_length - len(code_block_header) - 5  # Safe margin
                if limit <= 0:
                    limit = max_length // 2

            for i in range(0, len(line), limit):
                sub_part = line[i : i + limit]
                if in_code_block:
                    sub_chunk = code_block_header + "\n" + sub_part
                    chunks.append(_close_chunk(sub_chunk))
                else:
                    chunks.append(sub_part)

            continue

        # Standard case: split if the line doesn't fit in the current chunk
        if total_len_with_line > max_length:
            if current_chunk:
                if in_code_block:
                    chunks.append(_close_chunk(current_chunk))
                else:
                    chunks.append(current_chunk)

            # Start new chunk with the line (and opening tag if currently in code block)
            if in_code_block:
                current_chunk = code_block_header + "\n" + line
            else:
                current_chunk = line
        else:
            # Append the line to the current chunk
            if not current_chunk and in_code_block:
                current_chunk = code_block_header + "\n" + line
            else:
                current_chunk += line

        in_code_block = next_in_code_block
        code_block_header = next_code_block_header

    if current_chunk:
        if in_code_block:
            chunks.append(_close_chunk(current_chunk))
        else:
            chunks.append(current_chunk)

    return chunks


def truncate_middle(text: str, max_len: int, placeholder: str = "\n\n... [Truncated for Brevity] ...\n\n") -> str:
    """Truncates text in the middle if it exceeds max_len, preserving beginning and end.

    It attempts to split cleanly on newline boundaries to preserve markdown formatting.

    Args:
        text: The input string.
        max_len: Maximum allowed character length.
        placeholder: Deletion indicator placed in the middle.

    Returns:
        The truncated string.
    """
    if len(text) <= max_len:
        return text

    budget = max_len - len(placeholder)
    if budget <= 0:
        return text[:max_len]

    keep_start = int(budget * 0.45)
    keep_end = budget - keep_start

    # Snap to clean newline boundaries near the split indices without leaving the budget: the head ends at the
    # LAST newline before keep_start and the tail starts at the FIRST newline after its cut, so at most one
    # partial line is dropped on each side.
    start_idx = text.rfind("\n", max(0, keep_start - 100), keep_start)
    if start_idx == -1:
        start_idx = keep_start

    end_idx = text.find("\n", len(text) - keep_end, min(len(text), len(text) - keep_end + 100))
    if end_idx == -1:
        end_idx = len(text) - keep_end
    else:
        end_idx += 1  # the tail starts on a fresh line

    if start_idx < end_idx:
        return text[:start_idx] + placeholder + text[end_idx:]

    return text[:keep_start] + placeholder + text[-keep_end:]


def truncate_context_middle(text: str, max_len: int = 3000) -> str:
    """Truncates text in the middle if it exceeds max_len, preserving beginning and end.

    It attempts to split cleanly on newline boundaries to preserve markdown list formatting.

    Args:
        text: The input context string.
        max_len: Maximum allowed character length.

    Returns:
        The truncated string with a deletion indicator in the middle.
    """
    return truncate_middle(text, max_len, "\n\n... [Timeline Truncated for Brevity] ...\n\n")


# LaTeX to Unicode symbol mapping for Discord readability
LATEX_SYMBOL_MAP = {
    # Greek letters (lowercase)
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\zeta": "ζ",
    r"\eta": "η",
    r"\theta": "θ",
    r"\iota": "ι",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\rho": "ρ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\upsilon": "υ",
    r"\phi": "φ",
    r"\chi": "χ",
    r"\psi": "ψ",
    r"\omega": "ω",
    # Greek letters (uppercase)
    r"\Gamma": "Γ",
    r"\Delta": "Δ",
    r"\Theta": "Θ",
    r"\Lambda": "Λ",
    r"\Xi": "Ξ",
    r"\Pi": "Π",
    r"\Sigma": "Σ",
    r"\Upsilon": "Υ",
    r"\Phi": "Φ",
    r"\Psi": "Ψ",
    r"\Omega": "Ω",
    # Operators & Relations
    r"\sum": "∑",
    r"\prod": "∏",
    r"\int": "∫",
    r"\approx": "≈",
    r"\neq": "≠",
    r"\le": "≤",
    r"\leq": "≤",
    r"\ge": "≥",
    r"\geq": "≥",
    r"\times": "×",
    r"\cdot": "·",
    r"\div": "÷",
    r"\pm": "±",
    r"\infty": "∞",
    r"\to": "→",
    r"\rightarrow": "→",
    r"\leftarrow": "←",
    r"\Rightarrow": "⇒",
    r"\Leftarrow": "⇐",
    r"\leftrightarrow": "↔",
    r"\Leftrightarrow": "⇔",
    r"\in": "∈",
    r"\notin": "∉",
    r"\subset": "⊂",
    r"\supset": "⊃",
    r"\subseteq": "⊆",
    r"\supseteq": "⊇",
    r"\cap": "∩",
    r"\cup": "∪",
    r"\forall": "∀",
    r"\exists": "∃",
    r"\nabla": "∇",
    r"\partial": "∂",
    r"\empty": "∅",
    r"\emptyset": "∅",
    r"\sqrt": "√",
    # Logic and set operations
    r"\land": "∧",
    r"\wedge": "∧",
    r"\lor": "∨",
    r"\vee": "∨",
    r"\lnot": "¬",
    r"\neg": "¬",
    r"\setminus": "∖",
    # Arrows and equivalence
    r"\iff": "⇔",
    r"\equiv": "≡",
    r"\sim": "~",
    r"\simeq": "≃",
    r"\cong": "≅",
    r"\propto": "∝",
    r"\mapsto": "↦",
    r"\longrightarrow": "⟶",
    r"\longleftarrow": "⟵",
    r"\uparrow": "↑",
    r"\downarrow": "↓",
    r"\Uparrow": "⇑",
    r"\Downarrow": "⇓",
    # Geometry and dots
    r"\dots": "…",
    r"\cdots": "…",
    r"\ldots": "…",
    r"\angle": "∠",
    r"\perp": "⊥",
    r"\parallel": "∥",
    r"\triangle": "△",
    r"\degree": "°",
    r"\hbar": "ℏ",
    r"\ell": "ℓ",
    r"\aleph": "ℵ",
    r"\langle": "⟨",
    r"\rangle": "⟩",
    r"\lfloor": "⌊",
    r"\rfloor": "⌋",
    r"\lceil": "⌈",
    r"\rceil": "⌉",
    r"\bullet": "•",
    r"\circ": "∘",
    r"\star": "⋆",
    r"\ast": "∗",
    r"\oplus": "⊕",
    r"\otimes": "⊗",
    r"\mp": "∓",
    r"\ll": "≪",
    r"\gg": "≫",
}

SUPERSCRIPT_MAP = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "=": "⁼",
    "(": "⁽",
    ")": "⁾",
    "n": "ⁿ",
    "i": "ⁱ",
    "x": "ˣ",
}

SUBSCRIPT_MAP = {
    "0": "₀",
    "1": "₁",
    "2": "₂",
    "3": "₃",
    "4": "₄",
    "5": "₅",
    "6": "₆",
    "7": "₇",
    "8": "₈",
    "9": "₉",
    "+": "₊",
    "-": "₋",
    "=": "₌",
    "(": "₍",
    ")": "₎",
    "a": "ₐ",
    "e": "ₑ",
    "h": "ₕ",
    "i": "ᵢ",
    "j": "ⱼ",
    "k": "ₖ",
    "l": "ₗ",
    "m": "ₘ",
    "n": "ₙ",
    "o": "ₒ",
    "p": "ₚ",
    "r": "ᵣ",
    "s": "ₛ",
    "t": "ₜ",
    "u": "ᵤ",
    "v": "ᵥ",
    "x": "ₓ",
}

BLACKBOARD_MAP = {
    "A": "𝔸",
    "B": "𝔹",
    "C": "ℂ",
    "D": "𝔻",
    "E": "𝔼",
    "F": "𝔽",
    "G": "𝔾",
    "H": "ℍ",
    "I": "𝕀",
    "J": "𝕁",
    "K": "𝕂",
    "L": "𝕃",
    "M": "𝕄",
    "N": "ℕ",
    "O": "𝕆",
    "P": "ℙ",
    "Q": "ℚ",
    "R": "ℝ",
    "S": "𝕊",
    "T": "𝕋",
    "U": "𝕌",
    "V": "𝕍",
    "W": "𝕎",
    "X": "𝕏",
    "Y": "𝕐",
    "Z": "ℤ",
    "k": "𝕜",
}

CALLIGRAPHIC_MAP = {
    "A": "𝒜",
    "B": "ℬ",
    "C": "𝒞",
    "D": "𝒟",
    "E": "ℰ",
    "F": "ℱ",
    "G": "𝒢",
    "H": "ℋ",
    "I": "ℐ",
    "J": "𝒥",
    "K": "𝒦",
    "L": "ℒ",
    "M": "ℳ",
    "N": "𝒩",
    "O": "𝒪",
    "P": "𝒫",
    "Q": "𝒬",
    "R": "ℛ",
    "S": "𝒮",
    "T": "𝒯",
    "U": "𝒰",
    "V": "𝒱",
    "W": "𝒲",
    "X": "𝒳",
    "Y": "𝒴",
    "Z": "𝒵",
}


def _to_superscript(text: str) -> str | None:
    res = []
    for c in text:
        if c in SUPERSCRIPT_MAP:
            res.append(SUPERSCRIPT_MAP[c])
        else:
            return None
    return "".join(res)


def _to_subscript(text: str) -> str | None:
    res = []
    for c in text:
        if c in SUBSCRIPT_MAP:
            res.append(SUBSCRIPT_MAP[c])
        else:
            return None
    return "".join(res)


def _to_blackboard(text: str) -> str:
    """Convert letters to Unicode blackboard bold symbols."""
    return "".join(BLACKBOARD_MAP.get(c, c) for c in text)


def _to_calligraphic(text: str) -> str:
    """Convert letters to Unicode calligraphic/script symbols."""
    return "".join(CALLIGRAPHIC_MAP.get(c, c) for c in text)


def _clean_latex_expression(expr: str) -> str:
    expr = expr.strip()
    if not expr:
        return ""

    # 1. Fractions: \frac{num}{den} -> (num)/(den)
    prev = ""
    while prev != expr:
        prev = expr
        expr = re.sub(r"\\frac\s*{(.*?)}\s*{(.*?)}", r"(\1)/(\2)", expr)

    # 2. Square roots: \sqrt{expr} -> √(expr), \sqrt[n]{expr} -> ⁿ√(expr)
    prev = ""
    while prev != expr:
        prev = expr
        expr = re.sub(
            r"\\sqrt\s*\[(.*?)\]\s*{(.*?)}",
            lambda m: f"{_to_superscript(m.group(1)) or f'({m.group(1)})'}√({m.group(2)})",
            expr,
        )
        expr = re.sub(r"\\sqrt\s*{(.*?)}", r"√(\1)", expr)

    # 3. Superscripts and Subscripts
    expr = re.sub(
        r"\^{(.*?)}",
        lambda m: _to_superscript(content := m.group(1)) or f"^({content})",
        expr,
    )
    expr = re.sub(
        r"_{(.*?)}",
        lambda m: _to_subscript(content := m.group(1)) or f"_({content})",
        expr,
    )

    expr = re.sub(
        r"\^([a-zA-Z0-9+-=])",
        lambda m: _to_superscript(m.group(1)) or f"^({m.group(1)})",
        expr,
    )
    expr = re.sub(
        r"_([a-zA-Z0-9+-=])",
        lambda m: _to_subscript(m.group(1)) or f"_({m.group(1)})",
        expr,
    )

    # 4. Remove environments and delimiter sizing commands (\left, \right, \big, etc.)
    expr = re.sub(r"\\begin{[a-zA-Z]*?}", "", expr)
    expr = re.sub(r"\\end{[a-zA-Z]*?}", "", expr)
    expr = re.sub(r"\\(?:left|right)\.", "", expr)
    expr = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b\s*", "", expr)

    # 5. Remove common LaTeX formatting commands and font styles
    expr = re.sub(
        r"\\mathbb\s*(?:{([^{}]*)}|([a-zA-Z]))",
        lambda m: _to_blackboard(m.group(1) or m.group(2)),
        expr,
    )
    expr = re.sub(
        r"\\(?:mathcal|mathscr)\s*(?:{([^{}]*)}|([a-zA-Z]))",
        lambda m: _to_calligraphic(m.group(1) or m.group(2)),
        expr,
    )
    expr = re.sub(r"\\(?:mathbf|textbf)\s*{(.*?)}", r"**\1**", expr)
    expr = re.sub(r"\\(?:mathit|textit)\s*{(.*?)}", r"*\1*", expr)
    expr = re.sub(r"\\texttt\s*{(.*?)}", r"`\1`", expr)
    expr = re.sub(
        r"\\(?:mathrm|text|textnormal|operatorname)\s*{(.*?)}", r"\1", expr
    )
    expr = re.sub(r"\\label\s*{(.*?)}", "", expr)

    # 6. Replace LaTeX symbols (using word boundary check to prevent partial command matching)
    sorted_symbols = sorted(LATEX_SYMBOL_MAP.keys(), key=len, reverse=True)
    for sym in sorted_symbols:
        expr = re.sub(re.escape(sym) + r"(?![a-zA-Z])", LATEX_SYMBOL_MAP[sym], expr)

    # 7. Clean up remaining backslashes
    expr = re.sub(r"\\([\,>\s])", r"\1", expr)
    expr = re.sub(r"\\([{}])", r"\1", expr)

    expr = re.sub(r"\s+", " ", expr)

    return expr.strip()


def _clean_latex_inline(expr: str) -> str:
    return _clean_latex_expression(expr)


def _clean_latex_block(expr: str) -> str:
    cleaned = _clean_latex_expression(expr)
    lines = [f"> {line.strip()}" for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""
    return "\n" + "\n".join(lines) + "\n"


def _clean_latex_outside_code_block(text: str) -> str:
    # Replace block math \[...\]
    text = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: _clean_latex_block(m.group(1)),
        text,
        flags=re.DOTALL,
    )

    # Replace block math $$...$$
    text = re.sub(
        r"\$\$(.*?)\$\$",
        lambda m: _clean_latex_block(m.group(1)),
        text,
        flags=re.DOTALL,
    )

    # Replace inline math \(...\)
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: _clean_latex_inline(m.group(1)),
        text,
    )

    # Replace inline math $...$
    text = re.sub(
        r"\$(?!\s)(.*?)(?<!\s)\$",
        lambda m: _clean_latex_inline(m.group(1)),
        text,
    )

    return text


def clean_latex(text: str) -> str:
    """Replace LaTeX formulas with plain text or rich text symbols for readability.

    Args:
        text: The input text containing LaTeX formulas.

    Returns:
        Text with LaTeX formulas replaced by readable unicode representations.
    """
    if not text:
        return text

    parts = text.split("```")
    for i in range(len(parts)):
        if i % 2 == 0:  # Even index means outside code block
            parts[i] = _clean_latex_outside_code_block(parts[i])

    return "```".join(parts)


def extract_grep_snippet(text: str, query: str, window: int = 70) -> str:
    """Extract a snippet of text around the first occurrence of query (case-insensitive).

    If the query is not found, returns the start of the text.
    """
    if not text:
        return ""

    text_lower = text.lower()
    query_lower = query.lower()

    idx = text_lower.find(query_lower)
    if idx == -1:
        # Fallback to start if not found
        if len(text) > window * 2:
            return text[: window * 2].strip().replace("\n", " ") + "..."
        return text.strip().replace("\n", " ")

    start = max(0, idx - window)
    end = min(len(text), idx + len(query) + window)

    snippet = text[start:end]

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""

    return prefix + snippet.strip().replace("\n", " ") + suffix


def chunk_message_text(text: str, threshold: int = 80) -> list[str]:
    """Splits conversational message text into chunks based on sentence boundaries and newlines.

    Accumulates sentences/lines until the character count exceeds threshold.

    Args:
        text: Input string.
        threshold: Character count limit to start a new chunk.

    Returns:
        List of chunks as strings.
    """
    if not text:
        return []

    atoms = []
    raw_lines = text.splitlines(keepends=True)
    for line in raw_lines:
        if not line:
            continue
        splits = re.split(r"(?<=[。！？.!?;])", line)
        for s in splits:
            if s:
                atoms.append(s)

    chunks = []
    current_chunk = []
    current_len = 0

    for atom in atoms:
        atom_len = len(atom)
        if current_len + atom_len > threshold and current_chunk:
            chunks.append("".join(current_chunk).strip())
            current_chunk = [atom]
            current_len = atom_len
        else:
            current_chunk.append(atom)
            current_len += atom_len

    if current_chunk:
        chunks.append("".join(current_chunk).strip())

    return [c for c in chunks if c]


def parse_search_keywords(query: str) -> list[str]:
    """Parse a search query into distinct keyword phrases supporting OR and quoted strings.

    Supports:
    - Double quotes for exact phrases with spaces: `"exact phrase"` -> `'exact phrase'`
    - Whitespace separation: `foo bar` -> `['foo', 'bar']` (default OR)
    - Explicit OR operators: `foo OR bar or baz | qux` -> `['foo', 'bar', 'baz', 'qux']`
    - Case-insensitivity for operators (OR, or, Or, oR, |)
    - Stripping empty tokens and deduplicating while preserving order.

    Args:
        query: Raw search query string.

    Returns:
        List of non-empty search keyword strings.
    """
    if not query:
        return []

    # Pattern matches either a double-quoted phrase or a sequence of non-whitespace non-quote characters
    pattern = re.compile(r'"([^"]+)"|(\S+)')
    tokens: list[str] = []
    or_operators = {"or", "|"}

    for match in pattern.finditer(query):
        quoted, unquoted = match.groups()
        if quoted is not None:
            cleaned = quoted.strip()
            if cleaned:
                tokens.append(cleaned)
        elif unquoted is not None:
            # Check if this token is an explicit OR operator (or contains '|' like a|b)
            if unquoted.lower() in or_operators:
                continue
            if "|" in unquoted:
                sub_tokens = [s.strip() for s in unquoted.split("|") if s.strip()]
                for st in sub_tokens:
                    if st.lower() not in or_operators and st:
                        tokens.append(st)
            else:
                tokens.append(unquoted)

    # Deduplicate while preserving order, case-insensitive comparison
    seen = set()
    result = []
    for t in tokens:
        t_norm = t.lower()
        if t_norm not in seen:
            seen.add(t_norm)
            result.append(t)

    return result


_INJECTED_XML_BLOCKS_RE = re.compile(
    r"<(?:instructions|memory_pinned\b[^>]*|recent_sessions\b[^>]*|context\b[^>]*|facts|memory|"
    r"background_context\b[^>]*|relevant_historical_context)>.*?"
    r"</(?:instructions|memory_pinned|recent_sessions|context|facts|memory|"
    r"background_context|relevant_historical_context)>\s*",
    re.DOTALL,
)
_CURRENT_MSG_TAG_RE = re.compile(r"</?current_message\b[^>]*>\s*")
_UI_FENCED_BLOCK_RE = re.compile(r"^[ \t]*```ui[ \t]*\r?\n.*?^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
_LEGACY_QUESTION_BLOCK_RE = re.compile(r"\[question:\s*[^\]]+\]")

_FURIGANA_RE = re.compile(
    r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3005-\u3007]+)"
    r"\s*[（(][\u3040-\u309f\u30a0-\u30ffー・\s]+[）)]"
)

_CJK_CHAR_RANGES = r"\u3005-\u3007\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_FTS_SCAN_RE = re.compile(f"([{_CJK_CHAR_RANGES}]+)|([a-zA-Z0-9_]+)")
_FTS_RESERVED_KEYWORDS = frozenset({"and", "or", "not", "near"})


def strip_injected_blocks(text: str) -> str:
    """Strip system-injected XML wrappers and interactive UI blocks from message text.

    Args:
        text: Raw message text potentially containing XML context wrappers or UI blocks.

    Returns:
        Cleaned conversational text.
    """
    if not text:
        return ""
    cleaned = _INJECTED_XML_BLOCKS_RE.sub("", text)
    cleaned = _CURRENT_MSG_TAG_RE.sub("", cleaned)
    cleaned = _UI_FENCED_BLOCK_RE.sub("", cleaned)
    cleaned = _LEGACY_QUESTION_BLOCK_RE.sub("", cleaned)
    return cleaned.strip()


def strip_furigana(text: str) -> str:
    """Strip kana readings in parentheses immediately following Kanji (`漢字(かな)` -> `漢字`).

    Args:
        text: Input string possibly containing Japanese furigana annotations.

    Returns:
        Text with furigana parentheticals removed.
    """
    if not text:
        return ""
    return _FURIGANA_RE.sub(r"\1", text)


def _tokenize_segment_for_index(segment: str) -> list[str]:
    """Emit index tokens for a single cleaned text segment."""
    tokens: list[str] = []
    for match in _FTS_SCAN_RE.finditer(segment):
        cjk_run, ascii_word = match.groups()
        if ascii_word is not None:
            tokens.append(ascii_word.lower())
        elif cjk_run is not None:
            n = len(cjk_run)
            if n == 1:
                tokens.append(cjk_run)
            else:
                for i in range(n - 1):
                    tokens.append(cjk_run[i : i + 2])
                tokens.append(cjk_run[-1])
    return tokens


def fts_tokenize(text: str, *, for_query: bool = False) -> str:
    """Tokenize CJK and ASCII text for SQLite FTS5 (`unicode61`) indexing or querying.

    Index mode (`for_query=False`):
      - Strips injected XML blocks and UI blocks.
      - Appends a furigana-stripped copy (`漢字(かな)` -> `漢字`) when furigana is present so both
        kana readings and contiguous Kanji bigrams are indexed.
      - For CJK runs of length `n >= 2`, emits all overlapping bigrams plus the trailing unigram
        `c_{n-1}` (so single-character prefix queries `c*` match final characters as well).
      - Isolated single CJK characters emit the unigram; ASCII words are lower-cased.

    Query mode (`for_query=True`):
      - Strips injected blocks and furigana, discarding punctuation/quotes safely.
      - CJK runs `>= 2` become adjacent-bigram FTS5 phrases (`"东京 京出 出差"`).
      - Isolated single CJK characters become FTS5 prefix queries (`猫*`).
      - ASCII words are lower-cased (quoting FTS5 reserved keywords like `not`/`and`/`or`/`near`).

    Args:
        text: Raw document or search query string.
        for_query: True to format as a safe FTS5 MATCH expression; False to format for indexing.

    Returns:
        Space-delimited token string (or FTS5 query expression).
    """
    cleaned = strip_injected_blocks(text)
    if not cleaned:
        return ""

    if not for_query:
        tokens = _tokenize_segment_for_index(cleaned)
        furi_stripped = strip_furigana(cleaned)
        if furi_stripped != cleaned:
            tokens.extend(_tokenize_segment_for_index(furi_stripped))
        return " ".join(tokens)

    query_source = strip_furigana(cleaned)
    parts: list[str] = []
    for match in _FTS_SCAN_RE.finditer(query_source):
        cjk_run, ascii_word = match.groups()
        if ascii_word is not None:
            lower_word = ascii_word.lower()
            if lower_word in _FTS_RESERVED_KEYWORDS:
                parts.append(f'"{lower_word}"')
            else:
                parts.append(lower_word)
        elif cjk_run is not None:
            n = len(cjk_run)
            if n == 1:
                parts.append(f"{cjk_run}*")
            else:
                bigrams = " ".join(cjk_run[i : i + 2] for i in range(n - 1))
                parts.append(f'"{bigrams}"')
    return " ".join(parts)


