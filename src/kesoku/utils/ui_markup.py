"""Structural parsing helpers for interactive UI markup in assistant replies.

Supported markup (platform-neutral; adapters decide how to render it):

* A fenced ```ui block containing YAML::

      ```ui
      type: select          # select | multiselect
      prompt: Which one?
      options:
        - First
        - Second [note]
      max: 2                # multiselect only, defaults to len(options)
      layout: cards         # optional presentation hint for rich clients: cards | list
      ```

  Options of both `select` and `multiselect` may also be mappings
  `{value?, name?, label?, subtitle?, desc?, avatar?, group?, badge?, badge_tone?, mutex_group?}`; the canonical
  answer string is `value`, else `name（subtitle）`, else `name`/`label`. `group` labels a section (in `multiselect`,
  options sharing a `group` are mutually exclusive). `badge` is a short tag shown before the label, `badge_tone`
  (`accent|warn|danger|primary|muted`) a color hint, and `mutex_group` (alias `mutex`) a mutual-exclusion key that
  works across `group` sections in `multiselect`. Their metadata is exposed as `UiQuestion.option_items` for rich
  clients while `options` stays a plain `list[str]`; `UiQuestion.display_labels()` gives text-only platforms
  `[badge] name — subtitle` labels.
  Unquoted option-field scalars are kept verbatim (`subtitle: [cost] $40`, `name: *bold*`, `subtitle: a #1`,
  flow `{name: a, subtitle: risk: x}`).

* `<details><summary>TITLE</summary>BODY</details>` collapsible sections.

Multiselect answers are posted back as a single user message `选择：A；B；C` (see `format_multi_selection`).
"""

import json
import re
from dataclasses import dataclass
from typing import Any

import yaml

from kesoku.constants import MessageRole, MessageType
from kesoku.logger import setup_logger
from kesoku.utils.text import normalize_html_br

logger = setup_logger(__name__)

UI_TYPE_SELECT = "select"
UI_TYPE_MULTISELECT = "multiselect"
UI_TYPES = (UI_TYPE_SELECT, UI_TYPE_MULTISELECT)
UI_LAYOUTS = ("cards", "list", "shop")
# Recognized keys of a structured option mapping (any other key means an accidental YAML mapping).
_OPTION_ITEM_KEYS = frozenset(
    {
        "value",
        "name",
        "label",
        "subtitle",
        "desc",
        "avatar",
        "group",
        "badge",
        "badge_tone",
        "mutex_group",
        "mutex",
        "sticky",
    }
)
# Valid boolean text tokens for optional `sticky` option flag.
_STICKY_TRUE_VALUES = frozenset({"true", "1", "yes"})
_STICKY_FALSE_VALUES = frozenset({"false", "0", "no"})
# Recognized `badge_tone` values (presentation hints; unknown tones are silently dropped).
_BADGE_TONES = frozenset({"accent", "warn", "danger", "primary", "muted"})

MULTI_SELECT_PREFIX = "选择："
MULTI_SELECT_SEPARATOR = "；"

# Fenced ```ui block: opening fence line, body, closing fence line (structural parsing only).
UI_BLOCK_RE = re.compile(r"^[ \t]*```ui[ \t]*\r?\n(?P<body>.*?)^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
# `<details>` with a leading `<summary>` (attributes such as `open` are tolerated).
DETAILS_RE = re.compile(
    r"<details(?:\s[^>]*)?>\s*<summary>(?P<title>.*?)</summary>(?P<body>.*?)</details>",
    re.DOTALL | re.IGNORECASE,
)

# Lenient fallback parsing of a YAML-ish body: top-level `key: value` lines and `- item` list lines.
_TOP_KEY_RE = re.compile(r"^(?P<key>[A-Za-z_]+)\s*:\s*(?P<value>.*)$")
_SCALAR_FIELD_RE = re.compile(
    r"^(?P<prefix>[ \t]*(?:-[ \t]+)?"
    r"(?P<key>prompt|value|name|label|subtitle|desc|group|badge_tone|badge|mutex_group|mutex|sticky)[ \t]*:[ \t]*)"
    r"(?P<value>.+?)[ \t]*$",
    re.IGNORECASE,
)
_FILE_WRAPPER_RE = re.compile(r"^\[file:\s*(.+?)\s*\]$")
_LIST_ITEM_RE = re.compile(r"^\s+-\s*(?P<item>.*)$|^-(?:\s+(?P<item0>.*))?$")
# Any `key: value` line (optionally a `- ` list item) of a ui body, used to track block-scalar context.
_ANY_FIELD_RE = re.compile(
    r"^(?P<lead>[ \t]*(?:-[ \t]+)?)(?P<key>[A-Za-z_][\w-]*)[ \t]*:(?:[ \t]+(?P<value>.*?))?[ \t]*$"
)
# A valid YAML block-scalar header (`|`, `>-`, `|2`, `>+1`, `|1-`, ...), optionally followed by a comment.
_BLOCK_SCALAR_HEADER_RE = re.compile(r"^[|>](?:[1-9][-+]?|[-+][1-9]?)?(?:[ \t]+#.*)?$")
# Characters/prefixes that change the meaning of a plain YAML scalar when they start it.
_YAML_INDICATOR_STARTS = ("[", "{", "*", "&", "!", "%", "@", "`", "|", ">", "#", ",", "- ", "? ", ": ")
_YAML_INDICATOR_ONLY = frozenset({"-", "?", ":", "~"})
# Plain scalars YAML would resolve to booleans / null instead of text (YAML 1.1, as used by PyYAML).
_YAML_NON_TEXT_WORDS = frozenset({"yes", "no", "true", "false", "on", "off", "y", "n", "null"})
# Option fields whose unquoted scalars are quoted by the pre-pass (keys of `_SCALAR_FIELD_RE` minus `prompt`).
_OPTION_SCALAR_KEYS = frozenset(
    {"value", "name", "label", "subtitle", "desc", "group", "badge", "badge_tone", "mutex_group", "mutex", "sticky"}
)
# Lenient parsing of structured options: a `- {key: v, ...}` flow item and a `key: v` field line.
_OPTION_KEY_ALT = r"value|name|label|subtitle|desc|avatar|group|badge_tone|badge|mutex_group|mutex|sticky"
_FLOW_OPTION_SPLIT_RE = re.compile(rf",\s*(?=(?:{_OPTION_KEY_ALT})\s*:)", re.IGNORECASE)
_OPTION_FIELD_LINE_RE = re.compile(
    rf"^(?P<key>{_OPTION_KEY_ALT})[ \t]*:(?:[ \t]+(?P<value>.*?))?[ \t]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class UiQuestion:
    """A validated interactive question parsed from a ```ui block."""

    prompt: str
    options: list[str]
    multi: bool
    max: int
    # Optional presentation hint (`"cards"` | `"list"`) for rich clients; plain adapters ignore it.
    layout: str | None = None
    # Optional per-option metadata `{value, name?, subtitle?, avatar?, group?, badge?, badge_tone?, mutex_group?}`
    # aligned with `options` (rich clients only); structured options are accepted for both `select` and `multiselect`.
    option_items: tuple[dict[str, str], ...] = ()

    def display_labels(self) -> list[str]:
        """Return per-option text labels for platforms that print choices as plain text.

        Each label is `name — subtitle` (or `name`) when the option item has a name/subtitle, else the canonical
        value; an option `badge` is prefixed as `[badge] `. Returns `[]` when the labels would be identical to
        `options` (plain questions), so callers can keep using `options` unchanged.
        """
        if not self.option_items or len(self.option_items) != len(self.options):
            return []
        labels: list[str] = []
        for option, item in zip(self.options, self.option_items):
            name = str(item.get("name") or "").strip()
            subtitle = str(item.get("subtitle") or "").strip()
            badge = str(item.get("badge") or "").strip()
            head = name or option
            if badge:
                head = f"[{badge}] {head}"
            labels.append(f"{head} — {subtitle}" if subtitle else head)
        return [] if labels == list(self.options) else labels

    def to_segment(self, rich: bool = False) -> dict[str, Any]:
        """Convert to the gateway question segment shape.

        Args:
            rich: When True, also include the optional `layout` / `option_items` presentation metadata. When False,
                structured questions whose display labels differ from their values add `choice_labels` for
                text-only rendering (plain questions keep exactly the base shape).
        """
        seg: dict[str, Any] = {
            "type": "question",
            "question": self.prompt,
            "choices": list(self.options),
            "multi": self.multi,
            "max": self.max,
        }
        if rich:
            if self.layout:
                seg["layout"] = self.layout
            if self.option_items:
                seg["option_items"] = [dict(item) for item in self.option_items]
        else:
            labels = self.display_labels()
            if labels:
                seg["choice_labels"] = labels
        return seg


def _is_quoted_scalar(value: str) -> bool:
    """Whether value is exactly one YAML quoted scalar (single-quoted with `''` escapes, or double-quoted)."""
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


def _strip_quotes(value: str) -> str:
    """Remove one pair of surrounding quotes when the scalar is a single quoted scalar (unescaping it)."""
    value = value.strip()
    if not _is_quoted_scalar(value):
        return value
    if value[0] == "'":
        return value[1:-1].replace("''", "'")
    try:
        decoded = json.loads(value)
    except ValueError:
        return value[1:-1].replace('\\"', '"')
    return decoded if isinstance(decoded, str) else value[1:-1]


def _indent_of(line: str) -> int:
    """Return the number of leading spaces/tabs of a line."""
    return len(line) - len(line.lstrip(" \t"))


def _lenient_flow_option(item: str) -> dict[str, str] | None:
    """Parse a `{key: v, key: v}` flow option whose first key is a recognized option key (values verbatim).

    Values are split only before a recognized `key:` so commas and colons inside values are kept; one pair of
    surrounding quotes is stripped and ` #` is never treated as a comment.
    """
    text = item.strip()
    if len(text) < 2 or text[0] != "{" or text[-1] != "}":
        return None
    inner = text[1:-1].strip()
    out: dict[str, str] = {}
    for part in _FLOW_OPTION_SPLIT_RE.split(inner):
        match = _OPTION_FIELD_LINE_RE.match(part.strip())
        if not match:
            return None
        out[match.group("key").lower()] = _strip_quotes(match.group("value") or "")
    return out or None


def _lenient_parse(body: str) -> dict[str, Any]:
    """Parse a YAML-ish ui body line by line, keeping option items verbatim.

    Used when strict YAML fails (e.g. `: ` inside the prompt) or yields non-string options
    (e.g. an option starting with `[`). Inside `options:`, structured items are recognized structurally:
    a `- {key: v, ...}` flow item whose first key is a recognized option key, or a `- key: v` item (recognized
    key, or a bare `-` line) extended by following deeper-indented `key: v` lines. A `|`/`>` header (option field
    or top-level key) collects the deeper indented lines as a block scalar; with no such lines the header text is
    kept verbatim. Anything else stays a verbatim string item (`- Note: text`).
    """
    data: dict[str, Any] = {}
    current_list_key: str | None = None
    current_item: dict[str, str] | None = None
    item_indent = 0
    # Open block scalar: (target mapping, key, raw header, key indent, collected lines).
    block: tuple[dict[str, Any], str, str, int, list[str]] | None = None

    def _close_block() -> None:
        nonlocal block
        if block is not None:
            target, key, header, _, lines = block
            if lines:
                joiner = "\n" if header[0] == "|" else " "
                target[key] = joiner.join(line.strip() for line in lines).strip()
            else:
                target[key] = header
        block = None

    def _field_into(item: dict[str, str], field: re.Match[str], key_indent: int) -> None:
        nonlocal block
        key = field.group("key").lower()
        value = field.group("value") or ""
        if _BLOCK_SCALAR_HEADER_RE.match(value):
            block = (item, key, value, key_indent, [])
        else:
            item[key] = _strip_quotes(value)

    for raw_line in body.splitlines():
        line = raw_line.rstrip()
        if block is not None:
            if not line.strip() or _indent_of(line) > block[3]:
                if line.strip():
                    block[4].append(line)
                continue
            _close_block()
        if not line.strip():
            continue
        item_match = _LIST_ITEM_RE.match(line)
        if item_match and current_list_key:
            item = item_match.group("item") if item_match.group("item") is not None else item_match.group("item0")
            item = item or ""
            current_item = None
            if current_list_key == "options":
                flow = _lenient_flow_option(item)
                field = _OPTION_FIELD_LINE_RE.match(item.strip())
                if flow is not None:
                    data.setdefault(current_list_key, []).append(flow)
                    continue
                if field is not None or not item.strip():
                    # `- key: v` starts a mapping; a bare `-` starts one filled by the following field lines.
                    current_item = {}
                    item_indent = _indent_of(line)
                    data.setdefault(current_list_key, []).append(current_item)
                    if field is not None:
                        _field_into(current_item, field, len(line) - len(item.lstrip()))
                    continue
            data.setdefault(current_list_key, []).append(_strip_quotes(item))
            continue
        if current_item is not None and _indent_of(line) > item_indent:
            field = _OPTION_FIELD_LINE_RE.match(line.strip())
            if field is not None:
                _field_into(current_item, field, _indent_of(line))
            continue
        key_match = _TOP_KEY_RE.match(line)
        if key_match:
            current_item = None
            key = key_match.group("key").lower()
            raw_value = key_match.group("value").strip()
            if _BLOCK_SCALAR_HEADER_RE.match(raw_value):
                current_list_key = None
                block = (data, key, raw_value.split(" #", 1)[0].strip(), 0, [])
                continue
            value = raw_value.split(" #", 1)[0].strip()
            if value:
                if key == "options" and value.startswith("[") and value.endswith("]"):
                    # Inline flow list: split items verbatim on commas.
                    data[key] = [_strip_quotes(v) for v in value[1:-1].split(",")]
                else:
                    data[key] = _strip_quotes(value)
                current_list_key = None
            else:
                current_list_key = key
                data[key] = []
    _close_block()
    return data


def _is_text_scalar(value: Any) -> bool:
    """Whether a YAML-loaded value is a str/int/float (bools, dates, lists and mappings are not)."""
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _strict_parse(body: str) -> dict[str, Any] | None:
    """Parse the ui body with YAML; returns None when it is not a mapping with string options."""
    try:
        data = yaml.safe_load(body)
    except yaml.YAMLError:
        return None
    if not isinstance(data, dict):
        return None
    lowered = {str(k).lower(): v for k, v in data.items()}
    is_shop_layout = isinstance(lowered.get("layout"), str) and lowered["layout"].strip().lower() == "shop"
    options = lowered.get("options")
    if options is None and is_shop_layout:
        options = []
    elif not isinstance(options, list):
        return None
    if any(isinstance(o, dict) for o in options):
        # Structured option items: accept dicts mixed with plain scalars (numbers are stringified). A dict with
        # unknown keys is an accidental YAML mapping (e.g. `- Beta [file: x]`), so fall back to lenient parsing.
        for o in options:
            if isinstance(o, dict):
                keys = {str(k).lower() for k in o}
                if not keys or not keys <= _OPTION_ITEM_KEYS:
                    return None
                # A field YAML resolved to a list/mapping/bool/date (e.g. `name: [tag]`, `name: Yes`) would be
                # silently dropped; the lenient parser keeps such text verbatim instead (`sticky` allows bool).
                if any(
                    v is not None
                    and not (str(k).lower() == "sticky" and isinstance(v, bool))
                    and not _is_text_scalar(v)
                    for k, v in o.items()
                ):
                    return None
            elif not _is_text_scalar(o):
                return None
    elif not all(isinstance(o, str) for o in options):
        return None
    prompt = lowered.get("prompt")
    if not isinstance(prompt, str) and not (is_shop_layout and prompt is None):
        return None
    return lowered


def _strip_file_wrapper(value: str) -> str:
    """Strip an optional `[file: ...]` wrapper from a media reference."""
    value = value.strip()
    match = _FILE_WRAPPER_RE.match(value)
    return match.group(1).strip() if match else value


def _normalize_option_dict(item: dict[Any, Any]) -> dict[str, str] | None:
    """Normalize a structured option `{value?, name?, label?, subtitle?, desc?, avatar?, group?, badge?, ...}`.

    Returns `{value, name?, subtitle?, avatar?, group?, badge?, badge_tone?, mutex_group?}` where `value` is the
    canonical answer string posted back when the option is picked, or None when no usable value can be derived.
    `badge_tone` is kept only when it is one of `_BADGE_TONES` (unknown tones are dropped); `mutex` is an alias of
    `mutex_group`.
    """
    lowered = {str(k).lower(): v for k, v in item.items()}

    def _field(*keys: str) -> str:
        for key in keys:
            raw = lowered.get(key)
            if isinstance(raw, (str, int, float)) and not isinstance(raw, bool) and str(raw).strip():
                return str(raw).strip()
        return ""

    value = _field("value")
    name = _field("name", "label")
    subtitle = _field("subtitle", "desc")
    avatar = _strip_file_wrapper(_field("avatar"))
    group = _field("group")
    badge = _field("badge")
    badge_tone = _field("badge_tone").lower()
    mutex_group = _field("mutex_group", "mutex")
    raw_sticky = lowered.get("sticky")
    sticky_val = ""
    if isinstance(raw_sticky, bool):
        sticky_val = "true" if raw_sticky else "false"
    elif isinstance(raw_sticky, (str, int, float)):
        norm_sticky = str(raw_sticky).strip().lower()
        if norm_sticky in _STICKY_TRUE_VALUES:
            sticky_val = "true"
        elif norm_sticky in _STICKY_FALSE_VALUES:
            sticky_val = "false"
    if not value:
        value = f"{name}（{subtitle}）" if name and subtitle else name
    if not value:
        return None
    out: dict[str, str] = {"value": value}
    if name:
        out["name"] = name
    if subtitle:
        out["subtitle"] = subtitle
    if avatar:
        out["avatar"] = avatar
    if group:
        out["group"] = group
    if badge:
        out["badge"] = badge
    if badge_tone in _BADGE_TONES:
        out["badge_tone"] = badge_tone
    if mutex_group:
        out["mutex_group"] = mutex_group
    if sticky_val:
        out["sticky"] = sticky_val
    return out


def _normalize_options(raw_options: list[Any]) -> tuple[list[str], tuple[dict[str, str], ...]]:
    """Split raw options into canonical answer strings and (when any option is structured) aligned metadata.

    Plain scalar options produce `{value}` metadata entries only when at least one structured option is
    present, so `option_items` is either empty or aligned 1:1 with the returned options.
    """
    options: list[str] = []
    items: list[dict[str, str]] = []
    structured = False
    for raw in raw_options:
        if isinstance(raw, dict):
            norm = _normalize_option_dict(raw)
            if norm is None:
                continue
            structured = True
            options.append(norm["value"])
            items.append(norm)
        elif isinstance(raw, (str, int, float)) and not isinstance(raw, bool):
            text = str(raw).strip()
            if text:
                options.append(text)
                items.append({"value": text})
    return options, (tuple(items) if structured else ())


def _validate(data: dict[str, Any]) -> UiQuestion | None:
    """Validate parsed fields and build a UiQuestion (None when required fields are missing or invalid)."""
    raw_type = data.get("type")
    ui_type = str(raw_type).strip().lower() if raw_type is not None else ""
    if not ui_type:
        ui_type = UI_TYPE_SELECT
    elif ui_type not in UI_TYPES:
        return None
    raw_layout = data.get("layout")
    layout = str(raw_layout).strip().lower() if isinstance(raw_layout, str) else ""
    layout_value = layout if layout in UI_LAYOUTS else None
    is_shop_layout = layout_value == "shop"
    prompt = data.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        prompt_text = prompt.strip()
    elif is_shop_layout and (prompt is None or isinstance(prompt, str)):
        prompt_text = ""
    else:
        return None
    raw_options = data.get("options")
    if raw_options is None and is_shop_layout:
        options, option_items = [], ()
    elif isinstance(raw_options, list):
        options, option_items = _normalize_options(raw_options)
        if not options and not is_shop_layout:
            return None
    else:
        return None
    multi = ui_type == UI_TYPE_MULTISELECT
    max_choices = 1
    if multi and options:
        max_choices = len(options)
        raw_max = data.get("max")
        if raw_max is not None:
            try:
                max_choices = int(str(raw_max).strip())
            except ValueError:
                return None
            max_choices = max(1, min(max_choices, len(options)))
    return UiQuestion(
        prompt=prompt_text,
        options=options,
        multi=multi,
        max=max_choices,
        layout=layout_value,
        option_items=option_items,
    )


def _needs_option_quoting(val: str) -> bool:
    """Whether an unquoted option-field scalar would be misread (or truncated) by strict YAML.

    True for `: ` / ` #` inside, a trailing `:`, a leading YAML indicator (`[ { * & ! % @` backtick `| > # ,`,
    `- `, `? `), a lone indicator, words YAML resolves to bool/null (`Yes`, `off`, ...), and text that starts
    with a quote without being one quoted scalar (`"A" vs "B"`).
    """
    if not val:
        return False
    if val[0] in ("'", '"'):
        return not _is_quoted_scalar(val)
    return (
        ": " in val
        or " #" in val
        or "\t#" in val
        or val.endswith(":")
        or val.startswith(_YAML_INDICATOR_STARTS)
        or val in _YAML_INDICATOR_ONLY
        or val.lower() in _YAML_NON_TEXT_WORDS
    )


def _opens_block_scalar(val: str, key_indent: int, following: list[str]) -> bool:
    """Whether `val` is a valid block-scalar header whose next non-blank line is indented deeper than the key."""
    if not _BLOCK_SCALAR_HEADER_RE.match(val):
        return False
    for nxt in following:
        if nxt.strip():
            return _indent_of(nxt) > key_indent
    return False


def _quote_option_fields(body: str) -> str:
    """Pre-pass quoting unquoted block-style option-field scalars so strict YAML keeps them verbatim.

    Applies to indented or `- `-prefixed option-field lines (`_OPTION_SCALAR_KEYS`) whose scalar would be
    misread by YAML (see `_needs_option_quoting`). Real block scalars (a valid `|`/`>` header followed by deeper
    indented lines) and their lines are left untouched; a header-like value without such lines (`subtitle: >3`)
    is quoted as text. Top-level keys are never touched.
    """
    lines = body.splitlines(keepends=True)
    out_lines: list[str] = []
    block_indent: int | None = None
    for idx, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        eol = line[len(stripped) :]
        if block_indent is not None:
            if not stripped.strip() or _indent_of(stripped) > block_indent:
                out_lines.append(line)
                continue
            block_indent = None
        match = _ANY_FIELD_RE.match(stripped)
        if match:
            lead = match.group("lead")
            key = match.group("key")
            val = match.group("value") or ""
            if _opens_block_scalar(val, len(lead), lines[idx + 1 :]):
                block_indent = len(lead)
                out_lines.append(line)
                continue
            if lead and key.lower() in _OPTION_SCALAR_KEYS and (
                _needs_option_quoting(val) or _BLOCK_SCALAR_HEADER_RE.match(val)
            ):
                prefix = stripped[: match.start("value")]
                out_lines.append(prefix + json.dumps(val, ensure_ascii=False) + eol)
                continue
        out_lines.append(line)
    return "".join(out_lines)


def _quote_yaml_scalars(body: str) -> str | None:
    """Quote unquoted `prompt:` and option-field values containing `: ` so strict YAML can parse them."""
    changed = False
    out_lines: list[str] = []
    for line in body.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        eol = line[len(stripped) :]
        match = _SCALAR_FIELD_RE.match(stripped)
        if match:
            key = match.group("key").lower()
            val = match.group("value")
            is_top_prompt = key == "prompt" and not stripped.startswith((" ", "\t", "-"))
            if is_top_prompt and val and val[0] not in ("'", '"', "|", ">"):
                out_lines.append(match.group("prefix") + json.dumps(val, ensure_ascii=False) + eol)
                changed = True
                continue
            if not is_top_prompt and key != "prompt" and ": " in val and val[0] not in ("'", '"', "|", ">", "{", "["):
                out_lines.append(match.group("prefix") + json.dumps(val, ensure_ascii=False) + eol)
                changed = True
                continue
        out_lines.append(line)
    return "".join(out_lines) if changed else None


def parse_ui_block_body(body: str) -> UiQuestion | None:
    """Parse the YAML body of a ```ui block into a UiQuestion, or None if invalid.

    Option-field scalars are first quoted by an unconditional pre-pass (`_quote_option_fields`) so structured
    options survive YAML indicators, ` #` and `: ` verbatim. Strict YAML is then tried (with one retry quoting
    the top-level `prompt:`); a lenient line-based parser is used as a fallback so that plain option text
    containing brackets or colons is kept verbatim and structured items are still recognized.
    """
    prepared = _quote_option_fields(body)
    strict = _strict_parse(prepared)
    if strict is None:
        quoted = _quote_yaml_scalars(prepared)
        if quoted is not None:
            strict = _strict_parse(quoted)
    if strict is not None:
        question = _validate(strict)
        if question is not None:
            return question
    return _validate(_lenient_parse(body))


def find_first_ui_block(text: str | None) -> tuple[re.Match[str] | None, UiQuestion | None]:
    """Return the first ```ui block match in text and its parsed question (None when invalid)."""
    if not text or "```ui" not in text:
        return None, None
    match = UI_BLOCK_RE.search(text)
    if not match:
        return None, None
    return match, parse_ui_block_body(match.group("body"))


def extract_ui_options(text: str | None) -> tuple[list[str], bool]:
    """Return (options, multi) of the interactive (first) ```ui block in text, or ([], False)."""
    _, question = find_first_ui_block(text)
    if question is None:
        return [], False
    return list(question.options), question.multi


def format_multi_selection(choices: list[str]) -> str:
    """Format a multiselect answer as the single user message posted back to the agent."""
    return MULTI_SELECT_PREFIX + MULTI_SELECT_SEPARATOR.join(choices)


def _split_outside_parens(body: str, sep: str) -> list[str]:
    """Split `body` on `sep` only outside balanced `(...)` and `（...）` parentheses."""
    ascii_stack: list[int] = []
    full_stack: list[int] = []
    openers: set[int] = set()
    closers: set[int] = set()
    for idx, ch in enumerate(body):
        if ch == "(":
            ascii_stack.append(idx)
        elif ch == ")" and ascii_stack:
            openers.add(ascii_stack.pop())
            closers.add(idx)
        elif ch == "（":
            full_stack.append(idx)
        elif ch == "）" and full_stack:
            openers.add(full_stack.pop())
            closers.add(idx)
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(body):
        if idx in openers:
            depth += 1
            continue
        if idx in closers:
            if depth > 0:
                depth -= 1
            continue
        if ch == sep and depth == 0:
            part = body[start:idx].strip()
            if part:
                parts.append(part)
            start = idx + 1
    tail = body[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def parse_multi_selection(text: str | None) -> list[str] | None:
    """Parse a `选择：A；B` multiselect answer into its parts (None when the text is not in that format)."""
    if not text:
        return None
    stripped = text.strip()
    if not stripped.startswith(MULTI_SELECT_PREFIX):
        return None
    parts = _split_outside_parens(stripped[len(MULTI_SELECT_PREFIX) :], MULTI_SELECT_SEPARATOR)
    return parts or None


def collapse_ui_blocks(text: str) -> str:
    """Collapse every valid ```ui block in text to its plain prompt text (stripping fences and options).

    Leaving half-stripped ```ui fences in history causes the LLM to imitate incomplete ```ui blocks
    (e.g., omitting `type: select`), and the user's chosen answer already appears as the next user message.
    Invalid blocks are left untouched. Output is deterministic for prefix-caching stability.

    Args:
        text: Assistant message text.

    Returns:
        Text with valid ```ui blocks replaced by their prompt text.
    """
    if not text or "```ui" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        question = parse_ui_block_body(match.group("body"))
        if question is None:
            return match.group(0)
        return question.prompt

    return UI_BLOCK_RE.sub(_replace, text)


def render_details_as_text(title: str, body: str) -> str:
    """Plain-text fallback rendering of a `<details>` section."""
    title = title.strip()
    body = body.strip()
    if not title:
        return body
    if not body:
        return f"**{title}**"
    return f"**{title}**\n\n{body}"


def render_question_as_text(question: str, choices: list[str], multi: bool = False, max_choices: int = 1) -> str:
    """Plain-text fallback rendering of a question for platforms without interactive components."""
    lines = [question.strip()]
    if multi:
        lines.append(f"(select up to {max_choices})")
    lines.extend(f"{idx}. {choice}" for idx, choice in enumerate(choices, start=1))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------
# Rich fenced blocks: ```bilingual and ```card (platform-neutral; generic structure only, no domain semantics)
# ---------------------------------------------------------------------------------------------------------------

RICH_BLOCK_RE = re.compile(
    r"^[ \t]*```(?P<kind>bilingual|card)[ \t]*\r?\n(?P<body>.*?)^[ \t]*```[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)
# Unfenced bilingual quote emitted by role intro / companion / classroom prompts:
#   > <Japanese line(s); one or more consecutive quote lines, at least one containing kana>
#   <spoiler>Chinese translation (may span up to 8 lines)</spoiler>   (or ||Chinese|| or a plain translation line)
#   [voice: /optional/path.wav]
INLINE_BILINGUAL_MAX_LINES = 8
_KANA = r"\u3040-\u309f\u30a0-\u30ff"
_QLINE = r"[^\r\n]*"  # body of one quote line (after the `> ` marker)
_QNEXT = r"\r?\n[ \t]*>[ \t]*"  # newline + the next line's `> ` marker
_ML_CHAR = r"(?:(?!</spoiler>|```)[^\r\n])"
_BAR_CHAR = r"(?:(?!```)[^\r\n|])"
_N = INLINE_BILINGUAL_MAX_LINES - 1
INLINE_BILINGUAL_RE = re.compile(
    rf"^[ \t]*>[ \t]*(?P<ja>(?:{_QLINE}{_QNEXT}){{0,{_N}}}?[^\r\n]*[{_KANA}][^\r\n]*?(?:{_QNEXT}{_QLINE}?){{0,{_N}}}?)"
    r"[ \t]*\r?\n"
    r"(?:"
    rf"(?:[ \t]*\r?\n)?[ \t]*(?:>[ \t]*)?<spoiler>[ \t]*"
    rf"(?P<zh_sp>{_ML_CHAR}*?(?:\r?\n{_ML_CHAR}*?){{0,{_N}}}?)[ \t]*</spoiler>[ \t]*"
    rf"|(?:[ \t]*\r?\n)?[ \t]*(?:>[ \t]*)?\|\|[ \t]*"
    rf"(?P<zh_bar>{_BAR_CHAR}+?(?:\r?\n{_BAR_CHAR}*?){{0,{_N}}}?)[ \t]*\|\|[ \t]*"
    rf"|[ \t]*(?P<zh_plain>(?![>#*`\-\[\s<|])[^\r\n{_KANA}]*"
    rf"[^\r\n\s{_KANA}])[ \t]*"
    r")"
    r"(?:\r?\n(?:[ \t]*\r?\n)?[ \t]*\[voice:\s*(?P<voice>[^\]]+?)\s*\][ \t]*)?",
    re.MULTILINE | re.IGNORECASE,
)
_QUOTE_CONT_RE = re.compile(r"\r?\n[ \t]*>[ \t]?")
CARD_KIND_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MEDIA_TAG_RE = re.compile(r"^\s*\[(?P<kind>file|voice):\s*(?P<path>[^\]]+?)\s*\]\s*$")
# Inline ruby notations: `漢字(かな)` / `漢字（かな）` (base = preceding kanji run) and `{base|reading}`.
_KANJI_CLASS = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3005\u3006\u30f6\u30f5"
_STRAY_RUBY_RP_RE = re.compile(r"<rp>[^<]*</rp>", re.IGNORECASE)
_STRAY_RUBY_TAG_RE = re.compile(r"</?(?:ruby|rt|rp|rb)\b[^>]*>", re.IGNORECASE)
_RUBY_KANA = rf"[{_KANA}ー・\uFF66-\uFF9F\t ]"
_INLINE_RUBY_RE = re.compile(
    r"\{(?P<b1>[^{}|\n]+)\|(?P<r1>[^{}|\n]+)\}"
    rf"|(?P<b3>[{_KANJI_CLASS}]+(?P<oku>[\u3041-\u3096]{{1,3}}))[(（](?P<r3>{_RUBY_KANA}+?(?P=oku))[)）]"
    rf"|(?P<b2>[{_KANJI_CLASS}]+(?:[\u3041-\u3096]{{1,2}}[{_KANJI_CLASS}]+)*)[(（](?P<r2>{_RUBY_KANA}+)[)）]"
    r"|<ruby>\s*(?P<b4>[^<>]+?)\s*(?:<rp>[^<]*</rp>\s*)?<rt>\s*(?P<r4>[^<>]*?)\s*</rt>"
    r"\s*(?:<rp>[^<]*</rp>\s*)?</ruby>"
    rf"|[｜|](?P<b5>[^｜|《》()（）\n]+?)《(?P<r5>{_RUBY_KANA}+)》"
    rf"|(?P<b6>[{_KANJI_CLASS}]+)《(?P<r6>{_RUBY_KANA}+)》",
    re.IGNORECASE,
)
CARD_FALLBACK_MAX_LINES = 12
CARD_FALLBACK_VALUE_MAX_CHARS = 200
_CARD_TITLE_KEYS = ("title", "name", "banner", "headline", "source")
_NAME_LANG_KEYS = ("zh", "ja", "en", "local")


def _html_escape(text: str) -> str:
    """Escape text for safe inclusion in a minimal HTML string."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _strip_stray_ruby_tags(text: str) -> str:
    """Drop stray/unclosed ruby/rt/rp/rb tags from plain runs without altering other markup."""
    if not text or "<" not in text:
        return text
    cleaned = _STRAY_RUBY_RP_RE.sub("", text)
    return _STRAY_RUBY_TAG_RE.sub("", cleaned)


def _parts_from_inline(text: str) -> list[dict[str, str]]:
    """Split inline ruby notation into `[{base, rt?}]` parts (plain runs have no `rt`)."""
    parts: list[dict[str, str]] = []
    last = 0
    for m in _INLINE_RUBY_RE.finditer(text):
        if m.start() > last:
            plain = _strip_stray_ruby_tags(text[last : m.start()])
            if plain:
                parts.append({"base": plain})
        base = (
            m.group("b1")
            or m.group("b3")
            or m.group("b2")
            or m.group("b4")
            or m.group("b5")
            or m.group("b6")
            or ""
        )
        if m.group("b4") is not None or m.group("b5") is not None or m.group("b6") is not None:
            base = base.strip()
        rt = (
            m.group("r1")
            or m.group("r3")
            or m.group("r2")
            or m.group("r4")
            or m.group("r5")
            or m.group("r6")
            or ""
        ).strip()
        if rt:
            parts.append({"base": base, "rt": rt})
        elif base:
            parts.append({"base": base})
        last = m.end()
    if last < len(text):
        tail = _strip_stray_ruby_tags(text[last:])
        if tail:
            parts.append({"base": tail})
    return parts


def _parts_from_pairs(plain: str, pairs: list[tuple[str, str]]) -> list[dict[str, str]]:
    """Annotate `plain` sequentially with `(base, reading)` pairs; unmatched pairs are skipped."""
    parts: list[dict[str, str]] = []
    cursor = 0
    for base, rt in pairs:
        if not base:
            continue
        idx = plain.find(base, cursor)
        if idx < 0:
            continue
        if idx > cursor:
            parts.append({"base": plain[cursor:idx]})
        parts.append({"base": base, "rt": rt})
        cursor = idx + len(base)
    if cursor < len(plain):
        parts.append({"base": plain[cursor:]})
    return parts


def _parts_from_mapping(plain: str, mapping: dict[str, str]) -> list[dict[str, str]]:
    """Annotate every occurrence of mapping keys in `plain` (longest key first at each position)."""
    keys = sorted((k for k in mapping if k), key=len, reverse=True)
    parts: list[dict[str, str]] = []
    buf = ""
    i = 0
    while i < len(plain):
        hit = next((k for k in keys if plain.startswith(k, i)), None)
        if hit is None:
            buf += plain[i]
            i += 1
            continue
        if buf:
            parts.append({"base": buf})
            buf = ""
        parts.append({"base": hit, "rt": str(mapping[hit])})
        i += len(hit)
    if buf:
        parts.append({"base": buf})
    return parts


def _merge_plain_parts(parts: list[dict[str, str]]) -> list[dict[str, str]]:
    """Merge adjacent unannotated parts and drop empty ones."""
    merged: list[dict[str, str]] = []
    for p in parts:
        if not p.get("base"):
            continue
        if "rt" not in p and merged and "rt" not in merged[-1]:
            merged[-1] = {"base": merged[-1]["base"] + p["base"]}
        else:
            merged.append(p)
    return merged


def _coerce_media_tag(value: Any) -> Any:
    """Map YAML's reading of an unquoted `[file: p]` / `[voice: p]` (`[{"file": p}]`) back to the tag string."""
    if (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], dict)
        and len(value[0]) == 1
    ):
        (key, inner), = value[0].items()
        if key in ("file", "voice") and isinstance(inner, (str, int, float)) and str(inner).strip():
            return f"[{key}: {str(inner).strip()}]"
    return value


def _media_ref(value: Any) -> dict[str, Any] | None:
    """Normalize a voice/file reference (`[voice: p]`, bare path, or `{ref|path, duration_ms}`)."""
    value = _coerce_media_tag(value)
    if isinstance(value, str) and value.strip():
        m = _MEDIA_TAG_RE.match(value)
        return {"ref": (m.group("path") if m else value).strip()}
    if isinstance(value, dict):
        ref = value.get("ref") or value.get("path")
        if not isinstance(ref, str) or not ref.strip():
            return None
        m = _MEDIA_TAG_RE.match(ref)
        out: dict[str, Any] = {"ref": (m.group("path") if m else ref).strip()}
        dur = value.get("duration_ms")
        if isinstance(dur, (int, float)) and dur >= 0:
            out["duration_ms"] = int(dur)
        return out
    return None


def parse_bilingual_block_body(body: str) -> dict[str, Any] | None:
    """Parse a ```bilingual YAML body (`ja`, `ruby`, `zh`, `voice`, `tokens`, optional `speaker`).

    Returns:
        A `bilingual` segment dict with `ja_plain`, escaped `ja_html` (only `<ruby>`/`<rt>` markup),
        structured `ruby_parts` and passthrough fields, or None when invalid.
    """
    try:
        data = yaml.safe_load(body)
    except yaml.YAMLError:
        return None
    if not isinstance(data, dict):
        return None
    ja_raw = data.get("ja")
    ruby = data.get("ruby")
    if not isinstance(ja_raw, str) or not ja_raw.strip():
        if isinstance(ruby, str) and ruby.strip():
            ja_raw = ruby
        else:
            return None
    ja_raw = ja_raw.strip()
    inline_parts = _merge_plain_parts(_parts_from_inline(ja_raw))
    ja_plain = "".join(p["base"] for p in inline_parts)

    parts: list[dict[str, str]]
    if isinstance(ruby, str) and ruby.strip():
        parts = _parts_from_inline(ruby.strip())
        if "".join(p["base"] for p in parts) != ja_plain:
            # Ruby string disagrees with ja: keep ja text, annotate with the ruby string's readings.
            pairs = [(p["base"], p["rt"]) for p in parts if "rt" in p]
            parts = _parts_from_pairs(ja_plain, pairs)
    elif isinstance(ruby, list):
        pairs: list[tuple[str, str]] = []
        for item in ruby:
            if isinstance(item, dict) and isinstance(item.get("base"), str) and isinstance(item.get("rt"), str):
                pairs.append((item["base"], item["rt"]))
            elif isinstance(item, (list, tuple)) and len(item) == 2 and all(isinstance(x, str) for x in item):
                pairs.append((item[0], item[1]))
        parts = _parts_from_pairs(ja_plain, pairs)
    elif isinstance(ruby, dict):
        parts = _parts_from_mapping(ja_plain, {str(k): str(v) for k, v in ruby.items()})
    else:
        parts = inline_parts
    parts = _merge_plain_parts(parts)

    html_chunks: list[str] = []
    for p in parts:
        base = _html_escape(p["base"])
        if "rt" in p:
            html_chunks.append(f"<ruby>{base}<rt>{_html_escape(p['rt'])}</rt></ruby>")
        else:
            html_chunks.append(base)

    zh = data.get("zh")
    zh_text = normalize_html_br(zh).replace("\r\n", "\n").strip() if isinstance(zh, str) else ""
    segment: dict[str, Any] = {
        "type": "bilingual",
        "ja": ja_raw,
        "ja_plain": ja_plain,
        "ja_html": "".join(html_chunks),
        "ruby_parts": parts,
        "zh": zh_text,
    }
    if ruby is not None and isinstance(ruby, (str, list, dict)):
        segment["ruby"] = ruby
    speaker = data.get("speaker", data.get("name"))
    if isinstance(speaker, str) and speaker.strip():
        segment["speaker"] = speaker.strip()
    voice = _media_ref(data.get("voice"))
    if voice is not None:
        segment["voice"] = voice
    tokens = data.get("tokens")
    if isinstance(tokens, list):
        clean_tokens = [t for t in tokens if isinstance(t, dict) and isinstance(t.get("surface"), str)]
        if clean_tokens:
            segment["tokens"] = clean_tokens
    return segment


def parse_card_block_body(body: str) -> dict[str, Any] | None:
    """Parse a ```card YAML body; requires a string `kind`, every other field is passed through verbatim."""
    try:
        data = yaml.safe_load(body)
    except yaml.YAMLError:
        return None
    if not isinstance(data, dict):
        return None
    kind = data.get("kind")
    if not isinstance(kind, str) or not CARD_KIND_RE.match(kind.strip()):
        return None
    payload = {str(k): _coerce_media_tag(v) for k, v in data.items() if k != "kind"}
    return {"type": "card", "kind": kind.strip(), "data": _jsonable(payload)}


def _jsonable(value: Any) -> Any:
    """Coerce YAML-loaded values (dates, sets, ...) into JSON-serializable structures."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _localized_text(value: Any) -> str | None:
    """Return a display string from a scalar or a `{zh, ja, en}`-style mapping."""
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    if isinstance(value, dict):
        for key in _NAME_LANG_KEYS:
            v = value.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None


def card_media_refs(data: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Return top-level card fields whose value is exactly a `[file: ...]` / `[voice: ...]` tag."""
    refs: dict[str, dict[str, str]] = {}
    for key, value in data.items():
        if isinstance(value, str):
            m = _MEDIA_TAG_RE.match(value)
            if m:
                refs[key] = {"kind": m.group("kind"), "ref": m.group("path").strip()}
    return refs


def render_bilingual_as_text(segment: dict[str, Any]) -> str:
    """Plain-text fallback for a bilingual segment (`speaker：ja`, `zh`, and a voice tag when present)."""
    ja = str(segment.get("ja_plain") or "").strip()
    speaker = str(segment.get("speaker") or "").strip()
    lines = [f"{speaker}：{ja}" if speaker else ja]
    zh = str(segment.get("zh") or "").strip()
    if zh:
        lines.append(zh)
    voice = segment.get("voice")
    if isinstance(voice, dict) and voice.get("ref"):
        lines.append(f"[voice: {voice['ref']}]")
    return "\n".join(line for line in lines if line)


def render_card_as_text(segment: dict[str, Any]) -> str:
    """Plain-text fallback for a card: a bold title plus up to 12 scalar key points; media tags are kept."""
    data = segment.get("data") if isinstance(segment.get("data"), dict) else {}
    title: str | None = None
    title_key: str | None = None
    for key in _CARD_TITLE_KEYS:
        title = _localized_text(data.get(key))
        if title:
            title_key = key
            break
    lines = [f"**{title or segment.get('kind', 'card')}**"]
    media_refs = card_media_refs(data)
    for key, value in data.items():
        if len(lines) > CARD_FALLBACK_MAX_LINES:
            break
        if key == title_key or key in media_refs or key == "glossary":
            continue
        text: str | None = None
        if isinstance(value, list):
            items = [t for t in (_localized_text(v) for v in value) if t]
            if items:
                text = "、".join(items)
        else:
            text = _localized_text(value)
        if text:
            if len(text) > CARD_FALLBACK_VALUE_MAX_CHARS:
                text = text[: CARD_FALLBACK_VALUE_MAX_CHARS - 1] + "…"
            lines.append(f"- {key}: {text}")
    for ref in media_refs.values():
        lines.append(f"[{ref['kind']}: {ref['ref']}]")
    return "\n".join(lines)


def parse_rich_block(kind: str, body: str) -> dict[str, Any] | None:
    """Parse a ```bilingual / ```card block body into its segment, or None when invalid."""
    if kind == "bilingual":
        return parse_bilingual_block_body(body)
    if kind == "card":
        return parse_card_block_body(body)
    return None


_INLINE_SPEAKER_RE = re.compile(
    r"^(?P<q>[「『])?(?P<spk>[^「『:：。！？!?、，\r\n]{1,24}?)\s*[:：]\s*(?P<rest>.+)$"
)
_ZH_SPEAKER_RE = re.compile(
    r"^(?P<spk>[^「『:：。！？!?、，（）()\r\n]{1,12}?)\s*[:：]\s*(?P<rest>.+)$"
)


def _normalize_lines(text: str) -> str:
    """Normalize HTML `<br>` tags to newlines, strip every line, and drop blank lines."""
    normalized = normalize_html_br(text)
    return "\n".join(line.strip() for line in normalized.replace("\r\n", "\n").split("\n") if line.strip())


def parse_inline_bilingual_match(match: re.Match[str]) -> dict[str, Any] | None:
    """Build a `bilingual` segment from an `INLINE_BILINGUAL_RE` match."""
    ja = _normalize_lines(_QUOTE_CONT_RE.sub("\n", match.group("ja") or ""))
    zh = _normalize_lines(match.group("zh_sp") or match.group("zh_bar") or match.group("zh_plain") or "")
    voice = (match.group("voice") or "").strip()
    if not ja or not zh or not re.search(f"[{_KANA}]", ja):
        return None
    speaker: str | None = None
    jm = _INLINE_SPEAKER_RE.match(ja)
    if jm:
        rest = jm.group("rest").strip()
        if jm.group("q") and rest.endswith("」") and not rest.startswith(("「", "『")):
            rest = rest[:-1].strip()
        zm = _ZH_SPEAKER_RE.match(zh)
        if zm:
            speaker = zm.group("spk").strip()
            zh = zm.group("rest").strip()
            ja = rest
        else:
            spk_plain = _INLINE_RUBY_RE.sub(
                lambda m: m.group("b1") or m.group("b3") or m.group("b2") or "",
                jm.group("spk"),
            ).strip()
            if 1 <= len(spk_plain) <= 12:
                speaker = spk_plain
                ja = rest
    payload: dict[str, Any] = {"ja": ja, "zh": zh}
    if speaker:
        payload["speaker"] = speaker
    if voice:
        payload["voice"] = voice
    return parse_bilingual_block_body(yaml.safe_dump(payload, allow_unicode=True))


def render_rich_block_as_text(segment: dict[str, Any]) -> str:
    """Plain-text fallback for any rich segment."""
    if segment.get("type") == "bilingual":
        return render_bilingual_as_text(segment)
    if segment.get("type") == "card":
        return render_card_as_text(segment)
    return ""


def flatten_rich_blocks(text: str) -> str:
    """Replace every valid ```bilingual / ```card block in `text` with its readable plain-text fallback.

    Invalid blocks are left untouched.
    """
    if not text or "```" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        segment = parse_rich_block(match.group("kind"), match.group("body"))
        if segment is None:
            return match.group(0)
        return render_rich_block_as_text(segment)

    return RICH_BLOCK_RE.sub(_replace, text)


# ---------------------------------------------------------------------------------------------------------------
# Cross-turn repeated unpicked UI option detection (100% domain-agnostic)
# ---------------------------------------------------------------------------------------------------------------

_SCAFFOLD_HEADER_PREFIX = "[Note: This conversation uses custom turn-based"
_LEGACY_QUESTION_CAPTURE_RE = re.compile(r"\[question:\s*([^\]]+)\]")
_LEADING_BADGE_RE = re.compile(r"^(?:\[[^\]]{1,24}\]|【[^】]{1,24}】)\s*")
_SUBTITLE_DASH_RE = re.compile(r"\s*(?:—|–|\s-\s)\s*")
_TRAILING_PARENS_RE = re.compile(r"(?:\s*[（(][^()（）]{1,80}[）)])+\s*$")
_OPT_PUNCT_STRIP = " \t\r\n。.!！?？:：;；,，·•\"'“”‘’「」『』"
_ASCII_WORD_RE = re.compile(r"^[a-z0-9 _-]+$")

# Multilingual "reroll / show more options" meta-options excluded from staleness tracking.
_REROLL_OPTION_RE = re.compile(
    r"再帮我想|再想几个|换一批|换几个|换别的|换个思路|重新想|其他选项|更多选项|其他建议|给我更多|"
    r"more options|other options|different options|something else|show more|refresh options|reroll|"
    r"他の選択肢|別の選択肢|別の案|もっと見る",
    re.IGNORECASE,
)

_SINGLE_NUM_PICK_RE = re.compile(
    r"^\s*(?:选|選|选择|選択|option|opt|#)?\s*第?\s*"
    r"(?P<num>[0-9０-９]{1,2}|十[一二三四五六七八九]|[一二三四五六七八九十])\s*"
    r"(?:个|個|号|號|番|项|項)?\s*[.。、)）!！]?\s*$",
    re.IGNORECASE,
)
_MULTI_NUM_PICK_RE = re.compile(
    r"^\s*(?:选|選|选择|選択|options?|opts?)?\s*"
    r"(?P<nums>(?:[0-9０-９]{1,2})(?:\s*[,，、/和与&+]\s*[0-9０-９]{1,2})+)\s*"
    r"[.。!！]?\s*$",
    re.IGNORECASE,
)
_CN_DIGIT_MAP: dict[str, int] = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


@dataclass(frozen=True)
class UiOptionEntry:
    """Normalized entry for a single interactive option in an assistant message."""

    label: str
    value: str
    canonical_key: str
    sticky: bool = False


def is_scaffold_message(msg: Any) -> bool:
    """Return True when ``msg`` is a compacted conversation history scaffold message."""
    meta = getattr(msg, "metadata", None)
    if isinstance(meta, dict) and meta.get("is_scaffold"):
        return True
    content = getattr(msg, "content", None) or ""
    return _SCAFFOLD_HEADER_PREFIX in content


def is_human_user_message(msg: Any) -> bool:
    """Return True when ``msg`` is an interactive human USER message (excluding scaffold, cronjob, and system)."""
    if getattr(msg, "role", None) != MessageRole.USER or is_scaffold_message(msg):
        return False
    meta = getattr(msg, "metadata", None)
    meta_dict = meta if isinstance(meta, dict) else {}
    raw_sender = str(getattr(msg, "sender", None) or "").strip().lower()
    raw_sender_name = str(meta_dict.get("sender_name") or "").strip().lower()
    return raw_sender not in ("cronjob", "system") and raw_sender_name not in ("cronjob", "system")


def _strip_option_decorations(text: str) -> str:
    """Strip leading badge markers and trailing dash/parenthetical subtitles while keeping the core phrase."""
    s = (text or "").strip()
    if not s:
        return ""
    without_badge = _LEADING_BADGE_RE.sub("", s).strip()
    if without_badge:
        s = without_badge
    parts = _SUBTITLE_DASH_RE.split(s, maxsplit=1)
    if len(parts) == 2 and parts[0].strip():
        s = parts[0].strip()
    without_parens = _TRAILING_PARENS_RE.sub("", s).strip()
    if without_parens:
        s = without_parens
    return s


def _normalize_choice_exact(text: str) -> str:
    """Normalize a full option/choice string for exact comparison."""
    return re.sub(r"\s+", "", text or "").strip(_OPT_PUNCT_STRIP).lower()


def _normalize_option_core(text: str) -> str:
    """Derive a subtitle-insensitive canonical key for an option label or choice string."""
    core = _strip_option_decorations(text)
    normalized = _normalize_choice_exact(core)
    if normalized:
        return normalized
    return _normalize_choice_exact(text)


def _is_reroll_option(entry: UiOptionEntry) -> bool:
    """Return True when an option is a multilingual 'show more / reroll options' meta-action."""
    return bool(_REROLL_OPTION_RE.search(entry.label) or _REROLL_OPTION_RE.search(entry.value))


def extract_ui_option_entries(assistant_text: str | None) -> list[UiOptionEntry]:
    """Extract normalized interactive option entries from an assistant reply.

    Strictly uses ``find_first_ui_block`` so option extraction stays 100% aligned with gateway rendering
    and ``is_clicked_option``. Falls back to legacy ``[question: ...]`` syntax only when no `````ui``
    block is present.
    """
    if not assistant_text:
        return []

    ui_match, question = find_first_ui_block(assistant_text)
    entries: list[UiOptionEntry] = []
    if question is not None:
        if question.option_items:
            for item in question.option_items:
                val = str(item.get("value") or "").strip()
                name = str(item.get("name") or "").strip()
                label = name or val
                if not label:
                    continue
                sticky = str(item.get("sticky") or "").strip().lower() in _STICKY_TRUE_VALUES
                key = _normalize_option_core(label)
                if key:
                    entries.append(UiOptionEntry(label=label, value=val or label, canonical_key=key, sticky=sticky))
            return entries
        for opt in question.options:
            val = str(opt).strip()
            if not val:
                continue
            key = _normalize_option_core(val)
            if key:
                entries.append(UiOptionEntry(label=val, value=val, canonical_key=key, sticky=False))
        return entries

    if ui_match is not None:
        return []

    # Fallback to legacy `[question: stem || opt1 | opt2]` (or `stem | opt1 | opt2`) when no ```ui block exists.
    matches = _LEGACY_QUESTION_CAPTURE_RE.findall(assistant_text)
    if not matches:
        return []
    inner = matches[-1].strip()
    if "||" in inner:
        _, choices_part = inner.split("||", 1)
        legacy_opts = [c.strip() for c in choices_part.split("|") if c.strip()]
    else:
        parts = [p.strip() for p in inner.split("|")]
        legacy_opts = [p for p in parts[1:] if p]
    for opt in legacy_opts:
        key = _normalize_option_core(opt)
        if key:
            entries.append(UiOptionEntry(label=opt, value=opt, canonical_key=key, sticky=False))
    return entries


def _parse_single_number_token(token: str) -> int | None:
    """Parse an ASCII/fullwidth integer or Chinese numeral (1..19) into a positive int."""
    s = token.strip()
    if not s:
        return None
    if s in _CN_DIGIT_MAP:
        return _CN_DIGIT_MAP[s]
    if len(s) == 2 and s[0] == "十" and s[1] in _CN_DIGIT_MAP:
        return 10 + _CN_DIGIT_MAP[s[1]]
    ascii_digits = s.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    if ascii_digits.isdigit():
        val = int(ascii_digits)
        return val if val > 0 else None
    return None


def _parse_numeric_picks(text: str, max_idx: int) -> set[int]:
    """Return 1-based option indices selected by a numeric or multi-numeric reply."""
    if not text or max_idx <= 0:
        return set()
    single = _SINGLE_NUM_PICK_RE.match(text)
    if single:
        num = _parse_single_number_token(single.group("num"))
        return {num} if num is not None and 1 <= num <= max_idx else set()
    multi = _MULTI_NUM_PICK_RE.match(text)
    if multi:
        nums_str = multi.group("nums")
        picks: set[int] = set()
        for raw_part in re.split(r"[,，、/和与&+\s]+", nums_str):
            num = _parse_single_number_token(raw_part)
            if num is not None and 1 <= num <= max_idx:
                picks.add(num)
        return picks
    return set()


def _selected_option_keys(
    user_msg: Any,
    options: list[UiOptionEntry],
    *,
    check_free_mention: bool,
) -> set[str]:
    """Return the set of ``canonical_key`` values selected (or explicitly mentioned on current turn) by ``user_msg``."""
    if not options:
        return set()

    exact_map: dict[str, str] = {}
    core_map: dict[str, str] = {}
    for opt in options:
        for raw in (opt.value, opt.label):
            exact = _normalize_choice_exact(raw)
            if exact:
                exact_map.setdefault(exact, opt.canonical_key)
            core = _normalize_option_core(raw)
            if core:
                core_map.setdefault(core, opt.canonical_key)
        core_map.setdefault(opt.canonical_key, opt.canonical_key)

    def _match_token(token: str) -> set[str]:
        hits: set[str] = set()
        cleaned = (token or "").strip()
        if not cleaned:
            return hits
        exact = _normalize_choice_exact(cleaned)
        if exact in exact_map:
            hits.add(exact_map[exact])
        core = _normalize_option_core(cleaned)
        if core in core_map:
            hits.add(core_map[core])
        for idx in _parse_numeric_picks(cleaned, len(options)):
            hits.add(options[idx - 1].canonical_key)
        return hits

    picked: set[str] = set()

    # 1. Structured UI pick metadata (`metadata.ui_pick.choices`).
    meta = getattr(user_msg, "metadata", None)
    if isinstance(meta, dict):
        ui_pick = meta.get("ui_pick")
        if isinstance(ui_pick, dict):
            choices = ui_pick.get("choices")
            if isinstance(choices, list):
                for ch in choices:
                    if isinstance(ch, str) and ch.strip():
                        picked |= _match_token(ch)

    # 2. User text: numeric picks, multiselect `选择：A；B`, and exact/core single-option matches.
    raw_text = (getattr(user_msg, "content", None) or "").strip()
    if raw_text:
        picked |= _match_token(raw_text)
        multi_parts = parse_multi_selection(raw_text)
        if multi_parts:
            for part in multi_parts:
                picked |= _match_token(part)

        # 3. Current-group explicit free-text mention check (avoids false positives on 1-char tokens).
        if check_free_mention:
            compact_text = re.sub(r"\s+", "", raw_text).lower()
            spaced_text = re.sub(r"\s+", " ", raw_text).lower()
            for opt in options:
                if opt.canonical_key in picked:
                    continue
                matched = False
                for raw_cand in (_strip_option_decorations(opt.label), opt.label, opt.value):
                    spaced_cand = re.sub(r"\s+", " ", raw_cand or "").strip(_OPT_PUNCT_STRIP).lower()
                    compact_cand = re.sub(r"\s+", "", spaced_cand)
                    if len(compact_cand) < 2:
                        continue
                    if _ASCII_WORD_RE.match(spaced_cand):
                        if re.search(rf"(?<![a-z0-9_]){re.escape(spaced_cand)}(?![a-z0-9_])", spaced_text):
                            matched = True
                            break
                    elif compact_cand in compact_text:
                        matched = True
                        break
                if matched:
                    picked.add(opt.canonical_key)

    return picked


def detect_repeated_unpicked_ui_options(
    history: list[Any],
    *,
    latest_user_idx: int,
    min_streak: int = 3,
    max_scan_turns: int = 12,
) -> list[tuple[str, int]]:
    """Detect interactive `````ui`` options repeatedly offered and left unpicked across consecutive turns.

    Groups messages by ``ASSISTANT`` text reply paired with all subsequent consecutive human ``USER``
    messages (taking the union of picked options per group so consecutive user messages never double-count),
    ignores ``TOOL``/``SYSTEM``/cronjob/system messages, stops at the latest compacted scaffold boundary,
    and skips options marked ``sticky: true`` as well as multilingual reroll/more-options items.

    Args:
        history: Uncollapsed chronological message list (before ``prepare_history_for_llm``).
        latest_user_idx: Index of the active user message in ``history``.
        min_streak: Minimum consecutive unpicked turns required to report an option (<= 0 disables).
        max_scan_turns: Maximum number of assistant-user turn groups to inspect backwards.

    Returns:
        List of ``(option_label, streak)`` pairs in display order from the latest assistant `````ui`` block.
    """
    if min_streak <= 0 or max_scan_turns <= 0 or not history:
        return []
    if latest_user_idx <= 0 or latest_user_idx >= len(history):
        return []
    if not is_human_user_message(history[latest_user_idx]):
        return []

    # Do not scan across compacted scaffold boundaries.
    start_idx = 0
    for idx in range(latest_user_idx - 1, -1, -1):
        if is_scaffold_message(history[idx]):
            start_idx = idx + 1
            break
    window = history[start_idx : latest_user_idx + 1]

    # Group by ASSISTANT text message -> list of following consecutive human USER messages.
    turn_groups: list[tuple[Any, list[Any]]] = []
    current_assistant: Any = None
    current_users: list[Any] = []
    for msg in window:
        role = getattr(msg, "role", None)
        if role == MessageRole.ASSISTANT:
            msg_type = getattr(msg, "type", MessageType.TEXT)
            sender = getattr(msg, "sender", "")
            content = (getattr(msg, "content", None) or "").strip()
            if msg_type != MessageType.TEXT or sender == "Notification" or not content:
                continue
            if current_assistant is not None and current_users:
                turn_groups.append((current_assistant, current_users))
            current_assistant = msg
            current_users = []
        elif is_human_user_message(msg):
            if current_assistant is not None:
                current_users.append(msg)

    if current_assistant is not None and current_users:
        turn_groups.append((current_assistant, current_users))

    if not turn_groups:
        return []

    last_assistant, last_users = turn_groups[-1]
    opts_last = extract_ui_option_entries(getattr(last_assistant, "content", None))
    if not opts_last:
        return []

    picked_last: set[str] = set()
    for u_msg in last_users:
        picked_last |= _selected_option_keys(u_msg, opts_last, check_free_mention=True)

    candidates: list[UiOptionEntry] = []
    seen_keys: set[str] = set()
    for opt in opts_last:
        if opt.sticky or _is_reroll_option(opt) or opt.canonical_key in picked_last:
            continue
        if opt.canonical_key in seen_keys:
            continue
        seen_keys.add(opt.canonical_key)
        candidates.append(opt)

    if not candidates:
        return []

    streaks: dict[str, int] = {opt.canonical_key: 1 for opt in candidates}
    active_keys: set[str] = set(streaks.keys())

    prior_groups = turn_groups[:-1]
    if max_scan_turns > 1:
        prior_groups = prior_groups[-(max_scan_turns - 1) :]
    else:
        prior_groups = []

    for prev_assistant, prev_users in reversed(prior_groups):
        if not active_keys:
            break
        opts_k = extract_ui_option_entries(getattr(prev_assistant, "content", None))
        if not opts_k:
            break
        keys_k = {opt.canonical_key for opt in opts_k if not opt.sticky}
        picked_k: set[str] = set()
        for u_msg in prev_users:
            picked_k |= _selected_option_keys(u_msg, opts_k, check_free_mention=False)

        still_active: set[str] = set()
        for key in active_keys:
            if key in keys_k and key not in picked_k:
                streaks[key] += 1
                still_active.add(key)
        active_keys = still_active

    return [(opt.label, streaks[opt.canonical_key]) for opt in candidates if streaks[opt.canonical_key] >= min_streak]


def format_stale_ui_options_constraint(stale_options: list[tuple[str, int]]) -> str:
    """Format a compact, domain-agnostic XML constraint block for repeatedly unpicked `````ui`` options."""
    if not stale_options:
        return ""
    formatted_items: list[str] = []
    for label, streak in stale_options:
        safe_label = re.sub(r"[\r\n]+", " ", str(label)).replace("<", "＜").replace(">", "＞").strip()
        if safe_label:
            formatted_items.append(f'"{safe_label}" ({streak} turns unpicked)')
    if not formatted_items:
        return ""
    items_str = "; ".join(formatted_items)
    return (
        "<ui_options_constraint>\n"
        f"Repeatedly unpicked ```ui options: {items_str}.\n"
        "Do NOT repeat these options in your next ```ui block unless the user explicitly asks for them "
        "or they are persistent navigation actions marked `sticky: true`. Replace them with fresh, context-relevant "
        "alternatives or offer fewer options.\n"
        "</ui_options_constraint>"
    )
