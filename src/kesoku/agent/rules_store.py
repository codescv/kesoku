"""Canonical engine-native session rules store (`$STAGING_DIR/game/rules.json` + `context/50-rules.md`).

Shared in-process by the native `manage_rules` LLM tool, the App `rules.update` RPC, and the `/rules`
chatbot slash command. Locking (`game/.gm.lock`), JSON schema, and `50-rules.md` rendering stay 1:1
compatible with external game skills (`gm game start` / `gm game stop` scope cleanup).
"""

from __future__ import annotations

import contextlib
import difflib
import errno
import fcntl
import json
import os
import re
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

from kesoku.agent.memory_writer import atomic_write_text
from kesoku.utils.path import realpath_within

RULE_TEXT_MAX_BYTES = 600
RULE_REASON_MAX_CHARS = 200
RULES_JSON_MAX_BYTES = 512 * 1024
RULES_ACTIVE_RENDER_CAP = 20
RULES_RETIRED_RENDER_CAP = 10
RULES_CONTEXT_MAX_LINES = 60
RULES_CONTEXT_MAX_CHARS = 5500
RULES_LOCK_TIMEOUT_SECONDS = 10.0
RULES_LOCK_POLL_INTERVAL = 0.02
TOMBSTONE_TTL_TURNS = 3
_TOMB_SINCE_KEY = "tomb_since"

RULES_ACTIONS = ("add", "update", "retire", "revive", "pin")
RULE_ID_RE = re.compile(r"^(?:[Rr])?(\d{1,6})$")
RULE_SCOPE_TOOL_RE = re.compile(r"^[A-Za-z0-9_.#-]{1,64}$")
RULE_SCOPE_RPC_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

_RULE_PREFIX_STRIP_RE = re.compile(r"^(?:定个规矩|加条规则|新规则|规则|规矩|从现在起|今后|以后)[：:\s，,]*")
_TOMB_TEXT_CLIP = 80
_TOMB_REASON_CLIP = 40
_MIN_TOMBSTONES = 3
_ACTIVE_CLIP_FLOOR = 80
_PINNED_CLIP_FLOOR = 20

RULES_FOOTER = (
    "- 💡 当用户在本会话提出持续生效的规则、偏好、格式约束或禁令时，须当回合调用 "
    '`manage_rules(action="add", text="...")`（默认 `scope="global"`；'
    "仅在激活模式/游戏时可传上下文中显示的活跃实例或模式 `scope`）落档并持续遵守；"
    '修改用 `manage_rules(action="update", rule_id="R#", text="...")`、'
    '置顶用 `manage_rules(action="pin", rule_id="R#")`、'
    '废除用 `manage_rules(action="retire", rule_id="R#", reason="...")`，严禁只口头答应或让用户复述。'
    "表内编号（R#）仅供工具索引，须自然落实规则，严禁在正文中写出“根据规则R#”等出戏措辞（用户主动查改规则时除外）。"
)


class RuleStoreError(Exception):
    """Structured domain error raised by `rules_store` operations."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Initialize with a canonical error code, message, and optional structured details."""
        self.code = code
        self.message = message
        self.details = dict(details) if isinstance(details, dict) else None
        super().__init__(f"{code}: {message}")


def _safe_int(value: Any, default: int = 0) -> int:
    """Parse an integer safely (rejecting booleans)."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    return default


def _rule_scope(rule: dict[str, Any]) -> str:
    """Return a rule's normalized scope (`global` when unset)."""
    return str(rule.get("scope") or "global").strip() or "global"


def _is_pinned(rule: dict[str, Any]) -> bool:
    """Return True when `rule` is pinned."""
    return bool(rule.get("pinned", False))


def _sort_active_rules(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return active rules sorted with pinned rules first, preserving relative order."""
    return sorted(rules, key=lambda r: 0 if _is_pinned(r) else 1)


def _normalize_rule_text(text: str) -> str:
    """Normalize rule text for tombstone and duplicate matching."""
    cleaned = _RULE_PREFIX_STRIP_RE.sub("", str(text).strip())
    return "".join(
        ch for ch in cleaned.lower() if not ch.isspace() and ch not in "，,。.!！?？:：;；「」『』\"'()（）[]"
    )


def _find_active_duplicate(
    rules: Sequence[dict[str, Any]],
    candidate_text: str,
    *,
    exclude: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return another active rule with identical normalized text, or None."""
    nc = _normalize_rule_text(candidate_text)
    if not nc:
        return None
    for existing in rules:
        if existing is exclude or existing.get("status") != "active":
            continue
        if _normalize_rule_text(str(existing.get("text") or "")) == nc:
            return existing
    return None


def _find_tombstone_rule(rules: Sequence[dict[str, Any]], text: str) -> dict[str, Any] | None:
    """Return the first retired rule whose normalized text equals `text`."""
    nc = _normalize_rule_text(text)
    if not nc:
        return None
    for r in rules:
        if (
            isinstance(r, dict)
            and r.get("status") == "retired"
            and _normalize_rule_text(str(r.get("text") or "")) == nc
        ):
            return r
    return None


def _find_similar_tombstone_rule(rules: Sequence[dict[str, Any]], text: str) -> dict[str, str] | None:
    """Return `{id, text}` of a similar (non-equal) retired rule for non-blocking warnings."""
    nc = _normalize_rule_text(text)
    if not nc:
        return None
    for r in rules:
        if not isinstance(r, dict) or r.get("status") != "retired":
            continue
        nr = _normalize_rule_text(str(r.get("text") or ""))
        if not nr or nc == nr:
            continue
        if (len(nc) >= 4 and (nc in nr or nr in nc)) or difflib.SequenceMatcher(None, nc, nr).ratio() >= 0.75:
            return {"id": str(r.get("id") or ""), "text": str(r.get("text") or "")}
    return None


def _find_rule_in_list(rules: Sequence[Any], norm_id: str) -> dict[str, Any] | None:
    """Locate a rule dict in `rules` by normalized ID (`R<digits>`)."""
    target = norm_id.strip().upper()
    for r in rules:
        if isinstance(r, dict) and str(r.get("id") or "").upper() == target:
            return r
    return None


def _format_similar_warning(sim: dict[str, str] | None) -> str | None:
    """Format the non-blocking Chinese warning string for a similar retired rule."""
    if sim is None:
        return None
    return (
        f"新规则与已废弃墓碑 {sim['id']}（「{sim['text']}」）相似但不相同，已照常登记；"
        "请确认这是用户的新要求而不是复活旧规则。"
    )


def jail_rules_paths(
    staging_dir: str,
    *,
    create_dirs: bool = False,
) -> tuple[str, str, str, str, str]:
    """Verify and return `(game_dir, rules_path, lock_path, ctx_dir, rules_md_path)` jailed inside `staging_dir`."""
    if not staging_dir or not isinstance(staging_dir, str) or "\x00" in staging_dir:
        raise RuleStoreError("BAD_REQUEST", "invalid session staging path")
    if os.path.islink(staging_dir):
        raise RuleStoreError("BAD_REQUEST", "invalid session staging path")
    if os.path.exists(staging_dir) and not os.path.isdir(staging_dir):
        raise RuleStoreError("BAD_REQUEST", "invalid session staging path")

    game_dir = os.path.join(staging_dir, "game")
    rules_path = os.path.join(game_dir, "rules.json")
    lock_path = os.path.join(game_dir, ".gm.lock")
    ctx_dir = os.path.join(staging_dir, "context")
    rules_md_path = os.path.join(ctx_dir, "50-rules.md")

    def _check_all() -> None:
        for path, expect_dir, msg in (
            (game_dir, True, "invalid game directory"),
            (rules_path, False, "invalid rules path"),
            (lock_path, False, "invalid lock path"),
            (ctx_dir, True, "invalid context directory"),
            (rules_md_path, False, "invalid rules context path"),
        ):
            if os.path.islink(path) or not realpath_within(staging_dir, path):
                raise RuleStoreError("BAD_REQUEST", msg)
            if os.path.exists(path) and (not os.path.isdir(path) if expect_dir else not os.path.isfile(path)):
                raise RuleStoreError("BAD_REQUEST", msg)

    _check_all()
    if create_dirs:
        os.makedirs(game_dir, exist_ok=True)
        os.makedirs(ctx_dir, exist_ok=True)
        _check_all()
    return game_dir, rules_path, lock_path, ctx_dir, rules_md_path


@contextlib.contextmanager
def with_rules_lock(
    staging_dir: str,
    *,
    timeout: float = RULES_LOCK_TIMEOUT_SECONDS,
) -> Iterator[None]:
    """Acquire an exclusive `fcntl.flock` on `<staging>/game/.gm.lock` using bounded `LOCK_NB` polling."""
    game_dir, _, lock_path, _, _ = jail_rules_paths(staging_dir, create_dirs=False)
    os.makedirs(game_dir, exist_ok=True)
    if os.path.islink(game_dir) or not realpath_within(staging_dir, game_dir):
        raise RuleStoreError("BAD_REQUEST", "invalid game directory")
    if os.path.islink(lock_path) or not realpath_within(staging_dir, lock_path):
        raise RuleStoreError("BAD_REQUEST", "invalid lock path")

    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError as e:
        raise RuleStoreError("BAD_REQUEST", "invalid lock path") from e

    acquired = False
    deadline = time.monotonic() + max(0.0, float(timeout))
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EAGAIN):
                    raise RuleStoreError("INTERNAL", f"failed acquiring rules lock: {e}") from e
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuleStoreError("BUSY", "rules store is busy; retry shortly") from e
                time.sleep(min(RULES_LOCK_POLL_INTERVAL, remaining))
        yield
    finally:
        try:
            if acquired:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _read_validated_rules_json(
    staging_dir: str,
    rules_path: str,
    *,
    create_if_missing: bool = False,
) -> dict[str, Any]:
    """Load and validate `<staging>/game/rules.json`, rejecting symlinks, oversize files, or bad schemas."""
    if os.path.islink(rules_path) or not realpath_within(staging_dir, rules_path):
        raise RuleStoreError("BAD_REQUEST", "invalid rules path")
    if not os.path.isfile(rules_path):
        if create_if_missing and not os.path.exists(rules_path):
            return {"counter": 0, "rules": []}
        if os.path.exists(rules_path):
            raise RuleStoreError("BAD_REQUEST", "invalid rules path")
        raise RuleStoreError("NOT_FOUND", "rules.json not found")
    try:
        if os.path.getsize(rules_path) > RULES_JSON_MAX_BYTES:
            raise RuleStoreError("BAD_REQUEST", "rules.json too large")
        with open(rules_path, encoding="utf-8") as f:
            data = json.load(f)
    except RuleStoreError:
        raise
    except (OSError, ValueError) as e:
        raise RuleStoreError("BAD_REQUEST", "invalid rules.json") from e
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise RuleStoreError("BAD_REQUEST", "invalid rules.json structure")
    data.setdefault("counter", len(data["rules"]))
    return data


def visible_rule_scopes(staging_dir: str) -> set[str]:
    """Return `{'global'}` plus active, non-archived instance keys from `game/games.json`."""
    scopes = {"global"}
    if not staging_dir or os.path.islink(staging_dir):
        return scopes
    path = os.path.join(staging_dir, "game", "games.json")
    if os.path.islink(path) or not os.path.isfile(path) or not realpath_within(staging_dir, path):
        return scopes
    try:
        if os.path.getsize(path) > RULES_JSON_MAX_BYTES:
            return scopes
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return scopes
    insts = raw.get("instances") if isinstance(raw, dict) else raw
    if not isinstance(insts, list):
        return scopes
    for inst in insts:
        if not isinstance(inst, dict):
            continue
        if not (bool(inst.get("active", True)) and not bool(inst.get("archived", False))):
            continue
        for field in ("game", "short", "id"):
            val = str(inst.get(field) or "").strip()
            if val:
                scopes.add(val)
    return scopes


def _read_scene_turn(staging_dir: str) -> int:
    """Read the current positive turn from `game/scene.json` (defaults to 1)."""
    path = os.path.join(staging_dir, "game", "scene.json")
    if os.path.islink(path) or not os.path.isfile(path) or not realpath_within(staging_dir, path):
        return 1
    try:
        if os.path.getsize(path) > RULES_JSON_MAX_BYTES:
            return 1
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return 1
    if isinstance(raw, dict):
        turn = _safe_int(raw.get("turn"))
        if turn > 0:
            return turn
    return 1


def _escape_rule_cell(value: Any) -> str:
    """Escape a rule cell for `50-rules.md` (`|` -> `｜`, CR/LF -> space, empty -> `-`)."""
    if value is None:
        return "-"
    if isinstance(value, list):
        text = "、".join(str(item) for item in value) if value else "-"
    elif isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = str(value).strip()
    if not text:
        return "-"
    return re.sub(r"[\r\n]+", " ", text).replace("|", "｜")


def _clip(text: str, limit: int) -> str:
    """Clip `text` to `limit` characters with an ellipsis when exceeded."""
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _cap_lines(lines: list[str], max_lines: int = RULES_CONTEXT_MAX_LINES) -> list[str]:
    """Ensure rendered output does not exceed `max_lines` lines."""
    if len(lines) <= max_lines:
        return lines
    compact = [line for line in lines if line.strip()]
    if len(compact) <= max_lines:
        return compact
    return [*compact[: max_lines - 1], f"<!-- truncated to {max_lines} lines -->"]


def _assemble_rules_markdown(
    active_rows: Sequence[dict[str, Any]],
    total_active: int,
    retired_rows: Sequence[dict[str, Any]],
    retired_pool_len: int,
    clipped_active: bool,
) -> str:
    """Assemble `50-rules.md` (zero YAML frontmatter) from prepared active/retired rows."""
    lines: list[str] = ["# 动态规则与墓碑 (Session Rules & Tombstones)"]
    if active_rows:
        lines.append("| ID | 版本 | 作用域 (Scope) | 生效规则内容 (Active Rule) |")
        lines.append("|---|---|---|---|")
        for row in active_rows:
            lines.append(f"| {row['id_cell']} | v{row['version']} | {row['scope_cell']} | {row['text']} |")
    else:
        lines.append("- **当前生效规则 (Active Rules)**: （无）")

    hidden_active = total_active - len(active_rows)
    if hidden_active > 0 and clipped_active:
        lines.append(
            f"- ℹ️ 另有 {hidden_active} 条生效规则未展开，且部分规则已折叠摘要；"
            '调用 manage_rules(action="list") 查看全部。'
        )
    elif hidden_active > 0:
        lines.append(f'- ℹ️ 另有 {hidden_active} 条生效规则未完整展开；调用 manage_rules(action="list") 查看全部。')
    elif clipped_active:
        lines.append('- ℹ️ 部分规则已折叠摘要；调用 manage_rules(action="list") 查看全文。')

    lines.append("## 🚫 已废弃规则（严禁复活或模仿）")
    if retired_rows:
        lines.append("| 墓碑ID | 作用域 | 已废弃规则（禁止执行/禁止重新添加） | 废弃原因 |")
        lines.append("|---|---|---|---|")
        for row in retired_rows:
            lines.append(f"| {row['id_cell']} | {row['scope_cell']} | {row['text']} | {row['reason']} |")
        if retired_pool_len > len(retired_rows):
            lines.append(
                f"- ℹ️ 另有 {retired_pool_len - len(retired_rows)} 条近期已废弃规则未展开；"
                '调用 manage_rules(action="list") 查看全部。'
            )
    else:
        lines.append("- （无已废弃规则）")

    lines.append(RULES_FOOTER)
    lines = _cap_lines(lines, RULES_CONTEXT_MAX_LINES)
    return "\n".join(lines) + "\n"


def _apply_active_clip(rows: Sequence[dict[str, Any]], *, pinned_target: bool, cap: int) -> bool:
    """Clip either pinned or unpinned active rows to `cap` and return whether any active row is clipped."""
    for row in rows:
        if row["pinned"] is pinned_target:
            orig = row["orig_text"]
            row["text"] = _clip(orig, cap)
            row["clipped"] = len(orig) > cap
    return any(row["clipped"] for row in rows)


def render_rules_markdown(staging_dir: str, data: dict[str, Any]) -> str:
    """Render `context/50-rules.md` (zero frontmatter, <= 60 lines, <= 5500 chars via 5-stage degradation)."""
    visible = visible_rule_scopes(staging_dir)
    all_rules = [r for r in (data.get("rules") or []) if isinstance(r, dict)]
    scoped = [r for r in all_rules if _rule_scope(r) in visible]
    active = _sort_active_rules([r for r in scoped if r.get("status") == "active"])
    retired = [r for r in scoped if r.get("status") == "retired"]

    total_active = len(active)
    active_rows: list[dict[str, Any]] = []
    for r in active[:RULES_ACTIVE_RENDER_CAP]:
        rid = str(r.get("id") or "")
        pinned = _is_pinned(r)
        id_cell = _escape_rule_cell(f"📌 {rid}" if pinned else rid)
        orig_text = _escape_rule_cell(r.get("text"))
        active_rows.append(
            {
                "id_cell": id_cell,
                "version": r.get("version", 1),
                "scope_cell": _escape_rule_cell(_rule_scope(r)),
                "orig_text": orig_text,
                "text": orig_text,
                "pinned": pinned,
                "clipped": False,
            }
        )

    retired_slice = retired[-RULES_RETIRED_RENDER_CAP:]
    retired_pool_len = len(retired_slice)
    retired_rows: list[dict[str, Any]] = []
    for r in retired_slice:
        orig_text = _escape_rule_cell(r.get("text"))
        orig_reason = _escape_rule_cell(r.get("retire_reason") or "用户废除")
        retired_rows.append(
            {
                "id_cell": _escape_rule_cell(r.get("id")),
                "scope_cell": _escape_rule_cell(_rule_scope(r)),
                "orig_text": orig_text,
                "text": orig_text,
                "orig_reason": orig_reason,
                "reason": orig_reason,
            }
        )

    # Stage 0: full render within cap.
    rendered = _assemble_rules_markdown(active_rows, total_active, retired_rows, retired_pool_len, False)
    if len(rendered) <= RULES_CONTEXT_MAX_CHARS:
        return rendered

    # Stage 1: clip tombstone text & reason.
    for row in retired_rows:
        row["text"] = _clip(row["orig_text"], _TOMB_TEXT_CLIP)
        row["reason"] = _clip(row["orig_reason"], _TOMB_REASON_CLIP)
    rendered = _assemble_rules_markdown(active_rows, total_active, retired_rows, retired_pool_len, False)
    if len(rendered) <= RULES_CONTEXT_MAX_CHARS:
        return rendered

    # Stage 2: drop oldest tombstones down to `_MIN_TOMBSTONES` (3).
    while len(retired_rows) > _MIN_TOMBSTONES and len(rendered) > RULES_CONTEXT_MAX_CHARS:
        retired_rows.pop(0)
        rendered = _assemble_rules_markdown(active_rows, total_active, retired_rows, retired_pool_len, False)
    if len(rendered) <= RULES_CONTEXT_MAX_CHARS:
        return rendered

    # Stage 3: binary-search largest clip width for unpinned active rules in [80, max_unpinned].
    unpinned = [row for row in active_rows if not row["pinned"]]
    if unpinned:
        max_unpinned = max(len(row["orig_text"]) for row in unpinned)
        if max_unpinned >= _ACTIVE_CLIP_FLOOR:
            lo, hi = _ACTIVE_CLIP_FLOOR, max_unpinned
            best: str | None = None
            while lo <= hi:
                mid = (lo + hi) // 2
                clipped = _apply_active_clip(active_rows, pinned_target=False, cap=mid)
                cand = _assemble_rules_markdown(active_rows, total_active, retired_rows, retired_pool_len, clipped)
                if len(cand) <= RULES_CONTEXT_MAX_CHARS:
                    best = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best is not None:
                return best
            clipped = _apply_active_clip(active_rows, pinned_target=False, cap=_ACTIVE_CLIP_FLOOR)
            rendered = _assemble_rules_markdown(active_rows, total_active, retired_rows, retired_pool_len, clipped)
            if len(rendered) <= RULES_CONTEXT_MAX_CHARS:
                return rendered

    # Stage 4: pop trailing unpinned active rules while keeping pinned rows intact.
    while len(rendered) > RULES_CONTEXT_MAX_CHARS:
        last_unpinned = next(
            (idx for idx in range(len(active_rows) - 1, -1, -1) if not active_rows[idx]["pinned"]),
            None,
        )
        if last_unpinned is None:
            break
        active_rows.pop(last_unpinned)
        clipped = any(row["clipped"] for row in active_rows)
        rendered = _assemble_rules_markdown(active_rows, total_active, retired_rows, retired_pool_len, clipped)
    if len(rendered) <= RULES_CONTEXT_MAX_CHARS:
        return rendered

    # Stage 5: extreme fallback when pinned rows alone exceed budget — binary-search pinned clip in [20, max_pinned].
    pinned_only = [row for row in active_rows if row["pinned"]]
    if pinned_only:
        max_pinned = max(len(row["orig_text"]) for row in pinned_only)
        if max_pinned >= _PINNED_CLIP_FLOOR:
            lo, hi = _PINNED_CLIP_FLOOR, max_pinned
            best_pinned: str | None = None
            while lo <= hi:
                mid = (lo + hi) // 2
                clipped = _apply_active_clip(active_rows, pinned_target=True, cap=mid)
                cand = _assemble_rules_markdown(active_rows, total_active, retired_rows, retired_pool_len, clipped)
                if len(cand) <= RULES_CONTEXT_MAX_CHARS:
                    best_pinned = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best_pinned is not None:
                return best_pinned
            clipped = _apply_active_clip(active_rows, pinned_target=True, cap=_PINNED_CLIP_FLOOR)
            rendered = _assemble_rules_markdown(active_rows, total_active, retired_rows, retired_pool_len, clipped)

    return rendered


def list_rules(
    staging_dir: str,
    *,
    scope: str | None = None,
    include_retired: bool = True,
) -> dict[str, Any]:
    """Read-only, lock-free inspection of session rules (never creates `staging_dir` or `game/`)."""
    _, rules_path, _, _, _ = jail_rules_paths(staging_dir, create_dirs=False)

    clean_scope: str | None = None
    if scope is not None:
        if not isinstance(scope, str) or not RULE_SCOPE_TOOL_RE.fullmatch(scope.strip()):
            raise RuleStoreError("BAD_REQUEST", "invalid 'scope'")
        clean_scope = scope.strip()

    if not os.path.exists(rules_path):
        data: dict[str, Any] = {"counter": 0, "rules": []}
    else:
        data = _read_validated_rules_json(staging_dir, rules_path, create_if_missing=False)

    visible = visible_rule_scopes(staging_dir)
    all_rules = [dict(r) for r in data["rules"] if isinstance(r, dict)]
    filtered = all_rules
    if clean_scope is not None:
        filtered = [r for r in all_rules if _rule_scope(r) in ("global", clean_scope)]

    active = _sort_active_rules([r for r in filtered if r.get("status") == "active"])
    retired = [r for r in filtered if r.get("status") == "retired"]

    return {
        "ok": True,
        "counter": max(0, _safe_int(data.get("counter", len(all_rules)))),
        "visible_scopes": sorted(visible),
        "active": active,
        "retired": retired if include_retired else [],
        "total_active": len(active),
        "total_retired": len(retired),
    }


def mutate_rules(
    staging_dir: str,
    *,
    action: str,
    rule_id: str | None = None,
    text: str | None = None,
    scope: str | None = None,
    reason: str | None = None,
    pinned: bool | None = None,
    force_revive: bool = False,
    user_turn: int | None = None,
    allow_instance_hash: bool = True,
    require_visible_scope: bool = True,
    timeout: float = RULES_LOCK_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Validate, lock, mutate `game/rules.json`, and atomically re-render `context/50-rules.md`."""
    if not isinstance(action, str) or action not in RULES_ACTIONS:
        raise RuleStoreError("BAD_REQUEST", "'action' must be 'add', 'update', 'retire', 'revive', or 'pin'")

    norm_rule_id: str | None = None
    if action == "add":
        if rule_id is not None:
            raise RuleStoreError("BAD_REQUEST", "'rule_id' is not valid when action is 'add'")
    else:
        if rule_id is None:
            raise RuleStoreError("BAD_REQUEST", f"'rule_id' is required when action is '{action}'")
        if not isinstance(rule_id, str) or "\x00" in rule_id or len(rule_id) > 32:
            raise RuleStoreError("BAD_REQUEST", "invalid 'rule_id'")
        m = RULE_ID_RE.fullmatch(rule_id.strip())
        if not m:
            raise RuleStoreError("BAD_REQUEST", "invalid 'rule_id'")
        norm_rule_id = f"R{m.group(1)}"

    clean_text: str | None = None
    if action in ("retire", "pin"):
        if text is not None:
            raise RuleStoreError("BAD_REQUEST", f"'text' is not valid when action is '{action}'")
    elif action in ("add", "update") or text is not None:
        if not isinstance(text, str) or "\x00" in text or len(text) > 4096:
            raise RuleStoreError("BAD_REQUEST", "'text' must be a non-empty string")
        stripped = text.strip()
        if not stripped:
            raise RuleStoreError("BAD_REQUEST", "'text' must not be empty")
        if len(stripped.encode("utf-8")) > RULE_TEXT_MAX_BYTES:
            raise RuleStoreError("VALIDATION_ERROR", f"rule text exceeds {RULE_TEXT_MAX_BYTES} UTF-8 bytes")
        clean_text = stripped

    scope_re = RULE_SCOPE_TOOL_RE if allow_instance_hash else RULE_SCOPE_RPC_RE
    norm_scope: str | None = "global" if action == "add" else None
    if scope is not None:
        if not isinstance(scope, str) or not scope_re.fullmatch(scope):
            raise RuleStoreError("BAD_REQUEST", "invalid 'scope'")
        norm_scope = scope

    clean_reason = ""
    if reason is not None:
        if action != "retire":
            raise RuleStoreError("BAD_REQUEST", "'reason' is only valid when action is 'retire'")
        if not isinstance(reason, str) or "\x00" in reason or len(reason) > RULE_REASON_MAX_CHARS:
            raise RuleStoreError("BAD_REQUEST", f"'reason' must be a string (≤ {RULE_REASON_MAX_CHARS} chars)")
        clean_reason = reason.strip()

    norm_pinned: bool | None = None
    if pinned is not None:
        if action != "pin":
            raise RuleStoreError("BAD_REQUEST", "'pinned' is only valid when action is 'pin'")
        if not isinstance(pinned, bool):
            raise RuleStoreError("BAD_REQUEST", "'pinned' must be a boolean")
        norm_pinned = pinned

    if not isinstance(force_revive, bool):
        raise RuleStoreError("BAD_REQUEST", "'force_revive' must be a boolean")
    if force_revive and action not in ("add", "update"):
        raise RuleStoreError("BAD_REQUEST", "'force_revive' is only valid when action is 'add' or 'update'")

    # Pre-check paths and existence before creating game/ or acquiring lock.
    _, rules_path, _, _, rules_md_path = jail_rules_paths(staging_dir, create_dirs=False)
    if action != "add" and not os.path.exists(rules_path):
        raise RuleStoreError("NOT_FOUND", "rules.json not found")

    def _check_visible_scope() -> None:
        if (
            require_visible_scope
            and action in ("add", "update", "revive")
            and norm_scope is not None
            and norm_scope != "global"
        ):
            visible = visible_rule_scopes(staging_dir)
            if norm_scope not in visible:
                sorted_visible = sorted(visible)
                raise RuleStoreError(
                    "BAD_REQUEST",
                    f"Scope '{norm_scope}' is not active in this session (active scopes: {sorted_visible}). "
                    "Use scope='global' for session-wide rules.",
                    details={"visible_scopes": sorted_visible},
                )

    _check_visible_scope()

    with with_rules_lock(staging_dir, timeout=timeout):
        _check_visible_scope()
        data = _read_validated_rules_json(staging_dir, rules_path, create_if_missing=(action == "add"))
        rules: list[dict[str, Any]] = [r for r in data["rules"] if isinstance(r, dict)]
        data["rules"] = rules
        meta: dict[str, Any] = {
            "duplicate": False,
            "revived": False,
            "already_active": False,
            "pin_changed": False,
            "similar_tombstone": None,
        }
        now_iso = datetime.now(UTC).isoformat()

        def _persist() -> None:
            jail_rules_paths(staging_dir, create_dirs=True)
            atomic_write_text(rules_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            atomic_write_text(rules_md_path, render_rules_markdown(staging_dir, data))

        def _result(target_rule: dict[str, Any]) -> dict[str, Any]:
            sim = meta["similar_tombstone"]
            return {
                "ok": True,
                "action": action,
                "rule": dict(target_rule),
                "rules": [dict(r) for r in data["rules"]],
                "counter": max(0, _safe_int(data.get("counter", len(data["rules"])))),
                "duplicate": bool(meta["duplicate"]),
                "revived": bool(meta["revived"]),
                "already_active": bool(meta["already_active"]),
                "pin_changed": bool(meta["pin_changed"]),
                "similar_tombstone": sim,
                "warning": _format_similar_warning(sim),
            }

        if action == "add":
            assert clean_text is not None
            dup = _find_active_duplicate(rules, clean_text)
            tomb = _find_tombstone_rule(rules, clean_text)
            if tomb is not None:
                if not force_revive:
                    raise RuleStoreError(
                        "RULE_TOMBSTONE_CONFLICT",
                        f"rule conflicts with retired tombstone {tomb['id']}",
                        details={
                            "tombstone_id": str(tomb.get("id") or ""),
                            "tombstone_text": str(tomb.get("text") or ""),
                        },
                    )
                if dup is not None:
                    meta["duplicate"] = True
                    return _result(dup)
                tomb["status"] = "active"
                tomb["version"] = _safe_int(tomb.get("version") or 1, 1) + 1
                tomb["text"] = clean_text
                tomb["scope"] = norm_scope or "global"
                tomb["revived_at"] = now_iso
                tomb.pop("retire_reason", None)
                tomb.pop("retired_at", None)
                meta["revived"] = True
                _persist()
                return _result(tomb)

            if dup is not None:
                meta["duplicate"] = True
                return _result(dup)

            meta["similar_tombstone"] = _find_similar_tombstone_rule(rules, clean_text)
            data["counter"] = _safe_int(data.get("counter", len(rules))) + 1
            eff_turn = (
                user_turn
                if (isinstance(user_turn, int) and not isinstance(user_turn, bool) and user_turn > 0)
                else _read_scene_turn(staging_dir)
            )
            rec: dict[str, Any] = {
                "id": f"R{data['counter']}",
                "version": 1,
                "scope": norm_scope or "global",
                "status": "active",
                "text": clean_text,
                "turn": eff_turn,
                "created_at": now_iso,
            }
            rules.append(rec)
            _persist()
            return _result(rec)

        assert norm_rule_id is not None
        target = _find_rule_in_list(rules, norm_rule_id)
        if target is None:
            raise RuleStoreError(
                "NOT_FOUND",
                f"rule '{norm_rule_id}' not found",
                details={"available_ids": [str(r.get("id") or "") for r in rules]},
            )

        if action == "update":
            assert clean_text is not None
            was_retired = target.get("status") == "retired"
            if was_retired and not force_revive:
                raise RuleStoreError(
                    "RULE_TOMBSTONE_CONFLICT",
                    f"rule {target['id']} is retired",
                    details={
                        "tombstone_id": str(target.get("id") or ""),
                        "tombstone_text": str(target.get("text") or ""),
                    },
                )
            tomb = _find_tombstone_rule(rules, clean_text)
            if tomb is not None and tomb.get("id") != target.get("id") and not force_revive:
                raise RuleStoreError(
                    "RULE_TOMBSTONE_CONFLICT",
                    f"rule conflicts with retired tombstone {tomb['id']}",
                    details={
                        "tombstone_id": str(tomb.get("id") or ""),
                        "tombstone_text": str(tomb.get("text") or ""),
                    },
                )
            dup = _find_active_duplicate(rules, clean_text, exclude=target)
            if dup is not None:
                raise RuleStoreError("BAD_REQUEST", f"rule duplicates active rule {dup['id']}")
            others = [r for r in rules if r is not target]
            meta["similar_tombstone"] = _find_similar_tombstone_rule(others, clean_text)
            target["text"] = clean_text
            target["status"] = "active"
            if norm_scope is not None:
                target["scope"] = norm_scope
            target["version"] = _safe_int(target.get("version") or 1, 1) + 1
            target["updated_at"] = now_iso
            if was_retired:
                target["revived_at"] = now_iso
                target.pop("retire_reason", None)
                target.pop("retired_at", None)
                meta["revived"] = True
            _persist()
            return _result(target)

        if action == "retire":
            target["status"] = "retired"
            target["retire_reason"] = clean_reason or "用户指令废除"
            target["retired_at"] = now_iso
            target.pop("pinned", None)
            _persist()
            return _result(target)

        if action == "revive":
            if target.get("status") == "active":
                meta["already_active"] = True
                return _result(target)
            candidate_text = clean_text if clean_text is not None else str(target.get("text") or "")
            dup = _find_active_duplicate(rules, candidate_text, exclude=target)
            if dup is not None:
                raise RuleStoreError("BAD_REQUEST", f"rule duplicates active rule {dup['id']}")
            tomb = _find_tombstone_rule(rules, candidate_text)
            if tomb is not None and tomb.get("id") != target.get("id"):
                raise RuleStoreError(
                    "RULE_TOMBSTONE_CONFLICT",
                    f"rule conflicts with retired tombstone {tomb['id']}",
                    details={
                        "tombstone_id": str(tomb.get("id") or ""),
                        "tombstone_text": str(tomb.get("text") or ""),
                    },
                )
            if clean_text is not None:
                others = [r for r in rules if r is not target]
                meta["similar_tombstone"] = _find_similar_tombstone_rule(others, clean_text)
                target["text"] = clean_text
                target["updated_at"] = now_iso
            if norm_scope is not None:
                target["scope"] = norm_scope
            target["status"] = "active"
            target["version"] = _safe_int(target.get("version") or 1, 1) + 1
            target["revived_at"] = now_iso
            target.pop("retire_reason", None)
            target.pop("retired_at", None)
            meta["revived"] = True
            _persist()
            return _result(target)

        # pin
        if target.get("status") == "retired":
            raise RuleStoreError("BAD_REQUEST", f"retired rule {target['id']} cannot be pinned")
        prev = _is_pinned(target)
        new_pinned = (not prev) if norm_pinned is None else bool(norm_pinned)
        changed = new_pinned != prev
        meta["pin_changed"] = changed
        if changed:
            target["pinned"] = new_pinned
            _persist()
        else:
            target.setdefault("pinned", new_pinned)
        return _result(target)


def sweep_tombstones(
    staging_dir: str,
    current_turn: Any,
    *,
    ttl_turns: int = TOMBSTONE_TTL_TURNS,
    timeout: float = 2.0,
) -> dict[str, list[str]]:
    """Stamp newly seen tombstones and purge those kept for `ttl_turns` user turns.

    A rule retired during turn `T` is stamped by the sweep of turn `T+1`, remains in `rules.json`
    and `50-rules.md` for turns `T+1..T+ttl_turns`, and is purged at turn `T+ttl_turns+1`.
    The stamp is tied to `retired_at` so revive -> retire gets a fresh TTL automatically.

    Returns:
        `{"stamped": [...], "purged": [...]}`.
    """
    if not isinstance(current_turn, int) or isinstance(current_turn, bool) or current_turn <= 0:
        return {"stamped": [], "purged": []}

    _, rules_path, _, _, rules_md_path = jail_rules_paths(staging_dir, create_dirs=False)
    if not os.path.isfile(rules_path):
        return {"stamped": [], "purged": []}

    try:
        pre_data = _read_validated_rules_json(staging_dir, rules_path, create_if_missing=False)
    except RuleStoreError as err:
        if err.code == "NOT_FOUND":
            return {"stamped": [], "purged": []}
        raise
    pre_rules = [r for r in pre_data["rules"] if isinstance(r, dict)]
    if not any(r.get("status") == "retired" or _TOMB_SINCE_KEY in r for r in pre_rules):
        return {"stamped": [], "purged": []}

    stamped: list[str] = []
    purged: list[str] = []
    with with_rules_lock(staging_dir, timeout=timeout):
        if not os.path.isfile(rules_path):
            return {"stamped": [], "purged": []}
        data = _read_validated_rules_json(staging_dir, rules_path, create_if_missing=False)
        kept: list[Any] = []
        changed = False
        for rule in data["rules"]:
            if not isinstance(rule, dict):
                kept.append(rule)
                continue
            if rule.get("status") == "retired":
                retired_at = rule.get("retired_at")
                since = rule.get(_TOMB_SINCE_KEY)
                since_turn = since.get("turn") if isinstance(since, dict) else None
                valid = (
                    isinstance(since, dict)
                    and since.get("retired_at") == retired_at
                    and isinstance(since_turn, int)
                    and not isinstance(since_turn, bool)
                    and 0 < since_turn <= current_turn
                )
                if not valid:
                    rule[_TOMB_SINCE_KEY] = {"turn": current_turn, "retired_at": retired_at}
                    stamped.append(str(rule.get("id") or ""))
                    changed = True
                    kept.append(rule)
                elif current_turn - since_turn >= ttl_turns:
                    purged.append(str(rule.get("id") or ""))
                    changed = True
                else:
                    kept.append(rule)
            else:
                if _TOMB_SINCE_KEY in rule:
                    rule.pop(_TOMB_SINCE_KEY, None)
                    changed = True
                kept.append(rule)

        if changed:
            data["rules"] = kept
            jail_rules_paths(staging_dir, create_dirs=True)
            atomic_write_text(rules_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            atomic_write_text(rules_md_path, render_rules_markdown(staging_dir, data))

    return {"stamped": stamped, "purged": purged}
