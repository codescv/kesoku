"""Request handlers for sessions, messages, modes, memory files, devices, media hydration and search.

Every handler has the signature `async (ctx: RequestContext, payload: dict) -> dict | Reply | None` and raises
`ProtocolError` for request failures. Persona / avatar / profile requests live in `persona.py`, memory
proposals in `proposals.py`, per-mode memory policies in `memory_policy.py`.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import difflib
import fcntl
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from kesoku.agent.llm import GeminiLLM
from kesoku.agent.memory_store import (
    default_pinned_cache,
    parse_memory_frontmatter,
    resolve_shared_profile_path,
    sync_role_memories,
)
from kesoku.agent.memory_writer import (
    atomic_write_text,
    normalize_rel_memory_path,
    validate_pinned_write,
    with_memory_lock,
)
from kesoku.agent.turn_executor import validate_llm_override
from kesoku.constants import MessageRole
from kesoku.context import KesokuContext
from kesoku.gateway.chatbot.app.host import Reply, RequestContext, realpath_within
from kesoku.gateway.chatbot.app.lexical import (
    DEFAULT_LEXICAL_MODEL,
    LEXICAL_CACHE_MAX,
    LEXICAL_MAX_CONCURRENT,
    LEXICAL_PREFETCH_CAP,
    LEXICAL_PREWARM_MAX_SENTENCES,
    LEXICAL_TEXT_MAX_CHARS,
    LEXICAL_TIMEOUT_SECONDS,
    LEXICAL_TOKEN_MAX_CHARS,
    SENTENCE_LEXICAL_CACHE_MAX,
    _join_note,
    _match_lex_token,
    _merge_lex_tokens,
    _parse_lexical_tokens,
    _render_lex_markdown,
    attach_spans,
    build_lexical_prompt,
    lexical_thinking_config_for_model,
    normalize_sentence_key,
    sanitize_lex_text,
    strip_ruby,
)
from kesoku.gateway.chatbot.app.lexical import (
    LEX_FIELDS as LEX_FIELDS,
)
from kesoku.gateway.chatbot.app.lexical import (
    _parse_lexical_token as _parse_lexical_token,
)
from kesoku.gateway.chatbot.app.media import probe_audio_duration_ms
from kesoku.gateway.chatbot.app.proposals import proposal_for_wire
from kesoku.gateway.chatbot.app.protocol import (
    AVATAR_REF_RE,
    LIMITS,
    MODE_ID_RE,
    ROLE_ID_RE,
    ProtocolError,
    bounded_int,
    optional_str,
    require_session_id,
    require_str,
)
from kesoku.gateway.chatbot.app.segments import media_file_rev, message_to_record
from kesoku.logger import setup_logger
from kesoku.utils.ui_markup import format_multi_selection

if TYPE_CHECKING:
    from kesoku.gateway.chatbot.app.adapter import AppChatbot

logger = setup_logger(__name__)

MEMORY_FILE_MAX_BYTES = 64 * 1024
MEMORY_LIST_MAX_FILES = 500
TITLE_MAX_CHARS = 120
# Placeholder titles that do not count as a user-chosen (manual) session title.
DEFAULT_SESSION_TITLES = ("", "新对话", "New Chat", "New Session")
# `media.hydrate` upload reuse lives in `MediaManager`'s single LRU under the session-independent scope below, so
# shared files (character avatars, artwork) are uploaded once and only re-signed afterwards. The TTL stays well
# below the relay bucket's 7-day object lifecycle so a cached object is always still present when re-signed.
HYDRATE_CACHE_SCOPE = "hydrate"
HYDRATE_UPLOAD_CACHE_TTL_SECONDS = 24 * 3600.0
# Upper bound on concurrent `media.hydrate` uploads (cache misses read + transfer whole files through the relay).
HYDRATE_MAX_CONCURRENCY = 4
# Shared total budget (< client's 60s hydrate timeout) and per-attempt RPC timeout for `media.hydrate`.
HYDRATE_TOTAL_BUDGET_SECONDS = 50.0
HYDRATE_ATTEMPT_TIMEOUT_SECONDS = 25.0
HYDRATE_MIN_RETRY_REMAINING_SECONDS = 5.0
PKMN_ART_REL = os.path.join("games", "pokemon_assistant", "data", "art")
PREFS_LIST_MAX_ITEMS = 16
PREFS_LIST_ITEM_MAX_CHARS = 40
PREFS_TEXT_MAX_CHARS = 600
ROSTER_KEY_MAX_CHARS = 120
ROSTER_REF_MAX_CHARS = 160
ROSTER_PROMPT_MAX_CHARS = 2000
ROSTER_JSON_MAX_BYTES = 1024 * 1024
CHARACTERS_JSON_MAX_BYTES = 4 * 1024 * 1024
ROSTER_MD_MAX_LINES = 40
ROSTER_MD_MAX_CHARS = 5500
ROSTER_MD_PROMPT_CELL_CHARS = 200
ROSTER_MD_BASE_CELL_CHARS = 80
PARTY_KEY_MAX_CHARS = 120
PARTY_JSON_MAX_BYTES = 512 * 1024
PARTY_GM_TIMEOUT_SECONDS = 15.0
PARTY_COMBAT_ROLES = frozenset({"player", "active"})
PARTY_MAX_COMBATANTS = 4
# `party.update{action: "dismiss"}`: only off-field members can be dismissed; their equipped gear is sold on the spot.
PARTY_DISMISSIBLE_ROLES = frozenset({"reserve", "support"})
PARTY_ACTIONS = ("deploy", "bench", "swap", "dismiss")
# Fallback resale rule (mirrors the reference `gm.py party dismiss`): a recorded purchase `cost` sells at 50%;
# otherwise `(base + per_point * points) * tier` with `points` from the item's numeric bonuses and triggers.
PARTY_RESALE_RATIO_PCT = 50
PARTY_SALE_BASE = 20
PARTY_SALE_PER_POINT = 10
PARTY_SALE_TRIGGER_FIELDS = ("on_miss", "on_crit", "combo_gain", "exclusive")
PARTY_SALE_SLOT_ORDER = ("weapon", "armor", "accessory")
PARTY_SALE_MAX_ITEMS = 16
PARTY_EVENT_MAX_ITEMS = 4
PARTY_EVENT_NOTE_MAX_CHARS = 200
_PARTY_DMG_MOD_RE = re.compile(r"([+-])\s*(\d+)\s*$")
_PARTY_DICE_RE = re.compile(r"\d*\s*[dD]\s*\d+")
RULES_JSON_MAX_BYTES = 512 * 1024
RULES_GM_TIMEOUT_SECONDS = 15.0
RULES_ACTIONS = ("add", "update", "retire", "revive", "pin")
RULE_ID_RE = re.compile(r"^R?\d+$", re.IGNORECASE)
RULE_SCOPE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
RULE_TEXT_MAX_BYTES = LIMITS["RULE_TEXT_MAX_BYTES"]
RULE_REASON_MAX_CHARS = LIMITS["RULE_REASON_MAX_CHARS"]
RULES_CONTEXT_MAX_LINES = 40
_RULE_PREFIX_STRIP_RE = re.compile(r"^(?:定个规矩|加条规则|新规则|规则|规矩|从现在起|今后|以后)[：:\s，,]*")
TRANSLATOR_PREFS_KEYS = ("native_lang", "foreign_langs", "src_lang", "dst_lang", "formality")
WORKSPACE_LIST_MAX = 500
WORKSPACE_TEXT_MAX_BYTES = 256 * 1024
WORKSPACE_HIDDEN_DIRS = frozenset(
    {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)
WORKSPACE_BLOCKED_EXTS = (".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".pem", ".key", ".p12", ".pfx")
WORKSPACE_MEDIA_EXTS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".svg",
    ".wav",
    ".mp3",
    ".ogg",
    ".m4a",
    ".flac",
    ".mp4",
    ".webm",
)
WORKSPACE_WRITE_MAX_BYTES = 10 * 1024 * 1024
WORKSPACE_DOWNLOAD_MAX_BYTES = 15 * 1024 * 1024
# Engine<->relay text frames are capped at 1 MiB, so larger downloads go through a signed media URL instead.
WORKSPACE_DOWNLOAD_INLINE_MAX_BYTES = 640 * 1024
WORKSPACE_DELETE_SCAN_MAX_ENTRIES = 20000
# Top-level `$AWD` directories that may be edited inside but never deleted as a whole.
WORKSPACE_PROTECTED_TOP_DIRS = frozenset({"roles", "instructions", "skills", "sessions"})
_WORKSPACE_DB_NAME_RE = re.compile(r"\.(?:db|sqlite3?)(?:[-.][a-z0-9_-]*)*$", re.IGNORECASE)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_FRONTMATTER_BLOCK_RE = re.compile(r"\A---\r?\n(?P<body>.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_VISIBILITY_LINE_RE = re.compile(r"^visibility\s*:.*$", re.MULTILINE)
CROSS_CHANNEL_IGNORE_GLOBS = ["game-*"]
_CLIENT_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high"})


def _encode_cursor(updated_at: float, session_id: str) -> str:
    """Encode a keyset cursor for `session.list`."""
    return f"{updated_at:.6f}:{session_id}"


def _decode_cursor(raw: Any) -> tuple[float, str] | None:
    """Decode a `session.list` cursor (None when absent); raises BAD_REQUEST when malformed."""
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or ":" not in raw or len(raw) > 100:
        raise ProtocolError("BAD_REQUEST", "invalid cursor")
    ts_part, sid = raw.split(":", 1)
    try:
        return float(ts_part), sid
    except ValueError as e:
        raise ProtocolError("BAD_REQUEST", "invalid cursor") from e


def set_frontmatter_visibility(text: str, visibility: str) -> str:
    """Return `text` with its YAML frontmatter `visibility:` set (adding a frontmatter block when absent)."""
    m = _FRONTMATTER_BLOCK_RE.match(text)
    line = f"visibility: {visibility}"
    if m:
        body = m.group("body")
        if _VISIBILITY_LINE_RE.search(body):
            new_body = _VISIBILITY_LINE_RE.sub(line, body, count=1)
        else:
            new_body = body.rstrip("\n") + "\n" + line
        return f"---\n{new_body}\n---\n" + text[m.end() :]
    return f"---\n{line}\n---\n" + text


@dataclass(slots=True)
class _InflightLexical:
    """One in-flight (or queued pre-warm) whole-sentence lexical LLM analysis shared across callers."""

    future: asyncio.Future[list[dict[str, Any]]]
    prefetch: bool
    queued: bool = False


def _is_thinking_unsupported_error(err: BaseException) -> bool:
    """Return True when a provider error indicates thinking_budget/thinking_level is rejected."""
    msg = str(err).lower()
    return "thinking" in msg and any(k in msg for k in ("400", "invalid", "not supported", "unsupported", "budget"))


def _validate_choices_list(raw: Any, field_name: str) -> list[str]:
    """Validate a non-empty list of 1..20 choice strings (each non-empty and <= 500 chars after stripping).

    Args:
        raw: Untrusted payload field value.
        field_name: Field name used in the `ProtocolError` message.

    Returns:
        List of stripped choice strings.
    """
    if not isinstance(raw, list) or not raw or len(raw) > 20:
        raise ProtocolError("BAD_REQUEST", f"{field_name} must be a non-empty list of strings")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ProtocolError("BAD_REQUEST", f"{field_name} must be a non-empty list of strings")
        stripped = item.strip()
        if not stripped or len(stripped) > 500:
            raise ProtocolError("BAD_REQUEST", f"{field_name} must be a non-empty list of strings")
        cleaned.append(stripped)
    return cleaned


def _sanitize_event_label(value: str) -> str:
    """Collapse CR/LF and neutralize angle brackets in a pending client-event label."""
    return re.sub(r"[\r\n]+", " ", value).replace("<", "＜").replace(">", "＞").strip()


class RequestHandlers:
    """Core request handlers bound to an `AppChatbot`."""

    def __init__(self, app: AppChatbot) -> None:
        """Bind handlers to the adapter."""
        self.app = app
        self._lexical_cache: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()
        self._sentence_lexical_cache: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
        self._sentence_inflight: dict[tuple[str, str], _InflightLexical] = {}
        self._lexical_active_calls: int = 0
        self._lexical_llm_entry: tuple[tuple[Any, ...], Any] | None = None
        self._zero_thinking_unsupported_models: set[str] = set()
        self._low_thinking_unsupported_models: set[str] = set()
        self._prewarm_sem = asyncio.Semaphore(LEXICAL_PREFETCH_CAP)
        self._prewarm_tasks: set[asyncio.Task[Any]] = set()
        # `media.hydrate`: bounded concurrency + single-flight per (realpath, st_mtime_ns, st_size).
        self._hydrate_semaphore = asyncio.Semaphore(HYDRATE_MAX_CONCURRENCY)
        self._hydrate_inflight: dict[tuple[str, int, int], asyncio.Task[dict[str, Any]]] = {}
        self._clock: Callable[[], float] = time.monotonic
        # Per-canonical-path ref-counted locks serializing workspace writes/deletes.
        self._workspace_locks: dict[str, tuple[asyncio.Lock, int]] = {}
        self._mode_defaults_lock = asyncio.Lock()
        self._workspace_id: str | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def db(self) -> Any:
        """Synchronous database manager."""
        return self.app.sync_db

    async def _get_session(self, session_id: str) -> Any:
        session = await self.app.gateway.db.get_session(session_id)
        if session is None:
            raise ProtocolError("NOT_FOUND", "session not found")
        return session

    def _role_exists(self, role: str) -> bool:
        if not ROLE_ID_RE.match(role) and role != "default":
            return False
        path = os.path.join(self.app.roles_dir, role)
        return os.path.isdir(path) and realpath_within(self.app.roles_dir, path)

    def _validate_role(self, role: Any) -> str:
        if not isinstance(role, str) or not (ROLE_ID_RE.match(role) or role == "default"):
            raise ProtocolError("BAD_REQUEST", "invalid role id")
        if not self._role_exists(role):
            raise ProtocolError("NOT_FOUND", f"role '{role}' not found")
        return role

    def _memories_dir(self, role: str) -> str:
        return os.path.join(self.app.roles_dir, role, "memories")

    def _all_channel_ids(self) -> list[str]:
        cfg = self.app.kconfig
        ids = {self.app.chatbot_id}
        for d in [cfg.discord, *cfg.chatbots.discord]:
            ids.add(d.chatbot_id)
        for w in [cfg.wechat, *cfg.chatbots.wechat]:
            ids.add(w.chatbot_id)
        for g in [cfg.google_chat, *cfg.chatbots.google_chat]:
            ids.add(g.chatbot_id)
        for a in cfg.chatbots.app:
            ids.add(a.chatbot_id)
        ids.discard("cronjob")
        return sorted(ids)

    async def session_summary(self, row: dict[str, Any], head_seq: int | None = None) -> dict[str, Any]:
        """Build a `SessionSummary` from a `list_sessions_by_chatbots` row."""
        sid = row["session_id"]
        bindings: list[str] = list(row.get("chatbot_ids") or [])
        prefs = await asyncio.to_thread(self.db.get_app_session_prefs, sid)
        origin = (prefs or {}).get("origin_channel") or next(
            (b for b in bindings if b != self.app.chatbot_id), self.app.chatbot_id
        )
        mode_id = await asyncio.to_thread(self.app.policy.current_mode, sid)
        if head_seq is None:
            head_seq = await self.app.outbox.head(sid)
        return {
            "session_id": sid,
            "title": row.get("title") or "",
            "role": row.get("role") or "default",
            "chatbot_id": self.app.chatbot_id if self.app.chatbot_id in bindings else (bindings[0] if bindings else
                                                                                       self.app.chatbot_id),
            "origin_channel": origin,
            "mode_id": mode_id,
            "created_at": row.get("created_at"),
            "updated_at": row.get("updated_at"),
            "head_seq": int(head_seq or 0),
            "app_bound": self.app.chatbot_id in bindings,
        }

    async def summary_for(self, session_id: str) -> dict[str, Any]:
        """Return a `SessionSummary` for one session id."""
        session = await self._get_session(session_id)
        bindings = await asyncio.to_thread(self.db.list_channel_bindings, session_id)
        return await self.session_summary(
            {
                "session_id": session.id,
                "title": session.title,
                "created_at": session.created_at,
                "updated_at": session.updated_at,
                "role": session.role_name or "default",
                "chatbot_ids": sorted({b[0] for b in bindings}),
            }
        )

    async def _session_persona(self, session_id: str) -> tuple[str | None, str | None]:
        """Return `(role_id, display_name)` of the session persona (display name None when unknown)."""
        try:
            session = await self.app.gateway.db.get_session(session_id)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Session lookup failed for {session_id}: {e}")
            session = None
        role_id = (session.role_name if session else None) or self.app.app_config.default_role
        if not role_id:
            return None, None
        try:
            summary = await asyncio.to_thread(self.app.persona.registry.get, role_id)
        except Exception as e:  # noqa: BLE001 - a broken role.json must never break history
            logger.debug(f"Persona lookup failed for role {role_id}: {e}")
            summary = None
        name = (summary or {}).get("display_name")
        return role_id, name if isinstance(name, str) and name.strip() else None

    def default_llm_config(self) -> dict[str, Any]:
        """Return the engine's active default LLM config in wire `LlmOverride` shape."""
        cfg = self.app.kconfig
        provider = (cfg.agent.llm or "gemini").strip().lower()
        if provider == "claude":
            llm_provider = "claude"
            model_name = cfg.claude.model_name
            thinking_level = cfg.claude.thinking_level
            stream = cfg.claude.stream
        else:
            llm_provider = "gemini"
            model_name = cfg.gemini.model_name
            thinking_level = cfg.gemini.thinking_level
            stream = cfg.gemini.stream
        out: dict[str, Any] = {
            "llm": llm_provider,
            "model_name": str(model_name)[:80],
            "stream": bool(stream),
        }
        if isinstance(thinking_level, str) and thinking_level in _CLIENT_THINKING_LEVELS:
            out["thinking_level"] = thinking_level
        return out

    def mode_default_llms(self) -> dict[str, dict[str, Any]]:
        """Return per-mode configured LLM overrides sanitized for client `LlmOverrideSchema`."""
        out: dict[str, dict[str, Any]] = {}
        for mode in self.app.app_config.modes:
            if mode.llm_override is None:
                continue
            entry = mode.llm_override.model_dump(exclude_none=True)
            if isinstance(entry.get("model_name"), str):
                entry["model_name"] = entry["model_name"][:80]
            tl = entry.get("thinking_level")
            if tl is not None and (not isinstance(tl, str) or tl not in _CLIENT_THINKING_LEVELS):
                entry.pop("thinking_level", None)
            if entry:
                out[mode.id] = entry
        return out

    async def build_snapshot(self, session_id: str) -> dict[str, Any]:
        """Return the `session.snapshot` payload for `session_id`."""
        summary = await self.summary_for(session_id)
        msgs = await asyncio.to_thread(self.db.get_messages_page, session_id, None, 50, True)
        role_id, role_name = await self._session_persona(session_id)
        staging_dir = await self.app._staging_dir_for(session_id)
        if staging_dir and not realpath_within(self.app.sessions_dir, staging_dir):
            staging_dir = None
        records = [
            message_to_record(
                m,
                self.app.chatbot_id,
                role_id=role_id,
                role_display_name=role_name,
                workspace_dir=str(self.app.awd),
                staging_dir=staging_dir,
            )
            for m in msgs
        ]
        files, staging_rev = await self.app.state_watcher.snapshot(session_id)
        prefs = await asyncio.to_thread(self.db.get_app_session_prefs, session_id)
        llm_override = (prefs or {}).get("llm_override")
        mode_prefs = (prefs or {}).get("mode_prefs")
        pending_proposals: list[dict[str, Any]] = []
        try:
            rows = await asyncio.to_thread(self.app.proposals.store.list_sync, "pending", 50)
            pending_proposals = [proposal_for_wire(p) for p in rows if p.get("session_id") == session_id]
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Proposal snapshot lookup failed for {session_id}: {e}")
        payload: dict[str, Any] = {
            "session_id": session_id,
            "session": summary,
            "last_messages": records,
            "has_more": len(msgs) >= 50,
            "state_files": files,
            "staging_rev": staging_rev,
            "head_seq": summary["head_seq"],
            "origin_channel": summary["origin_channel"],
            "llm_override": llm_override,
            "default_llm": self.default_llm_config(),
            "mode_default_llms": self.mode_default_llms(),
            "mode_prefs": mode_prefs or {},
            "pending_proposals": pending_proposals,
            "prefs": {
                "llm_override": llm_override,
                "mode_prefs": mode_prefs,
            },
        }
        active = self.app.active_turn_snapshot(session_id)
        if active is not None:
            payload["active_turn"] = active
        return payload

    # ------------------------------------------------------------------ sync
    async def handle_sync_replay(self, ctx: RequestContext, payload: dict[str, Any]) -> None:
        """`sync.replay{session_id, after_seq, limit}` (relay-forwarded): unicast replay, then `sync.done|reset`."""
        session_id = require_session_id(payload)
        after = bounded_int(payload, "after_seq", 0, 0, 2**62)
        limit = bounded_int(payload, "limit", 500, 1, LIMITS["REPLAY_LIMIT_MAX"])
        result = await self.app.outbox.replay(session_id, after, limit)
        if result["reset"]:
            await self.app.send_to_device(
                ctx.device_id,
                "sync.reset",
                {"session_id": session_id, "reason": "OUTBOX_PRUNED", "head_seq": result["head_seq"]},
                reply_to=ctx.request_id,
                session_id=session_id,
            )
            return
        now = time.time()
        for env in result["events"]:
            out_env = {**env, "device_id": ctx.device_id}
            if out_env.get("type") == "media.ready" and isinstance(out_env.get("payload"), dict):
                exp = out_env["payload"].get("expires_at")
                if isinstance(exp, (int, float)) and exp - 30 <= now:
                    out_payload = dict(out_env["payload"])
                    out_payload.pop("url", None)
                    out_env["payload"] = out_payload
            await self.app.send_raw(out_env)
        done: dict[str, Any] = {
            "session_id": session_id,
            "replayed_through_seq": result["replayed_through_seq"],
            "head_seq": result["head_seq"],
            "has_more": result["has_more"],
        }
        active = self.app.active_turn_snapshot(session_id)
        if active is not None or not result["has_more"]:
            # An explicit null on the final page lets clients drop a stale typing indicator / preview.
            done["active_turn"] = active
        await self.app.send_to_device(ctx.device_id, "sync.done", done, reply_to=ctx.request_id, session_id=session_id)

    # ------------------------------------------------------------------ sessions
    async def handle_session_list(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`session.list{all_channels, role?, cursor?, limit}`."""
        all_channels = bool(payload.get("all_channels", False))
        role = optional_str(payload, "role", max_len=32)
        cursor = _decode_cursor(payload.get("cursor"))
        limit = bounded_int(payload, "limit", 50, 1, LIMITS["SESSION_LIST_MAX"])
        ids = self._all_channel_ids() if all_channels else [self.app.chatbot_id]
        rows = await self.app.gateway.list_sessions_by_chatbots(ids, role, cursor, limit + 1)
        has_more = len(rows) > limit
        rows = rows[:limit]
        heads = await self.app.outbox.heads([r["session_id"] for r in rows])
        sessions = [await self.session_summary(r, heads.get(r["session_id"], 0)) for r in rows]
        out: dict[str, Any] = {"sessions": sessions}
        if has_more and rows:
            out["next_cursor"] = _encode_cursor(float(rows[-1]["updated_at"]), rows[-1]["session_id"])
        return out

    async def handle_session_create(self, ctx: RequestContext, payload: dict[str, Any]) -> Reply:
        """`session.create{role?, title?, mode?, prefs?, llm_override?}` -> `session.snapshot`."""
        role_raw = payload.get("role")
        role = self._validate_role(role_raw) if role_raw else self.app.app_config.default_role
        raw_title = optional_str(payload, "title", max_len=TITLE_MAX_CHARS)
        title = raw_title or "New Session"
        # A client-supplied custom title is a manual choice that auto-naming must never overwrite.
        manual_title = (raw_title or "").strip() not in DEFAULT_SESSION_TITLES
        mode_id = optional_str(payload, "mode", max_len=40)
        if mode_id is not None and self.app.app_config.get_mode(mode_id) is None:
            raise ProtocolError("BAD_REQUEST", "unknown mode")
        prefs = payload.get("prefs")
        if prefs is not None and not isinstance(prefs, dict):
            raise ProtocolError("BAD_REQUEST", "prefs must be an object")
        if prefs:
            self._merge_prefs("", {}, prefs, mode_id=mode_id)  # validate before creating anything
        raw_llm_override = payload.get("llm_override")
        explicit_override: dict[str, Any] | None = None
        if raw_llm_override is not None:
            explicit_override = validate_llm_override(raw_llm_override, self.app.app_config.allowed_models)
            if explicit_override is None:
                raise ProtocolError("BAD_REQUEST", "llm_override is invalid or not in allowed_models")
        session_id = uuid.uuid4().hex[:8]
        channel_id = self.app.channel_for(session_id)
        await self.app.gateway.db.set_channel_role(self.app.chatbot_id, channel_id, role)
        await self.app.gateway.create_session(
            session_id=session_id,
            title=title.strip() or "New Session",
            chatbot_id=self.app.chatbot_id,
            channel_id=channel_id,
            role=role,
        )
        if manual_title:
            await self.app.gateway.db.update_session_title(session_id, title.strip(), title_source="manual")
        await asyncio.to_thread(
            self.db.upsert_app_session_prefs,
            session_id,
            origin_channel=self.app.chatbot_id,
            created_by_device=ctx.device_id,
        )
        await self.app.emit_session_event(
            session_id,
            "session.updated",
            {"session_id": session_id, "title": title, "role": role, "updated_at": time.time()},
        )
        if mode_id is not None and mode_id != "chat":
            if payload.get("defer_mode", True):
                await self.app.prepare_mode(session_id, mode_id, prefs or None)
            else:
                await self.app.start_mode(
                    session_id,
                    mode_id,
                    ctx.device_id,
                    prefs or None,
                    llm_override=explicit_override,
                )
        else:
            seed_prefs = await self.resolve_mode_seed_prefs(session_id, mode_id or "chat", prefs or None)
            if seed_prefs:
                await self.apply_mode_prefs(session_id, seed_prefs)
        if explicit_override is not None:
            await asyncio.to_thread(self.db.upsert_app_session_prefs, session_id, llm_override=explicit_override)
        return Reply("session.snapshot", await self.build_snapshot(session_id), session_id=session_id)

    async def handle_session_open(self, ctx: RequestContext, payload: dict[str, Any]) -> Reply:
        """`session.open{session_id}` -> `session.snapshot`."""
        session_id = require_session_id(payload)
        return Reply("session.snapshot", await self.build_snapshot(session_id), session_id=session_id)

    async def handle_session_rename(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`session.rename{session_id, title}`."""
        session_id = require_session_id(payload)
        title = require_str(payload, "title", max_len=TITLE_MAX_CHARS).strip()
        await self._get_session(session_id)
        await self.app.gateway.db.update_session_title(session_id, title, title_source="manual")
        now = time.time()
        await self.app.emit_session_event(
            session_id, "session.updated", {"session_id": session_id, "title": title, "updated_at": now}
        )
        return {"ok": True, "session_id": session_id, "title": title, "updated_at": now}

    async def handle_session_delete(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`session.delete{session_id}`: only sessions owned by the app channel may be deleted."""
        session_id = require_session_id(payload)
        await self._get_session(session_id)
        bindings = await asyncio.to_thread(self.db.list_channel_bindings, session_id)
        if any(b[0] != self.app.chatbot_id for b in bindings):
            raise ProtocolError("BAD_REQUEST", "sessions from other channels are read-only here")
        await self.app.gateway.delete_session(session_id)
        self.app.forget_session(session_id)
        await self.app.broadcast("session.deleted", {"session_id": session_id})
        return {"ok": True, "session_id": session_id, "deleted": True}

    def _session_notes_target(self, session: Any) -> tuple[str, str]:
        """Resolve and jail `(staging_dir, notes_path)` for `session` inside `sessions_dir`."""
        staging = os.path.join(self.app.sessions_dir, session.workspace_name)
        if not realpath_within(self.app.sessions_dir, staging):
            raise ProtocolError("BAD_REQUEST", "invalid session staging path")
        return staging, os.path.join(staging, "notes.md")

    async def handle_session_notes_get(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`session.notes.get{session_id}` -> `{session_id, content, bytes, updated_at}`."""
        session_id = require_session_id(payload)
        session = await self._get_session(session_id)
        staging, notes_path = self._session_notes_target(session)
        max_bytes = LIMITS["SESSION_NOTES_MAX_BYTES"]

        def _read() -> dict[str, Any]:
            if os.path.isfile(notes_path) and realpath_within(staging, notes_path):
                try:
                    with open(notes_path, "rb") as f:
                        raw = f.read(max_bytes)
                    st = os.stat(notes_path)
                except FileNotFoundError:
                    pass
                else:
                    text = raw.decode("utf-8", errors="ignore")
                    return {
                        "session_id": session_id,
                        "content": text,
                        "bytes": len(text.encode("utf-8")),
                        "updated_at": float(st.st_mtime),
                    }
            return {"session_id": session_id, "content": "", "bytes": 0, "updated_at": None}

        return await asyncio.to_thread(_read)

    async def handle_session_notes_put(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`session.notes.put{session_id, content}` -> atomic write / unlink + `state.sync` scan."""
        session_id = require_session_id(payload)
        content = payload.get("content")
        if not isinstance(content, str):
            raise ProtocolError("BAD_REQUEST", "content must be a string")
        if len(content.encode("utf-8")) > LIMITS["SESSION_NOTES_MAX_BYTES"]:
            raise ProtocolError("BAD_REQUEST", "notes too large")
        session = await self._get_session(session_id)
        staging, notes_path = self._session_notes_target(session)

        if not content.strip():
            def _clear() -> None:
                if os.path.isdir(notes_path) and not os.path.islink(notes_path):
                    raise ProtocolError("BAD_REQUEST", "notes path is a directory")
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(notes_path)

            await asyncio.to_thread(_clear)
            await self.app.state_watcher.scan(session_id)
            return {"session_id": session_id, "content": "", "bytes": 0, "updated_at": time.time()}

        def _write() -> tuple[int, float]:
            os.makedirs(staging, exist_ok=True)
            if not realpath_within(self.app.sessions_dir, staging):
                raise ProtocolError("BAD_REQUEST", "invalid session staging path")
            if os.path.islink(notes_path) or not realpath_within(staging, notes_path):
                raise ProtocolError("BAD_REQUEST", "invalid notes path")
            if os.path.isdir(notes_path):
                raise ProtocolError("BAD_REQUEST", "notes path is a directory")
            atomic_write_text(notes_path, content)
            st = os.stat(notes_path)
            return int(st.st_size), float(st.st_mtime)

        size, mtime = await asyncio.to_thread(_write)
        await self.app.state_watcher.scan(session_id)
        return {"session_id": session_id, "content": content, "bytes": size, "updated_at": mtime}

    async def handle_session_search(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`session.search{q, role?, all_channels?, limit}` over FTS5 messages + digests."""
        query = require_str(payload, "q", max_len=200).strip()
        role = optional_str(payload, "role", max_len=32)
        all_channels = bool(payload.get("all_channels", False))
        limit = bounded_int(payload, "limit", 20, 1, 50)
        roles = [role] if role else await asyncio.to_thread(self._list_role_ids)
        allowed_ids = set(self._all_channel_ids() if all_channels else [self.app.chatbot_id])

        def _search() -> list[dict[str, Any]]:
            hits: list[dict[str, Any]] = []
            for r in roles[:20]:
                for row in self.db.fts_search_messages(r, query, limit):
                    hits.append(
                        {
                            "session_id": row["session_id"],
                            "message_id": row.get("message_id"),
                            "snippet": str(row.get("raw_excerpt") or "")[:300],
                            "ts": float(row.get("ts") or 0.0),
                            "role": r,
                            "_rank": float(row.get("rank") or 0.0),
                        }
                    )
                for row in self.db.fts_search_digests(r, query, max(1, limit // 4)):
                    hits.append(
                        {
                            "session_id": row["session_id"],
                            "message_id": None,
                            "snippet": str(row.get("summary") or row.get("title") or "")[:300],
                            "ts": float(row.get("last_active_at") or 0.0),
                            "role": r,
                            "title": row.get("title") or "",
                            "_rank": float(row.get("rank") or 0.0),
                        }
                    )
            out: list[dict[str, Any]] = []
            seen: set[tuple[str, str | None]] = set()
            for h in sorted(hits, key=lambda x: x["_rank"]):
                key = (h["session_id"], h.get("message_id"))
                if key in seen:
                    continue
                bindings = {b[0] for b in self.db.list_channel_bindings(h["session_id"])}
                visible = bindings & allowed_ids
                if not visible:
                    continue
                seen.add(key)
                h.pop("_rank", None)
                h["chatbot_id"] = self.app.chatbot_id if self.app.chatbot_id in visible else sorted(visible)[0]
                out.append(h)
                if len(out) >= limit:
                    break
            return out

        return {"q": query, "hits": await asyncio.to_thread(_search)}

    def _list_role_ids(self) -> list[str]:
        try:
            names = sorted(os.listdir(self.app.roles_dir))
        except OSError:
            return ["default"]
        return [n for n in names if (ROLE_ID_RE.match(n) or n == "default") and self._role_exists(n)] or ["default"]

    async def handle_history_page(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`history.page{session_id, before_ts, limit}`."""
        session_id = require_session_id(payload)
        session = await self._get_session(session_id)
        before = payload.get("before_ts")
        if before is not None and (isinstance(before, bool) or not isinstance(before, (int, float))):
            raise ProtocolError("BAD_REQUEST", "before_ts must be a number")
        limit = bounded_int(payload, "limit", 50, 1, LIMITS["HISTORY_PAGE_MAX"])
        msgs = await asyncio.to_thread(self.db.get_messages_page, session_id, before, limit, True)
        role_id, role_name = await self._session_persona(session_id)
        staging_cand = os.path.join(self.app.sessions_dir, session.workspace_name)
        staging_dir = staging_cand if realpath_within(self.app.sessions_dir, staging_cand) else None
        return {
            "session_id": session_id,
            "messages": [
                message_to_record(
                    m,
                    self.app.chatbot_id,
                    role_id=role_id,
                    role_display_name=role_name,
                    workspace_dir=str(self.app.awd),
                    staging_dir=staging_dir,
                )
                for m in msgs
            ],
            "has_more": len(msgs) >= limit,
        }

    # ------------------------------------------------------------------ messages & turns
    async def handle_message_send(self, ctx: RequestContext, payload: dict[str, Any]) -> Reply:
        """Handle `message.send` with optional `llm_override`, `reply_to_question`, and `picked_choices`."""
        session_id = require_session_id(payload)
        client_msg_id = require_str(payload, "client_msg_id", max_len=64)
        text = payload.get("text", "")
        if not isinstance(text, str) or len(text) > LIMITS["MESSAGE_TEXT_MAX_CHARS"]:
            raise ProtocolError("BAD_REQUEST", "text must be a string within limits")
        attachments = payload.get("attachments") or []
        if not isinstance(attachments, list) or len(attachments) > LIMITS["ATTACHMENTS_MAX"]:
            raise ProtocolError("BAD_REQUEST", "attachments must be a list (≤ 10)")
        if not text.strip() and not attachments:
            raise ProtocolError("BAD_REQUEST", "empty message")
        llm_override = payload.get("llm_override")
        if llm_override is not None and validate_llm_override(llm_override, self.app.app_config.allowed_models) is None:
            raise ProtocolError("BAD_REQUEST", "llm_override is invalid or not in allowed_models")
        raw_picked = payload.get("picked_choices")
        cleaned_choices: list[str] | None = None
        if raw_picked is not None:
            cleaned_choices = _validate_choices_list(raw_picked, "picked_choices")
        extra: dict[str, Any] = {}
        raw_rtq = payload.get("reply_to_question")
        qid = raw_rtq.strip()[:64] if isinstance(raw_rtq, str) else ""
        if qid:
            extra["reply_to_question"] = qid
            if cleaned_choices:
                extra["ui_pick"] = {"question_message_id": qid, "choices": cleaned_choices}
        result = await self.app.ingest_app_message(
            session_id=session_id,
            device_id=ctx.device_id,
            client_msg_id=client_msg_id,
            text=text,
            attachments=attachments,
            llm_override=llm_override,
            extra_metadata=extra,
        )
        return Reply("message.ack", result, session_id=session_id)

    async def handle_ui_pick(self, ctx: RequestContext, payload: dict[str, Any]) -> Reply:
        """`ui.pick{session_id, question_message_id, choices}` == sending the formatted selection text."""
        session_id = require_session_id(payload)
        qid = require_str(payload, "question_message_id", max_len=64)
        cleaned_choices = _validate_choices_list(payload.get("choices"), "choices")
        text = cleaned_choices[0] if len(cleaned_choices) == 1 else format_multi_selection(cleaned_choices)
        result = await self.app.ingest_app_message(
            session_id=session_id,
            device_id=ctx.device_id,
            client_msg_id=str(payload.get("client_msg_id") or f"pick-{uuid.uuid4().hex[:12]}")[:64],
            text=text,
            attachments=[],
            llm_override=None,
            extra_metadata={"ui_pick": {"question_message_id": qid, "choices": cleaned_choices}},
        )
        return Reply("message.ack", result, session_id=session_id)

    async def handle_turn_stop(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`turn.stop{session_id}` -> gracefully stop the session worker."""
        session_id = require_session_id(payload)
        await self._get_session(session_id)
        agent = self.app.gateway.agent
        if agent is not None:
            await agent.stop_session_worker(session_id, immediate=False)
        self.app._active_turns.pop(session_id, None)
        return {"ok": True, "session_id": session_id, "stopped": True}

    # ------------------------------------------------------------------ modes & prefs
    async def handle_mode_start(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`mode.start{session_id, mode_id, prefs?, defer?}`: inject the configured launch prompt (or defer)."""
        session_id = require_session_id(payload)
        mode_id = require_str(payload, "mode_id", max_len=40)
        if self.app.app_config.get_mode(mode_id) is None:
            raise ProtocolError("BAD_REQUEST", "unknown mode")
        await self._get_session(session_id)
        prefs = payload.get("prefs")
        if prefs is not None and not isinstance(prefs, dict):
            raise ProtocolError("BAD_REQUEST", "prefs must be an object")
        defer = bool(payload.get("defer", False))
        ack = await self.app.start_mode(session_id, mode_id, ctx.device_id, prefs or None, defer=defer)
        return {"ok": True, "session_id": session_id, "mode_id": mode_id, **(ack or {})}

    async def handle_mode_stop(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`mode.stop{session_id, instance_id?, defer?}`: inject the configured stop prompt (or defer)."""
        session_id = require_session_id(payload)
        await self._get_session(session_id)
        defer = bool(payload.get("defer", False))
        ack = await self.app.stop_mode(
            session_id, ctx.device_id, optional_str(payload, "instance_id", max_len=64), defer=defer
        )
        return {"ok": True, "session_id": session_id, **(ack or {})}

    async def handle_mode_prefs_set(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`mode.prefs.set{session_id, prefs}`: persist opaque per-session prefs (≤ 4 KiB, zero LLM turns)."""
        session_id = require_session_id(payload)
        prefs = payload.get("prefs")
        if not isinstance(prefs, dict):
            raise ProtocolError("BAD_REQUEST", "prefs must be an object")
        await self._get_session(session_id)
        merged = await self.apply_mode_prefs(session_id, prefs)
        return {"ok": True, "session_id": session_id, "prefs": merged}

    async def handle_mode_defaults_get(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`mode.defaults.get{mode_id?}` -> `{defaults, default_llm, mode_default_llms}`."""
        mode_id = optional_str(payload, "mode_id", max_len=40)
        if mode_id is not None:
            mode_id = mode_id.strip()
            if not mode_id or "\x00" in mode_id or not MODE_ID_RE.fullmatch(mode_id):
                raise ProtocolError("BAD_REQUEST", "invalid mode_id")
        all_defaults = await asyncio.to_thread(self.db.get_app_mode_defaults)
        defaults = (
            ({mode_id: all_defaults[mode_id]} if mode_id in all_defaults else {})
            if mode_id is not None
            else all_defaults
        )
        return {
            "defaults": defaults,
            "default_llm": self.default_llm_config(),
            "mode_default_llms": self.mode_default_llms(),
        }

    async def handle_mode_defaults_set(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`mode.defaults.set{mode_id, prefs}` -> validate, merge & persist per-mode default prefs."""
        mode_id = require_str(payload, "mode_id", max_len=40).strip()
        if "\x00" in mode_id or self.app.app_config.get_mode(mode_id) is None:
            raise ProtocolError("BAD_REQUEST", "unknown mode")
        prefs = payload.get("prefs")
        if not isinstance(prefs, dict):
            raise ProtocolError("BAD_REQUEST", "prefs must be an object")
        async with self._mode_defaults_lock:
            all_defaults = await asyncio.to_thread(self.db.get_app_mode_defaults)
            existing = all_defaults.get(mode_id) or {}
            merged = self._merge_prefs("", existing, prefs, mode_id=mode_id)
            await asyncio.to_thread(self.db.set_app_mode_defaults_for, mode_id, merged)
        return {"mode_id": mode_id, "prefs": merged}

    async def resolve_mode_seed_prefs(
        self,
        session_id: str,
        mode_id: str,
        explicit_prefs: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Merge stored defaults for `mode_id` under existing session prefs and explicit `prefs`."""
        all_defaults = await asyncio.to_thread(self.db.get_app_mode_defaults)
        raw_defaults = all_defaults.get(mode_id) or {}
        valid_defaults: dict[str, Any] = {}
        for k, v in raw_defaults.items():
            try:
                self._merge_prefs(session_id, {}, {k: v}, mode_id=mode_id)
            except ProtocolError:
                continue
            valid_defaults[k] = v
        existing = (await asyncio.to_thread(self.db.get_app_session_prefs, session_id) or {}).get("mode_prefs") or {}
        patch: dict[str, Any] = {k: v for k, v in valid_defaults.items() if k not in existing}
        if explicit_prefs:
            patch.update(explicit_prefs)
        return patch or None

    async def apply_mode_prefs(self, session_id: str, prefs: dict[str, Any]) -> dict[str, Any]:
        """Merge `prefs` (None values delete) over the stored session `mode_prefs`, validate, persist and sync.

        Shared by `mode.prefs.set` and `mode.start{prefs}` / `session.create{mode, prefs}`.

        Returns:
            The merged prefs now stored for the session.

        Raises:
            ProtocolError: BAD_REQUEST for invalid keys / values, schema violations or > 4 KiB.
        """
        current = (await asyncio.to_thread(self.db.get_app_session_prefs, session_id) or {}).get("mode_prefs") or {}
        merged = self._merge_prefs(session_id, current, prefs)
        await asyncio.to_thread(self.db.upsert_app_session_prefs, session_id, mode_prefs=merged or None)
        await self._sync_mode_prefs_to_staging(session_id, merged)
        return merged

    def _merge_prefs(
        self,
        session_id: str,
        current: dict[str, Any],
        prefs: dict[str, Any],
        *,
        mode_id: str | None = None,
    ) -> dict[str, Any]:
        """Pure merge + validation of `prefs` over `current` (raises ProtocolError BAD_REQUEST when invalid)."""
        merged = {**current}
        for key, value in prefs.items():
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,40}", key):
                raise ProtocolError("BAD_REQUEST", "invalid prefs key")
            if value is None:
                merged.pop(key, None)
            elif isinstance(value, str):
                if "\x00" in value:
                    raise ProtocolError("BAD_REQUEST", "prefs string values must not contain NUL bytes")
                merged[key] = value
            elif isinstance(value, (int, float, bool)):
                merged[key] = value
            elif isinstance(value, list) and all(isinstance(v, (str, int, float, bool)) for v in value):
                if any(isinstance(v, str) and "\x00" in v for v in value):
                    raise ProtocolError("BAD_REQUEST", "prefs string values must not contain NUL bytes")
                merged[key] = value
            else:
                raise ProtocolError("BAD_REQUEST", "prefs values must be scalars or lists of scalars")
        self._validate_prefs_schema(session_id, merged, mode_id=mode_id)
        if len(json.dumps(merged, ensure_ascii=False).encode("utf-8")) > LIMITS["MODE_PREFS_MAX_BYTES"]:
            raise ProtocolError("BAD_REQUEST", f"prefs exceed {LIMITS['MODE_PREFS_MAX_BYTES'] // 1024} KiB")
        return merged

    async def _sync_mode_prefs_to_staging(self, session_id: str, prefs: dict[str, Any]) -> None:
        """Mirror `mode_prefs` into `context/05-app-prefs.md`, `game/pokemon.json` and `game/translator.json`."""
        try:
            session = await self._get_session(session_id)
        except Exception:  # noqa: BLE001
            return
        staging = os.path.join(self.app.sessions_dir, session.workspace_name)

        def _apply() -> bool:
            changed = False
            ctx_dir = os.path.join(staging, "context")
            prefs_md = os.path.join(ctx_dir, "05-app-prefs.md")
            if prefs:
                os.makedirs(ctx_dir, exist_ok=True)
                lines = ["## [App 模式偏好设置]"]
                for k, v in sorted(prefs.items()):
                    lines.append(f"- `{k}`: {v}")
                atomic_write_text(prefs_md, "\n".join(lines) + "\n")
                changed = True
            elif os.path.isfile(prefs_md):
                try:
                    os.remove(prefs_md)
                    changed = True
                except OSError:
                    pass

            pkmn_path = os.path.join(staging, "game", "pokemon.json")
            if ("game_version" in prefs or "pinned_context" in prefs) and os.path.isfile(pkmn_path):
                try:
                    with open(pkmn_path, encoding="utf-8") as f:
                        pdata = json.load(f)
                    if isinstance(pdata, dict):
                        if "game_version" in prefs:
                            pdata["game_version"] = prefs["game_version"]
                        if "pinned_context" in prefs:
                            pdata["pinned_context"] = prefs["pinned_context"]
                        atomic_write_text(pkmn_path, json.dumps(pdata, ensure_ascii=False, indent=2) + "\n")
                        changed = True
                except (OSError, ValueError):
                    pass

            tr_path = os.path.join(staging, "game", "translator.json")
            tr_updates = {k: prefs[k] for k in TRANSLATOR_PREFS_KEYS if k in prefs}
            if tr_updates and os.path.isfile(tr_path):
                try:
                    with open(tr_path, encoding="utf-8") as f:
                        tdata = json.load(f)
                    if isinstance(tdata, dict) and any(tdata.get(k) != v for k, v in tr_updates.items()):
                        tdata.update(tr_updates)
                        atomic_write_text(tr_path, json.dumps(tdata, ensure_ascii=False, indent=2) + "\n")
                        changed = True
                except (OSError, ValueError):
                    pass
            return changed

        did_change = await asyncio.to_thread(_apply)
        if did_change:
            await self.app.state_watcher.scan(session_id)

    def _validate_prefs_schema(
        self, session_id: str, prefs: dict[str, Any], *, mode_id: str | None = None
    ) -> None:
        """Validate keys/values against `mode_id`'s `prefs_schema` (when set) or the union of configured schemas."""
        schemas: dict[str, Any] = {}
        if mode_id:
            target_mode = self.app.app_config.get_mode(mode_id)
            if target_mode is not None and target_mode.prefs_schema:
                schemas = dict(target_mode.prefs_schema)
        if not schemas:
            for mode in self.app.app_config.modes:
                schemas.update(mode.prefs_schema or {})
        if not schemas:
            return
        for key, value in prefs.items():
            if key not in schemas:
                raise ProtocolError("BAD_REQUEST", f"prefs key '{key}' is not allowed")
            rule = schemas[key]
            if isinstance(rule, list) and value not in rule:
                raise ProtocolError("BAD_REQUEST", f"prefs value for '{key}' is not allowed")
            if rule == "string" and (not isinstance(value, str) or len(value) > 200 or "\x00" in value):
                raise ProtocolError("BAD_REQUEST", f"prefs value for '{key}' must be a short string")
            if rule == "text" and (not isinstance(value, str) or len(value) > PREFS_TEXT_MAX_CHARS or "\x00" in value):
                raise ProtocolError(
                    "BAD_REQUEST", f"prefs value for '{key}' must be text (≤ {PREFS_TEXT_MAX_CHARS} chars)"
                )
            if rule == "list" and (
                not isinstance(value, list)
                or len(value) > PREFS_LIST_MAX_ITEMS
                or not all(isinstance(v, str) and len(v) <= PREFS_LIST_ITEM_MAX_CHARS for v in value)
            ):
                raise ProtocolError(
                    "BAD_REQUEST",
                    f"prefs value for '{key}' must be a list of ≤{PREFS_LIST_MAX_ITEMS} short strings",
                )

    async def handle_model_set(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`model.set{session_id, llm_override|null}`: persist the default per-session LLM override."""
        session_id = require_session_id(payload)
        await self._get_session(session_id)
        raw = payload.get("llm_override")
        override = None
        if raw is not None:
            override = validate_llm_override(raw, self.app.app_config.allowed_models)
            if override is None:
                raise ProtocolError("BAD_REQUEST", "llm_override is invalid or not in allowed_models")
        await asyncio.to_thread(self.db.upsert_app_session_prefs, session_id, llm_override=override)
        return {"ok": True, "session_id": session_id, "llm_override": override}

    async def handle_role_set(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`role.set{session_id, role}`: rebind the session persona in place (stops the current worker)."""
        session_id = require_session_id(payload)
        role = self._validate_role(payload.get("role"))
        await self._get_session(session_id)
        await self.app.set_session_role(session_id, role)
        now = time.time()
        await self.app.emit_session_event(
            session_id, "session.updated", {"session_id": session_id, "role": role, "updated_at": now}
        )
        return {"ok": True, "session_id": session_id, "role": role}

    # ------------------------------------------------------------------ memory files
    def _memory_target(self, role: str, rel_path: Any) -> tuple[str, str, str]:
        if not isinstance(rel_path, str) or not rel_path.strip() or ".." in rel_path.replace("\\", "/").split("/"):
            raise ProtocolError("BAD_REQUEST", "invalid rel_path")
        if os.path.isabs(rel_path) or rel_path.startswith(("/", "\\")) or not rel_path.lower().endswith(".md"):
            raise ProtocolError("BAD_REQUEST", "rel_path must be a relative .md path")
        mem_dir = self._memories_dir(role)
        rel = normalize_rel_memory_path(rel_path, mem_dir)
        if not rel or not rel.endswith(".md"):
            raise ProtocolError("BAD_REQUEST", "rel_path must be a .md file inside the memory directory")
        shared_profile = resolve_shared_profile_path(mem_dir) if rel == "user/profile.md" else None
        if shared_profile is not None:
            return mem_dir, rel, shared_profile
        abs_path = os.path.join(mem_dir, rel)
        if os.path.exists(mem_dir) and not realpath_within(mem_dir, abs_path):
            raise ProtocolError("BAD_REQUEST", "rel_path escapes the memory directory")
        return mem_dir, rel, abs_path

    async def handle_memory_list(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`memory.list{role}` -> `{role, files:[{rel_path, pinned, bytes, updated_at, title}]}`."""
        role = self._validate_role(payload.get("role"))
        mem_dir = self._memories_dir(role)

        def _scan() -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            seen_rels: set[str] = set()
            shared_profile = resolve_shared_profile_path(mem_dir)
            if shared_profile is not None and os.path.isfile(shared_profile):
                try:
                    st = os.stat(shared_profile)
                    with open(shared_profile, encoding="utf-8", errors="replace") as f:
                        head = f.read(4096)
                    fm, _ = parse_memory_frontmatter(head)
                    out.append(
                        {
                            "rel_path": "user/profile.md",
                            "pinned": fm.visibility == "PINNED",
                            "bytes": int(st.st_size),
                            "updated_at": float(st.st_mtime),
                            "title": fm.description,
                        }
                    )
                    seen_rels.add("user/profile.md")
                except OSError:
                    pass
            if not os.path.isdir(mem_dir):
                return out
            for root, dirs, files in os.walk(mem_dir):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for name in sorted(files):
                    if name.startswith(".") or not name.endswith(".md"):
                        continue
                    path = os.path.join(root, name)
                    if not os.path.isfile(path) or not realpath_within(mem_dir, path):
                        continue
                    rel_p = os.path.relpath(path, mem_dir).replace(os.sep, "/")
                    if rel_p in seen_rels:
                        continue
                    try:
                        st = os.stat(path)
                        with open(path, encoding="utf-8", errors="replace") as f:
                            head = f.read(4096)
                    except OSError:
                        continue
                    fm, _ = parse_memory_frontmatter(head)
                    out.append(
                        {
                            "rel_path": rel_p,
                            "pinned": fm.visibility == "PINNED",
                            "bytes": int(st.st_size),
                            "updated_at": float(st.st_mtime),
                            "title": fm.description,
                        }
                    )
                    if len(out) >= MEMORY_LIST_MAX_FILES:
                        return out
            return out

        return {"role": role, "files": await asyncio.to_thread(_scan)}

    async def handle_memory_get(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`memory.get{role, rel_path}` -> `{role, rel_path, content, pinned}`."""
        role = self._validate_role(payload.get("role"))
        _, rel, abs_path = self._memory_target(role, payload.get("rel_path"))

        def _read() -> str:
            if os.path.getsize(abs_path) > MEMORY_FILE_MAX_BYTES * 4:
                raise ProtocolError("BAD_REQUEST", "memory file too large")
            with open(abs_path, encoding="utf-8", errors="replace") as f:
                return f.read()

        try:
            content = await asyncio.to_thread(_read)
        except FileNotFoundError as e:
            raise ProtocolError("NOT_FOUND", "memory file not found") from e
        fm, _ = parse_memory_frontmatter(content)
        return {"role": role, "rel_path": rel, "content": content, "pinned": fm.visibility == "PINNED"}

    async def _write_memory(self, role: str, mem_dir: str, abs_path: str, content: str) -> int:
        def _write() -> int:
            shared_profile = resolve_shared_profile_path(mem_dir)
            is_shared = shared_profile is not None and os.path.abspath(abs_path) == os.path.abspath(shared_profile)
            lock_dir = os.path.dirname(shared_profile) if is_shared and shared_profile is not None else mem_dir
            with with_memory_lock(lock_dir):
                size = atomic_write_text(abs_path, content)
            sync_role_memories(self.db, role, mem_dir)
            if is_shared:
                default_pinned_cache.invalidate()
            else:
                default_pinned_cache.invalidate(role)
            return size

        return await asyncio.to_thread(_write)

    async def handle_memory_put(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`memory.put{role, rel_path, content}` (only `.md`, jailed, PINNED only on allow-listed files)."""
        role = self._validate_role(payload.get("role"))
        mem_dir, rel, abs_path = self._memory_target(role, payload.get("rel_path"))
        content = payload.get("content")
        if not isinstance(content, str) or len(content.encode("utf-8")) > MEMORY_FILE_MAX_BYTES:
            raise ProtocolError("BAD_REQUEST", "content must be a string ≤ 64 KiB")
        err = validate_pinned_write(rel, content, self.app.kconfig.agent.memory_pinned_files)
        if err:
            raise ProtocolError("BAD_REQUEST", err)
        size = await self._write_memory(role, mem_dir, abs_path, content)
        return {"ok": True, "role": role, "rel_path": rel, "bytes": size}

    async def handle_memory_pin(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`memory.pin{role, rel_path, pinned}`: toggle frontmatter `visibility: PINNED`."""
        role = self._validate_role(payload.get("role"))
        mem_dir, rel, abs_path = self._memory_target(role, payload.get("rel_path"))
        pinned = bool(payload.get("pinned", True))
        try:
            current = await asyncio.to_thread(lambda: open(abs_path, encoding="utf-8").read())
        except FileNotFoundError as e:
            raise ProtocolError("NOT_FOUND", "memory file not found") from e
        updated = set_frontmatter_visibility(current, "PINNED" if pinned else "DEFAULT")
        err = validate_pinned_write(rel, updated, self.app.kconfig.agent.memory_pinned_files)
        if err:
            raise ProtocolError("BAD_REQUEST", err)
        await self._write_memory(role, mem_dir, abs_path, updated)
        return {"ok": True, "role": role, "rel_path": rel, "pinned": pinned}

    # ------------------------------------------------------------------ devices
    async def handle_device_list(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`device.list{include_revoked?}` -> `{devices:[...]}` (current device flagged)."""
        include_revoked = bool(payload.get("include_revoked", False))
        rows = await asyncio.to_thread(self.db.list_app_devices, include_revoked=include_revoked)
        devices = [
            {
                "device_id": r["device_id"],
                "name": r["name"],
                "kind": r["kind"] if r["kind"] in ("pair", "google") else "pair",
                "platform": r.get("platform"),
                "created_at": r["created_at"],
                "last_seen_at": r.get("last_seen_at"),
                "revoked_at": r.get("revoked_at"),
                "current": r["device_id"] == ctx.device_id,
            }
            for r in rows
        ]
        return {"devices": devices}

    async def handle_device_revoke(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`device.revoke{device_id}` (revocation is pushed to the relay immediately)."""
        device_id = require_str(payload, "device_id", max_len=64)
        row = await asyncio.to_thread(self.db.get_app_device, device_id)
        if row is None:
            raise ProtocolError("NOT_FOUND", "device not found")
        revoked = await self.app.pairing.revoke(device_id)
        return {"ok": True, "device_id": device_id, "revoked": True, "changed": revoked}

    # ------------------------------------------------------------------ media
    def _hydrate_roots(self) -> list[str]:
        return [
            self.app.sessions_dir,
            self.app.roles_dir,
            os.path.join(self.app.awd, "user"),
            os.path.join(self.app.awd, "characters"),
            os.path.join(self.app.awd, "games"),
        ]

    def _jail_hydrate_path(self, candidate: str) -> str | None:
        """Return the real path of `candidate` only when it lies inside an allowed hydration root."""
        for root in self._hydrate_roots():
            if os.path.isdir(root) and realpath_within(root, candidate):
                return os.path.realpath(candidate)
        return None

    def _resolve_local_ref(self, ref: str, staging: str | None) -> str | None:
        """Resolve a relative workspace ref: session staging first, `pkmn/<file>` artwork, then `$AWD` media roots.

        Empty refs, NUL bytes and `..` segments are rejected; every hit must stay inside its own root.
        """
        if not ref or "\x00" in ref or os.path.isabs(ref):
            return None
        norm = os.path.normpath(ref.replace("/", os.sep))
        parts = norm.split(os.sep)
        if ".." in ref.replace("\\", "/").split("/") or ".." in parts or norm in (".", ""):
            return None
        if staging:
            cand = os.path.join(staging, norm)
            if os.path.isdir(staging) and realpath_within(staging, cand) and os.path.isfile(cand):
                return os.path.realpath(cand)
        awd = self.app.awd
        if parts[0] == "pkmn" and len(parts) >= 2:
            art_root = os.path.join(awd, PKMN_ART_REL)
            cand = os.path.join(art_root, os.path.basename(norm))
            if os.path.isdir(art_root) and realpath_within(art_root, cand) and os.path.isfile(cand):
                return os.path.realpath(cand)
        if parts[0] in ("roles", "characters", "user", "games"):
            cand = os.path.join(awd, norm)
            if os.path.isdir(awd) and realpath_within(awd, cand) and os.path.isfile(cand):
                return self._jail_hydrate_path(cand)
        return None

    def _has_pending_hydrate_candidate(self, staging: str, raw: str) -> bool:
        """Return True if a jailed `.pending.json` sidecar exists for `raw` inside allowed hydration roots."""
        if not raw or "\x00" in raw:
            return False
        if not os.path.isabs(raw) and ".." in raw.replace("\\", "/").split("/"):
            return False
        candidates = (
            [raw]
            if os.path.isabs(raw)
            else [
                os.path.join(staging, raw),
                os.path.join(self.app.awd, raw),
                os.path.join(self.app.roles_dir, raw),
                os.path.join(self.app.awd, "characters", raw),
            ]
        )
        roots = [r for r in (staging, *self._hydrate_roots()) if r and os.path.isdir(r)]
        for cand in candidates:
            for root in roots:
                if not realpath_within(root, cand):
                    continue
                real = os.path.realpath(cand)
                if os.path.exists(f"{real}.pending.json"):
                    return True
                if cand != real:
                    cand_marker = f"{cand}.pending.json"
                    if realpath_within(root, cand_marker) and os.path.exists(cand_marker):
                        return True
        return False

    def _resolve_hydrate_candidate(self, staging: str, raw: str) -> str | None:
        """Resolve `raw` inside `staging`, `awd` roots, or `<awd>/characters/*/characters.json` character names."""
        if not raw or "\x00" in raw:
            return None
        local = self._resolve_local_ref(raw, staging)
        if local:
            return local
        if not os.path.isabs(raw) and ".." in raw.replace("\\", "/").split("/"):
            return None
        candidates = [raw] if os.path.isabs(raw) else [
            os.path.join(staging, raw),
            os.path.join(self.app.awd, raw),
            os.path.join(self.app.roles_dir, raw),
            os.path.join(self.app.awd, "characters", raw),
        ]
        for cand in candidates:
            jailed = self._jail_hydrate_path(cand)
            if jailed and os.path.isfile(jailed):
                return jailed

        # Character registry lookup by name / trigger / alias (e.g. character ref in game/roster.json)
        chars_root = os.path.join(self.app.awd, "characters")
        needle = raw.strip().lower()
        if needle and os.path.isdir(chars_root):
            for sub, entry in self._iter_character_registry():
                names = [str(entry.get("name") or ""), str(entry.get("trigger") or "")]
                aliases = entry.get("aliases")
                if isinstance(aliases, list):
                    names.extend(str(a) for a in aliases)
                if any(n.strip().lower() == needle for n in names if n):
                    jailed = self._resolve_character_asset(chars_root, sub, entry)
                    if jailed:
                        return jailed
        return None

    def _iter_character_registry(self) -> list[tuple[str, dict[str, Any]]]:
        """Scan `<awd>/characters/*/characters.json` deterministically (jailed via `realpath_within`)."""
        chars_root = os.path.join(self.app.awd, "characters")
        if not os.path.isdir(chars_root) or not realpath_within(self.app.awd, chars_root):
            return []
        try:
            subdirs = sorted(os.listdir(chars_root))
        except OSError:
            return []
        found: list[tuple[str, dict[str, Any]]] = []
        for sub in subdirs:
            if not sub or sub.startswith(".") or sub in (".", ".."):
                continue
            cjson = os.path.join(chars_root, sub, "characters.json")
            if not os.path.isfile(cjson) or not realpath_within(chars_root, cjson):
                continue
            try:
                if os.path.getsize(cjson) > CHARACTERS_JSON_MAX_BYTES:
                    continue
                with open(cjson, encoding="utf-8") as f:
                    entries = json.load(f)
            except (OSError, ValueError):
                continue
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, dict):
                    found.append((sub, entry))
        return found

    def _resolve_character_asset(self, chars_root: str, sub: str, entry: dict[str, Any]) -> str | None:
        """Resolve a character's `avatar` (preferred) then `image` relative to `$AWD` first, then `characters/<sub>`."""
        for field in ("avatar", "image"):
            raw_val = entry.get(field)
            if not isinstance(raw_val, str):
                continue
            rel = raw_val.strip()
            if not rel or "\x00" in rel or os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
                continue
            for cand in (os.path.join(self.app.awd, rel), os.path.join(chars_root, sub, rel)):
                jailed = self._jail_hydrate_path(cand)
                if jailed and os.path.isfile(jailed):
                    return jailed
        return None

    def _resolve_character_ref(self, candidate: str) -> str:
        """Resolve `candidate` against `<awd>/characters/*/characters.json` (exact case-insensitive match)."""
        trimmed = candidate.strip()
        if not trimmed:
            return ""
        needle = trimmed.lower()
        for _sub, entry in self._iter_character_registry():
            name = str(entry.get("name") or "").strip()
            trigger = str(entry.get("trigger") or "").strip()
            names = [name, trigger]
            aliases = entry.get("aliases")
            if isinstance(aliases, list):
                names.extend(str(a).strip() for a in aliases if isinstance(a, str))
            if any(n.lower() == needle for n in names if n):
                return trigger or name or trimmed
        return trimmed

    # ------------------------------------------------------------------ characters & roster
    async def handle_character_list(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`character.list{}` -> `{characters:[{name, ref, aliases, group, avatar}]}` from `<awd>/characters/*`."""

        def _scan() -> list[dict[str, Any]]:
            chars_root = os.path.join(self.app.awd, "characters")
            awd_real = os.path.realpath(self.app.awd)
            out: list[dict[str, Any]] = []
            for sub, entry in self._iter_character_registry():
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                ref = str(entry.get("trigger") or name).strip()
                raw_aliases = entry.get("aliases")
                aliases = (
                    [str(a).strip() for a in raw_aliases if isinstance(a, str) and str(a).strip()]
                    if isinstance(raw_aliases, list)
                    else []
                )
                group = str(entry.get("group") or sub).strip()
                avatar = ""
                avatar_rev: str | None = None
                jailed = self._resolve_character_asset(chars_root, sub, entry)
                if jailed and realpath_within(self.app.awd, jailed):
                    avatar = os.path.relpath(jailed, awd_real).replace(os.sep, "/")
                    avatar_rev = media_file_rev(jailed)
                item: dict[str, Any] = {
                    "name": name,
                    "ref": ref,
                    "aliases": aliases,
                    "group": group,
                    "avatar": avatar,
                }
                if avatar_rev:
                    item["avatar_rev"] = avatar_rev
                out.append(item)
            out.sort(key=lambda c: (c["group"].lower(), c["name"].lower(), c["ref"].lower()))
            return out

        return {"characters": await asyncio.to_thread(_scan)}

    async def handle_roster_update(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`roster.update{session_id, key, ref?, prompt?, fusion?, transform_prompt?}` -> update `game/roster.json`."""
        session_id = require_session_id(payload)
        key = require_str(payload, "key", max_len=ROSTER_KEY_MAX_CHARS)
        if "\x00" in key:
            raise ProtocolError("BAD_REQUEST", "'key' must not contain NUL bytes")

        has_ref = "ref" in payload and payload["ref"] is not None
        has_prompt = "prompt" in payload and payload["prompt"] is not None
        has_fusion = "fusion" in payload and payload["fusion"] is not None
        has_transform_prompt = "transform_prompt" in payload and payload["transform_prompt"] is not None
        if not (has_ref or has_prompt or has_fusion or has_transform_prompt):
            raise ProtocolError(
                "BAD_REQUEST", "at least one of ref, prompt, fusion or transform_prompt is required"
            )

        ref_val: str | None = None
        if has_ref:
            raw_ref = payload["ref"]
            if not isinstance(raw_ref, str) or len(raw_ref) > ROSTER_REF_MAX_CHARS or "\x00" in raw_ref:
                raise ProtocolError("BAD_REQUEST", f"'ref' must be a string (≤ {ROSTER_REF_MAX_CHARS} chars)")
            ref_val = raw_ref

        prompt_val: str | None = None
        if has_prompt:
            raw_prompt = payload["prompt"]
            if not isinstance(raw_prompt, str) or len(raw_prompt) > ROSTER_PROMPT_MAX_CHARS or "\x00" in raw_prompt:
                raise ProtocolError("BAD_REQUEST", f"'prompt' must be a string (≤ {ROSTER_PROMPT_MAX_CHARS} chars)")
            prompt_val = raw_prompt

        transform_prompt_val: str | None = None
        if has_transform_prompt:
            raw_tf = payload["transform_prompt"]
            if not isinstance(raw_tf, str) or len(raw_tf) > ROSTER_PROMPT_MAX_CHARS or "\x00" in raw_tf:
                raise ProtocolError(
                    "BAD_REQUEST", f"'transform_prompt' must be a string (≤ {ROSTER_PROMPT_MAX_CHARS} chars)"
                )
            if not raw_tf.strip():
                raise ProtocolError("BAD_REQUEST", "'transform_prompt' must not be empty")
            transform_prompt_val = raw_tf

        fusion_val: bool | None = None
        if has_fusion:
            raw_fusion = payload["fusion"]
            if not isinstance(raw_fusion, bool):
                raise ProtocolError("BAD_REQUEST", "'fusion' must be a boolean")
            fusion_val = raw_fusion

        session = await self._get_session(session_id)
        staging = os.path.join(self.app.sessions_dir, session.workspace_name)
        if not realpath_within(self.app.sessions_dir, staging):
            raise ProtocolError("BAD_REQUEST", "invalid session staging path")

        def _update() -> dict[str, Any]:
            game_dir = os.path.join(staging, "game")
            roster_path = os.path.join(game_dir, "roster.json")
            lock_path = os.path.join(game_dir, ".gm.lock")
            ctx_dir = os.path.join(staging, "context")
            roster_md_path = os.path.join(ctx_dir, "60-roster.md")

            if os.path.islink(game_dir) or not realpath_within(staging, game_dir):
                raise ProtocolError("NOT_FOUND", "roster.json not found")
            if (
                os.path.islink(roster_path)
                or not realpath_within(staging, roster_path)
                or not os.path.isfile(roster_path)
            ):
                raise ProtocolError("NOT_FOUND", "roster.json not found")
            if os.path.islink(lock_path) or not realpath_within(staging, lock_path):
                raise ProtocolError("BAD_REQUEST", "invalid lock path")

            resolved_ref: str | None = None
            if ref_val is not None:
                trimmed = ref_val.strip()
                resolved_ref = self._resolve_character_ref(trimmed) if trimmed else ""

            with _with_gm_lock(lock_path):
                if (
                    os.path.islink(roster_path)
                    or not realpath_within(staging, roster_path)
                    or not os.path.isfile(roster_path)
                ):
                    raise ProtocolError("NOT_FOUND", "roster.json not found")
                try:
                    if os.path.getsize(roster_path) > ROSTER_JSON_MAX_BYTES:
                        raise ProtocolError("BAD_REQUEST", "roster.json too large")
                    with open(roster_path, encoding="utf-8") as f:
                        data = json.load(f)
                except ProtocolError:
                    raise
                except (OSError, ValueError) as e:
                    raise ProtocolError("BAD_REQUEST", "invalid roster.json") from e

                if not isinstance(data, dict) or not isinstance(data.get("members"), dict):
                    raise ProtocolError("BAD_REQUEST", "invalid roster.json structure")

                members: dict[str, Any] = data["members"]
                card = members.get(key)
                if not isinstance(card, dict):
                    raise ProtocolError("NOT_FOUND", f"roster member '{key}' not found")

                base = card.get("base_appearance")
                if not isinstance(base, dict):
                    base = {
                        "prompt": str(card.get("prompt") or ""),
                        "ref": str(card.get("ref") or ""),
                    }
                    card["base_appearance"] = base
                else:
                    base.setdefault("prompt", str(card.get("prompt") or ""))
                    base.setdefault("ref", str(card.get("ref") or ""))

                tf = card.get("transformed_appearance")
                is_transformed = card.get("form_state") == "transformed" and isinstance(tf, dict)

                if transform_prompt_val is not None and not is_transformed:
                    if not (has_ref or has_prompt or has_fusion):
                        raise ProtocolError("BAD_REQUEST", "member is not transformed")

                if resolved_ref is not None:
                    base["ref"] = resolved_ref
                    card["ref"] = resolved_ref
                    if is_transformed and isinstance(tf, dict):
                        tf["ref"] = resolved_ref

                if prompt_val is not None:
                    clean_prompt = prompt_val.strip()
                    base["prompt"] = clean_prompt
                    outfit = str(card.get("outfit") or "").strip()
                    if outfit and clean_prompt != outfit and not clean_prompt.endswith("，" + outfit):
                        card.pop("outfit", None)
                    if not is_transformed:
                        card["prompt"] = clean_prompt

                if transform_prompt_val is not None and is_transformed and isinstance(tf, dict):
                    clean_tf = transform_prompt_val.strip()
                    effective_ref = (
                        resolved_ref
                        if resolved_ref is not None
                        else str(tf.get("ref") or base.get("ref") or card.get("ref") or "")
                    )
                    card["transformed_appearance"] = {
                        "prompt": clean_tf,
                        "ref": effective_ref,
                        "rendered": True,
                    }
                    card["prompt"] = clean_tf

                if fusion_val is not None:
                    if fusion_val:
                        card["fusion"] = True
                    else:
                        card.pop("fusion", None)

                atomic_write_text(roster_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")

                os.makedirs(ctx_dir, exist_ok=True)
                if os.path.islink(ctx_dir) or not realpath_within(staging, ctx_dir):
                    raise ProtocolError("BAD_REQUEST", "invalid context directory")
                if os.path.islink(roster_md_path) or not realpath_within(staging, roster_md_path):
                    raise ProtocolError("BAD_REQUEST", "invalid roster context path")
                atomic_write_text(roster_md_path, _render_roster_markdown(members))
                return dict(card)

        updated_card = await asyncio.to_thread(_update)
        await self.app.state_watcher.scan(session_id)
        return {"session_id": session_id, "key": key, "member": updated_card}

    async def handle_party_update(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`party.update{session_id, action, member, replace_member?, to_role?}` -> update `game/party.json`.

        `action: "dismiss"` removes an off-field (`reserve` / `support`) member outside combat, selling their
        equipped gear on the spot; the result then carries `sold_items` / `gold_gained` / `gold_total`.
        """
        session_id = require_session_id(payload)
        action = require_str(payload, "action", max_len=16)
        if action not in PARTY_ACTIONS:
            raise ProtocolError("BAD_REQUEST", "'action' must be 'deploy', 'bench', 'swap', or 'dismiss'")

        member = require_str(payload, "member", max_len=PARTY_KEY_MAX_CHARS)
        if "\x00" in member:
            raise ProtocolError("BAD_REQUEST", "'member' must not contain NUL bytes")

        replace_member: str | None = None
        if action == "swap":
            replace_member = require_str(payload, "replace_member", max_len=PARTY_KEY_MAX_CHARS)
            if "\x00" in replace_member:
                raise ProtocolError("BAD_REQUEST", "'replace_member' must not contain NUL bytes")
            if replace_member == member:
                raise ProtocolError("BAD_REQUEST", "'member' and 'replace_member' must differ")
        elif "replace_member" in payload and payload["replace_member"] is not None:
            raise ProtocolError("BAD_REQUEST", "'replace_member' is only valid when action is 'swap'")

        raw_to_role = payload.get("to_role")
        if raw_to_role is None:
            to_role = "reserve"
        elif isinstance(raw_to_role, str) and raw_to_role in ("reserve", "support"):
            to_role = raw_to_role
        else:
            raise ProtocolError("BAD_REQUEST", "'to_role' must be 'reserve' or 'support'")

        session = await self._get_session(session_id)
        staging = os.path.join(self.app.sessions_dir, session.workspace_name)
        game_dir = os.path.join(staging, "game")
        party_path = os.path.join(game_dir, "party.json")
        lock_path = os.path.join(game_dir, ".gm.lock")
        gm_py = os.path.join(self.app.awd, "skills", "gm", "gm.py")

        def _precheck() -> tuple[bool, str | None, dict[str, Any]]:
            if os.path.islink(staging) or not realpath_within(self.app.sessions_dir, staging):
                raise ProtocolError("BAD_REQUEST", "invalid session staging path")
            if os.path.islink(game_dir) or not realpath_within(staging, game_dir):
                raise ProtocolError("NOT_FOUND", "party.json not found")
            if os.path.islink(lock_path) or not realpath_within(staging, lock_path):
                raise ProtocolError("BAD_REQUEST", "invalid lock path")
            data = _read_validated_party_json(staging, party_path)
            members: dict[str, Any] = data["members"]
            if not isinstance(members.get(member), dict):
                raise ProtocolError("NOT_FOUND", f"party member '{member}' not found")
            if replace_member is not None and not isinstance(members.get(replace_member), dict):
                raise ProtocolError("NOT_FOUND", f"party member '{replace_member}' not found")
            if action == "dismiss":
                _check_party_dismissible(staging, data, member)
            before_roles = {str(k): v.get("role") for k, v in members.items() if isinstance(v, dict)}
            has_gm_script = not os.path.islink(gm_py) and os.path.isfile(gm_py) and realpath_within(self.app.awd, gm_py)
            awd_dir = self.app.awd if os.path.isdir(self.app.awd) else None
            return has_gm_script, awd_dir, before_roles

        has_gm, awd_cwd, before_roles = await asyncio.to_thread(_precheck)
        sale: dict[str, Any] = {}
        if has_gm:
            receipt = await _run_party_gm_command(
                self.app.awd,
                awd_cwd,
                gm_py,
                staging,
                action,
                member,
                replace_member,
                to_role,
            )
            updated_data = await asyncio.to_thread(_read_validated_party_json, staging, party_path)
            if action == "dismiss":
                sale = _normalize_party_sale(receipt)
        else:
            updated_data, sale = await asyncio.to_thread(
                _apply_party_update_fallback,
                staging,
                party_path,
                lock_path,
                action,
                member,
                replace_member,
                to_role,
            )

        await self.app.state_watcher.scan(session_id)
        members = updated_data["members"]
        after_roles = {str(k): v.get("role") for k, v in members.items() if isinstance(v, dict)}
        if before_roles != after_roles:
            safe_member = _sanitize_event_label(member)
            if action == "swap":
                safe_replace = _sanitize_event_label(replace_member or "")
                summary = f"party.update: swapped {safe_member} (active) in for {safe_replace} ({to_role})"
            elif action == "deploy":
                summary = f"party.update: deployed {safe_member} (active)"
            elif action == "dismiss":
                summary = _party_dismiss_summary(safe_member, sale)
            else:
                summary = f"party.update: benched {safe_member} ({to_role})"
            await asyncio.to_thread(
                self.db.append_pending_session_event,
                session_id,
                {"kind": "party.update", "summary": summary, "ts": time.time()},
            )
        active_party = [
            str(k) for k, v in members.items() if isinstance(v, dict) and v.get("role") in PARTY_COMBAT_ROLES
        ]
        reserve_party = [str(k) for k, v in members.items() if isinstance(v, dict) and v.get("role") == "reserve"]
        support_party = [str(k) for k, v in members.items() if isinstance(v, dict) and v.get("role") == "support"]
        result: dict[str, Any] = {
            "ok": True,
            "session_id": session_id,
            "action": action,
            "member": member,
            "members": members,
            "active_party": active_party,
            "reserve_party": reserve_party,
            "support_party": support_party,
        }
        if action == "dismiss":
            result.update({k: v for k, v in sale.items() if k != "note"})
        return result

    async def handle_rules_update(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`rules.update{session_id, action, rule_id?, text?, scope?, reason?, pinned?, force_revive?}`."""
        session_id = require_session_id(payload)
        action = require_str(payload, "action", max_len=16)
        if action not in RULES_ACTIONS:
            raise ProtocolError("BAD_REQUEST", "'action' must be 'add', 'update', 'retire', 'revive', or 'pin'")

        rule_id: str | None = None
        has_rule_id = "rule_id" in payload and payload["rule_id"] is not None
        if action == "add":
            if has_rule_id:
                raise ProtocolError("BAD_REQUEST", "'rule_id' is not valid when action is 'add'")
        else:
            if not has_rule_id:
                raise ProtocolError("BAD_REQUEST", f"'rule_id' is required when action is '{action}'")
            raw_id = payload["rule_id"]
            if (
                not isinstance(raw_id, str)
                or "\x00" in raw_id
                or len(raw_id) > 32
                or not RULE_ID_RE.fullmatch(raw_id.strip())
            ):
                raise ProtocolError("BAD_REQUEST", "invalid 'rule_id'")
            norm_id = raw_id.strip().upper()
            rule_id = norm_id if norm_id.startswith("R") else f"R{norm_id}"

        has_text = "text" in payload and payload["text"] is not None
        clean_text: str | None = None
        if action in ("retire", "pin"):
            if has_text:
                raise ProtocolError("BAD_REQUEST", f"'text' is not valid when action is '{action}'")
        elif action in ("add", "update") or has_text:
            raw_text = payload.get("text")
            if not isinstance(raw_text, str) or "\x00" in raw_text or len(raw_text) > 4096:
                raise ProtocolError("BAD_REQUEST", "'text' must be a non-empty string")
            stripped = raw_text.strip()
            if not stripped:
                raise ProtocolError("BAD_REQUEST", "'text' must not be empty")
            if len(stripped.encode("utf-8")) > RULE_TEXT_MAX_BYTES:
                raise ProtocolError("VALIDATION_ERROR", f"rule text exceeds {RULE_TEXT_MAX_BYTES} UTF-8 bytes")
            clean_text = stripped

        scope: str | None = "global" if action == "add" else None
        if "scope" in payload and payload["scope"] is not None:
            raw_scope = payload["scope"]
            if not isinstance(raw_scope, str) or not RULE_SCOPE_RE.fullmatch(raw_scope):
                raise ProtocolError("BAD_REQUEST", "invalid 'scope'")
            scope = raw_scope

        reason = ""
        if "reason" in payload and payload["reason"] is not None:
            if action != "retire":
                raise ProtocolError("BAD_REQUEST", "'reason' is only valid when action is 'retire'")
            raw_reason = payload["reason"]
            if not isinstance(raw_reason, str) or "\x00" in raw_reason or len(raw_reason) > RULE_REASON_MAX_CHARS:
                raise ProtocolError("BAD_REQUEST", f"'reason' must be a string (≤ {RULE_REASON_MAX_CHARS} chars)")
            reason = raw_reason.strip()

        pinned: bool | None = None
        if "pinned" in payload and payload["pinned"] is not None:
            if action != "pin":
                raise ProtocolError("BAD_REQUEST", "'pinned' is only valid when action is 'pin'")
            if not isinstance(payload["pinned"], bool):
                raise ProtocolError("BAD_REQUEST", "'pinned' must be a boolean")
            pinned = payload["pinned"]

        force_revive = False
        if "force_revive" in payload and payload["force_revive"] is not None:
            if not isinstance(payload["force_revive"], bool):
                raise ProtocolError("BAD_REQUEST", "'force_revive' must be a boolean")
            if payload["force_revive"] and action not in ("add", "update"):
                raise ProtocolError("BAD_REQUEST", "'force_revive' is only valid when action is 'add' or 'update'")
            force_revive = payload["force_revive"]

        session = await self._get_session(session_id)
        bindings = await asyncio.to_thread(self.db.list_channel_bindings, session_id)
        bound_chatbots = {b[0] for b in bindings}
        if bound_chatbots and self.app.chatbot_id not in bound_chatbots:
            raise ProtocolError("BAD_REQUEST", "sessions from other channels are read-only here")

        staging = os.path.join(self.app.sessions_dir, session.workspace_name)
        game_dir = os.path.join(staging, "game")
        rules_path = os.path.join(game_dir, "rules.json")
        lock_path = os.path.join(game_dir, ".gm.lock")
        ctx_dir = os.path.join(staging, "context")
        rules_md_path = os.path.join(ctx_dir, "50-rules.md")
        gm_py = os.path.join(self.app.awd, "skills", "gm", "gm.py")

        def _precheck() -> tuple[bool, str | None, dict[str, Any] | None]:
            if os.path.islink(staging) or not realpath_within(self.app.sessions_dir, staging):
                raise ProtocolError("BAD_REQUEST", "invalid session staging path")
            for p, expect_dir, msg in (
                (game_dir, True, "invalid game directory"),
                (rules_path, False, "invalid rules path"),
                (lock_path, False, "invalid lock path"),
                (ctx_dir, True, "invalid context directory"),
                (rules_md_path, False, "invalid rules context path"),
            ):
                if os.path.islink(p) or not realpath_within(staging, p):
                    raise ProtocolError("BAD_REQUEST", msg)
                if os.path.exists(p) and (not os.path.isdir(p) if expect_dir else not os.path.isfile(p)):
                    raise ProtocolError("BAD_REQUEST", msg)

            data = _read_validated_rules_json(staging, rules_path, create_if_missing=(action == "add"))
            before_rule: dict[str, Any] | None = None
            if rule_id is not None:
                before_rule = _find_rule_in_list(data["rules"], rule_id)
                if before_rule is None:
                    raise ProtocolError("NOT_FOUND", f"rule '{rule_id}' not found")
                before_rule = dict(before_rule)

            has_gm_script = not os.path.islink(gm_py) and os.path.isfile(gm_py) and realpath_within(self.app.awd, gm_py)
            awd_dir = self.app.awd if os.path.isdir(self.app.awd) else None
            return has_gm_script, awd_dir, before_rule

        has_gm, awd_cwd, before_rule = await asyncio.to_thread(_precheck)
        if has_gm:
            receipt = await _run_rules_gm_command(
                self.app.awd,
                awd_cwd,
                gm_py,
                staging,
                rules_path,
                action,
                rule_id=rule_id,
                text=clean_text,
                scope=scope,
                reason=reason,
                pinned=pinned,
                force_revive=force_revive,
            )
            updated_data = await asyncio.to_thread(
                _read_validated_rules_json, staging, rules_path, create_if_missing=True
            )
            target_rule = receipt.get("rule") if isinstance(receipt.get("rule"), dict) else None
            if target_rule is None and rule_id is not None:
                target_rule = _find_rule_in_list(updated_data["rules"], rule_id)
            if target_rule is None:
                raise ProtocolError("INTERNAL", "rules update returned no rule")
            is_duplicate = bool(receipt.get("duplicate"))
            is_revived = bool(receipt.get("revived"))
            is_already_active = bool(receipt.get("already_active"))
            pin_changed = (
                bool(receipt.get("changed"))
                if action == "pin" and "changed" in receipt
                else (
                    bool((before_rule or {}).get("pinned", False)) != bool(target_rule.get("pinned", False))
                    if action == "pin"
                    else False
                )
            )
            sim = receipt.get("similar_tombstone")
            similar_tombstone = (
                {"id": str(sim["id"]), "text": str(sim["text"])}
                if isinstance(sim, dict) and sim.get("id") and sim.get("text")
                else None
            )
        else:
            updated_data, target_rule, meta = await asyncio.to_thread(
                _apply_rules_update_fallback,
                staging,
                rules_path,
                lock_path,
                ctx_dir,
                rules_md_path,
                action,
                rule_id=rule_id,
                text=clean_text,
                scope=scope,
                reason=reason,
                pinned=pinned,
                force_revive=force_revive,
            )
            is_duplicate = bool(meta.get("duplicate"))
            is_revived = bool(meta.get("revived"))
            is_already_active = bool(meta.get("already_active"))
            pin_changed = bool(meta.get("pin_changed"))
            similar_tombstone = meta.get("similar_tombstone")

        await self.app.state_watcher.scan(session_id)

        should_enqueue = not is_duplicate and not is_already_active and (action != "pin" or pin_changed)
        if should_enqueue:
            summary = _format_rules_event_summary(action, target_rule, revived=is_revived)
            await asyncio.to_thread(
                self.db.append_pending_session_event,
                session_id,
                {"kind": "rules.update", "summary": summary, "ts": time.time()},
            )

        all_rules = [dict(r) for r in updated_data["rules"] if isinstance(r, dict)]
        counter = max(0, _party_int(updated_data.get("counter", len(all_rules))))
        result: dict[str, Any] = {
            "ok": True,
            "session_id": session_id,
            "action": action,
            "rule": dict(target_rule),
            "rules": all_rules,
            "counter": counter,
        }
        if is_duplicate:
            result["duplicate"] = True
        if is_revived:
            result["revived"] = True
        if is_already_active:
            result["already_active"] = True
        if similar_tombstone is not None:
            result["similar_tombstone"] = similar_tombstone
        return result

    async def _hydrate_upload(self, path: str, session_id: str | None) -> dict[str, Any]:
        """Upload `path` for `media.hydrate`, reusing a recent upload of the same unchanged file.

        Reuse is keyed by `(realpath, st_mtime_ns, st_size)` (independent of the session) in `MediaManager`'s
        upload LRU, so repeatedly hydrated shared files such as character avatars are uploaded once and only
        re-signed afterwards. Concurrent hydrates of the same file version share one in-flight upload, and at most
        `HYDRATE_MAX_CONCURRENCY` hydrate uploads run at once.
        """
        try:
            real = await asyncio.to_thread(os.path.realpath, path)
            st = await asyncio.to_thread(os.stat, real)
            key: tuple[str, int, int] | None = (real, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            key = None
        if key is None:
            return await self._hydrate_upload_bounded(path, session_id)
        task = self._hydrate_inflight.get(key)
        if task is None:
            task = asyncio.ensure_future(self._hydrate_upload_bounded(path, session_id))
            self._hydrate_inflight[key] = task
            task.add_done_callback(lambda t, k=key: self._hydrate_flight_done(k, t))
        # Shield: one cancelled waiter must not cancel the upload the other waiters share.
        return dict(await asyncio.shield(task))

    def _hydrate_flight_done(self, key: tuple[str, int, int], task: asyncio.Task[dict[str, Any]]) -> None:
        if self._hydrate_inflight.get(key) is task:
            del self._hydrate_inflight[key]
        if not task.cancelled():
            task.exception()  # mark retrieved even when every waiter was cancelled

    async def _hydrate_upload_bounded(self, path: str, session_id: str | None) -> dict[str, Any]:
        """Upload `path` for `media.hydrate` with bounded concurrency, per-attempt timeout, and one timeout retry."""
        deadline = self._clock() + HYDRATE_TOTAL_BUDGET_SECONDS
        async with self._hydrate_semaphore:
            max_attempts = 2
            for attempt in range(max_attempts):
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise TimeoutError("media.hydrate upload budget exhausted")
                attempt_timeout = min(HYDRATE_ATTEMPT_TIMEOUT_SECONDS, remaining)
                try:
                    async with asyncio.timeout(attempt_timeout):
                        return await self.app.media.upload_file(
                            path,
                            purpose="message" if session_id else "asset",
                            session_id=session_id,
                            cache_scope=HYDRATE_CACHE_SCOPE,
                            cache_ttl=HYDRATE_UPLOAD_CACHE_TTL_SECONDS,
                            request_timeout=attempt_timeout,
                        )
                except TimeoutError:
                    remaining_after = deadline - self._clock()
                    if attempt + 1 >= max_attempts or remaining_after < HYDRATE_MIN_RETRY_REMAINING_SECONDS:
                        raise
                    if not await asyncio.to_thread(os.path.isfile, path):
                        raise
                    logger.info(
                        "Retrying media.hydrate upload for %s after timeout (%.1fs budget remaining)",
                        os.path.basename(path),
                        remaining_after,
                    )
            raise TimeoutError("media.hydrate upload timed out")  # pragma: no cover

    async def handle_media_hydrate(self, ctx: RequestContext, payload: dict[str, Any]) -> Reply:
        """`media.hydrate{session_id?, message_id?, ref}` -> `media.ready` (realpath-jailed lazy upload)."""
        ref = require_str(payload, "ref", max_len=1024).strip()
        message_id = optional_str(payload, "message_id", max_len=64)
        placeholder_id = optional_str(payload, "placeholder_id", max_len=64)
        session_id: str | None = None
        if AVATAR_REF_RE.match(ref):
            path = self.app.persona.resolve_avatar_ref(ref)
        else:
            session_id = require_session_id(payload)
            session = await self._get_session(session_id)
            staging = os.path.join(self.app.sessions_dir, session.workspace_name)
            raw = ref
            m = re.match(r"^\[(?:file|voice):\s*(.+?)\s*\]$", raw)
            if m:
                raw = m.group(1)
            raw = raw.replace("$STAGING_DIR", staging).replace("${STAGING_DIR}", staging)
            path = await asyncio.to_thread(self._resolve_hydrate_candidate, staging, raw)
        if not path or not await asyncio.to_thread(os.path.isfile, path):
            is_avatar = bool(AVATAR_REF_RE.match(ref))
            ref_inner = raw if not is_avatar else ref
            ref_name = os.path.basename(ref_inner.rstrip("/\\")) or ref_inner
            if not is_avatar and await asyncio.to_thread(self._has_pending_hydrate_candidate, staging, raw):
                logger.debug(
                    "media.hydrate pending (session=%s, ref_basename=%s)",
                    session_id or "-",
                    ref_name[:120],
                )
                raise ProtocolError("NOT_FOUND", "media generating", details={"pending": True}, quiet=True)
            logger.warning(
                "media.hydrate NOT_FOUND (session=%s, ref_basename=%s)",
                session_id or "-",
                ref_name[:120],
            )
            raise ProtocolError("NOT_FOUND", "media not available")
        size = await asyncio.to_thread(os.path.getsize, path)
        if size > LIMITS["MESSAGE_MEDIA_MAX_BYTES"]:
            raise ProtocolError("BAD_REQUEST", "media too large")
        rev_before = await asyncio.to_thread(media_file_rev, path)
        uploaded = await self._hydrate_upload(path, session_id)
        kind = "voice" if str(uploaded.get("mime") or "").startswith("audio/") else "file"
        out: dict[str, Any] = {
            "message_id": message_id,
            "ref": ref,
            "kind": kind,
            "object": uploaded["object"],
            "url": uploaded["url"],
            "mime": uploaded.get("mime"),
            "bytes": uploaded.get("bytes"),
            "expires_at": uploaded.get("expires_at"),
        }
        if kind != "voice" and rev_before:
            rev_after = await asyncio.to_thread(media_file_rev, path)
            if rev_after == rev_before:
                out["rev"] = rev_before
        if placeholder_id:
            out["placeholder_id"] = placeholder_id
        if session_id:
            out["session_id"] = session_id
        if kind == "voice" or path.lower().endswith(".wav"):
            duration_ms = await asyncio.to_thread(probe_audio_duration_ms, path)
            if duration_ms is not None:
                out["duration_ms"] = duration_ms
        return Reply("media.ready", out, session_id=session_id)

    # ------------------------------------------------------------------ lexical
    def _has_mock_or_injected_llm(self) -> bool:
        """Return True when the context has a mocked `get_llm`, injected `_llm`, or mock provider."""
        ctx = self.app.gateway.context
        if not isinstance(ctx, KesokuContext):
            return True
        if "get_llm" in getattr(ctx, "__dict__", {}) or type(ctx).get_llm is not KesokuContext.get_llm:
            return True
        if getattr(ctx, "_llm", None) is not None:
            return True
        cfg = getattr(ctx, "config", None) or getattr(self.app, "kconfig", None)
        provider = str(getattr(getattr(cfg, "agent", None), "llm", "") or "").strip().lower()
        return provider == "mock"

    def _can_prewarm_lexical(self) -> bool:
        """Return True when proactive pre-warm should run (fast Gemini lexical path or mocked/injected LLM).

        Non-Gemini production providers (e.g. Claude) are skipped so proactive pre-warming does not fire
        multiple expensive main-model calls on every finalized message.
        """
        if self._has_mock_or_injected_llm():
            return True
        ctx = self.app.gateway.context
        cfg = getattr(ctx, "config", None) or getattr(self.app, "kconfig", None)
        provider = str(getattr(getattr(cfg, "agent", None), "llm", "") or "").strip().lower()
        return provider == "gemini" and getattr(cfg, "gemini", None) is not None

    def _get_lexical_llm(self) -> tuple[Any, str]:
        """Resolve the LLM client and model id for fast Japanese lexical analysis.

        When the active provider is Gemini and `context.get_llm` is not mocked/overridden, returns a
        cached lightweight `GeminiLLM` configured with `lexical_model_name` (or `search_model_name` /
        `DEFAULT_LEXICAL_MODEL`), zero thinking (or `low` for models requiring low thinking),
        `temperature=0.1`, and `response_mime_type='application/json'`. Falls back cleanly to
        `context.get_llm(...)` for mocked contexts and non-Gemini providers.
        """
        ctx = self.app.gateway.context
        cfg = getattr(ctx, "config", None) or getattr(self.app, "kconfig", None)
        provider = str(getattr(getattr(cfg, "agent", None), "llm", "") or "").strip().lower()
        gemini_cfg = getattr(cfg, "gemini", None)
        if provider == "gemini" and gemini_cfg is not None and not self._has_mock_or_injected_llm():
            model_name = (
                (gemini_cfg.lexical_model_name or "").strip()
                or (gemini_cfg.search_model_name or "").strip()
                or DEFAULT_LEXICAL_MODEL
            )
            if model_name in self._low_thinking_unsupported_models:
                thinking = {"thinking_level": None, "thinking_budget": None}
            elif model_name in self._zero_thinking_unsupported_models:
                thinking = {"thinking_level": "low", "thinking_budget": None}
            else:
                thinking = lexical_thinking_config_for_model(model_name)
            timeout_secs = min(
                float(
                    getattr(gemini_cfg, "request_timeout_seconds", LEXICAL_TIMEOUT_SECONDS)
                    or LEXICAL_TIMEOUT_SECONDS
                ),
                LEXICAL_TIMEOUT_SECONDS,
            )
            cache_key = (
                model_name,
                gemini_cfg.auth_mode,
                gemini_cfg.project_id,
                gemini_cfg.location,
                gemini_cfg.api_key,
                thinking["thinking_level"],
                thinking["thinking_budget"],
                timeout_secs,
            )
            if self._lexical_llm_entry is not None and self._lexical_llm_entry[0] == cache_key:
                return self._lexical_llm_entry[1], model_name
            fast_cfg = gemini_cfg.model_copy(
                update={
                    "model_name": model_name,
                    "thinking_level": thinking["thinking_level"],
                    "stream": False,
                    "context_caching": False,
                    "request_timeout_seconds": timeout_secs,
                }
            )
            instance = GeminiLLM(
                config=fast_cfg,
                thinking_budget=thinking["thinking_budget"],
                temperature=0.1,
                response_mime_type="application/json",
                include_thoughts=False,
            )
            self._lexical_llm_entry = (cache_key, instance)
            return instance, model_name

        try:
            llm = ctx.get_llm(thinking_level="low")
        except Exception:
            llm = ctx.get_llm()
        model_id = str(
            getattr(llm, "model_name", None)
            or (getattr(getattr(cfg, "claude", None), "model_name", None) if provider == "claude" else None)
            or provider
            or "default"
        )
        return llm, model_id

    def _get_cached_sentence_tokens(self, cache_key: tuple[str, str]) -> list[dict[str, Any]] | None:
        hit = self._sentence_lexical_cache.get(cache_key)
        if hit is not None:
            self._sentence_lexical_cache.move_to_end(cache_key)
        return hit

    async def handle_lexical_explain(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`lexical.explain{session_id, text, token?, offset?, prefetch?}`.

        Analyses the whole sentence into natural sense groups once and caches it per `(model_id, plain_text)`.
        Supports background `prefetch=True` (token optional) with a dedicated concurrency cap, in-flight
        deduplication shared with interactive taps, and offset-aware span disambiguation.
        """
        session_id = require_session_id(payload)
        raw_prefetch = payload.get("prefetch", False)
        if not isinstance(raw_prefetch, bool):
            raise ProtocolError("BAD_REQUEST", "'prefetch' must be a boolean")
        prefetch = raw_prefetch

        text = require_str(payload, "text", max_len=LEXICAL_TEXT_MAX_CHARS)
        if prefetch:
            raw_token = optional_str(payload, "token", max_len=LEXICAL_TOKEN_MAX_CHARS) or ""
            token = sanitize_lex_text(strip_ruby(raw_token))
        else:
            raw_token = require_str(payload, "token", max_len=LEXICAL_TOKEN_MAX_CHARS).strip()
            token = sanitize_lex_text(strip_ruby(raw_token))
            if not token:
                raise ProtocolError("BAD_REQUEST", "'token' must contain non-empty text")

        raw_offset = payload.get("offset")
        offset: int | None = None
        if raw_offset is not None:
            if (
                isinstance(raw_offset, bool)
                or not isinstance(raw_offset, (int, float))
                or raw_offset < 0
                or int(raw_offset) != raw_offset
            ):
                raise ProtocolError("BAD_REQUEST", "'offset' must be a non-negative integer")
            offset = int(raw_offset)

        await self._get_session(session_id)
        sentence_key = normalize_sentence_key(text)
        if not sentence_key:
            raise ProtocolError("BAD_REQUEST", "'text' must contain non-empty text")

        llm, model_id = self._get_lexical_llm()
        cache_key = (model_id, sentence_key)

        cached_tokens = self._get_cached_sentence_tokens(cache_key)
        if cached_tokens is not None:
            if prefetch:
                return {
                    "session_id": session_id,
                    "prefetched": True,
                    "cached": True,
                    "tokens": cached_tokens,
                }
            if _match_lex_token(cached_tokens, token, offset=offset, sentence=sentence_key) is not None:
                return self._lexical_reply(
                    session_id,
                    token,
                    cached_tokens,
                    cached=True,
                    offset=offset,
                    sentence=sentence_key,
                )

        if not prefetch and offset is None:
            cached = self._lexical_cache.get((model_id, sentence_key, token))
            if cached is not None and cached.get("tokens"):
                self._lexical_cache.move_to_end((model_id, sentence_key, token))
                return self._lexical_reply(
                    session_id,
                    token,
                    cached["tokens"],
                    cached=True,
                    offset=offset,
                    sentence=sentence_key,
                )

        fresh, shared = await self._run_sentence_analysis(
            cache_key,
            sentence_key,
            token,
            llm=llm,
            offset=offset,
            prefetch=prefetch,
        )
        existing = self._get_cached_sentence_tokens(cache_key) or []
        merged = attach_spans(sentence_key, _merge_lex_tokens(existing, fresh))
        self._store_sentence_tokens(cache_key, merged)
        if prefetch:
            return {
                "session_id": session_id,
                "prefetched": True,
                "cached": shared,
                "tokens": merged,
            }
        return self._lexical_reply(
            session_id,
            token,
            merged,
            cached=shared,
            offset=offset,
            sentence=sentence_key,
        )

    async def _execute_inflight_entry(
        self,
        cache_key: tuple[str, str],
        entry: _InflightLexical,
        sentence: str,
        token: str,
        *,
        llm: Any,
        is_prefetch: bool,
    ) -> list[dict[str, Any]]:
        """Run the LLM call for a registered `_InflightLexical` entry and resolve its shared future."""
        cap = LEXICAL_PREFETCH_CAP if is_prefetch else LEXICAL_MAX_CONCURRENT
        if self._lexical_active_calls >= cap:
            msg = "prefetch concurrency cap reached" if is_prefetch else "too many concurrent lexical requests"
            err = ProtocolError("BUSY", msg, quiet=is_prefetch)
            entry.queued = False
            if not entry.future.done():
                entry.future.set_exception(err)
                entry.future.exception()
            if self._sentence_inflight.get(cache_key) is entry:
                del self._sentence_inflight[cache_key]
            raise err

        entry.queued = False
        entry.prefetch = is_prefetch
        self._lexical_active_calls += 1
        try:
            result = await self._generate_sentence_tokens(sentence, token, llm=llm)
            if not entry.future.done():
                entry.future.set_result(result)
            return result
        except BaseException as e:
            if not entry.future.done():
                entry.future.set_exception(e if isinstance(e, Exception) else ProtocolError("INTERNAL", "cancelled"))
                entry.future.exception()  # mark retrieved so an unawaited failure is not logged
            raise
        finally:
            self._lexical_active_calls -= 1
            if self._sentence_inflight.get(cache_key) is entry:
                del self._sentence_inflight[cache_key]

    async def _start_sentence_analysis(
        self,
        cache_key: tuple[str, str],
        sentence: str,
        token: str,
        *,
        llm: Any,
        is_prefetch: bool,
    ) -> list[dict[str, Any]]:
        """Start one bounded LLM pass over `sentence` and register its shared in-flight future."""
        cap = LEXICAL_PREFETCH_CAP if is_prefetch else LEXICAL_MAX_CONCURRENT
        if self._lexical_active_calls >= cap:
            msg = "prefetch concurrency cap reached" if is_prefetch else "too many concurrent lexical requests"
            raise ProtocolError("BUSY", msg, quiet=is_prefetch)

        loop = asyncio.get_running_loop()
        entry = _InflightLexical(future=loop.create_future(), prefetch=is_prefetch, queued=False)
        self._sentence_inflight[cache_key] = entry
        return await self._execute_inflight_entry(
            cache_key,
            entry,
            sentence,
            token,
            llm=llm,
            is_prefetch=is_prefetch,
        )

    async def _run_sentence_analysis(
        self,
        cache_key: tuple[str, str],
        sentence: str,
        token: str,
        *,
        llm: Any,
        offset: int | None,
        prefetch: bool,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Join an in-flight/queued sentence analysis or start a new one (interactive taps retry failed prefetches)."""
        for attempt in range(2):
            pending = self._sentence_inflight.get(cache_key)
            if pending is not None:
                # Promote a queued pre-warm entry immediately on an interactive tap using interactive capacity.
                if not prefetch and pending.queued and self._lexical_active_calls < LEXICAL_MAX_CONCURRENT:
                    fresh = await self._execute_inflight_entry(
                        cache_key,
                        pending,
                        sentence,
                        token,
                        llm=llm,
                        is_prefetch=False,
                    )
                    return fresh, False

                shared: list[dict[str, Any]] | None = None
                try:
                    shared = await asyncio.shield(pending.future)
                except Exception:
                    if prefetch or not pending.prefetch:
                        raise
                if shared is not None:
                    if prefetch:
                        return shared, True
                    if shared and _match_lex_token(shared, token, offset=offset, sentence=sentence) is not None:
                        return shared, True
                    if attempt == 0 and cache_key in self._sentence_inflight:
                        continue
                    if attempt > 0:
                        return shared, True
            if attempt > 0:
                break
            fresh = await self._start_sentence_analysis(
                cache_key,
                sentence,
                token,
                llm=llm,
                is_prefetch=prefetch,
            )
            return fresh, False
        return self._get_cached_sentence_tokens(cache_key) or [], True

    async def _call_lexical_llm(self, llm: Any, prompt: str) -> Any:
        """Invoke `llm.generate`, falling back from `thinking_budget=0` → `low` → unset if rejected."""
        try:
            return await llm.generate(prompt=prompt)
        except Exception as e:
            model_name = str(getattr(llm, "model_name", "") or "")
            tb = getattr(llm, "_thinking_budget", None)
            tl = getattr(getattr(llm, "config", None), "thinking_level", None)
            if not model_name or not _is_thinking_unsupported_error(e):
                raise
            if tb == 0 and model_name not in self._zero_thinking_unsupported_models:
                self._zero_thinking_unsupported_models.add(model_name)
                logger.info(
                    f"lexical.explain: model '{model_name}' rejected thinking_budget=0 ({e}); retrying with low."
                )
                fallback_llm, _ = self._get_lexical_llm()
                return await self._call_lexical_llm(fallback_llm, prompt)
            if tl is not None and model_name not in self._low_thinking_unsupported_models:
                self._low_thinking_unsupported_models.add(model_name)
                logger.info(
                    f"lexical.explain: model '{model_name}' rejected thinking_level='{tl}' ({e}); "
                    "retrying without thinking_config."
                )
                fallback_llm, _ = self._get_lexical_llm()
                return await fallback_llm.generate(prompt=prompt)
            raise

    async def _generate_sentence_tokens(
        self,
        text: str,
        token: str,
        *,
        llm: Any | None = None,
    ) -> list[dict[str, Any]]:
        prompt = build_lexical_prompt(text)
        if llm is None:
            llm, _ = self._get_lexical_llm()
        try:
            res = await self._call_lexical_llm(llm, prompt)
        except Exception as e:
            logger.warning(f"lexical.explain generation failed: {e}")
            raise ProtocolError("INTERNAL", "explanation unavailable") from e
        raw = (getattr(res, "content", None) or "").strip()
        if not raw:
            raise ProtocolError("INTERNAL", "explanation unavailable")
        parsed = _parse_lexical_tokens(token, raw, sentence=text)
        if not parsed:
            raise ProtocolError("INTERNAL", "unparseable lexical analysis response")
        return parsed

    def _store_sentence_tokens(self, cache_key: tuple[str, str], tokens: list[dict[str, Any]]) -> None:
        clean = [
            t
            for t in tokens
            if isinstance(t, dict) and not t.get("fallback") and str(t.get("surface") or "").strip()
        ]
        if not clean:
            return
        model_id, sentence = cache_key
        self._sentence_lexical_cache[cache_key] = clean
        self._sentence_lexical_cache.move_to_end(cache_key)
        while len(self._sentence_lexical_cache) > SENTENCE_LEXICAL_CACHE_MAX:
            self._sentence_lexical_cache.popitem(last=False)
        for t in clean:
            key = (model_id, sentence, t["surface"])
            self._lexical_cache[key] = {"token": t, "tokens": clean}
            self._lexical_cache.move_to_end(key)
        while len(self._lexical_cache) > LEXICAL_CACHE_MAX:
            self._lexical_cache.popitem(last=False)

    @staticmethod
    def _lexical_reply(
        session_id: str,
        token: str,
        tokens: list[dict[str, Any]],
        *,
        cached: bool = False,
        offset: int | None = None,
        sentence: str | None = None,
    ) -> dict[str, Any]:
        matched = _match_lex_token(tokens, token, offset=offset, sentence=sentence) or {"surface": token}
        if matched.get("surface") != token:
            matched = {**matched, "surface": token, "note": _join_note(matched, token)}
        matched = {**matched, "explanation_markdown": _render_lex_markdown(matched)}
        return {
            "session_id": session_id,
            "surface": token,
            "token": matched,
            "tokens": tokens,
            "explanation_markdown": matched["explanation_markdown"],
            "cached": cached,
        }

    async def prewarm_lexical_sentences(self, sentences: Sequence[str]) -> int:
        """Background pre-warm of up to `LEXICAL_PREWARM_MAX_SENTENCES` unique Japanese sentences.

        Pre-registers shared in-flight entries at scheduling time so client prefetches for queued
        sentences join the pending pre-warm instead of getting rejected with `BUSY`. Respects
        `LEXICAL_PREFETCH_CAP` and suppresses non-cancellation exceptions silently at debug level.
        """
        unique: list[str] = []
        seen: set[str] = set()
        for raw in sentences:
            if not isinstance(raw, str):
                continue
            plain = normalize_sentence_key(raw)
            if not plain or len(plain) > LEXICAL_TEXT_MAX_CHARS or plain in seen:
                continue
            seen.add(plain)
            unique.append(plain)
            if len(unique) >= LEXICAL_PREWARM_MAX_SENTENCES:
                break
        if not unique:
            return 0

        try:
            llm, model_id = self._get_lexical_llm()
        except Exception as e:
            logger.debug(f"lexical prewarm skipped (LLM unavailable): {e}")
            return 0

        loop = asyncio.get_running_loop()
        queued_items: list[tuple[tuple[str, str], str, _InflightLexical]] = []
        for s in unique:
            cache_key = (model_id, s)
            if cache_key in self._sentence_lexical_cache or cache_key in self._sentence_inflight:
                continue
            entry = _InflightLexical(future=loop.create_future(), prefetch=True, queued=True)
            self._sentence_inflight[cache_key] = entry
            queued_items.append((cache_key, s, entry))
        if not queued_items:
            return 0

        warmed = 0

        async def _warm_one(cache_key: tuple[str, str], sentence: str, entry: _InflightLexical) -> None:
            nonlocal warmed
            try:
                async with self._prewarm_sem:
                    if not entry.queued or entry.future.done():
                        return
                    if cache_key in self._sentence_lexical_cache:
                        entry.queued = False
                        cached = self._sentence_lexical_cache[cache_key]
                        if not entry.future.done():
                            entry.future.set_result(cached)
                        if self._sentence_inflight.get(cache_key) is entry:
                            del self._sentence_inflight[cache_key]
                        return
                    try:
                        fresh = await self._execute_inflight_entry(
                            cache_key,
                            entry,
                            sentence,
                            "",
                            llm=llm,
                            is_prefetch=True,
                        )
                        existing = self._get_cached_sentence_tokens(cache_key) or []
                        merged = attach_spans(sentence, _merge_lex_tokens(existing, fresh))
                        self._store_sentence_tokens(cache_key, merged)
                        if merged:
                            warmed += 1
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        logger.debug(f"lexical prewarm skipped for sentence: {e}")
            finally:
                # Only clean up entries that were never claimed by `_execute_inflight_entry`
                # (e.g. cancelled while still queued on `_prewarm_sem`).
                if entry.queued:
                    entry.queued = False
                    if not entry.future.done():
                        entry.future.set_exception(ProtocolError("INTERNAL", "cancelled"))
                        entry.future.exception()
                    if self._sentence_inflight.get(cache_key) is entry:
                        del self._sentence_inflight[cache_key]

        tasks = [asyncio.create_task(_warm_one(ck, s, ent)) for ck, s, ent in queued_items]
        for t in tasks:
            self._prewarm_tasks.add(t)
            t.add_done_callback(self._prewarm_tasks.discard)
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return warmed

    def cancel_prewarm(self) -> None:
        """Cancel any in-flight lexical pre-warm background tasks."""
        for task in list(self._prewarm_tasks):
            if not task.done():
                task.cancel()
        self._prewarm_tasks.clear()

    # ------------------------------------------------------------------ workspace browser
    @contextlib.asynccontextmanager
    async def _workspace_path_lock(self, real_path: str):
        """Serialize workspace mutations targeting the same canonical path with ref-counted cleanup."""
        key = await asyncio.to_thread(os.path.realpath, real_path)
        existing = self._workspace_locks.get(key)
        if existing is None:
            lock = asyncio.Lock()
            self._workspace_locks[key] = (lock, 1)
        else:
            lock, refs = existing
            self._workspace_locks[key] = (lock, refs + 1)
        try:
            async with lock:
                yield
        finally:
            cur = self._workspace_locks.get(key)
            if cur is not None and cur[0] is lock:
                if cur[1] <= 1:
                    del self._workspace_locks[key]
                else:
                    self._workspace_locks[key] = (lock, cur[1] - 1)

    async def _run_workspace_mutation_locked(
        self, real_path: str, fn: Callable[[], dict[str, Any]]
    ) -> dict[str, Any]:
        """Run a blocking mutation in a thread while holding the per-path lock until the thread finishes.

        If the awaiting coroutine is cancelled mid-write, keep holding the lock until the already-started
        worker thread completes before re-raising `CancelledError`, preventing interleaving with the next CAS.
        """
        async with self._workspace_path_lock(real_path):
            task: asyncio.Task[dict[str, Any]] = asyncio.ensure_future(asyncio.to_thread(fn))
            cancelled: asyncio.CancelledError | None = None
            while True:
                try:
                    result = await asyncio.shield(task)
                except asyncio.CancelledError as exc:
                    cancelled = exc
                    if task.done():
                        break
                    continue
                break
            if cancelled is not None:
                if not task.cancelled():
                    task.exception()
                raise cancelled
            return result

    async def _get_workspace_id(self) -> str:
        """Return and cache the persistent workspace identifier from SQLite `app_meta`."""
        if self._workspace_id is None:
            self._workspace_id = await asyncio.to_thread(self.db.get_or_create_workspace_id)
        return self._workspace_id

    @staticmethod
    def _file_sha256_and_mtime(path: str) -> tuple[str | None, float | None]:
        """Compute raw-byte SHA-256 hex digest and mtime for `path`, or `(None, None)` if unreadable."""
        if not os.path.isfile(path):
            return None, None
        h = hashlib.sha256()
        with open(path, "rb") as f:
            st = os.fstat(f.fileno())
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest(), float(st.st_mtime)

    @staticmethod
    def _is_workspace_blocked(name: str) -> bool:
        """Return True if a path component is blocked in the workspace browser."""
        low = name.lower()
        if not name or name in (".", "..") or low in WORKSPACE_HIDDEN_DIRS:
            return True
        if low == ".env" or low.startswith(".env."):
            return True
        if low.endswith(WORKSPACE_BLOCKED_EXTS):
            return True
        return False

    @classmethod
    def _is_workspace_protected(cls, name: str) -> bool:
        """Blocked names plus database sidecars (`kesoku.db.bak`, `x.sqlite-journal`) for mutating RPCs."""
        return cls._is_workspace_blocked(name) or bool(_WORKSPACE_DB_NAME_RE.search(name or ""))

    def _resolve_workspace_mutation(self, payload: dict[str, Any]) -> tuple[str, str, str]:
        """Resolve `path` (or legacy `rel_path`) for write/mkdir/delete/download.

        Returns:
            `(rel_path, lexical_abs_path, real_abs_path)`; the root itself and protected segments are rejected.
        """
        raw = payload.get("path", payload.get("rel_path"))
        if not isinstance(raw, str) or not raw.strip():
            raise ProtocolError("BAD_REQUEST", "path is required")
        rel_path, real_path = self._resolve_workspace_path(raw, allow_root=False)
        parts = rel_path.split("/")
        if any(self._is_workspace_protected(p) for p in parts):
            raise ProtocolError("BAD_REQUEST", "access to this path is restricted")
        lexical = os.path.join(self.app.awd, *parts)
        parent = os.path.dirname(lexical)
        if os.path.realpath(parent) != os.path.realpath(self.app.awd) and not realpath_within(self.app.awd, parent):
            raise ProtocolError("BAD_REQUEST", "path escapes workspace")
        return rel_path, lexical, real_path

    @staticmethod
    def _classify_workspace_file(path: str) -> str:
        """Return `dir`, `media`, `text` or `binary` for a workspace entry (sniffs the first 4 KiB)."""
        if os.path.isdir(path):
            return "dir"
        if os.path.splitext(path)[1].lower() in WORKSPACE_MEDIA_EXTS:
            return "media"
        try:
            with open(path, "rb") as f:
                head = f.read(4096)
        except OSError:
            return "binary"
        return "binary" if b"\x00" in head else "text"

    def _resolve_workspace_path(self, rel_path_raw: Any, *, allow_root: bool) -> tuple[str, str]:
        """Resolve and jail a relative path inside `$AWD`."""
        if rel_path_raw is None:
            rel_path_raw = ""
        if not isinstance(rel_path_raw, str) or "\x00" in rel_path_raw or len(rel_path_raw) > 512:
            raise ProtocolError("BAD_REQUEST", "invalid rel_path")
        raw_stripped = rel_path_raw.strip()
        if raw_stripped.startswith(("/", "\\")):
            raise ProtocolError("BAD_REQUEST", "rel_path must be a relative path")
        cleaned = raw_stripped.replace("\\", "/").strip("/")
        if not cleaned:
            if not allow_root:
                raise ProtocolError("BAD_REQUEST", "rel_path is required")
            return "", os.path.realpath(self.app.awd)
        parts = [p for p in cleaned.split("/") if p]
        if any(self._is_workspace_blocked(p) for p in parts):
            raise ProtocolError("BAD_REQUEST", "access to this path is restricted")
        candidate = os.path.join(self.app.awd, *parts)
        if not realpath_within(self.app.awd, candidate):
            raise ProtocolError("BAD_REQUEST", "path escapes workspace")
        return "/".join(parts), os.path.realpath(candidate)

    async def handle_workspace_list(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`workspace.list{rel_path?, show_hidden?}` -> `{rel_path, entries}` jailed inside `$AWD`."""
        rel_path_raw = optional_str(payload, "rel_path", max_len=512) or ""
        show_hidden = bool(payload.get("show_hidden", False))
        rel_path, real_dir = self._resolve_workspace_path(rel_path_raw, allow_root=True)

        def _list_dir() -> list[dict[str, Any]]:
            if not os.path.isdir(real_dir):
                raise ProtocolError("NOT_FOUND", "directory not found")
            try:
                names = os.listdir(real_dir)
            except OSError as e:
                raise ProtocolError("NOT_FOUND", "cannot list directory") from e
            entries: list[dict[str, Any]] = []
            for name in names:
                if self._is_workspace_blocked(name):
                    continue
                if not show_hidden and name.startswith("."):
                    continue
                full = os.path.join(real_dir, name)
                if not realpath_within(self.app.awd, full):
                    continue
                try:
                    st = os.stat(full)
                    is_dir = os.path.isdir(full)
                except OSError:
                    continue
                kind = "dir" if is_dir else "file"
                entry_rel = f"{rel_path}/{name}".lstrip("/") if rel_path else name
                entries.append(
                    {
                        "name": name,
                        "rel_path": entry_rel,
                        "kind": kind,
                        "bytes": 0 if is_dir else int(st.st_size),
                        "mtime": float(st.st_mtime),
                    }
                )
            entries.sort(key=lambda e: (0 if e["kind"] == "dir" else 1, str(e["name"]).lower()))
            return entries[:WORKSPACE_LIST_MAX]

        result: dict[str, Any] = {"rel_path": rel_path, "entries": await asyncio.to_thread(_list_dir)}
        if rel_path == "":
            try:
                result["workspace_id"] = await self._get_workspace_id()
                result["workspace_cas"] = True
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Failed loading workspace_id for root workspace.list: {e}")
        return result

    async def handle_workspace_read(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`workspace.read{rel_path}` -> text content or uploaded media URL jailed inside `$AWD`."""
        rel_path_raw = require_str(payload, "rel_path", max_len=512)
        rel_path, real_file = self._resolve_workspace_path(rel_path_raw, allow_root=False)
        if not await asyncio.to_thread(os.path.isfile, real_file):
            raise ProtocolError("NOT_FOUND", "file not found", quiet=True)
        try:
            st = await asyncio.to_thread(os.stat, real_file)
        except OSError as e:
            raise ProtocolError("NOT_FOUND", "file not found", quiet=True) from e
        size = int(st.st_size)
        mtime = float(st.st_mtime)
        name = os.path.basename(real_file)
        ext = os.path.splitext(name)[1].lower()
        if ext in WORKSPACE_MEDIA_EXTS:
            if size > LIMITS["MESSAGE_MEDIA_MAX_BYTES"]:
                raise ProtocolError("BAD_REQUEST", "media file too large")
            uploaded = await self.app.media.upload_file(real_file, purpose="asset")
            return {
                "rel_path": rel_path,
                "name": name,
                "kind": "media",
                "mime": str(uploaded.get("mime") or "application/octet-stream"),
                "bytes": size,
                "mtime": mtime,
                "object": uploaded.get("object"),
                "url": uploaded.get("url"),
                "expires_at": uploaded.get("expires_at"),
            }

        def _read_file() -> dict[str, Any]:
            with open(real_file, "rb") as f:
                fst = os.fstat(f.fileno())
                head = f.read(WORKSPACE_TEXT_MAX_BYTES + 1)
            cur_size = int(fst.st_size)
            cur_mtime = float(fst.st_mtime)
            if b"\x00" in head[:4096]:
                return {
                    "rel_path": rel_path,
                    "name": name,
                    "kind": "binary",
                    "mime": "application/octet-stream",
                    "bytes": cur_size,
                    "mtime": cur_mtime,
                }
            truncated = len(head) > WORKSPACE_TEXT_MAX_BYTES
            raw_bytes = head if not truncated else head[:WORKSPACE_TEXT_MAX_BYTES]
            sha256 = hashlib.sha256(raw_bytes).hexdigest() if not truncated else None
            text = raw_bytes.decode("utf-8", errors="replace")
            mime = "text/markdown" if ext == ".md" else ("application/json" if ext == ".json" else "text/plain")
            out: dict[str, Any] = {
                "rel_path": rel_path,
                "name": name,
                "kind": "text",
                "mime": mime,
                "bytes": cur_size,
                "mtime": cur_mtime,
                "content": text,
                "truncated": truncated,
                # Saving a truncated preview would cut the file, so only complete text files are editable.
                "writable": not truncated and not self._is_workspace_protected(name),
            }
            if sha256 is not None:
                out["sha256"] = sha256
            return out

        return await asyncio.to_thread(_read_file)

    async def handle_workspace_write(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`workspace.write{path, content?|base64?, overwrite?, append?, expected_sha256?}` -> atomic write.

        `append:true` (base64 or text) appends a chunk to an existing file so clients can upload files larger
        than one 1 MiB relay frame in several requests; the resulting file is still capped at 10 MiB.
        `expected_sha256` enables compare-and-swap (`null` = must not exist; 64-char lowercase hex = must match
        raw bytes on disk) and cannot be combined with `append:true`.
        """
        rel_path, lexical, real_path = self._resolve_workspace_mutation(payload)
        content = payload.get("content")
        b64 = payload.get("base64")
        if content is not None and not isinstance(content, str):
            raise ProtocolError("BAD_REQUEST", "content must be a string")
        if b64 is not None and not isinstance(b64, str):
            raise ProtocolError("BAD_REQUEST", "base64 must be a string")
        if b64 is not None and content is not None:
            raise ProtocolError("BAD_REQUEST", "provide either content or base64, not both")
        overwrite = payload.get("overwrite", True)
        append = payload.get("append", False)
        if not isinstance(overwrite, bool) or not isinstance(append, bool):
            raise ProtocolError("BAD_REQUEST", "overwrite/append must be booleans")
        has_expected = "expected_sha256" in payload
        expected_sha256 = payload.get("expected_sha256")
        if has_expected:
            if append:
                raise ProtocolError("BAD_REQUEST", "expected_sha256 cannot be combined with append")
            if expected_sha256 is not None and (
                not isinstance(expected_sha256, str) or not _SHA256_HEX_RE.fullmatch(expected_sha256)
            ):
                raise ProtocolError("BAD_REQUEST", "expected_sha256 must be null or a 64-char lowercase hex digest")
        if b64 is not None:
            if len(b64) > (WORKSPACE_WRITE_MAX_BYTES * 4) // 3 + 8:
                raise ProtocolError("BAD_REQUEST", "file too large (max 10 MiB)")
            raw_b64 = b64.split(",", 1)[1] if b64.startswith("data:") and "," in b64 else b64
            try:
                data = base64.b64decode("".join(raw_b64.split()), validate=True)
            except (binascii.Error, ValueError) as e:
                raise ProtocolError("BAD_REQUEST", "invalid base64 payload") from e
        else:
            data = (content or "").encode("utf-8")
        if len(data) > WORKSPACE_WRITE_MAX_BYTES:
            raise ProtocolError("BAD_REQUEST", "file too large (max 10 MiB)")

        def _write() -> dict[str, Any]:
            if os.path.isdir(lexical) or os.path.isdir(real_path):
                raise ProtocolError("BAD_REQUEST", "path is a directory")
            exists = os.path.lexists(lexical)
            if has_expected:
                if expected_sha256 is None:
                    if exists or os.path.exists(real_path):
                        cur_sha, cur_mtime = self._file_sha256_and_mtime(real_path)
                        return {
                            "conflict": True,
                            "cas": True,
                            "path": rel_path,
                            "sha256": cur_sha,
                            "mtime": cur_mtime,
                        }
                else:
                    if not os.path.isfile(real_path):
                        return {
                            "conflict": True,
                            "cas": True,
                            "path": rel_path,
                            "sha256": None,
                            "mtime": None,
                        }
                    cur_sha, cur_mtime = self._file_sha256_and_mtime(real_path)
                    if cur_sha != expected_sha256:
                        return {
                            "conflict": True,
                            "cas": True,
                            "path": rel_path,
                            "sha256": cur_sha,
                            "mtime": cur_mtime,
                        }
            if exists and not overwrite and not append:
                raise ProtocolError("BAD_REQUEST", "file already exists")
            parent = os.path.dirname(real_path)
            try:
                os.makedirs(parent, exist_ok=True)
            except (FileExistsError, NotADirectoryError) as e:
                raise ProtocolError("BAD_REQUEST", "parent path is not a directory") from e
            in_root = os.path.realpath(parent) == os.path.realpath(self.app.awd)
            if not (in_root or realpath_within(self.app.awd, parent)):
                raise ProtocolError("BAD_REQUEST", "path escapes workspace")
            did_append = False
            if append and os.path.isfile(real_path):
                if os.path.getsize(real_path) + len(data) > WORKSPACE_WRITE_MAX_BYTES:
                    raise ProtocolError("BAD_REQUEST", "file too large (max 10 MiB)")
                with open(real_path, "ab") as f:
                    f.write(data)
                did_append = True
            else:
                mode = (os.stat(real_path).st_mode & 0o777) if os.path.isfile(real_path) else 0o644
                fd, tmp = tempfile.mkstemp(prefix=".kesoku-upload-", dir=parent)
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
                    os.chmod(tmp, mode)
                    os.replace(tmp, real_path)
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp)
                    raise
            st = os.stat(real_path)
            if did_append:
                new_sha, _ = self._file_sha256_and_mtime(real_path)
            else:
                new_sha = hashlib.sha256(data).hexdigest()
            return {
                "path": rel_path,
                "name": os.path.basename(real_path),
                "size": int(st.st_size),
                "mtime": float(st.st_mtime),
                "kind": self._classify_workspace_file(real_path),
                "sha256": new_sha,
                "cas": True,
            }

        return await self._run_workspace_mutation_locked(real_path, _write)

    async def handle_workspace_mkdir(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`workspace.mkdir{path}` -> create a jailed directory (parents included, idempotent)."""
        rel_path, _lexical, real_path = self._resolve_workspace_mutation(payload)

        def _mkdir() -> dict[str, Any]:
            if os.path.exists(real_path) and not os.path.isdir(real_path):
                raise ProtocolError("BAD_REQUEST", "a file with this name already exists")
            try:
                os.makedirs(real_path, exist_ok=True)
            except (FileExistsError, NotADirectoryError) as e:
                raise ProtocolError("BAD_REQUEST", "parent path is not a directory") from e
            if not realpath_within(self.app.awd, real_path):
                raise ProtocolError("BAD_REQUEST", "path escapes workspace")
            return {"path": rel_path, "name": os.path.basename(real_path), "kind": "dir"}

        return await asyncio.to_thread(_mkdir)

    async def handle_workspace_delete(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`workspace.delete{path}` -> delete a jailed file / symlink / directory tree.

        The `$AWD` root, protected top-level directories (`roles`, `instructions`, `skills`, `sessions`) and
        trees containing protected entries (`.git`, `.env*`, databases) are refused.
        """
        rel_path, lexical, real_path = self._resolve_workspace_mutation(payload)
        if rel_path.lower() in WORKSPACE_PROTECTED_TOP_DIRS:
            raise ProtocolError("BAD_REQUEST", "this top-level directory is protected")

        def _delete() -> dict[str, Any]:
            if os.path.islink(lexical):
                os.unlink(lexical)
                return {"path": rel_path, "deleted": True}
            if not os.path.exists(real_path):
                raise ProtocolError("NOT_FOUND", "path not found")
            if os.path.isdir(real_path):
                if os.path.realpath(real_path) == os.path.realpath(self.app.awd):
                    raise ProtocolError("BAD_REQUEST", "cannot delete the workspace root")
                scanned = 0
                for root, dirs, files in os.walk(real_path, followlinks=False):
                    for name in (*dirs, *files):
                        scanned += 1
                        if scanned > WORKSPACE_DELETE_SCAN_MAX_ENTRIES:
                            raise ProtocolError("BAD_REQUEST", "directory too large to delete from the app")
                        if self._is_workspace_protected(name):
                            raise ProtocolError("BAD_REQUEST", f"directory contains a protected entry: {name}")
                shutil.rmtree(real_path)
            else:
                os.unlink(real_path)
            return {"path": rel_path, "deleted": True}

        return await self._run_workspace_mutation_locked(real_path, _delete)

    async def handle_workspace_download(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`workspace.download{path}` -> `{path, name, size, mime_type, base64}` (≤ 15 MiB).

        Files up to 640 KiB are inlined as base64 (relay text frames are capped at 1 MiB); larger files are
        uploaded to media storage and returned as a signed `url` (+ `object`, `expires_at`) with no `base64`.
        """
        rel_path, _lexical, real_path = self._resolve_workspace_mutation(payload)
        if not await asyncio.to_thread(os.path.isfile, real_path):
            if await asyncio.to_thread(os.path.isdir, real_path):
                raise ProtocolError("BAD_REQUEST", "cannot download a directory")
            raise ProtocolError("NOT_FOUND", "file not found")
        size = int((await asyncio.to_thread(os.stat, real_path)).st_size)
        if size > WORKSPACE_DOWNLOAD_MAX_BYTES:
            raise ProtocolError("BAD_REQUEST", "file too large to download (max 15 MiB)")
        name = os.path.basename(real_path)
        mime_type = mimetypes.guess_type(name)[0] or (
            "text/markdown" if name.lower().endswith(".md") else "application/octet-stream"
        )
        out: dict[str, Any] = {"path": rel_path, "name": name, "size": size, "mime_type": mime_type}
        if size <= WORKSPACE_DOWNLOAD_INLINE_MAX_BYTES:
            raw = await asyncio.to_thread(lambda: open(real_path, "rb").read())  # noqa: SIM115
            out["base64"] = base64.b64encode(raw).decode("ascii")
            return out
        try:
            uploaded = await self.app.media.upload_file(real_path, purpose="asset", mime=mime_type)
        except Exception as e:
            logger.warning(f"workspace.download media upload failed for '{rel_path}': {e}")
            raise ProtocolError("ENGINE_OFFLINE", "media storage unavailable for large download") from e
        out.update(
            {"url": uploaded.get("url"), "object": uploaded.get("object"), "expires_at": uploaded.get("expires_at")}
        )
        return out

    # ------------------------------------------------------------------ misc
    async def handle_ping(self, ctx: RequestContext, payload: dict[str, Any]) -> Reply:
        """`ping` forwarded by a relay -> `pong`."""
        return Reply("pong", {})


@contextlib.contextmanager
def _with_gm_lock(lock_path: str) -> Iterator[None]:
    """Acquire an exclusive `fcntl.flock` on `<staging>/game/.gm.lock` (run on worker threads only)."""
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(lock_path, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _clip_one_line(text: Any, limit: int) -> str:
    """Collapse whitespace/newlines to single spaces and clip `text` to `limit` characters."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _escape_roster_cell(value: Any) -> str:
    """Escape a value for safe display inside a single Markdown table cell."""
    if value is None:
        return "-"
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text:
        return "-"
    return text.replace("|", r"\|")


def _render_roster_markdown(members: dict[str, Any]) -> str:
    """Render `context/60-roster.md` matching `gm/roster.py`'s 5-column table (≤ 40 lines, ≤ 5500 chars)."""
    fm_lines = ["---", "memory_policy: real_facts_only", "---"]
    header = [
        "# 登场角色与形象设定 (Roster)",
        (
            "- **生图说明**: 用 `ai-image` 生图时，直接将下表中的「参考图绑定 (Ref)」全名与"
            "「当前形象与设定 Prompt」写进 `--prompt`，并把入画真人 Ref 全名传给 "
            '`--cast "<Ref1>,<Ref2>"` 即可（对于「像 XX 的 YY」复合形象角色，'
            '须通过 `--ref "<XX>"` 绑定 `<XX>` 参考图并在 Prompt 中写明具有 `<XX>` '
            "本人五官/发型特征与 `<YY>` 的身体形态/物种/角色神态；"
            "若画面中仅有「像 XX 的 YY」融合角色出场而独立真人 `<Ref>` 本人未出场，"
            "须在 `--prompt` 中显式注明 "
            "`(IMPORTANT: the reference photo of <Ref> is used strictly for the facial/hairstyle "
            "features on the <YY> character(s); do NOT draw a standalone human <Ref> in this scene)`）。"
        ),
        "| 角色名称 (Name) | 参考图绑定 (Ref) | 形态 | 当前形象与设定 Prompt | 基础外表 |",
        "|---|---|---|---|---|",
    ]
    rows: list[tuple[str, str]] = []
    for mkey, m in members.items():
        if not isinstance(m, dict):
            continue
        disp_raw = str(m.get("name") or mkey)
        disp_name = _escape_roster_cell(disp_raw)
        base_obj = m.get("base_appearance") if isinstance(m.get("base_appearance"), dict) else {}
        tf_obj = m.get("transformed_appearance") if isinstance(m.get("transformed_appearance"), dict) else None
        is_tf = m.get("form_state") == "transformed" and tf_obj is not None
        ref_str = _escape_roster_cell(m.get("ref") or base_obj.get("ref") or "-")
        form = "🔮已变身" if is_tf else "基础形态"
        base_prompt = str(base_obj.get("prompt") or ("" if is_tf else m.get("prompt") or "")).strip()
        if is_tf and tf_obj is not None:
            active_prompt = str(m.get("prompt") or tf_obj.get("prompt") or "").strip()
        else:
            active_prompt = str(m.get("prompt") if "prompt" in m else base_prompt).strip()
        tf_suffix = next((sfx for sfx in ("（生图用 ", "（保留 ") if sfx in active_prompt), "")
        if is_tf and tf_suffix and active_prompt.endswith("）"):
            head_tf, sep_tf, tail_tf = active_prompt.rpartition(tf_suffix)
            keep_suffix = f"{sep_tf}{tail_tf}"
            clipped_head = _clip_one_line(head_tf, max(40, ROSTER_MD_PROMPT_CELL_CHARS - len(keep_suffix)))
            prompt_str = _escape_roster_cell(f"{clipped_head}{keep_suffix}")
        else:
            prompt_str = _escape_roster_cell(_clip_one_line(active_prompt, ROSTER_MD_PROMPT_CELL_CHARS) or "-")
        base_str = (
            _escape_roster_cell(_clip_one_line(base_prompt, ROSTER_MD_BASE_CELL_CHARS) or "-")
            if is_tf
            else "（同左）"
        )
        rows.append((disp_raw, f"| {disp_name} | {ref_str} | {form} | {prompt_str} | {base_str} |"))

    if not rows:
        all_lines = [*fm_lines, *header, "| - | - | - | （暂无登记角色） | - |"]
        return "\n".join(all_lines) + "\n"

    full_lines = [*fm_lines, *header, *(r for _, r in rows)]
    if len(full_lines) <= ROSTER_MD_MAX_LINES and len("\n".join(full_lines)) + 1 <= ROSTER_MD_MAX_CHARS:
        return "\n".join(full_lines) + "\n"

    kept_rows: list[str] = []
    for idx, (_name, row) in enumerate(rows):
        omitted = [n for n, _ in rows[idx + 1 :]]
        footer = f"（另有 {len(omitted)} 人未列出：{_clip_one_line('、'.join(omitted), 80)}）" if omitted else ""
        candidate = [*fm_lines, *header, *kept_rows, row, *([footer] if footer else [])]
        if len(candidate) <= ROSTER_MD_MAX_LINES and len("\n".join(candidate)) + 1 <= ROSTER_MD_MAX_CHARS:
            kept_rows.append(row)
        else:
            break
    omitted_names = [n for n, _ in rows[len(kept_rows) :]]
    footer = f"（另有 {len(omitted_names)} 人未列出：{_clip_one_line('、'.join(omitted_names), 80)}）"
    all_lines = [*fm_lines, *header, *kept_rows, footer]
    return "\n".join(all_lines) + "\n"


def _read_validated_party_json(staging: str, party_path: str) -> dict[str, Any]:
    """Load and validate `<staging>/game/party.json`, rejecting symlinks, oversize files, or bad schemas."""
    if os.path.islink(party_path) or not realpath_within(staging, party_path) or not os.path.isfile(party_path):
        raise ProtocolError("NOT_FOUND", "party.json not found")
    try:
        if os.path.getsize(party_path) > PARTY_JSON_MAX_BYTES:
            raise ProtocolError("BAD_REQUEST", "party.json too large")
        with open(party_path, encoding="utf-8") as f:
            data = json.load(f)
    except ProtocolError:
        raise
    except (OSError, ValueError) as e:
        raise ProtocolError("BAD_REQUEST", "invalid party.json") from e
    if not isinstance(data, dict) or not isinstance(data.get("members"), dict):
        raise ProtocolError("BAD_REQUEST", "invalid party.json structure")
    return data


async def _exec_gm_subprocess(
    argv: list[str],
    *,
    awd_cwd: str | None,
    env: dict[str, str],
    timeout_secs: float,
    label: str,
) -> tuple[int, dict[str, Any] | None, str]:
    """Execute `<awd>/skills/gm/gm.py` without shell interpolation and return `(rc, parsed_json, err_msg)`."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=awd_cwd,
        env=env,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_secs)
    except TimeoutError as e:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        raise ProtocolError("INTERNAL", f"{label} timed out") from e

    out_text = (stdout or b"").decode("utf-8", errors="replace").strip()
    parsed: dict[str, Any] | None = None
    if out_text:
        try:
            raw = json.loads(out_text)
            if isinstance(raw, dict):
                parsed = raw
        except ValueError:
            parsed = None

    err_msg = ""
    if proc.returncode != 0:
        if parsed and isinstance(parsed.get("error"), str):
            err_msg = parsed["error"].strip()
        if not err_msg:
            err_lines = (stderr or b"").decode("utf-8", errors="replace").strip().splitlines()
            err_msg = " ".join(err_lines[-3:]).strip() or f"{label} failed (exit {proc.returncode})"
    return int(proc.returncode or 0), parsed, err_msg


async def _run_party_gm_command(
    awd: str,
    awd_cwd: str | None,
    gm_py: str,
    staging: str,
    action: str,
    member: str,
    replace_member: str | None,
    to_role: str,
) -> dict[str, Any]:
    """Delegate `party.update` to `<awd>/skills/gm/gm.py` without shell interpolation; return its JSON receipt."""
    argv: list[str] = [
        sys.executable,
        gm_py,
        "--staging-dir",
        staging,
        "--games-dir",
        os.path.join(awd, "games"),
        "party",
    ]
    if action == "deploy":
        argv.extend(["deploy", "--", member])
    elif action == "bench":
        argv.append("bench")
        if to_role == "support":
            argv.append("--support")
        argv.extend(["--", member])
    elif action == "dismiss":
        argv.extend(["dismiss", "--no-image", "--no-flip", "--", member])
    else:
        argv.append("swap")
        if to_role == "support":
            argv.append("--support")
        argv.extend(["--no-image", "--no-flip", "--", member, str(replace_member or "")])

    env = os.environ.copy()
    env["GM_DIRECTOR"] = "0"
    env.pop("USER_TURN", None)

    rc, parsed, err_msg = await _exec_gm_subprocess(
        argv,
        awd_cwd=awd_cwd,
        env=env,
        timeout_secs=PARTY_GM_TIMEOUT_SECONDS,
        label="party update",
    )
    if rc != 0:
        raise ProtocolError("BAD_REQUEST", err_msg)
    return parsed if parsed is not None else {}


def _party_int(raw: Any) -> int:
    """`int(raw)` for finite numbers / numeric strings, else 0 (bools and NaN are ignored)."""
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) else 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and re.fullmatch(r"\s*-?\d+\s*", raw):
        return int(raw)
    return 0


def _party_living_enemies(data: dict[str, Any]) -> bool:
    """True when `party.json` lists an enemy with `hp > 0`."""
    enemies = data.get("enemies")
    if not isinstance(enemies, dict):
        return False
    return any(isinstance(e, dict) and _party_int(e.get("hp")) > 0 for e in enemies.values())


def _session_in_combat_phase(staging: str) -> bool:
    """True when an active instance in `game/games.json` has `slots.phase == "combat"` (best effort)."""
    path = os.path.join(staging, "game", "games.json")
    if os.path.islink(path) or not os.path.isfile(path) or not realpath_within(staging, path):
        return False
    try:
        if os.path.getsize(path) > PARTY_JSON_MAX_BYTES:
            return False
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return False
    insts = raw.get("instances") if isinstance(raw, dict) else raw
    if not isinstance(insts, list):
        return False

    def _phase(inst: dict[str, Any]) -> str:
        slots = inst.get("slots")
        raw = slots.get("phase") if isinstance(slots, dict) else None
        if isinstance(raw, dict):  # typed slot shape `{"value": ...}`
            raw = raw.get("value")
        return str(raw or "").strip().lower() if isinstance(raw, str) else ""

    return any(
        isinstance(i, dict) and i.get("active", True) is not False and not i.get("archived") and _phase(i) == "combat"
        for i in insts
    )


def _check_party_dismissible(staging: str, data: dict[str, Any], member: str) -> None:
    """Reject dismissing a protagonist / on-field member, a non off-field role, or anyone during combat."""
    target = data["members"].get(member)
    if not isinstance(target, dict):
        raise ProtocolError("NOT_FOUND", f"party member '{member}' not found")
    role = target.get("role")
    if role == "player" or target.get("protagonist") is True:
        raise ProtocolError("BAD_REQUEST", f"player '{member}' cannot be dismissed")
    if role in PARTY_COMBAT_ROLES:
        raise ProtocolError("BAD_REQUEST", f"'{member}' is on the field; bench them before dismissing")
    if role not in PARTY_DISMISSIBLE_ROLES:
        raise ProtocolError("BAD_REQUEST", f"'{member}' is not off-field (reserve / support) and cannot be dismissed")
    if _party_living_enemies(data) or _session_in_combat_phase(staging):
        raise ProtocolError("BAD_REQUEST", "cannot dismiss party members during combat")


def _party_item_sale_price(item: dict[str, Any], level: Any) -> int:
    """Resale price (>= 1) of an equipped item: 50% of a recorded `cost`, else a stat-based estimate."""
    cost = _party_int(item.get("cost"))
    if cost > 0:
        return max(1, cost * PARTY_RESALE_RATIO_PCT // 100)
    points = abs(_party_int(item.get("hit"))) + abs(_party_int(item.get("ac")))
    dmg = str(item.get("dmg") or "").strip()
    if dmg:
        if dmg.isdigit():
            points += int(dmg)
        else:
            mod = _PARTY_DMG_MOD_RE.search(dmg)
            if mod:
                points += int(mod.group(2))
            if _PARTY_DICE_RE.search(dmg):
                points += 1
    points += 2 * sum(1 for f in PARTY_SALE_TRIGGER_FIELDS if item.get(f))
    tier = 1 + (max(1, _party_int(level) or 1) - 1) // 2
    return max(1, (PARTY_SALE_BASE + PARTY_SALE_PER_POINT * points) * tier)


def _party_member_sale(member: dict[str, Any]) -> list[dict[str, Any]]:
    """`[{slot, name, price}]` for every named item in the member's `equip` map (known slots first)."""
    equip = member.get("equip") if isinstance(member.get("equip"), dict) else {}
    slots = [s for s in PARTY_SALE_SLOT_ORDER if s in equip] + [s for s in equip if s not in PARTY_SALE_SLOT_ORDER]
    sold: list[dict[str, Any]] = []
    for slot in slots:
        item = equip.get(slot)
        name = str(item.get("name") or "").strip() if isinstance(item, dict) else ""
        if name:
            sold.append({"slot": str(slot), "name": name, "price": _party_item_sale_price(item, member.get("level"))})
    return sold


def _normalize_party_sale(receipt: dict[str, Any]) -> dict[str, Any]:
    """Sanitize a dismissal receipt into `{sold_items, gold_gained, gold_total, currency?}` for the client."""
    items: list[dict[str, Any]] = []
    raw_items = receipt.get("sold_items") if isinstance(receipt.get("sold_items"), list) else []
    for it in raw_items[:PARTY_SALE_MAX_ITEMS]:
        if not isinstance(it, dict):
            continue
        name = _clip_one_line(it.get("name"), PARTY_KEY_MAX_CHARS)
        if not name:
            continue
        items.append(
            {"slot": _clip_one_line(it.get("slot"), 32), "name": name, "price": max(0, _party_int(it.get("price")))}
        )
    raw_total = receipt.get("gold_total")
    has_total = isinstance(raw_total, (int, float, str)) and not isinstance(raw_total, bool)
    gold_total = _party_int(raw_total) if has_total else None
    out: dict[str, Any] = {
        "sold_items": items,
        "gold_gained": max(0, _party_int(receipt.get("gold_gained"))),
        "gold_total": gold_total,
    }
    currency = _clip_one_line(receipt.get("currency"), 24)
    if currency:
        out["currency"] = currency
    note = _clip_one_line(receipt.get("gm_note"), PARTY_EVENT_NOTE_MAX_CHARS)
    if note:
        out["note"] = note
    return out


def _party_dismiss_summary(safe_member: str, sale: dict[str, Any]) -> str:
    """Game-agnostic `pending_events` line for a dismissal.

    Lists the sale (already applied; at most `PARTY_EVENT_MAX_ITEMS` items) and relays the engine's own
    `gm_note` verbatim when the game engine returned one. `;` (the report item separator) is replaced.
    """
    items = sale.get("sold_items") or []
    if not items:
        detail = "no equipped gear to sell"
    else:
        shown = ", ".join(f"{it['name']} {it['price']}" for it in items[:PARTY_EVENT_MAX_ITEMS])
        if len(items) > PARTY_EVENT_MAX_ITEMS:
            shown += f", +{len(items) - PARTY_EVENT_MAX_ITEMS} more"
        total = sale.get("gold_total")
        tail = f", total {total}" if isinstance(total, int) else ""
        currency = sale.get("currency") or "gold"
        detail = f"sold {shown} for +{sale.get('gold_gained', 0)} {currency}{tail}, already credited"
    note = f" note: {sale['note']}" if sale.get("note") else ""
    return _sanitize_event_label(f"party.update: dismissed {safe_member} ({detail}).{note}").replace(";", ",")


def _apply_party_update_fallback(
    staging: str,
    party_path: str,
    lock_path: str,
    action: str,
    member: str,
    replace_member: str | None,
    to_role: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fallback `party.update` mutator when `skills/gm/gm.py` is absent in standalone workspaces.

    Returns `(party_data, sale)`; `sale` is `{}` except for `dismiss`, which sells the member's gear into the
    top-level `party.json` `gold` (created when absent) and removes the member and any combo naming them.
    """
    sale: dict[str, Any] = {}
    with _with_gm_lock(lock_path):
        data = _read_validated_party_json(staging, party_path)
        members: dict[str, Any] = data["members"]
        target = members.get(member)
        if not isinstance(target, dict):
            raise ProtocolError("NOT_FOUND", f"party member '{member}' not found")

        def _other_combatants(exclude: str) -> int:
            return sum(
                1
                for k, v in members.items()
                if k != exclude and isinstance(v, dict) and v.get("role") in PARTY_COMBAT_ROLES
            )

        if action == "deploy":
            role = target.get("role")
            if role == "narrator":
                raise ProtocolError("BAD_REQUEST", f"'{member}' is narrator and cannot deploy")
            if role not in PARTY_COMBAT_ROLES:
                if _other_combatants(member) >= PARTY_MAX_COMBATANTS:
                    raise ProtocolError("BAD_REQUEST", f"combat party is full (max {PARTY_MAX_COMBATANTS})")
                target["role"] = "active"
        elif action == "bench":
            role = target.get("role")
            if role == "player":
                raise ProtocolError("BAD_REQUEST", f"player '{member}' cannot be benched")
            if role == "narrator":
                raise ProtocolError("BAD_REQUEST", f"narrator '{member}' cannot be benched")
            target["role"] = to_role
        elif action == "dismiss":
            _check_party_dismissible(staging, data, member)
            sold = _party_member_sale(target)
            proceeds = sum(int(it["price"]) for it in sold)
            gold_total: int | None = None
            if "gold" in data or proceeds > 0:
                gold_total = _party_int(data.get("gold")) + proceeds
                data["gold"] = gold_total
            members.pop(member, None)
            combos = data.get("combos")
            if isinstance(combos, list):
                data["combos"] = [
                    c
                    for c in combos
                    if not (isinstance(c, dict) and isinstance(c.get("members"), list) and member in c["members"])
                ]
            sale = {"sold_items": sold, "gold_gained": proceeds, "gold_total": gold_total}
        else:
            leave_entry = members.get(str(replace_member or ""))
            if not isinstance(leave_entry, dict):
                raise ProtocolError("NOT_FOUND", f"party member '{replace_member}' not found")
            if target.get("role") not in ("reserve", "support"):
                raise ProtocolError("BAD_REQUEST", f"'{member}' is already active or cannot be deployed")
            leave_role = leave_entry.get("role")
            if leave_role == "player":
                raise ProtocolError("BAD_REQUEST", f"player '{replace_member}' cannot be swapped out")
            if leave_role != "active":
                raise ProtocolError("BAD_REQUEST", f"'{replace_member}' is not active and cannot be swapped out")
            leave_entry["role"] = to_role
            if _other_combatants(member) >= PARTY_MAX_COMBATANTS:
                raise ProtocolError("BAD_REQUEST", f"combat party is full (max {PARTY_MAX_COMBATANTS})")
            target["role"] = "active"

        atomic_write_text(party_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        return data, sale


def _normalize_rule_text(text: str) -> str:
    """Normalize rule text for tombstone and duplicate matching (matches `gm/rules.py`)."""
    cleaned = _RULE_PREFIX_STRIP_RE.sub("", str(text).strip())
    return "".join(
        ch for ch in cleaned.lower() if not ch.isspace() and ch not in "，,。.!！?？:：;；「」『』\"'()（）[]"
    )


def _find_tombstone_rule(rules: list[dict[str, Any]], text: str) -> dict[str, Any] | None:
    """Return the first retired rule whose normalized text matches `text`."""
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


def _find_similar_tombstone_rule(rules: list[dict[str, Any]], text: str) -> dict[str, str] | None:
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


def _read_validated_rules_json(
    staging: str,
    rules_path: str,
    *,
    create_if_missing: bool = False,
) -> dict[str, Any]:
    """Load and validate `<staging>/game/rules.json`, rejecting symlinks, oversize files, or bad schemas."""
    if os.path.islink(rules_path) or not realpath_within(staging, rules_path):
        raise ProtocolError("BAD_REQUEST", "invalid rules path")
    if not os.path.isfile(rules_path):
        if create_if_missing and not os.path.exists(rules_path):
            return {"counter": 0, "rules": []}
        raise ProtocolError("NOT_FOUND", "rules.json not found")
    try:
        if os.path.getsize(rules_path) > RULES_JSON_MAX_BYTES:
            raise ProtocolError("BAD_REQUEST", "rules.json too large")
        with open(rules_path, encoding="utf-8") as f:
            data = json.load(f)
    except ProtocolError:
        raise
    except (OSError, ValueError) as e:
        raise ProtocolError("BAD_REQUEST", "invalid rules.json") from e
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise ProtocolError("BAD_REQUEST", "invalid rules.json structure")
    data.setdefault("counter", len(data["rules"]))
    return data


def _lookup_rule_text_sync(staging: str, rules_path: str, rule_id: str) -> str:
    """Best-effort lookup of a rule's text by ID for tombstone error details."""
    try:
        data = _read_validated_rules_json(staging, rules_path, create_if_missing=True)
    except ProtocolError:
        return ""
    found = _find_rule_in_list(data["rules"], rule_id)
    return str(found.get("text") or "") if found else ""


def _visible_rule_scopes(staging: str) -> set[str]:
    """Return `{'global'}` plus active instance keys from `game/games.json` (game-agnostic)."""
    scopes = {"global"}
    path = os.path.join(staging, "game", "games.json")
    if os.path.islink(path) or not os.path.isfile(path) or not realpath_within(staging, path):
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
        if not isinstance(inst, dict) or inst.get("active", True) is False or inst.get("archived"):
            continue
        for field in ("game", "short", "id"):
            val = str(inst.get(field) or "").strip()
            if val:
                scopes.add(val)
    return scopes


def _read_scene_turn(staging: str) -> int:
    """Read the current positive turn from `game/scene.json` (defaults to 1)."""
    path = os.path.join(staging, "game", "scene.json")
    if os.path.islink(path) or not os.path.isfile(path) or not realpath_within(staging, path):
        return 1
    try:
        if os.path.getsize(path) > RULES_JSON_MAX_BYTES:
            return 1
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return 1
    if isinstance(raw, dict):
        turn = _party_int(raw.get("turn"))
        if turn > 0:
            return turn
    return 1


def _escape_rule_cell(value: Any) -> str:
    """Escape a rule cell for `50-rules.md` matching `gm.render._escape_cell` (`|` -> `｜`, CR/LF -> space)."""
    if value is None:
        return "-"
    text = re.sub(r"[\r\n]+", " ", str(value)).strip()
    if not text:
        return "-"
    return text.replace("|", "｜")


def _render_rules_markdown(staging: str, data: dict[str, Any]) -> str:
    """Render `context/50-rules.md` with pinned rules sorted first and capped to 40 lines."""
    visible = _visible_rule_scopes(staging)
    all_rules = [r for r in (data.get("rules") or []) if isinstance(r, dict)]
    scoped = [r for r in all_rules if (str(r.get("scope") or "global").strip() or "global") in visible]
    active = sorted(
        (r for r in scoped if r.get("status") == "active"),
        key=lambda r: 0 if r.get("pinned") else 1,
    )
    retired = [r for r in scoped if r.get("status") == "retired"]

    lines: list[str] = [
        "---",
        "memory_policy: real_facts_only",
        "---",
        "# 动态规则与墓碑 (Session Rules & Tombstones)",
    ]
    if active:
        lines.append("| ID | 版本 | 作用域 (Scope) | 生效规则内容 (Active Rule) |")
        lines.append("|---|---|---|---|")
        for r in active[:12]:
            rid = str(r.get("id") or "")
            id_cell = f"📌 {rid}" if r.get("pinned") else rid
            r_scope = str(r.get("scope") or "global").strip() or "global"
            ver = r.get("version", 1)
            text_cell = _escape_rule_cell(r.get("text"))
            lines.append(f"| {_escape_rule_cell(id_cell)} | v{ver} | {_escape_rule_cell(r_scope)} | {text_cell} |")
    else:
        lines.append("- **当前生效规则 (Active Rules)**: （无）")

    lines.append("## 🚫 已废弃规则（严禁复活或模仿）")
    if retired:
        lines.append("| 墓碑ID | 作用域 | 已废弃规则（禁止执行/禁止重新添加） | 废弃原因 |")
        lines.append("|---|---|---|---|")
        for r in retired[-10:]:
            r_scope = str(r.get("scope") or "global").strip() or "global"
            reason = str(r.get("retire_reason") or "用户废除")
            rid_cell = _escape_rule_cell(r.get("id"))
            scope_cell = _escape_rule_cell(r_scope)
            text_cell = _escape_rule_cell(r.get("text"))
            reason_cell = _escape_rule_cell(reason)
            lines.append(f"| {rid_cell} | {scope_cell} | {text_cell} | {reason_cell} |")
    else:
        lines.append("- （无已废弃规则）")

    if len(lines) > RULES_CONTEXT_MAX_LINES:
        lines = [*lines[: RULES_CONTEXT_MAX_LINES - 1], "<!-- truncated to 40 lines -->"]
    return "\n".join(lines) + "\n"


async def _run_rules_gm_command(
    awd: str,
    awd_cwd: str | None,
    gm_py: str,
    staging: str,
    rules_path: str,
    action: str,
    *,
    rule_id: str | None,
    text: str | None,
    scope: str | None,
    reason: str,
    pinned: bool | None,
    force_revive: bool,
) -> dict[str, Any]:
    """Delegate `rules.update` to `<awd>/skills/gm/gm.py rules ...` without shell interpolation."""
    argv: list[str] = [
        sys.executable,
        gm_py,
        "--staging-dir",
        staging,
        "--games-dir",
        os.path.join(awd, "games"),
        "rules",
    ]
    if action == "add":
        argv.extend(["add", f"--scope={scope or 'global'}"])
        if force_revive:
            argv.append("--force-revive")
        argv.extend(["--", str(text or "")])
    elif action == "update":
        argv.append("update")
        if scope is not None:
            argv.append(f"--scope={scope}")
        if force_revive:
            argv.append("--force-revive")
        argv.extend(["--", str(rule_id or ""), str(text or "")])
    elif action == "retire":
        argv.append("retire")
        if reason:
            argv.append(f"--reason={reason}")
        argv.extend(["--", str(rule_id or "")])
    elif action == "revive":
        argv.append("revive")
        if scope is not None:
            argv.append(f"--scope={scope}")
        if text is not None:
            argv.extend(["--", str(rule_id or ""), text])
        else:
            argv.extend(["--", str(rule_id or "")])
    else:  # pin
        argv.append("pin")
        if pinned is True:
            argv.append("--on")
        elif pinned is False:
            argv.append("--off")
        argv.extend(["--", str(rule_id or "")])

    env = os.environ.copy()
    env["STAGING_DIR"] = staging
    env["GM_DIRECTOR"] = "0"
    env.pop("USER_TURN", None)

    rc, parsed, err_msg = await _exec_gm_subprocess(
        argv,
        awd_cwd=awd_cwd,
        env=env,
        timeout_secs=RULES_GM_TIMEOUT_SECONDS,
        label="rules update",
    )
    if rc != 0:
        if parsed and parsed.get("tombstone_id"):
            tomb_id = str(parsed["tombstone_id"])
            tomb_text = str(parsed.get("tombstone_text") or "") or await asyncio.to_thread(
                _lookup_rule_text_sync, staging, rules_path, tomb_id
            )
            raise ProtocolError(
                "RULE_TOMBSTONE_CONFLICT",
                err_msg,
                details={"tombstone_id": tomb_id, "tombstone_text": tomb_text},
            )
        if parsed and "available_ids" in parsed:
            raise ProtocolError("NOT_FOUND", err_msg)
        raise ProtocolError("BAD_REQUEST", err_msg)
    return parsed if parsed is not None else {}


def _apply_rules_update_fallback(
    staging: str,
    rules_path: str,
    lock_path: str,
    ctx_dir: str,
    rules_md_path: str,
    action: str,
    *,
    rule_id: str | None,
    text: str | None,
    scope: str | None,
    reason: str,
    pinned: bool | None,
    force_revive: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Standalone `.gm.lock`-serialized fallback mutator when `skills/gm/gm.py` is absent."""
    os.makedirs(os.path.dirname(rules_path), exist_ok=True)
    if os.path.islink(lock_path) or not realpath_within(staging, lock_path):
        raise ProtocolError("BAD_REQUEST", "invalid lock path")

    with _with_gm_lock(lock_path):
        data = _read_validated_rules_json(staging, rules_path, create_if_missing=(action == "add"))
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
            atomic_write_text(rules_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            os.makedirs(ctx_dir, exist_ok=True)
            if os.path.islink(ctx_dir) or not realpath_within(staging, ctx_dir):
                raise ProtocolError("BAD_REQUEST", "invalid context directory")
            if os.path.islink(rules_md_path) or not realpath_within(staging, rules_md_path):
                raise ProtocolError("BAD_REQUEST", "invalid rules context path")
            atomic_write_text(rules_md_path, _render_rules_markdown(staging, data))

        def _reject_dup(candidate_text: str, *, exclude: dict[str, Any] | None = None) -> dict[str, Any] | None:
            nc = _normalize_rule_text(candidate_text)
            if not nc:
                return None
            for existing in rules:
                if existing is exclude or existing.get("status") != "active":
                    continue
                if _normalize_rule_text(str(existing.get("text") or "")) == nc:
                    return existing
            return None

        if action == "add":
            clean_text = str(text or "")
            dup = _reject_dup(clean_text)
            tomb = _find_tombstone_rule(rules, clean_text)
            if tomb is not None:
                if not force_revive:
                    raise ProtocolError(
                        "RULE_TOMBSTONE_CONFLICT",
                        f"rule conflicts with retired tombstone {tomb['id']}",
                        details={
                            "tombstone_id": str(tomb.get("id") or ""),
                            "tombstone_text": str(tomb.get("text") or ""),
                        },
                    )
                if dup is not None:
                    meta["duplicate"] = True
                    return data, dup, meta
                tomb["status"] = "active"
                tomb["version"] = _party_int(tomb.get("version") or 1) + 1
                tomb["text"] = clean_text
                tomb["scope"] = scope or "global"
                tomb["revived_at"] = now_iso
                tomb.pop("retire_reason", None)
                tomb.pop("retired_at", None)
                meta["revived"] = True
                _persist()
                return data, tomb, meta

            if dup is not None:
                meta["duplicate"] = True
                return data, dup, meta

            meta["similar_tombstone"] = _find_similar_tombstone_rule(rules, clean_text)
            data["counter"] = _party_int(data.get("counter", len(rules))) + 1
            rec: dict[str, Any] = {
                "id": f"R{data['counter']}",
                "version": 1,
                "scope": scope or "global",
                "status": "active",
                "text": clean_text,
                "turn": _read_scene_turn(staging),
                "created_at": now_iso,
            }
            rules.append(rec)
            _persist()
            return data, rec, meta

        target = _find_rule_in_list(rules, str(rule_id or ""))
        if target is None:
            raise ProtocolError("NOT_FOUND", f"rule '{rule_id}' not found")

        if action == "update":
            clean_text = str(text or "")
            was_retired = target.get("status") == "retired"
            if was_retired and not force_revive:
                raise ProtocolError(
                    "RULE_TOMBSTONE_CONFLICT",
                    f"rule {target['id']} is retired",
                    details={
                        "tombstone_id": str(target.get("id") or ""),
                        "tombstone_text": str(target.get("text") or ""),
                    },
                )
            tomb = _find_tombstone_rule(rules, clean_text)
            if tomb is not None and tomb.get("id") != target.get("id") and not force_revive:
                raise ProtocolError(
                    "RULE_TOMBSTONE_CONFLICT",
                    f"rule conflicts with retired tombstone {tomb['id']}",
                    details={"tombstone_id": str(tomb.get("id") or ""), "tombstone_text": str(tomb.get("text") or "")},
                )
            dup = _reject_dup(clean_text, exclude=target)
            if dup is not None:
                raise ProtocolError("BAD_REQUEST", f"rule duplicates active rule {dup['id']}")
            others = [r for r in rules if r is not target]
            meta["similar_tombstone"] = _find_similar_tombstone_rule(others, clean_text)
            target["text"] = clean_text
            target["status"] = "active"
            if scope is not None:
                target["scope"] = scope
            target["version"] = _party_int(target.get("version") or 1) + 1
            target["updated_at"] = now_iso
            if was_retired:
                target["revived_at"] = now_iso
                target.pop("retire_reason", None)
                target.pop("retired_at", None)
                meta["revived"] = True
            _persist()
            return data, target, meta

        if action == "retire":
            target["status"] = "retired"
            target["retire_reason"] = reason or "用户指令废除"
            target["retired_at"] = now_iso
            target.pop("pinned", None)
            _persist()
            return data, target, meta

        if action == "revive":
            if target.get("status") == "active":
                meta["already_active"] = True
                return data, target, meta
            candidate_text = text if text is not None else str(target.get("text") or "")
            dup = _reject_dup(candidate_text, exclude=target)
            if dup is not None:
                raise ProtocolError("BAD_REQUEST", f"rule duplicates active rule {dup['id']}")
            tomb = _find_tombstone_rule(rules, candidate_text)
            if tomb is not None and tomb.get("id") != target.get("id"):
                raise ProtocolError(
                    "RULE_TOMBSTONE_CONFLICT",
                    f"rule conflicts with retired tombstone {tomb['id']}",
                    details={"tombstone_id": str(tomb.get("id") or ""), "tombstone_text": str(tomb.get("text") or "")},
                )
            if text is not None:
                others = [r for r in rules if r is not target]
                meta["similar_tombstone"] = _find_similar_tombstone_rule(others, text)
                target["text"] = text
                target["updated_at"] = now_iso
            if scope is not None:
                target["scope"] = scope
            target["status"] = "active"
            target["version"] = _party_int(target.get("version") or 1) + 1
            target["revived_at"] = now_iso
            target.pop("retire_reason", None)
            target.pop("retired_at", None)
            meta["revived"] = True
            _persist()
            return data, target, meta

        # pin
        if target.get("status") == "retired":
            raise ProtocolError("BAD_REQUEST", f"retired rule {target['id']} cannot be pinned")
        prev = bool(target.get("pinned", False))
        new_pinned = (not prev) if pinned is None else bool(pinned)
        changed = new_pinned != prev
        meta["pin_changed"] = changed
        if changed:
            target["pinned"] = new_pinned
            _persist()
        else:
            target.setdefault("pinned", new_pinned)
        return data, target, meta


def _format_rules_event_summary(action: str, rule: dict[str, Any], *, revived: bool = False) -> str:
    """Build a game-agnostic, sanitized `<delivery_report>` summary line for `rules.update`."""
    rid = _sanitize_event_label(str(rule.get("id") or ""))
    r_scope = _sanitize_event_label(str(rule.get("scope") or "global"))
    safe_text = _sanitize_event_label(str(rule.get("text") or "")).replace(";", ",")
    if len(safe_text) > 120:
        safe_text = safe_text[:119] + "…"
    version = max(1, _party_int(rule.get("version") or 1))
    if action == "add":
        prefix = "force-revived" if revived else "added"
        raw = f"rules.update: {prefix} {rid} [{r_scope}]: {safe_text}"
    elif action == "update":
        prefix = "force-revived & updated" if revived else "updated"
        raw = f"rules.update: {prefix} {rid} v{version} [{r_scope}]: {safe_text}"
    elif action == "retire":
        safe_reason = _sanitize_event_label(str(rule.get("retire_reason") or "")).replace(";", ",")
        tail = f" ({safe_reason})" if safe_reason else ""
        raw = f"rules.update: retired {rid}{tail}"
    elif action == "revive":
        raw = f"rules.update: revived {rid} v{version} [{r_scope}]: {safe_text}"
    else:
        state = "pinned" if rule.get("pinned") else "unpinned"
        raw = f"rules.update: {state} {rid}"
    return _sanitize_event_label(raw).replace(";", ",")


def is_human_user_message(msg: Any) -> bool:
    """Return True for user-authored text messages (not cronjob / notification injections)."""
    return getattr(msg, "role", None) == MessageRole.USER and not (getattr(msg, "metadata", {}) or {}).get(
        "is_cronjob"
    )
