"""WeChat chatbot adapter for Kesoku AI Agent framework.

Connects Kesoku to WeChat personal accounts via Tencent's iLink Bot API.
Provides command-line pairing via barcode and supports text and media messages.
"""

import asyncio
import base64
import contextlib
import hashlib
import json
import mimetypes
import os
import re
import secrets
import shutil
import ssl
import subprocess
import tempfile
import textwrap
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import aiohttp
import certifi
import qrcode

from kesoku.config import WechatConfig, get_config, resolve_gateway_default_role
from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.db import Message
from kesoku.gateway.attachment_manager import AttachmentManager
from kesoku.gateway.chatbot.base import Chatbot, InboundMessageAttachment, InboundMessageDTO
from kesoku.gateway.chatbot.deferred_media import format_deferred_failure_message
from kesoku.gateway.gateway import Gateway
from kesoku.logger import setup_logger
from kesoku.utils.async_fs import (
    async_exists,
    async_read_bytes,
    async_read_text_file,
)
from kesoku.utils.crypto import (
    aes_padded_size as _aes_padded_size,
)
from kesoku.utils.image import (
    compress_image as _compress_image,
)
from kesoku.utils.image import (
    detect_image_mime_type as _detect_image_mime_type,
)
from kesoku.utils.permissions import secure_file_permissions

from .client import (
    ILINK_BASE_URL,
    ITEM_FILE,
    ITEM_IMAGE,
    ITEM_TEXT,
    ITEM_VIDEO,
    ITEM_VOICE,
    MEDIA_FILE,
    MEDIA_IMAGE,
    MEDIA_VIDEO,
    MEDIA_VOICE,
    MSG_STATE_FINISH,
    MSG_TYPE_BOT,
    TYPING_START,
    TYPING_STOP,
    WEIXIN_CDN_BASE_URL,
    ILinkClient,
)
from .listener import WeChatListener
from .media import WeChatMediaManager

logger = setup_logger(__name__)

MESSAGE_DEDUP_TTL_SECONDS = 300
WEIXIN_COPY_LINE_WIDTH = 120
TYPING_REFRESH_INTERVAL_SECONDS = 5.0
TYPING_MAX_DURATION_SECONDS = 600.0
TYPING_MAX_CONSECUTIVE_ERRORS = 3
ATTACHMENT_DOWNLOAD_CONCURRENCY = 6
WECHAT_IMAGE_COMPRESS_THRESHOLD_BYTES = 5 * 1024 * 1024
WECHAT_VIDEO_COMPRESS_THRESHOLD_BYTES = 5 * 1024 * 1024
WECHAT_VIDEO_COMPRESS_TIMEOUT_SECONDS = 60.0
MAX_BUFFERED_ATTACHMENTS = 20
PENDING_BATCH_MAX_AGE_SECONDS = 24 * 3600  # Restart replay cutoff (CDN tickets stale past 24h)
MIN_ATTACHMENT_MAX_HOLD_SECONDS = 45.0
STOP_FLUSH_TIMEOUT_SECONDS = 5.0

_WECHAT_TOOL_LABELS: dict[str, str] = {
    "web_search": "🔍 正在联网查询…",
    "run_shell_command": "💻 正在执行任务…",
    "read_file": "📖 正在读取文件…",
    "update_file": "📝 正在编辑文件…",
    "analyze_media": "🖼️ 正在分析媒体…",
    "memory_search": "🧠 正在检索记忆…",
    "use_skill": "🧩 正在调用技能…",
    "list_skills": "🧩 正在查找技能…",
    "skill_manager": "🧩 正在管理技能…",
    "manage_job": "⚙️ 正在处理后台任务…",
    "manage_rules": "📜 正在整理规则…",
    "delegate_subagent": "🤖 正在协作处理…",
}
_DEFAULT_WECHAT_TOOL_LABEL = "🛠️ 正在调用工具…"


def _format_wechat_tool_status(tool_name: str) -> str:
    """Format a concise, user-friendly Chinese status line for a WeChat tool call."""
    return _WECHAT_TOOL_LABELS.get(tool_name, _DEFAULT_WECHAT_TOOL_LABEL)


def _compress_video(path: str) -> bytes | None:
    """Transcode an outbound video into a smaller faststart H.264/AAC MP4 for WeChat CDN reliability.

    Returns the compressed bytes only when `ffmpeg` succeeds and shrinks the file; otherwise returns `None`
    so the caller safely falls back to the original payload.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        logger.warning("WeChat: ffmpeg not found; skipping video compression for %s", Path(path).name)
        return None
    try:
        orig_size = os.path.getsize(path)
    except OSError as exc:
        logger.warning("WeChat: failed to stat video %s before compression: %s", Path(path).name, exc)
        return None

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_fh:
            tmp_path = tmp_fh.name
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                path,
                "-c:v",
                "libx264",
                "-crf",
                "26",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                tmp_path,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=WECHAT_VIDEO_COMPRESS_TIMEOUT_SECONDS,
            check=False,
        )
        if res.returncode != 0:
            err_tail = (res.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()[-1:]
            logger.warning(
                "WeChat: ffmpeg failed for %s (rc=%d): %s",
                Path(path).name,
                res.returncode,
                err_tail[0] if err_tail else "unknown error",
            )
            return None
        compressed = Path(tmp_path).read_bytes()
        if not compressed or len(compressed) >= orig_size:
            logger.info(
                "WeChat: ffmpeg output for %s (%d bytes) did not shrink original (%d bytes); keeping original",
                Path(path).name,
                len(compressed),
                orig_size,
            )
            return None
        return compressed
    except Exception as exc:  # noqa: BLE001
        logger.warning("WeChat: video compression error for %s: %s", Path(path).name, exc)
        return None
    finally:
        if tmp_path:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


@dataclass
class _WechatTurnProgress:
    """Tracks per-session throttled tool-call status hints for WeChat."""

    channel_id: str
    turn_started_at: float
    last_sent_at: float | None = None
    pending_tool_label: str | None = None
    has_new_tool_call: bool = False
    timer_task: asyncio.Task[None] | None = None
    closed: bool = False


@dataclass
class _PendingAttachmentBatch:
    """Buffered or in-flight WeChat attachment batch held for follow-up text merging."""

    batch_id: str
    channel_id: str
    sender_id: str
    chat_type: str
    context_token: str
    message_ids: list[str]
    items: list[dict[str, Any]]
    first_timestamp: float
    last_timestamp: float
    generation: int = 0
    state: Literal["buffering", "flushing"] = "buffering"
    merged_text: str = ""
    timer_task: asyncio.Task[None] | None = None


def _has_graceable_media_item(item_list: list[dict[str, Any]]) -> bool:
    """Return True if item_list contains at least one image/video/file attachment eligible for grace merging.

    Voice messages (ITEM_VOICE) are intentionally excluded: a voice note is a complete utterance and must
    never incur an artificial grace delay.
    """
    return any(item.get("type") in (ITEM_IMAGE, ITEM_VIDEO, ITEM_FILE) for item in item_list)


class _PendingBatchStore:
    """Atomic JSON persistence (mode 0600, keyed by batch_id) for buffering & flushing WeChat batches."""

    def __init__(self, persist_path: str | None) -> None:
        """Initialize the pending batch store with an optional disk path."""
        self._path = persist_path

    @property
    def path(self) -> str | None:
        """Return the configured persistence file path, or None when in-memory only."""
        return self._path

    @staticmethod
    def _serialize_batch(batch: _PendingAttachmentBatch) -> dict[str, Any]:
        """Convert a batch into a JSON-serializable dictionary."""
        return {
            "batch_id": batch.batch_id,
            "channel_id": batch.channel_id,
            "sender_id": batch.sender_id,
            "chat_type": batch.chat_type,
            "context_token": batch.context_token,
            "message_ids": list(batch.message_ids),
            "items": list(batch.items),
            "first_timestamp": float(batch.first_timestamp),
            "last_timestamp": float(batch.last_timestamp),
            "state": batch.state,
            "merged_text": batch.merged_text,
        }

    def save(
        self,
        buffering: dict[tuple[str, str], _PendingAttachmentBatch],
        flushing: dict[str, _PendingAttachmentBatch],
    ) -> None:
        """Atomically persist all active buffering and in-flight flushing batches (mkstemp + os.replace)."""
        if not self._path:
            return
        payload: dict[str, dict[str, Any]] = {}
        for batch in buffering.values():
            payload[batch.batch_id] = self._serialize_batch(batch)
        for batch_id, batch in flushing.items():
            payload[batch_id] = self._serialize_batch(batch)

        if not payload and not os.path.exists(self._path):
            return

        tmp_path: str | None = None
        try:
            parent_dir = os.path.dirname(self._path) or "."
            os.makedirs(parent_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".wechat_pending_", suffix=".tmp", dir=parent_dir)
            secure_file_permissions(tmp_path)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._path)
            tmp_path = None
            secure_file_permissions(self._path)
        except Exception as e:
            if tmp_path:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
            logger.warning("WeChat: Failed to save pending attachment batches: %s", e)

    def load_all(self, *, now: float | None = None) -> list[_PendingAttachmentBatch]:
        """Load all persisted batches (both `buffering` and `flushing`), dropping corrupt/expired (>24h) entries."""
        if not self._path or not os.path.exists(self._path):
            return []
        try:
            with open(self._path, encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as e:
            logger.warning("WeChat: Failed to load pending attachment batches: %s", e)
            return []

        if not isinstance(raw, dict):
            return []

        cutoff_now = time.time() if now is None else float(now)
        loaded: list[_PendingAttachmentBatch] = []
        for raw_key, entry in raw.items():
            if not isinstance(entry, dict):
                continue
            try:
                batch_id = str(entry.get("batch_id") or raw_key or "").strip()
                channel_id = str(entry.get("channel_id") or "").strip()
                sender_id = str(entry.get("sender_id") or "").strip()
                chat_type = str(entry.get("chat_type") or "dm").strip() or "dm"
                context_token = str(entry.get("context_token") or "").strip()
                raw_items = entry.get("items")
                if not batch_id or not channel_id or not sender_id:
                    continue
                if not isinstance(raw_items, list) or not raw_items or not all(isinstance(i, dict) for i in raw_items):
                    continue
                first_ts = float(entry["first_timestamp"])
                last_ts = float(entry.get("last_timestamp", first_ts))
                if cutoff_now - first_ts > PENDING_BATCH_MAX_AGE_SECONDS:
                    continue
                raw_ids = entry.get("message_ids") or []
                message_ids = [str(m) for m in raw_ids if str(m)] if isinstance(raw_ids, list) else []
                raw_state = str(entry.get("state") or "buffering").strip().lower()
                state: Literal["buffering", "flushing"] = "flushing" if raw_state == "flushing" else "buffering"
                merged_text = str(entry.get("merged_text") or "")
                loaded.append(
                    _PendingAttachmentBatch(
                        batch_id=batch_id,
                        channel_id=channel_id,
                        sender_id=sender_id,
                        chat_type=chat_type,
                        context_token=context_token,
                        message_ids=message_ids,
                        items=list(raw_items),
                        first_timestamp=first_ts,
                        last_timestamp=last_ts,
                        generation=0,
                        state=state,
                        merged_text=merged_text,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue

        loaded.sort(key=lambda b: (b.first_timestamp, b.last_timestamp, b.batch_id))
        return loaded

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_RULE_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_FENCE_RE = re.compile(r"^```([^\n`]*)\s*$")


def _safe_id(value: str | None, keep: int = 8) -> str:
    raw = str(value or "").strip()
    if not raw:
        return "?"
    if len(raw) <= keep:
        return raw
    return raw[:keep]


class ContextTokenStore:
    """Persistent or in-memory cache for WeChat ``context_token`` keyed by account + peer."""

    def __init__(self, persist_path: str | None = None) -> None:
        """Initialize ContextTokenStore cache."""
        self._cache: dict[str, str] = {}
        self._persist_path = persist_path
        self._load()

    def _key(self, account_id: str, user_id: str) -> str:
        return f"{account_id}:{user_id}"

    def _load(self) -> None:
        if not self._persist_path or not os.path.exists(self._persist_path):
            return
        try:
            with open(self._persist_path, encoding="utf-8") as f:
                self._cache = json.load(f)
        except Exception as e:
            logger.warning("WeChat: Failed to load persistent context tokens: %s", e)

    def _save(self) -> None:
        if not self._persist_path:
            return
        try:
            with open(self._persist_path, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, ensure_ascii=False, indent=2)
            secure_file_permissions(self._persist_path)
        except Exception as e:
            logger.warning("WeChat: Failed to save persistent context tokens: %s", e)

    def get(self, account_id: str, user_id: str) -> str | None:
        """Get context token for the given user ID."""
        return self._cache.get(self._key(account_id, user_id))

    def set(self, account_id: str, user_id: str, token: str) -> None:
        """Store context token for the given user ID."""
        key = self._key(account_id, user_id)
        if self._cache.get(key) == token:
            return
        self._cache[key] = token
        self._save()

    def get_all_channels(self, account_id: str) -> list[str]:
        """Get all channel IDs (user IDs) associated with this account ID."""
        prefix = f"{account_id}:"
        return [k[len(prefix) :] for k in self._cache.keys() if k.startswith(prefix)]


class TypingTicketCache:
    """Short-lived typing ticket cache from ``getconfig``."""

    def __init__(self, ttl_seconds: float = 600.0):
        """Initialize TypingTicketCache."""
        self._ttl_seconds = ttl_seconds
        self._cache: dict[str, tuple[str, float]] = {}

    def get(self, user_id: str) -> str | None:
        """Get typing ticket for the given user ID."""
        entry = self._cache.get(user_id)
        if not entry:
            return None
        if time.time() - entry[1] >= self._ttl_seconds:
            self._cache.pop(user_id, None)
            return None
        return entry[0]

    def set(self, user_id: str, ticket: str) -> None:
        """Store typing ticket for the given user ID."""
        self._cache[user_id] = (ticket, time.time())

    def invalidate(self, user_id: str) -> None:
        """Remove cached typing ticket for the given user ID."""
        self._cache.pop(user_id, None)


class MessageDeduplicator:
    """Deduplicates incoming messages using a TTL cache of message IDs."""

    def __init__(self, ttl_seconds: float = MESSAGE_DEDUP_TTL_SECONDS):
        """Initialize MessageDeduplicator."""
        self._ttl_seconds = ttl_seconds
        self._cache: dict[str, float] = {}

    def is_duplicate(self, msg_id: str) -> bool:
        """Check if a message ID has been seen recently."""
        now = time.time()
        # Clean expired entries
        expired = [k for k, v in self._cache.items() if now - v > self._ttl_seconds]
        for k in expired:
            self._cache.pop(k, None)

        if msg_id in self._cache:
            return True
        self._cache[msg_id] = now
        return False


def _guess_chat_type(message: dict[str, Any], account_id: str) -> tuple[str, str]:
    room_id = str(message.get("room_id") or message.get("chat_room_id") or "").strip()
    to_user_id = str(message.get("to_user_id") or "").strip()
    is_group = bool(room_id) or (
        to_user_id and account_id and to_user_id != account_id and message.get("msg_type") == 1
    )
    if is_group:
        return "group", room_id or to_user_id or str(message.get("from_user_id") or "")
    return "dm", str(message.get("from_user_id") or "")


def _media_reference(item: dict[str, Any], key: str) -> dict[str, Any]:
    return (item.get(key) or {}).get("media") or {}


def _mime_from_filename(filename: str) -> str:
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def _split_table_row(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [cell.strip() for cell in row.split("|")]


def _rewrite_headers_for_weixin(line: str) -> str:
    match = _HEADER_RE.match(line)
    if not match:
        return line.rstrip()
    level = len(match.group(1))
    title = match.group(2).strip()
    if level == 1:
        return f"【{title}】"
    return f"**{title}**"


def _rewrite_table_block_for_weixin(lines: list[str]) -> str:
    if len(lines) < 2:
        return "\n".join(lines)
    headers = _split_table_row(lines[0])
    body_rows = [_split_table_row(line) for line in lines[2:] if line.strip()]
    if not headers or not body_rows:
        return "\n".join(lines)

    formatted_rows: list[str] = []
    for row in body_rows:
        pairs = []
        for idx, header in enumerate(headers):
            if idx >= len(row):
                break
            label = header or f"Column {idx + 1}"
            value = row[idx].strip()
            if value:
                pairs.append((label, value))
        if not pairs:
            continue
        if len(pairs) == 1:
            label, value = pairs[0]
            formatted_rows.append(f"- {label}: {value}")
            continue
        if len(pairs) == 2:
            label, value = pairs[0]
            other_label, other_value = pairs[1]
            formatted_rows.append(f"- {label}: {value}")
            formatted_rows.append(f"  {other_label}: {other_value}")
            continue
        summary = " | ".join(f"{label}: {value}" for label, value in pairs)
        formatted_rows.append(f"- {summary}")
    return "\n".join(formatted_rows) if formatted_rows else "\n".join(lines)


def _normalize_markdown_blocks(content: str) -> str:
    lines = content.splitlines()
    result: list[str] = []
    in_code_block = False
    blank_run = 0

    for raw_line in lines:
        line = raw_line.rstrip()
        if _FENCE_RE.match(line.strip()):
            in_code_block = not in_code_block
            result.append(line)
            blank_run = 0
            continue

        if in_code_block:
            result.append(line)
            continue

        if not line.strip():
            blank_run += 1
            if blank_run <= 1:
                result.append("")
            continue

        blank_run = 0
        result.append(_rewrite_headers_for_weixin(line))

    return "\n".join(result).strip()


def _wrap_copy_friendly_lines_for_weixin(content: str) -> str:
    if not content:
        return content

    wrapped: list[str] = []
    in_code_block = False

    for raw_line in content.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if _FENCE_RE.match(stripped):
            in_code_block = not in_code_block
            wrapped.append(line)
            continue

        if (
            in_code_block
            or len(line) <= WEIXIN_COPY_LINE_WIDTH
            or not stripped
            or stripped.startswith("|")
            or _TABLE_RULE_RE.match(stripped)
        ):
            wrapped.append(line)
            continue

        wrapped_lines = textwrap.wrap(
            line,
            width=WEIXIN_COPY_LINE_WIDTH,
            break_long_words=False,
            break_on_hyphens=False,
            replace_whitespace=False,
            drop_whitespace=True,
        )
        wrapped.extend(wrapped_lines or [line])

    return "\n".join(wrapped).strip()


def _split_markdown_blocks(content: str) -> list[str]:
    if not content:
        return []

    blocks: list[str] = []
    lines = content.splitlines()
    current: list[str] = []
    in_code_block = False

    for raw_line in lines:
        line = raw_line.rstrip()
        if _FENCE_RE.match(line.strip()):
            if not in_code_block and current:
                blocks.append("\n".join(current).strip())
                current = []
            current.append(line)
            in_code_block = not in_code_block
            if not in_code_block:
                blocks.append("\n".join(current).strip())
                current = []
            continue

        if in_code_block:
            current.append(line)
            continue

        if not line.strip():
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            continue
        current.append(line)

    if current:
        blocks.append("\n".join(current).strip())
    return [block for block in blocks if block]


def _split_delivery_units_for_weixin(content: str) -> list[str]:
    units: list[str] = []

    for block in _split_markdown_blocks(content):
        if _FENCE_RE.match(block.splitlines()[0].strip()):
            units.append(block)
            continue

        current: list[str] = []
        for raw_line in block.splitlines():
            line = raw_line.rstrip()
            if not line.strip():
                if current:
                    units.append("\n".join(current).strip())
                    current = []
                continue

            is_continuation = bool(current) and raw_line.startswith((" ", "\t"))
            if is_continuation:
                current.append(line)
                continue

            if current:
                units.append("\n".join(current).strip())
            current = [line]

        if current:
            units.append("\n".join(current).strip())

    return [unit for unit in units if unit]


def _looks_like_chatty_line_for_weixin(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if len(stripped) > 48:
        return False
    if line.startswith((" ", "\t")):
        return False
    if stripped.startswith((">", "-", "*", "【", "#", "|")):
        return False
    if _TABLE_RULE_RE.match(stripped):
        return False
    if re.match(r"^\*\*[^*]+\*\*$", stripped):
        return False
    if re.match(r"^\d+\.\s", stripped):
        return False
    return True


def _looks_like_heading_line_for_weixin(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _HEADER_RE.match(stripped):
        return True
    return len(stripped) <= 24 and stripped.endswith((":", "："))


def _should_split_short_chat_block_for_weixin(block: str) -> bool:
    lines = [line for line in block.splitlines() if line.strip()]
    if not 2 <= len(lines) <= 6:
        return False
    if _looks_like_heading_line_for_weixin(lines[0]):
        return False
    return all(_looks_like_chatty_line_for_weixin(line) for line in lines)


def _truncate_message(text: str, max_length: int) -> list[str]:
    if len(text) <= max_length:
        return [text]
    chunks = []
    for i in range(0, len(text), max_length):
        chunks.append(text[i : i + max_length])
    return chunks


def _pack_markdown_blocks_for_weixin(content: str, max_length: int) -> list[str]:
    if len(content) <= max_length:
        return [content]

    packed: list[str] = []
    current = ""
    for block in _split_markdown_blocks(content):
        candidate = block if not current else f"{current}\n\n{block}"
        if len(candidate) <= max_length:
            current = candidate
            continue
        if current:
            packed.append(current)
            current = ""
        if len(block) <= max_length:
            current = block
            continue
        packed.extend(_truncate_message(block, max_length))
    if current:
        packed.append(current)
    return packed


def _split_text_for_weixin_delivery(content: str, max_length: int, split_per_line: bool = False) -> list[str]:
    if not content:
        return []
    if split_per_line:
        if len(content) <= max_length and "\n" not in content:
            return [content]
        chunks: list[str] = []
        for unit in _split_delivery_units_for_weixin(content):
            if len(unit) <= max_length:
                chunks.append(unit)
                continue
            chunks.extend(_pack_markdown_blocks_for_weixin(unit, max_length))
        return [c for c in chunks if c] or [content]

    if len(content) <= max_length:
        return (
            [u for u in _split_delivery_units_for_weixin(content) if u]
            if _should_split_short_chat_block_for_weixin(content)
            else [content]
        )
    return _pack_markdown_blocks_for_weixin(content, max_length) or [content]


def _extract_text(item_list: list[dict[str, Any]]) -> str:
    for item in item_list:
        if item.get("type") == ITEM_TEXT:
            text = str((item.get("text_item") or {}).get("text") or "")
            ref = item.get("ref_msg") or {}
            ref_item = ref.get("message_item") or {}
            ref_type = ref_item.get("type")
            if ref_type in {ITEM_IMAGE, ITEM_VIDEO, ITEM_FILE, ITEM_VOICE}:
                title = ref.get("title") or ""
                prefix = f"[引用媒体: {title}]\n" if title else "[引用媒体]\n"
                return f"{prefix}{text}".strip()
            if ref_item:
                parts: list[str] = []
                if ref.get("title"):
                    parts.append(str(ref["title"]))
                ref_text = _extract_text([ref_item])
                if ref_text:
                    parts.append(ref_text)
                if parts:
                    return f"[引用: {' | '.join(parts)}]\n{text}".strip()
            return text
    for item in item_list:
        if item.get("type") == ITEM_VOICE:
            voice_text = str((item.get("voice_item") or {}).get("text") or "")
            if voice_text:
                return voice_text
    return ""


async def qr_login(
    timeout_seconds: int = 480,
) -> dict[str, str] | None:
    """Run the interactive iLink QR login flow in the terminal."""
    ssl_ctx = None
    try:
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass

    connector = aiohttp.TCPConnector(ssl=ssl_ctx) if ssl_ctx else None

    async with aiohttp.ClientSession(trust_env=True, connector=connector) as session:
        client = ILinkClient(session, base_url=ILINK_BASE_URL, token="")
        try:
            qr_resp = await client.get_bot_qrcode(bot_type=3)
        except Exception as exc:
            logger.error("weixin: failed to fetch QR code: %s", exc)
            return None

        qrcode_value = str(qr_resp.get("qrcode") or "")
        qrcode_url = str(qr_resp.get("qrcode_img_content") or "")
        if not qrcode_value:
            logger.error("weixin: QR response missing qrcode")
            return None

        qr_scan_data = qrcode_url if qrcode_url else qrcode_value

        print("\n请使用微信扫描以下二维码：")
        if qrcode_url:
            print(qrcode_url)
        try:
            qr = qrcode.QRCode()
            qr.add_data(qr_scan_data)
            qr.make(fit=True)
            qr.print_ascii(invert=True)
        except Exception as _qr_exc:
            print(f"（终端二维码渲染失败: {_qr_exc}，请直接打开上面的二维码链接）")

        deadline = time.monotonic() + timeout_seconds
        refresh_count = 0

        while time.monotonic() < deadline:
            try:
                status_resp = await client.get_qrcode_status(qrcode=qrcode_value)
            except TimeoutError:
                await asyncio.sleep(1)
                continue
            except Exception as exc:
                logger.warning("weixin: QR poll error: %s", exc)
                await asyncio.sleep(1)
                continue

            status = str(status_resp.get("status") or "wait")
            if status == "wait":
                print(".", end="", flush=True)
            elif status == "scaned":
                print("\n已扫码，请在微信里确认...")
            elif status == "scaned_but_redirect":
                redirect_host = str(status_resp.get("redirect_host") or "")
                if redirect_host:
                    client.base_url = f"https://{redirect_host}"
            elif status == "expired":
                refresh_count += 1
                if refresh_count > 3:
                    print("\n二维码多次过期，请重新执行登录。")
                    return None
                print(f"\n二维码已过期，正在刷新... ({refresh_count}/3)")
                try:
                    client.base_url = ILINK_BASE_URL
                    qr_resp = await client.get_bot_qrcode(bot_type=3)
                    qrcode_value = str(qr_resp.get("qrcode") or "")
                    qrcode_url = str(qr_resp.get("qrcode_img_content") or "")
                    qr_scan_data = qrcode_url if qrcode_url else qrcode_value
                    if qrcode_url:
                        print(qrcode_url)
                    try:
                        qr = qrcode.QRCode()
                        qr.add_data(qr_scan_data)
                        qr.make(fit=True)
                        qr.print_ascii(invert=True)
                    except Exception:
                        pass
                except Exception as exc:
                    logger.error("weixin: QR refresh failed: %s", exc)
                    return None
            elif status == "confirmed":
                account_id = str(status_resp.get("ilink_bot_id") or "")
                token = str(status_resp.get("bot_token") or "")
                baseurl = str(status_resp.get("baseurl") or ILINK_BASE_URL)
                user_id = str(status_resp.get("ilink_user_id") or "")
                if not account_id or not token:
                    logger.error("weixin: QR confirmed but credential payload incomplete")
                    return None
                print(f"\n微信连接成功，account_id={account_id}")
                return {
                    "account_id": account_id,
                    "token": token,
                    "base_url": baseurl,
                    "user_id": user_id,
                }
            await asyncio.sleep(1)

        print("\n微信登录超时。")
        return None


class WechatChatbot(Chatbot):
    """WeChat chatbot adapter for Kesoku AI Agent framework."""

    supports_deferred_media: bool = True
    # No native choice UI: questions are printed as numbered text (structured ones with `name — subtitle` labels).
    question_text_only: bool = True

    def __init__(self, chatbot_id: str, gateway: Gateway, wechat_config: WechatConfig | None = None) -> None:
        """Initialize WechatChatbot adapter."""
        super().__init__(chatbot_id, gateway)
        self.attachment_manager = AttachmentManager()
        cfg = get_config()
        if wechat_config is not None:
            self.config = wechat_config
        else:
            if isinstance(cfg.wechat, list):
                self.config = next((c for c in cfg.wechat if c.chatbot_id == chatbot_id), None)
                if not self.config:
                    self.config = WechatConfig(chatbot_id=chatbot_id)
            else:
                self.config = cfg.wechat

        if not self.config.enabled:
            raise ValueError("WeChat chatbot is disabled in configuration.")

        if not self.config.account_id or not self.config.token:
            raise ValueError(
                "WeChat chatbot is enabled but account_id or token is missing. "
                "Please run 'kesoku wechat pair' to initialize credentials."
            )

        self._running = False
        self._stopping = False
        self._poll_session_val: aiohttp.ClientSession | None = None
        self._send_session_val: aiohttp.ClientSession | None = None

        persist_path = None
        pending_persist_path = None
        if cfg.agent_working_dir:
            persist_path = os.path.join(cfg.agent_working_dir, ".wechat_context_tokens.json")
            safe_chatbot_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.chatbot_id.strip() or "wechat").strip("._")
            if not safe_chatbot_id:
                safe_chatbot_id = "wechat"
            pending_persist_path = os.path.join(
                cfg.agent_working_dir,
                f".wechat_pending_attachments_{safe_chatbot_id}.json",
            )
        self._token_store = ContextTokenStore(persist_path)
        self._pending_store = _PendingBatchStore(pending_persist_path)
        self._pending_attachment_batches: dict[tuple[str, str], _PendingAttachmentBatch] = {}
        self._flushing_batches: dict[str, _PendingAttachmentBatch] = {}
        self._inflight_flushes: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._attachment_max_hold_min: float = MIN_ATTACHMENT_MAX_HOLD_SECONDS
        self._stop_drain_task: asyncio.Task[None] | None = None
        self._typing_cache = TypingTicketCache()
        self._dedup = MessageDeduplicator()

        self._account_id = self.config.account_id.strip()
        self._token = self.config.token.strip()
        self._base_url = self.config.base_url.strip().rstrip("/")
        self._cdn_base_url = WEIXIN_CDN_BASE_URL

        self.poll_client: ILinkClient | None = None
        self.send_client: ILinkClient | None = None
        self.media_manager: WeChatMediaManager | None = None
        self.listener: WeChatListener | None = None

        self._typing_tasks: dict[str, asyncio.Task[None]] = {}
        self._typing_refresh_interval: float = TYPING_REFRESH_INTERVAL_SECONDS
        self._typing_max_duration: float = TYPING_MAX_DURATION_SECONDS
        self._progress_states: dict[str, _WechatTurnProgress] = {}

    @property
    def _poll_session(self) -> aiohttp.ClientSession | None:
        return self._poll_session_val

    @_poll_session.setter
    def _poll_session(self, session: aiohttp.ClientSession | None) -> None:
        self._poll_session_val = session
        if session:
            self.poll_client = ILinkClient(session, base_url=self._base_url, token=self._token)
            self.listener = WeChatListener(self.poll_client, self._process_message_safe)
        else:
            self.poll_client = None
            self.listener = None

    @property
    def _send_session(self) -> aiohttp.ClientSession | None:
        return self._send_session_val

    @_send_session.setter
    def _send_session(self, session: aiohttp.ClientSession | None) -> None:
        self._send_session_val = session
        if session:
            self.send_client = ILinkClient(session, base_url=self._base_url, token=self._token)
            self.media_manager = WeChatMediaManager(self.send_client)
        else:
            self.send_client = None
            self.media_manager = None

    def _build_wechat_custom_prompt(self, chat_id: str, chat_type: str) -> str:
        return f"""
# WeChat Platforms Instructions
You are interacting with the user via WeChat (Weixin).
- Channel/Chat Type: {chat_type}
- Chat ID: {chat_id}
- Wechat is for human interaction. Talk like a human. Don't use markdown formats, bullet points, etc.
- Keep your messages relatively concise since WeChat clients have character and readability limitations.
"""

    async def _compile_custom_prompt(self, channel_id: str, chat_type: str) -> str:
        custom_prompt = self._build_wechat_custom_prompt(channel_id, chat_type)
        if self.config.sys_prompt_file:
            sys_file = self.config.sys_prompt_file
            cfg = get_config()
            if not os.path.isabs(sys_file) and cfg.agent_working_dir:
                sys_file = os.path.join(cfg.agent_working_dir, sys_file)
            if await async_exists(sys_file):
                try:
                    custom_sys_prompt = await async_read_text_file(sys_file)
                    if custom_sys_prompt:
                        custom_prompt = f"{custom_prompt}\n\n{custom_sys_prompt}"
                except Exception as e:
                    logger.error(f"WeChat: Failed to read system prompt file {sys_file}: {e}")
        return custom_prompt

    async def start(self) -> None:
        """Start the WeChat bot and Gateway listener subscriber loop."""
        self._running = True
        self._stopping = False
        self._listener_task = self.spawn_subscriber_task()

        ssl_ctx = None
        try:
            ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            pass

        connector = aiohttp.TCPConnector(ssl=ssl_ctx) if ssl_ctx else None
        self._poll_session = aiohttp.ClientSession(trust_env=True, connector=connector)
        self._send_session = aiohttp.ClientSession(
            trust_env=True,
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=None),
        )

        await self._replay_persisted_batches()
        self.listener.start()
        logger.info(f"WeChat bot '{self.chatbot_id}' successfully connected.")
        await self._listener_task

    def stop(self) -> None:
        """Stop the WeChat bot, best-effort flush pending attachment batches, and disconnect sessions."""
        self._running = False
        self._stopping = True
        for task in list(self._typing_tasks.values()):
            if not task.done():
                task.cancel()
        self._typing_tasks.clear()
        for session_id in list(self._progress_states.keys()):
            self._clear_progress_state(session_id)
        super().stop()
        if self.listener:
            self.listener.stop()

        poll_session = self._poll_session
        send_session = self._send_session

        try:
            asyncio.get_running_loop()
            has_loop = True
        except RuntimeError:
            has_loop = False

        if not has_loop:
            for batch in self._pending_attachment_batches.values():
                if batch.timer_task is not None and not batch.timer_task.done():
                    batch.timer_task.cancel()
                    batch.timer_task = None
            return

        flush_tasks: list[asyncio.Task[None]] = []
        for batch_key in list(self._pending_attachment_batches.keys()):
            task = self._pop_and_start_flush_sync(batch_key)
            if task is not None:
                flush_tasks.append(task)
        for task in list(self._inflight_flushes.values()):
            if not task.done() and task not in flush_tasks:
                flush_tasks.append(task)

        if poll_session and not poll_session.closed:
            asyncio.create_task(poll_session.close())

        if flush_tasks:
            self._stop_drain_task = asyncio.create_task(
                self._drain_flushes_and_close_send_session(flush_tasks, send_session)
            )
        elif send_session and not send_session.closed:
            asyncio.create_task(send_session.close())

    async def _drain_flushes_and_close_send_session(
        self,
        flush_tasks: list[asyncio.Task[None]],
        send_session: aiohttp.ClientSession | None,
    ) -> None:
        """Await best-effort shutdown flush tasks up to timeout before closing the send session."""
        try:
            await asyncio.wait_for(
                asyncio.gather(*flush_tasks, return_exceptions=True),
                timeout=STOP_FLUSH_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning(
                "WeChat: timed out after %.1fs draining %d pending attachment batch(es) during stop()",
                STOP_FLUSH_TIMEOUT_SECONDS,
                len(flush_tasks),
            )
        finally:
            if send_session and not send_session.closed:
                await send_session.close()

    async def _handle_slash_command(self, chat_id: str, cmd_text: str, sender_id: str) -> None:
        """Process text-based slash commands for WeChat."""
        context_token = self._token_store.get(self._account_id, sender_id)
        client_id = f"kesoku-wechat-cmd-{uuid.uuid4().hex}"

        async def reply_func(text: str) -> None:
            try:
                await self.send_client.send_message(
                    to=chat_id,
                    text=text,
                    context_token=context_token,
                    client_id=client_id,
                )
            except Exception as e:
                logger.error(f"WeChat: failed to send command reply: {e}")

        await self.execute_command_from_text(cmd_text, reply_func, channel_id=chat_id)

    async def trigger_cronjob(
        self,
        channel_id: str | None,
        prompt_content: str,
        mention_user_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Trigger a scheduled cronjob in the specified WeChat chat/room."""
        if not channel_id:
            logger.error("WeChat: Cannot trigger cronjob without channel_id.")
            return

        await self._trigger_cronjob_for_channel(
            channel_id=channel_id,
            prompt_content=prompt_content,
            mention_user_id=mention_user_id,
            **kwargs,
        )

    async def _trigger_cronjob_for_channel(
        self,
        channel_id: str,
        prompt_content: str,
        mention_user_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Helper to trigger cronjob in a single specific channel."""
        chat_type = "group" if channel_id.endswith("@chatroom") else "dm"
        custom_prompt = await self._compile_custom_prompt(channel_id, chat_type)

        msg_content = prompt_content
        if mention_user_id:
            msg_content = f"@{mention_user_id} {msg_content}"

        tag = kwargs.get("tag")
        role = kwargs.get("role")
        await self.trigger_cronjob_message(
            channel_id=channel_id,
            prompt_content=msg_content,
            sender_name="Cronjob",
            custom_prompt=custom_prompt,
            metadata={"wechat_cronjob": True},
            title=f"WeChat Scheduled Job {channel_id}",
            tag=tag,
            role=role,
        )

        # Start typing keep-alive indicator
        context_token = self._token_store.get(self._account_id, channel_id)
        self._start_typing(channel_id, sender_id=channel_id, context_token=context_token)

    async def _process_message_safe(self, message: dict[str, Any]) -> None:
        try:
            await self._process_message(message)
        except Exception as exc:
            logger.error(
                "WeChat: unhandled inbound error: %s",
                exc,
                exc_info=True,
            )

    async def pre_ingest_hook(self, dto: InboundMessageDTO) -> None:
        """Hook executed before session resolution or creation."""
        context_token = dto.raw_metadata.get("context_token")
        if context_token:
            self._token_store.set(self._account_id, dto.channel_id, context_token)
        asyncio.create_task(self._maybe_fetch_typing_ticket(dto.channel_id, dto.sender_id, context_token or None))

    async def process_attachments_hook(
        self, session: Any, dto: InboundMessageDTO, raw_message: Any
    ) -> list[InboundMessageAttachment]:
        """Hook to process and save attachments concurrently using the resolved session workspace."""
        item_list = raw_message.get("item_list") or []
        if not item_list:
            return []

        sem = asyncio.Semaphore(ATTACHMENT_DOWNLOAD_CONCURRENCY)

        async def _process_item(item: dict[str, Any]) -> InboundMessageAttachment | None:
            item_type = item.get("type")
            filename = None
            data = None
            mime = "application/octet-stream"

            async with sem:
                if item_type == ITEM_IMAGE:
                    media = _media_reference(item, "image_item")
                    aeskey = (item.get("image_item") or {}).get("aeskey")
                    aes_key_b64 = (
                        base64.b64encode(bytes.fromhex(str(aeskey))).decode("ascii")
                        if aeskey
                        else media.get("aes_key")
                    )
                    try:
                        data = await self.media_manager.download_and_decrypt(
                            encrypted_query_param=media.get("encrypt_query_param"),
                            aes_key_b64=aes_key_b64,
                            full_url=media.get("full_url"),
                            timeout_seconds=30.0,
                        )
                        mime, ext = _detect_image_mime_type(data, fallback_mime="image/jpeg")
                        filename = f"wechat_image_{secrets.token_hex(4)}{ext}"
                    except Exception as e:
                        logger.warning("WeChat: image download failed: %s", e)

                elif item_type == ITEM_VIDEO:
                    media = _media_reference(item, "video_item")
                    try:
                        data = await self.media_manager.download_and_decrypt(
                            encrypted_query_param=media.get("encrypt_query_param"),
                            aes_key_b64=media.get("aes_key"),
                            full_url=media.get("full_url"),
                            timeout_seconds=120.0,
                        )
                        filename = f"wechat_video_{secrets.token_hex(4)}.mp4"
                        mime = "video/mp4"
                    except Exception as e:
                        logger.warning("WeChat: video download failed: %s", e)

                elif item_type == ITEM_FILE:
                    file_item = item.get("file_item") or {}
                    media = file_item.get("media") or {}
                    filename = str(file_item.get("file_name") or "document.bin")
                    mime = _mime_from_filename(filename)
                    try:
                        data = await self.media_manager.download_and_decrypt(
                            encrypted_query_param=media.get("encrypt_query_param"),
                            aes_key_b64=media.get("aes_key"),
                            full_url=media.get("full_url"),
                            timeout_seconds=60.0,
                        )
                    except Exception as e:
                        logger.warning("WeChat: file download failed: %s", e)

                elif item_type == ITEM_VOICE:
                    voice_item = item.get("voice_item") or {}
                    media = voice_item.get("media") or {}
                    if not voice_item.get("text"):
                        try:
                            data = await self.media_manager.download_and_decrypt(
                                encrypted_query_param=media.get("encrypt_query_param"),
                                aes_key_b64=media.get("aes_key"),
                                full_url=media.get("full_url"),
                                timeout_seconds=60.0,
                            )
                            filename = f"wechat_voice_{secrets.token_hex(4)}.silk"
                            mime = "audio/silk"
                        except Exception as e:
                            logger.warning("WeChat: voice download failed: %s", e)

            if data and filename:
                saved = await self.attachment_manager.save_attachment(
                    filename=filename,
                    workspace_name=session.workspace_name,
                    data=data,
                    collision_id=secrets.token_hex(4),
                )
                return InboundMessageAttachment(
                    path=saved["path"],
                    mime_type=mime,
                    filename=filename,
                )
            return None

        results = await asyncio.gather(*(_process_item(item) for item in item_list))
        attachments_metadata = [att for att in results if att is not None]

        image_paths = [att.path for att in attachments_metadata if att.mime_type.startswith("image/")]
        if image_paths:
            try:
                from kesoku.agent.llm import prewarm_image_attachments

                await asyncio.to_thread(prewarm_image_attachments, image_paths)
            except Exception as e:
                logger.debug("WeChat: image attachment prewarm skipped: %s", e)

        return attachments_metadata

    async def post_ingest_hook(self, session: Any, message: Message, dto: InboundMessageDTO) -> None:
        """Hook executed after the message is successfully posted to the gateway."""
        self._reset_progress_state(session.id, dto.channel_id)
        context_token = dto.raw_metadata.get("context_token") or self._token_store.get(
            self._account_id, dto.channel_id
        )
        self._start_typing(dto.channel_id, sender_id=dto.sender_id, context_token=context_token)

    async def _await_inflight_flush(self, prev_flush: asyncio.Task[None] | None) -> None:
        """Wait for a preceding inflight flush task without propagating its failure to later messages."""
        if prev_flush is None or prev_flush.done():
            return
        if prev_flush is asyncio.current_task():
            return
        try:
            await asyncio.shield(prev_flush)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        except Exception:
            pass

    async def _ingest_wechat_turn(
        self,
        *,
        sender_id: str,
        channel_id: str,
        chat_type: str,
        text: str,
        message_id: str,
        merged_message_ids: list[str],
        context_token: str,
        timestamp: float,
        raw_message: dict[str, Any],
    ) -> None:
        """Lazily resolve prompt/role and ingest a finalized WeChat turn into Gateway."""
        custom_prompt = await self._compile_custom_prompt(channel_id, chat_type)

        db_role = await self.gateway.db.get_channel_role(self.chatbot_id, channel_id)
        if isinstance(db_role, str):
            role = db_role
        else:
            role = resolve_gateway_default_role(self.gateway, self.chatbot_id)

        raw_metadata: dict[str, Any] = {
            "wechat_message_id": message_id,
            "chat_type": chat_type,
            "context_token": context_token,
        }
        if len(merged_message_ids) > 1:
            raw_metadata["wechat_merged_message_ids"] = list(merged_message_ids)

        dto = InboundMessageDTO(
            sender_id=sender_id,
            channel_id=channel_id,
            text=text,
            message_id=message_id,
            timestamp=timestamp,
            raw_metadata=raw_metadata,
            custom_prompt=custom_prompt,
            role=role,
        )

        async def reply_func(reply_text: str) -> None:
            msg_context_token = (
                context_token
                or self._token_store.get(self._account_id, channel_id)
                or self._token_store.get(self._account_id, sender_id)
            )
            client_id = f"kesoku-wechat-cmd-{uuid.uuid4().hex}"
            try:
                await self.send_client.send_message(
                    to=channel_id,
                    text=reply_text,
                    context_token=msg_context_token,
                    client_id=client_id,
                )
            except Exception as e:
                logger.error(f"WeChat: failed to send command reply: {e}")

        await self.ingest_message(dto, raw_message=raw_message, reply_callback=reply_func)

    async def _flush_attachment_batch(self, batch: _PendingAttachmentBatch) -> None:
        """Build the synthetic raw payload for ``batch`` and ingest it into Gateway."""
        raw_message: dict[str, Any] = {
            "from_user_id": batch.sender_id,
            "item_list": list(batch.items),
            "context_token": batch.context_token,
            "message_id": batch.message_ids[-1] if batch.message_ids else "",
        }
        if batch.chat_type == "group":
            raw_message["room_id"] = batch.channel_id
        else:
            raw_message["to_user_id"] = self._account_id

        await self._ingest_wechat_turn(
            sender_id=batch.sender_id,
            channel_id=batch.channel_id,
            chat_type=batch.chat_type,
            text=batch.merged_text,
            message_id=batch.message_ids[-1] if batch.message_ids else "",
            merged_message_ids=list(batch.message_ids),
            context_token=batch.context_token,
            timestamp=batch.last_timestamp,
            raw_message=raw_message,
        )

    async def _safe_flush_attachment_batch(self, batch: _PendingAttachmentBatch) -> None:
        """Flush a batch with at-least-once disk cleanup semantics.

        Removes the batch from ``_flushing_batches`` and disk only after ``ingest_message`` returns normally
        (or after logging a non-cancellation permanent failure to prevent poison-pill restart loops). On
        ``asyncio.CancelledError``, leaves the ``flushing`` entry intact on disk for startup replay.
        """
        try:
            await self._flush_attachment_batch(batch)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "WeChat: failed to flush pending attachment batch %s for (%s, %s); dropping poison batch",
                batch.batch_id,
                _safe_id(batch.channel_id),
                _safe_id(batch.sender_id),
            )
            self._flushing_batches.pop(batch.batch_id, None)
            self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)
            return
        self._flushing_batches.pop(batch.batch_id, None)
        self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)

    async def _run_flush_with_barrier(
        self,
        batch_key: tuple[str, str],
        batch: _PendingAttachmentBatch,
        prev_flush: asyncio.Task[None] | None,
    ) -> None:
        """Execute a popped batch flush while maintaining the per-(channel, sender) FIFO ordering barrier."""
        current = asyncio.current_task()
        try:
            await self._await_inflight_flush(prev_flush)
            await self._safe_flush_attachment_batch(batch)
        finally:
            if current is not None and self._inflight_flushes.get(batch_key) is current:
                self._inflight_flushes.pop(batch_key, None)

    def _pop_and_start_flush_sync(self, batch_key: tuple[str, str]) -> asyncio.Task[None] | None:
        """Synchronously pop a buffered batch, persist it as flushing, and launch its ordered flush task."""
        batch = self._pending_attachment_batches.pop(batch_key, None)
        if batch is None:
            return None
        batch.generation += 1
        if batch.timer_task is not None and not batch.timer_task.done():
            batch.timer_task.cancel()
        batch.timer_task = None
        batch.state = "flushing"
        self._flushing_batches[batch.batch_id] = batch
        self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)
        prev_flush = self._inflight_flushes.get(batch_key)
        task = asyncio.create_task(self._run_flush_with_barrier(batch_key, batch, prev_flush))
        self._inflight_flushes[batch_key] = task
        return task

    async def _grace_timer_fire(self, batch_key: tuple[str, str], expected_gen: int, delay: float) -> None:
        """Wait for the grace period, then synchronously transition the batch to flushing and ingest it."""
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        # Synchronous critical section (zero awaits):
        batch = self._pending_attachment_batches.get(batch_key)
        if batch is None or batch.generation != expected_gen:
            return
        self._pending_attachment_batches.pop(batch_key, None)
        batch.timer_task = None
        batch.state = "flushing"
        self._flushing_batches[batch.batch_id] = batch
        self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)
        prev_flush = self._inflight_flushes.get(batch_key)
        current = asyncio.current_task()
        if current is not None:
            self._inflight_flushes[batch_key] = current
        try:
            await self._await_inflight_flush(prev_flush)
            await self._safe_flush_attachment_batch(batch)
        finally:
            if current is not None and self._inflight_flushes.get(batch_key) is current:
                self._inflight_flushes.pop(batch_key, None)

    async def _replay_persisted_batches(self) -> int:
        """Replay unexpired persisted attachment batches (both buffering and flushing) on startup."""
        had_file = bool(self._pending_store.path and await async_exists(self._pending_store.path))
        batches = self._pending_store.load_all()
        if not batches:
            if had_file:
                self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)
            return 0

        for batch in batches:
            batch.state = "flushing"
            self._flushing_batches[batch.batch_id] = batch
        # Prune expired/corrupt entries immediately while preserving all valid batches as flushing.
        self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)

        replayed = 0
        for batch in batches:
            if batch.context_token:
                self._token_store.set(self._account_id, batch.channel_id, batch.context_token)
            await self._safe_flush_attachment_batch(batch)
            replayed += 1
        return replayed

    async def _process_message(self, message: dict[str, Any]) -> None:
        """Process one inbound WeChat message with synchronous attachment grace buffering and ordering barriers."""
        # --- Synchronous critical section (zero awaits before buffer registration / merge / pop) ---
        sender_id = str(message.get("from_user_id") or "").strip()
        if not sender_id or sender_id == self._account_id:
            return

        message_id = str(message.get("message_id") or "").strip()
        if message_id and self._dedup.is_duplicate(message_id):
            return

        item_list = list(message.get("item_list") or [])
        text = _extract_text(item_list)
        chat_type, channel_id = _guess_chat_type(message, self._account_id)
        context_token = str(message.get("context_token") or "").strip()
        if context_token:
            self._token_store.set(self._account_id, channel_id, context_token)

        batch_key = (channel_id, sender_id)
        now = time.time()
        grace = float(self.config.attachment_only_grace_seconds)
        max_hold = max(grace * 3.0, self._attachment_max_hold_min)
        is_attachment_only = (not text.strip()) and _has_graceable_media_item(item_list)

        if grace <= 0.0 or self._stopping:
            prev_flush = self._inflight_flushes.get(batch_key)
            await self._await_inflight_flush(prev_flush)
            await self._ingest_wechat_turn(
                sender_id=sender_id,
                channel_id=channel_id,
                chat_type=chat_type,
                text=text,
                message_id=message_id,
                merged_message_ids=[message_id] if message_id else [],
                context_token=context_token,
                timestamp=now,
                raw_message=message,
            )
            return

        # Branch 1: Pure image/video/file attachment -> buffer or extend grace timer.
        if is_attachment_only:
            batch = self._pending_attachment_batches.get(batch_key)
            if batch is None:
                batch = _PendingAttachmentBatch(
                    batch_id=uuid.uuid4().hex,
                    channel_id=channel_id,
                    sender_id=sender_id,
                    chat_type=chat_type,
                    context_token=context_token,
                    message_ids=[message_id] if message_id else [],
                    items=list(item_list),
                    first_timestamp=now,
                    last_timestamp=now,
                    generation=1,
                    state="buffering",
                )
                self._pending_attachment_batches[batch_key] = batch
                if len(batch.items) >= MAX_BUFFERED_ATTACHMENTS:
                    self._pop_and_start_flush_sync(batch_key)
                    return
                self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)
                batch.timer_task = asyncio.create_task(self._grace_timer_fire(batch_key, batch.generation, grace))
                return

            batch.items.extend(item_list)
            if message_id:
                batch.message_ids.append(message_id)
            if context_token:
                batch.context_token = context_token
            batch.last_timestamp = now
            batch.generation += 1
            if batch.timer_task is not None and not batch.timer_task.done():
                batch.timer_task.cancel()
            batch.timer_task = None

            remaining_cap = max_hold - max(0.0, now - batch.first_timestamp)
            if remaining_cap <= 0.0 or len(batch.items) >= MAX_BUFFERED_ATTACHMENTS:
                self._pop_and_start_flush_sync(batch_key)
                return

            delay = min(grace, remaining_cap)
            self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)
            batch.timer_task = asyncio.create_task(self._grace_timer_fire(batch_key, batch.generation, delay))
            return

        # Branch 2: Slash command -> flush any buffered attachments first, wait for completion, then run command.
        if text.strip().startswith("/"):
            flush_task = (
                self._pop_and_start_flush_sync(batch_key)
                if batch_key in self._pending_attachment_batches
                else self._inflight_flushes.get(batch_key)
            )
            await self._await_inflight_flush(flush_task)
            await self._ingest_wechat_turn(
                sender_id=sender_id,
                channel_id=channel_id,
                chat_type=chat_type,
                text=text,
                message_id=message_id,
                merged_message_ids=[message_id] if message_id else [],
                context_token=context_token,
                timestamp=now,
                raw_message=message,
            )
            return

        # Branch 3: Regular text, text+attachments, or voice -> merge with any buffered batch for this sender.
        has_payload = bool(text.strip()) or bool(item_list)
        merged_batch = self._pending_attachment_batches.pop(batch_key, None) if has_payload else None
        if merged_batch is not None:
            merged_batch.generation += 1
            if merged_batch.timer_task is not None and not merged_batch.timer_task.done():
                merged_batch.timer_task.cancel()
            merged_batch.timer_task = None
            merged_batch.state = "flushing"
            merged_batch.merged_text = text
            merged_batch.items = [*merged_batch.items, *item_list]
            if message_id:
                merged_batch.message_ids.append(message_id)
            if context_token:
                merged_batch.context_token = context_token
            merged_batch.last_timestamp = now
            self._flushing_batches[merged_batch.batch_id] = merged_batch
            self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)

            prev_flush = self._inflight_flushes.get(batch_key)
            current_task = asyncio.current_task()
            if current_task is not None:
                self._inflight_flushes[batch_key] = current_task
            merged_raw_message = {**message, "item_list": list(merged_batch.items)}
            try:
                await self._await_inflight_flush(prev_flush)
                await self._ingest_wechat_turn(
                    sender_id=sender_id,
                    channel_id=channel_id,
                    chat_type=chat_type,
                    text=text,
                    message_id=message_id or (merged_batch.message_ids[-1] if merged_batch.message_ids else ""),
                    merged_message_ids=list(merged_batch.message_ids),
                    context_token=merged_batch.context_token,
                    timestamp=merged_batch.last_timestamp,
                    raw_message=merged_raw_message,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                self._flushing_batches.pop(merged_batch.batch_id, None)
                self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)
                raise
            else:
                self._flushing_batches.pop(merged_batch.batch_id, None)
                self._pending_store.save(self._pending_attachment_batches, self._flushing_batches)
            finally:
                if current_task is not None and self._inflight_flushes.get(batch_key) is current_task:
                    self._inflight_flushes.pop(batch_key, None)
            return

        prev_flush = self._inflight_flushes.get(batch_key)
        await self._await_inflight_flush(prev_flush)
        await self._ingest_wechat_turn(
            sender_id=sender_id,
            channel_id=channel_id,
            chat_type=chat_type,
            text=text,
            message_id=message_id,
            merged_message_ids=[message_id] if message_id else [],
            context_token=context_token,
            timestamp=now,
            raw_message=message,
        )

    async def _fetch_typing_ticket(
        self,
        channel_id: str,
        user_id: str,
        context_token: str | None,
    ) -> str | None:
        client = self.poll_client or self.send_client
        if not client or not self._token:
            return None
        cached = self._typing_cache.get(channel_id)
        if cached:
            return cached
        try:
            response = await client.get_config(
                user_id=user_id,
                context_token=context_token,
            )
            typing_ticket = str(response.get("typing_ticket") or "")
            if typing_ticket:
                self._typing_cache.set(channel_id, typing_ticket)
                return typing_ticket
        except Exception as e:
            logger.debug("WeChat: getConfig failed: %s", e)
        return None

    async def _maybe_fetch_typing_ticket(
        self,
        channel_id: str,
        user_id: str | None = None,
        context_token: str | None = None,
    ) -> None:
        await self._fetch_typing_ticket(channel_id, user_id or channel_id, context_token)

    def _start_typing(
        self,
        channel_id: str,
        sender_id: str | None = None,
        context_token: str | None = None,
    ) -> None:
        """Start or keep alive the WeChat typing indicator loop for ``channel_id``."""
        if self.config.progress_feedback == "off":
            return
        if not self.send_client:
            return
        existing = self._typing_tasks.get(channel_id)
        if existing is not None and not existing.done():
            return
        self._typing_tasks[channel_id] = asyncio.create_task(
            self._keep_typing(channel_id, sender_id or channel_id, context_token)
        )

    async def _keep_typing(
        self,
        channel_id: str,
        user_id: str,
        context_token: str | None,
    ) -> None:
        """Continuously refresh ``TYPING_START`` until stopped or timeout."""
        deadline = time.monotonic() + self._typing_max_duration
        consecutive_errors = 0
        current_task = asyncio.current_task()
        try:
            while self.send_client is not None and time.monotonic() < deadline:
                ticket = self._typing_cache.get(channel_id)
                if not ticket:
                    ticket = await self._fetch_typing_ticket(channel_id, user_id, context_token)
                    if not ticket:
                        return
                try:
                    await self.send_client.send_typing(
                        to=channel_id,
                        typing_status=TYPING_START,
                        ticket=ticket,
                    )
                    consecutive_errors = 0
                except Exception as e:
                    consecutive_errors += 1
                    logger.debug("WeChat: typing refresh failed (%d): %s", consecutive_errors, e)
                    self._typing_cache.invalidate(channel_id)
                    if consecutive_errors >= TYPING_MAX_CONSECUTIVE_ERRORS:
                        return
                await asyncio.sleep(self._typing_refresh_interval)
        except asyncio.CancelledError:
            pass
        finally:
            if self._typing_tasks.get(channel_id) is current_task:
                self._typing_tasks.pop(channel_id, None)

    async def _pulse_typing_start(self, channel_id: str) -> None:
        """Immediately re-send ``TYPING_START`` after emitting an intermediate status bubble."""
        if self.config.progress_feedback == "off" or not self.send_client:
            return
        ticket = self._typing_cache.get(channel_id)
        if not ticket:
            return
        try:
            await self.send_client.send_typing(
                to=channel_id,
                typing_status=TYPING_START,
                ticket=ticket,
            )
        except Exception as e:
            logger.debug("WeChat: typing pulse failed: %s", e)

    async def _stop_typing(self, channel_id: str) -> None:
        """Cancel the typing keep-alive loop and send ``TYPING_STOP``."""
        task = self._typing_tasks.pop(channel_id, None)
        if task is not None and not task.done():
            task.cancel()
        if not self.send_client:
            return
        typing_ticket = self._typing_cache.get(channel_id)
        if typing_ticket:
            try:
                await self.send_client.send_typing(
                    to=channel_id,
                    typing_status=TYPING_STOP,
                    ticket=typing_ticket,
                )
            except Exception as e:
                logger.debug("WeChat: typing stop failed: %s", e)

    def _reset_progress_state(self, session_id: str, channel_id: str) -> _WechatTurnProgress:
        """Start fresh per-turn tool-call progress tracking for ``session_id``."""
        self._clear_progress_state(session_id)
        state = _WechatTurnProgress(channel_id=channel_id, turn_started_at=time.monotonic())
        self._progress_states[session_id] = state
        return state

    def _clear_progress_state(self, session_id: str) -> None:
        """Close and cancel any pending tool-call status timer for ``session_id``."""
        state = self._progress_states.pop(session_id, None)
        if state is None:
            return
        state.closed = True
        if state.timer_task is not None and not state.timer_task.done():
            state.timer_task.cancel()

    def _has_pending_interruption(self, session_id: str) -> bool:
        agent = getattr(self.gateway, "agent", None)
        if agent is None:
            return False
        workers = getattr(agent, "workers", None)
        if not isinstance(workers, dict):
            return False
        worker = workers.get(session_id)
        return bool(worker and not worker.queue_empty())

    async def _emit_progress_hint(self, session_id: str, state: _WechatTurnProgress) -> None:
        """Send a single concise tool-call status bubble and re-pulse typing."""
        if state.closed or not state.has_new_tool_call or not state.pending_tool_label:
            return
        if self._has_pending_interruption(session_id):
            return
        if not self.send_client:
            return
        label = state.pending_tool_label
        state.has_new_tool_call = False
        state.last_sent_at = time.monotonic()
        context_token = self._token_store.get(self._account_id, state.channel_id)
        client_id = f"kesoku-wechat-status-{uuid.uuid4().hex}"
        try:
            await self.send_client.send_message(
                to=state.channel_id,
                text=label,
                context_token=context_token,
                client_id=client_id,
            )
            await self._pulse_typing_start(state.channel_id)
        except Exception as e:
            logger.debug("WeChat: failed to send tool progress hint: %s", e)

    async def _delayed_progress_emit(self, session_id: str, state: _WechatTurnProgress, delay: float) -> None:
        """Wait until the next throttle window opens, then emit if a new tool call is pending."""
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            await self._emit_progress_hint(session_id, state)
        except asyncio.CancelledError:
            pass

    def supports_intermediate_messages(self) -> bool:
        """Enable intermediate hook for throttled tool-call hints when configured."""
        return self.config.progress_feedback == "status"

    async def handle_intermediate_message(self, message: Message) -> None:
        """Emit concise, throttled WeChat status hints on new tool calls only."""
        try:
            if message.type != MessageType.TOOL_CALL or message.role != MessageRole.TOOL:
                return
            if self._has_pending_interruption(message.session_id):
                return

            state = self._progress_states.get(message.session_id)
            if state is None or state.closed:
                state = self._reset_progress_state(message.session_id, message.channel_id)
            else:
                state.channel_id = message.channel_id

            meta = message.metadata if isinstance(message.metadata, dict) else {}
            tool_name = str(meta.get("tool_name") or message.sender or "tool")
            state.pending_tool_label = _format_wechat_tool_status(tool_name)
            state.has_new_tool_call = True

            now = time.monotonic()
            if state.last_sent_at is None:
                next_allowed = state.turn_started_at + self.config.progress_delay_seconds
            else:
                next_allowed = state.last_sent_at + self.config.progress_interval_seconds

            if now >= next_allowed:
                if state.timer_task is not None and not state.timer_task.done():
                    state.timer_task.cancel()
                await self._emit_progress_hint(message.session_id, state)
            elif state.timer_task is None or state.timer_task.done():
                state.timer_task = asyncio.create_task(
                    self._delayed_progress_emit(message.session_id, state, next_allowed - now)
                )
        finally:
            await self.gateway.db.update_message_status(message.id, MessageStatus.DELIVERED)

    async def handle_message(self, message: Message) -> None:
        """Process and send outgoing assistant messages to WeChat API."""
        is_tool_result = message.role == MessageRole.TOOL and message.type != MessageType.TOOL_CALL
        if not self.is_intermediate_message(message) and not is_tool_result:
            # Cancel pending delayed status bubbles before delivering final reply segments.
            self._clear_progress_state(message.session_id)
        await self.render_outgoing_message(message)

    def format_text(self, text: str) -> str:
        """Clean, normalize, and wrap markdown blocks for WeChat compatibility."""
        return _wrap_copy_friendly_lines_for_weixin(_normalize_markdown_blocks(text))

    def split_text_into_chunks(self, text: str, max_length: int) -> list[str]:
        """Split text blocks into chunks appropriate for WeChat character limits."""
        return _split_text_for_weixin_delivery(text, max_length)

    async def send_text_chunks(self, channel_id: str, chunks: list[str], message: Message) -> None:
        """Deliver formatted text chunks to WeChat API room or user context."""
        context_token = self._token_store.get(self._account_id, channel_id)
        for chunk in chunks:
            if chunk.strip():
                client_id = f"kesoku-wechat-{uuid.uuid4().hex}"
                try:
                    await self.send_client.send_message(
                        to=channel_id,
                        text=chunk,
                        context_token=context_token,
                        client_id=client_id,
                    )
                except Exception as e:
                    logger.error("WeChat: failed to send text: %s", e)

    async def send_file_segment(
        self,
        channel_id: str,
        file_path: str,
        message: Message,
    ) -> None:
        """Deliver a file attachment segment via WeChat media API with retry mechanism and logging."""
        if not await async_exists(file_path):
            logger.error("WeChat: Outbound file not found: %s", file_path)
            raise FileNotFoundError(f"File not found: {file_path}")

        context_token = self._token_store.get(self._account_id, channel_id)
        logger.info("WeChat: Starting file transmission for %s to channel %s...", Path(file_path).name, channel_id)

        retry_delays = (2, 5, 10)
        max_attempts = len(retry_delays) + 1  # 1 original attempt + 3 retries
        guessed_mime = mimetypes.guess_type(file_path)[0] or ""
        is_image = guessed_mime.startswith("image/")
        is_video = guessed_mime.startswith("video/")
        attempt = 0
        while attempt < max_attempts:
            attempt += 1
            force_compress = (is_image and attempt >= 3) or (is_video and attempt >= 2)
            if attempt > 1:
                if force_compress:
                    logger.info(
                        "WeChat: Retrying file transmission for %s [Attempt %d/%d, recompressed]...",
                        Path(file_path).name,
                        attempt,
                        max_attempts,
                    )
                else:
                    logger.info(
                        "WeChat: Retrying file transmission for %s [Attempt %d/%d]...",
                        Path(file_path).name,
                        attempt,
                        max_attempts,
                    )
            try:
                send_kwargs: dict[str, Any] = {
                    "chat_id": channel_id,
                    "path": file_path,
                    "context_token": context_token,
                }
                if force_compress:
                    send_kwargs["force_compress"] = True
                await self._send_file(**send_kwargs)
                logger.info(
                    "WeChat: File transmission completed successfully for %s to channel %s on attempt %d/%d.",
                    Path(file_path).name,
                    channel_id,
                    attempt,
                    max_attempts,
                )
                return
            except Exception as e:
                err_msg = "timeout" if isinstance(e, asyncio.TimeoutError) else str(e)
                if attempt < max_attempts:
                    delay = retry_delays[attempt - 1]
                    logger.warning(
                        "WeChat: File transmission failed on attempt %d/%d due to %s. Retrying in %d seconds...",
                        attempt,
                        max_attempts,
                        err_msg,
                        delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "WeChat: File transmission failed completely for %s to channel %s after %d attempts: %s",
                        Path(file_path).name,
                        channel_id,
                        max_attempts,
                        e,
                        exc_info=True,
                    )
                    raise

    async def send_voice_segment(self, channel_id: str, file_path: str, message: Message) -> None:
        """Deliver a voice segment, routing it directly as a generic file attachment."""
        await self.send_file_segment(channel_id, file_path, message)

    async def send_deferred_placeholder(
        self,
        channel_id: str,
        segment: dict[str, Any],
        message: Message,
        marker: dict[str, Any],
    ) -> None:
        """Return None so WeChat omits noisy non-editable placeholder messages."""
        _ = (channel_id, segment, message, marker)
        return None

    async def deliver_deferred_attachment(
        self,
        channel_id: str,
        file_path: str,
        message: Message,
        handle: Any,
        kind: str,
    ) -> None:
        """Append-deliver a deferred file or voice attachment to WeChat once ready."""
        _ = handle
        if kind == "voice":
            await self.send_voice_segment(channel_id, file_path, message)
        else:
            await self.send_file_segment(channel_id, file_path, message)

    async def fail_deferred_attachment(
        self,
        handle: Any,
        reason: str,
        message: Message,
        segment: dict[str, Any],
    ) -> None:
        """Send a sanitized plain-text failure notice when a deferred attachment fails on WeChat."""
        _ = handle
        notice = format_deferred_failure_message(segment.get("path", ""), reason)
        await self.send_text_chunks(message.channel_id, [notice], message)

    async def send_question_segment(
        self,
        channel_id: str,
        question: str,
        choices: list[str],
        message: Message,
        multi: bool = False,
        max_choices: int = 1,
    ) -> None:
        """WeChat has no native choice UI: send the question as a numbered text list."""
        await self.send_question_as_text(question, choices, message, multi, max_choices)

    async def on_message_delivered(self, message: Message) -> None:
        """Lifecycle hook: clear progress state and stop the typing keep-alive when final text is delivered."""
        if message.role == MessageRole.ASSISTANT and message.type == MessageType.TEXT:
            self._clear_progress_state(message.session_id)
            await self._stop_typing(message.channel_id)

    async def on_message_delivery_failed(self, message: Message, exception: Exception) -> None:
        """Lifecycle hook: ensure progress timers and typing keep-alive stop on delivery failure."""
        await super().on_message_delivery_failed(message, exception)
        self._clear_progress_state(message.session_id)
        await self._stop_typing(message.channel_id)

    async def _send_file(
        self,
        chat_id: str,
        path: str,
        context_token: str | None,
        playtime_sec: int | None = None,
        *,
        force_compress: bool = False,
    ) -> str:
        """Encrypt and upload a local file to WeChat CDN, then send the media message."""
        plaintext = await async_read_bytes(path)
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"

        # Compress outbound images when > 5 MiB or when forced on later CDN retry attempts.
        if mime.startswith("image/") and (force_compress or len(plaintext) > WECHAT_IMAGE_COMPRESS_THRESHOLD_BYTES):
            logger.info(
                "WeChat: Outbound image %s (%d bytes, %s), compressing...",
                Path(path).name,
                len(plaintext),
                "recompressed" if force_compress else "large",
            )
            plaintext = (
                _compress_image(plaintext)
                if force_compress
                else _compress_image(plaintext, max_size=WECHAT_IMAGE_COMPRESS_THRESHOLD_BYTES)
            )
            mime = "image/jpeg"
            logger.info("WeChat: Compressed image size: %d bytes", len(plaintext))
        # Compress outbound videos when > 5 MiB or when forced on CDN retry attempts (attempt >= 2).
        elif mime.startswith("video/") and (force_compress or len(plaintext) > WECHAT_VIDEO_COMPRESS_THRESHOLD_BYTES):
            logger.info(
                "WeChat: Outbound video %s (%d bytes, %s), compressing with ffmpeg...",
                Path(path).name,
                len(plaintext),
                "recompressed" if force_compress else "large",
            )
            compressed_video = await asyncio.to_thread(_compress_video, path)
            if compressed_video is not None and len(compressed_video) < len(plaintext):
                logger.info(
                    "WeChat: Compressed video %s: %d -> %d bytes",
                    Path(path).name,
                    len(plaintext),
                    len(compressed_video),
                )
                plaintext = compressed_video

        # Determine media type
        if mime.startswith("image/"):
            media_type = MEDIA_IMAGE
        elif mime.startswith("video/"):
            media_type = MEDIA_VIDEO
        elif path.endswith(".silk"):
            media_type = MEDIA_VOICE
        else:
            media_type = MEDIA_FILE

        filekey = secrets.token_hex(16)
        aes_key = secrets.token_bytes(16)
        rawsize = len(plaintext)

        logger.info("WeChat: Initiating send_file for path=%s, mime=%s, size=%d", path, mime, rawsize)

        encrypted_query_param = await self.media_manager.encrypt_and_upload(
            plaintext=plaintext,
            to_user_id=chat_id,
            media_type=media_type,
            filekey=filekey,
            aes_key=aes_key,
        )

        aes_key_for_api = base64.b64encode(aes_key.hex().encode("ascii")).decode("ascii")

        media_item = {
            "media": {
                "encrypt_query_param": encrypted_query_param,
                "aes_key": aes_key_for_api,
                "encrypt_type": 1,
            }
        }

        padded_size = _aes_padded_size(rawsize)

        if media_type == MEDIA_IMAGE:
            media_payload = {
                "type": ITEM_IMAGE,
                "image_item": {
                    "media": media_item["media"],
                    "mid_size": padded_size,
                },
            }
        elif media_type == MEDIA_VIDEO:
            rawfilemd5 = hashlib.md5(plaintext).hexdigest()
            media_payload = {
                "type": ITEM_VIDEO,
                "video_item": {
                    "media": media_item["media"],
                    "video_size": padded_size,
                    "video_md5": rawfilemd5,
                },
            }
        elif media_type == MEDIA_VOICE:
            media_payload = {
                "type": ITEM_VOICE,
                "voice_item": {
                    "media": media_item["media"],
                    "encode_type": 6,
                    "sample_rate": 24000,
                    "bits_per_sample": 16,
                    **({"playtime": playtime_sec} if playtime_sec is not None else {}),
                },
            }
        else:
            media_payload = {
                "type": ITEM_FILE,
                "file_item": {
                    "media": media_item["media"],
                    "file_name": Path(path).name,
                    "len": str(rawsize),
                },
            }

        last_message_id = f"kesoku-wechat-{uuid.uuid4().hex}"
        await self.send_client.send_raw_message(
            {
                "from_user_id": "",
                "to_user_id": chat_id,
                "client_id": last_message_id,
                "message_type": MSG_TYPE_BOT,
                "message_state": MSG_STATE_FINISH,
                "item_list": [media_payload],
                **({"context_token": context_token} if context_token else {}),
            }
        )
        return last_message_id

    async def is_dm_channel(self, channel_id: str) -> bool:
        """Check if the given channel is a DM channel (not a chatroom)."""
        return not channel_id.endswith("@chatroom")
