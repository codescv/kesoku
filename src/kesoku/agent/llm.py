"""LLM backend interface and implementations for Kesoku AI Agent.

Provides an abstract base class BaseLLM and a concrete GeminiLLM implementation.
"""

import asyncio
import base64
import hashlib
import inspect
import io
import json
import logging
import os
import random
import re
import threading
import time
import typing
import warnings
from abc import ABC
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import requests
from anthropic import AnthropicVertex
from google import genai
from google.genai import _api_client, _transformers, types
from google.genai import errors as genai_errors
from PIL import Image
from pydantic import BaseModel, Field

from kesoku.config import ClaudeConfig, GeminiConfig, KesokuConfig, get_config, resolve_gemini_cache_ttl
from kesoku.constants import REPLY_MARKER, MessageRole, MessageType
from kesoku.db import Message
from kesoku.logger import setup_logger

_NON_ASCII_RE = re.compile(r'[^\x00-\x7F]')

logger = setup_logger(__name__)

GEMINI_THINKING_LEVELS: frozenset[str] = frozenset({"minimal", "low", "medium", "high", "xhigh"})
CLAUDE_THINKING_LEVELS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})
STREAM_ZERO_CHUNK_RETRIES = 1
RESOURCE_EXHAUSTED_RETRY_DELAY_SEC = 8.0
RESOURCE_EXHAUSTED_RETRY_JITTER_SEC = 2.0
StreamCallback = Callable[[str, str], Awaitable[None]]


def _is_resource_exhausted(exc: Exception) -> bool:
    """Return True when `exc` is a Google GenAI 429 (`RESOURCE_EXHAUSTED`) client error."""
    return isinstance(exc, genai_errors.ClientError) and getattr(exc, "code", None) == 429

_EXPLICIT_CACHE_UNSUPPORTED_MODELS: set[str] = set()
_EXPLICIT_CACHE_UNSUPPORTED_LOCK = threading.Lock()


def is_explicit_cache_unsupported_model(model_name: str) -> bool:
    """Return True when `model_name` has been recorded as not supporting explicit context caching."""
    with _EXPLICIT_CACHE_UNSUPPORTED_LOCK:
        return model_name in _EXPLICIT_CACHE_UNSUPPORTED_MODELS


def _mark_explicit_cache_unsupported_model(model_name: str) -> bool:
    """Record `model_name` as not supporting explicit context caching; return True if newly added."""
    with _EXPLICIT_CACHE_UNSUPPORTED_LOCK:
        if model_name in _EXPLICIT_CACHE_UNSUPPORTED_MODELS:
            return False
        _EXPLICIT_CACHE_UNSUPPORTED_MODELS.add(model_name)
        return True


_EXPLICIT_CACHE_UNSUPPORTED_PHRASES: tuple[str, ...] = (
    "does not support explicit context caching",
    "explicit context caching is not supported",
    "explicit context caching not supported",
)


def _is_explicit_cache_unsupported_error(err: BaseException | str) -> bool:
    """Return True only when an exception explicitly states the model does not support explicit context caching.

    The match is deliberately narrow: marking a model unsupported disables explicit caching process-wide until
    restart, so transient/quota/argument errors that merely mention "explicit context caching" must not match.
    """
    err_lower = str(err).lower()
    return any(phrase in err_lower for phrase in _EXPLICIT_CACHE_UNSUPPORTED_PHRASES)


def summarize_request_config(config: Any) -> str:
    """Return a compact, privacy-preserving one-line summary of a provider request config for INFO logs.

    Logs sizes and short hashes instead of the full system instruction / tool schemas (which can be tens of KB and
    contain private persona prompts).
    """
    parts: list[str] = []
    system_instruction = getattr(config, "system_instruction", None)
    if system_instruction is not None:
        sys_text = system_instruction if isinstance(system_instruction, str) else str(system_instruction)
        digest = hashlib.sha1(sys_text.encode("utf-8", errors="replace")).hexdigest()[:8]
        parts.append(f"sys_len={len(sys_text)} sys_sha1={digest}")
    tools = getattr(config, "tools", None)
    if tools:
        n_decls = 0
        for tool in tools:
            decls = getattr(tool, "function_declarations", None)
            n_decls += len(decls) if decls else 1
        parts.append(f"tools={n_decls}")
    thinking = getattr(config, "thinking_config", None)
    if thinking is not None:
        level = getattr(thinking, "thinking_level", None)
        budget = getattr(thinking, "thinking_budget", None)
        parts.append(f"thinking={level if level is not None else budget}")
    cached_content = getattr(config, "cached_content", None)
    if cached_content:
        parts.append(f"cached_content={str(cached_content).rsplit('/', 1)[-1]}")
    return " ".join(parts) or "(empty config)"


def _resolve_gemini_thinking_level(level: str) -> Any:
    """Resolve a Gemini `thinking_level` string to `types.ThinkingLevel` (or uppercase wire enum string)."""
    upper = level.upper()
    return getattr(types.ThinkingLevel, upper, upper)


def _patch_requests_response_utf8_lines(response: requests.Response) -> requests.Response:
    r"""Patch a `requests.Response` so `iter_lines(decode_unicode=True)` decodes raw byte lines as UTF-8.

    Vertex AI SSE responses return `Content-Type: text/event-stream` without an explicit
    `charset` parameter, so `requests` defaults `response.encoding` to `ISO-8859-1` (RFC 2616).
    Calling `response.iter_lines(decode_unicode=True)` then both corrupts multi-byte UTF-8 text
    into Latin-1 mojibake and calls `str.splitlines()`, which splits mid-JSON whenever a UTF-8
    continuation byte equals `0x85` (`U+0085` NEXT LINE in Latin-1, e.g. `旅` `\xe6\x97\x85`
    or `充` `\xe5\x85\x85`). Iterating with `decode_unicode=False` splits raw `bytes` only on
    ASCII line breaks before decoding complete lines as UTF-8.

    Args:
        response: The `requests.Response` instance backing an SSE stream.

    Returns:
        The patched `requests.Response` instance.
    """
    if getattr(response, "_kesoku_utf8_lines_patched", False):
        return response

    orig_iter_lines = response.iter_lines
    if not response.encoding or response.encoding.lower() in ("iso-8859-1", "latin-1", "latin1"):
        response.encoding = "utf-8"

    def _utf8_iter_lines(
        chunk_size: int = requests.models.ITER_CHUNK_SIZE,
        decode_unicode: bool = False,
        delimiter: str | bytes | None = None,
    ) -> Iterator[str | bytes]:
        if not decode_unicode:
            yield from orig_iter_lines(chunk_size=chunk_size, decode_unicode=False, delimiter=delimiter)
            return
        byte_delim = delimiter.encode("utf-8") if isinstance(delimiter, str) else delimiter
        # Split on ASCII line breaks in raw bytes first (reassembling multi-byte UTF-8 across
        # network chunks and avoiding false `0x85` / `U+0085` line splits), then decode UTF-8.
        for raw_line in orig_iter_lines(chunk_size=chunk_size, decode_unicode=False, delimiter=byte_delim):
            if isinstance(raw_line, bytes):
                yield raw_line.decode("utf-8", errors="replace")
            else:
                yield raw_line

    response.iter_lines = _utf8_iter_lines  # type: ignore[method-assign]
    response._kesoku_utf8_lines_patched = True  # type: ignore[attr-defined]
    return response


def _ensure_genai_utf8_streaming() -> None:
    """Idempotently patch `google.genai` `HttpResponse._iter_response_stream` for UTF-8 `requests.Response` SSE."""
    http_response_cls = _api_client.HttpResponse
    if getattr(http_response_cls, "_kesoku_utf8_stream_patched", False):
        return

    orig_iter_response_stream = http_response_cls._iter_response_stream

    def _utf8_iter_response_stream(self: Any) -> Iterator[str]:
        stream_obj = getattr(self, "response_stream", None)
        if isinstance(stream_obj, requests.Response):
            _patch_requests_response_utf8_lines(stream_obj)
            try:
                yield from orig_iter_response_stream(self)
            finally:
                stream_obj.close()
        else:
            yield from orig_iter_response_stream(self)

    http_response_cls._iter_response_stream = _utf8_iter_response_stream  # type: ignore[method-assign]
    http_response_cls._kesoku_utf8_stream_patched = True  # type: ignore[attr-defined]


_ensure_genai_utf8_streaming()


async def _drain_blocking_stream(
    open_stream: Callable[[], Iterator[Any]],
    on_item: Callable[[Any], Awaitable[None]],
    *,
    idle_timeout: float | None = None,
    first_item_timeout: float | None = None,
) -> None:
    """Iterate a blocking SDK stream in a worker thread while awaiting `on_item` on the event loop.

    Args:
        open_stream: Zero-arg callable invoked on a worker thread that returns an iterator of stream items.
        on_item: Async callback awaited on the event loop for each yielded item in order.
        idle_timeout: Optional per-item idle timeout in seconds; raises `TimeoutError` if exceeded.
        first_item_timeout: Optional tighter timeout applied only while waiting for the first item.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stop_event = threading.Event()

    def _pump() -> None:
        try:
            stream_iter = open_stream()
            try:
                for item in stream_iter:
                    if stop_event.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, ("item", item))
            finally:
                close_fn = getattr(stream_iter, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        else:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    pump_task = asyncio.create_task(asyncio.to_thread(_pump))
    stream_error: Exception | None = None
    finished_pump = False
    received_first = False
    try:
        while True:
            eff_idle = idle_timeout if idle_timeout is not None and idle_timeout > 0 else None
            if not received_first and first_item_timeout is not None and first_item_timeout > 0:
                wait_timeout: float | None = (
                    min(first_item_timeout, eff_idle) if eff_idle is not None else first_item_timeout
                )
            else:
                wait_timeout = eff_idle
            if wait_timeout is not None:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=wait_timeout)
            else:
                kind, payload = await queue.get()
            received_first = True
            if kind == "item":
                await on_item(payload)
            elif kind == "error":
                finished_pump = True
                stream_error = payload
                break
            elif kind == "done":
                finished_pump = True
                break
    finally:
        stop_event.set()
        if finished_pump:
            await pump_task
        elif not pump_task.done():
            # Timed out or cancelled while the worker thread may still be blocked in a socket read: it cannot be
            # interrupted, but `stop_event` makes it exit after its next item. Keep a strong reference until it
            # finishes and consume its outcome so nothing surfaces as "Task exception was never retrieved".
            _ORPHANED_PUMP_TASKS.add(pump_task)
            pump_task.add_done_callback(_discard_orphaned_pump_task)
        else:
            _discard_orphaned_pump_task(pump_task)

    if stream_error is not None:
        raise stream_error


_ORPHANED_PUMP_TASKS: set[asyncio.Task[Any]] = set()


def _discard_orphaned_pump_task(task: asyncio.Task[Any]) -> None:
    """Drop the strong reference to an abandoned stream pump task and consume its result/exception."""
    _ORPHANED_PUMP_TASKS.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.debug(f"Abandoned LLM stream pump finished with error: {exc!r}")


class ToolCallRequest(BaseModel):
    """Represents a requested tool execution from the LLM."""

    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None
    tool_call_id: str | None = None


# Harm categories whose block threshold both the Gemini API and Vertex AI accept.
CONFIGURABLE_HARM_CATEGORIES = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
    "HARM_CATEGORY_CIVIC_INTEGRITY",
)

# Additional categories accepted only by Vertex AI (rejected by the Gemini API).
VERTEX_ONLY_HARM_CATEGORIES = (
    "HARM_CATEGORY_IMAGE_HATE",
    "HARM_CATEGORY_IMAGE_DANGEROUS_CONTENT",
    "HARM_CATEGORY_IMAGE_HARASSMENT",
    "HARM_CATEGORY_IMAGE_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_JAILBREAK",
)


class LLMResponse(BaseModel):
    """Standardized response from any LLM provider."""

    content: str
    thought: str | None = None
    thought_signature: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    prompt_tokens: int | None = None  # Input tokens (context history, system prompt, tools schema)
    candidates_tokens: int | None = None  # Output tokens generated by the model (thoughts, text responses, tool calls)
    total_tokens: int | None = None  # Total tokens consumed in this call (prompt + candidates)
    cached_tokens: int | None = None  # Cached input tokens
    ttft_ms: float | None = None  # Wall milliseconds to first non-thought stream chunk (or full call ms)
    finish_reason: str | None = None  # Provider finish reason (e.g. STOP, MAX_TOKENS, MALFORMED_FUNCTION_CALL)
    raw_response: str | None = None  # Raw model response representation
    thoughts_tokens: int | None = None  # Hidden reasoning tokens reported by the provider (if any)
    part_shapes: list[str] | None = None  # Run-length summary of the response part structure (telemetry)


class TextBlock(BaseModel):
    """Represents a standard text segment in the conversational turn."""

    type: Literal["text"] = "text"
    text: str


class ThoughtBlock(BaseModel):
    """Represents a structured thought process / reasoning segment."""

    type: Literal["thought"] = "thought"
    text: str
    thought_signature: str | None = None


class ImageBlock(BaseModel):
    """Represents an image attachment containing raw bytes."""

    type: Literal["image"] = "image"
    media_type: str
    data: bytes


class DocumentBlock(BaseModel):
    """Represents a document attachment (e.g., PDF) containing raw bytes."""

    type: Literal["document"] = "document"
    media_type: str
    data: bytes


class MediaBlock(BaseModel):
    """Represents a generic multimedia attachment (audio, video, etc.) containing raw bytes."""

    type: Literal["media"] = "media"
    media_type: str
    data: bytes


class ToolCallBlock(BaseModel):
    """Represents a requested tool call from the assistant."""

    type: Literal["tool_call"] = "tool_call"
    name: str
    arguments: dict[str, Any]
    tool_call_id: str
    thought_signature: str | None = None


class ToolResultBlock(BaseModel):
    """Represents the output result of an executed tool call."""

    type: Literal["tool_result"] = "tool_result"
    name: str
    tool_call_id: str
    result: str
    is_error: bool = False


LLMBlock = TextBlock | ThoughtBlock | ImageBlock | DocumentBlock | MediaBlock | ToolCallBlock | ToolResultBlock


class LLMTurn(BaseModel):
    """Represents a single conversational turn with one role."""

    role: MessageRole
    blocks: list[LLMBlock] = Field(default_factory=list)


def _resize_and_compress_image(file_bytes: bytes, max_size: int = 1024) -> tuple[bytes, str]:
    """Resize image to have max_size as maximum dimension and compress to WebP.

    Args:
        file_bytes: Original image file bytes.
        max_size: Maximum allowed width or height.

    Returns:
        Tuple of (processed_image_bytes, mime_type).
    """
    try:
        img = Image.open(io.BytesIO(file_bytes))

        # Convert palette or other modes to RGB/RGBA to support WebP format
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA")

        width, height = img.size
        if width > max_size or height > max_size:
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))

            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            logger.info(f"Resized image from {width}x{height} to {new_width}x{new_height}")

        out_io = io.BytesIO()
        img.save(out_io, format="WEBP", quality=80)
        compressed_bytes = out_io.getvalue()

        # Only use compressed bytes if it actually saves space
        if len(compressed_bytes) < len(file_bytes):
            logger.info(f"Compressed image using WebP: {len(file_bytes)} -> {len(compressed_bytes)} bytes")
            return compressed_bytes, "image/webp"

        return file_bytes, "image/webp"
    except Exception as e:
        logger.error(f"Failed to resize and compress image: {e}")
        return file_bytes, "image/webp"


_IMAGE_ATTACHMENT_LRU_MAXSIZE = 64
_IMAGE_ATTACHMENT_LRU: OrderedDict[tuple[str, int, int, int], tuple[bytes, str]] = OrderedDict()
_IMAGE_ATTACHMENT_LRU_LOCK = threading.Lock()
_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"})


def _load_or_compress_image_cached(
    path: str,
    fallback_mime: str = "image/jpeg",
    max_size: int = 1024,
) -> tuple[bytes, str]:
    """Load, resize, and WebP-compress an image file with a thread-safe bounded LRU cache."""
    abs_path = os.path.abspath(path)
    cache_key: tuple[str, int, int, int] | None = None
    try:
        st = os.stat(abs_path)
        cache_key = (abs_path, st.st_mtime_ns, st.st_size, max_size)
    except OSError:
        cache_key = None

    if cache_key is not None:
        with _IMAGE_ATTACHMENT_LRU_LOCK:
            cached = _IMAGE_ATTACHMENT_LRU.get(cache_key)
            if cached is not None:
                _IMAGE_ATTACHMENT_LRU.move_to_end(cache_key)
                return bytes(cached[0]), str(cached[1])

    with open(abs_path, "rb") as f:
        file_bytes = f.read()
    corrected_mime = _detect_image_mime_type(file_bytes, fallback_mime=fallback_mime)
    processed_bytes, processed_mime = _resize_and_compress_image(file_bytes, max_size=max_size)
    if processed_bytes != file_bytes:
        corrected_mime = processed_mime
        file_bytes = processed_bytes

    if cache_key is not None:
        with _IMAGE_ATTACHMENT_LRU_LOCK:
            _IMAGE_ATTACHMENT_LRU[cache_key] = (file_bytes, corrected_mime)
            _IMAGE_ATTACHMENT_LRU.move_to_end(cache_key)
            while len(_IMAGE_ATTACHMENT_LRU) > _IMAGE_ATTACHMENT_LRU_MAXSIZE:
                _IMAGE_ATTACHMENT_LRU.popitem(last=False)

    return bytes(file_bytes), str(corrected_mime)


def prewarm_image_attachments(
    paths: Sequence[str | dict[str, Any]],
    max_size: int = 1024,
) -> int:
    """Pre-populate the WebP image attachment LRU cache off the event loop.

    Args:
        paths: Sequence of saved attachment file paths or attachment metadata dicts.
        max_size: Maximum image width/height passed to `_resize_and_compress_image`.

    Returns:
        Number of image attachments successfully warmed into the LRU cache.
    """
    candidates: list[tuple[str, str]] = []
    for item in paths:
        if isinstance(item, dict):
            raw_p = str(item.get("path") or "")
            raw_mime = str(item.get("mime_type") or "")
        else:
            raw_p = str(item or "")
            raw_mime = ""
        if not raw_p or not os.path.isfile(raw_p):
            continue
        ext = os.path.splitext(raw_p)[1].lower()
        is_img = raw_mime.lower().startswith("image/") or ext in _IMAGE_EXTENSIONS
        if not is_img:
            try:
                with open(raw_p, "rb") as fh:
                    header = fh.read(16)
                is_img = bool(_detect_image_mime_type(header, fallback_mime=""))
            except OSError:
                is_img = False
        if is_img:
            candidates.append((raw_p, raw_mime or "image/jpeg"))

    if not candidates:
        return 0

    def _warm_one(pair: tuple[str, str]) -> int:
        p, m = pair
        try:
            _load_or_compress_image_cached(p, fallback_mime=m, max_size=max_size)
            return 1
        except Exception as exc:
            logger.warning(f"Failed to prewarm image attachment {p}: {exc}")
            return 0

    if len(candidates) == 1:
        return _warm_one(candidates[0])

    with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
        return sum(pool.map(_warm_one, candidates))


def _load_attachments(attachments: list[dict[str, Any]]) -> list[ImageBlock | DocumentBlock | MediaBlock]:
    """Load local attachments from paths and wrap them in ImageBlock, DocumentBlock, or MediaBlock.

    Args:
        attachments: List of dictionaries containing 'path' and 'mime_type'.

    Returns:
        List of loaded blocks.
    """
    blocks: list[ImageBlock | DocumentBlock | MediaBlock] = []
    for att in attachments:
        path = att.get("path")
        mime_type = att.get("mime_type", "application/octet-stream")
        if path and os.path.exists(path):
            try:
                if mime_type.startswith("image/"):
                    file_bytes, corrected_mime = _load_or_compress_image_cached(
                        path,
                        fallback_mime=mime_type,
                        max_size=1024,
                    )
                    blocks.append(ImageBlock(media_type=corrected_mime, data=file_bytes))
                    logger.info(f"Loaded native image part: {path} ({corrected_mime})")
                else:
                    with open(path, "rb") as f:
                        file_bytes = f.read()
                    if mime_type == "application/pdf":
                        blocks.append(DocumentBlock(media_type="application/pdf", data=file_bytes))
                        logger.info(f"Loaded native document part: {path} ({mime_type})")
                    else:
                        blocks.append(MediaBlock(media_type=mime_type, data=file_bytes))
                        logger.info(f"Loaded native media part: {path} ({mime_type})")
            except Exception as ex:
                logger.error(f"Failed to load attachment {path}: {ex}")
    return blocks


def history_to_turns(
    history: list[Message] | None,
    prompt: str | None = None,
    system_prompt: str | None = None,
) -> tuple[list[LLMTurn], str | None]:
    """Convert flat database Message history + latest prompt to structured LLMTurn IR.

    Also extracts and resolves the initial system prompt.

    Args:
        history: Sequential list of database Messages.
        prompt: Optional latest user prompt string.
        system_prompt: Optional system prompt string override.

    Returns:
        Tuple of (list of LLMTurns, resolved system prompt).
    """
    turns: list[LLMTurn] = []
    resolved_system_prompt = system_prompt

    def add_blocks(role: MessageRole, blocks: list[LLMBlock]) -> None:
        """Append blocks to the last turn if roles match; otherwise start a new turn."""
        if not blocks:
            return
        if turns and turns[-1].role == role:
            turns[-1].blocks.extend(blocks)
        else:
            turns.append(LLMTurn(role=role, blocks=blocks))

    # Pre-pass: Map tool call message IDs to tool_call_ids
    tool_call_ids = {}
    if history:
        for msg in history:
            if msg.role == MessageRole.TOOL and msg.type == MessageType.TOOL_CALL:
                tool_call_id = msg.metadata.get("tool_call_id") or msg.id
                tool_call_ids[msg.id] = tool_call_id

    accumulated_results = []

    def flush_results() -> None:
        nonlocal accumulated_results
        if not accumulated_results:
            return

        # Find the last assistant turn containing the tool calls
        prev_calls = []
        if turns and turns[-1].role == MessageRole.ASSISTANT:
            prev_calls = [b for b in turns[-1].blocks if isinstance(b, ToolCallBlock)]

        if prev_calls:
            # Sort accumulated results to match the order of previous tool calls
            call_order = {c.tool_call_id: idx for idx, c in enumerate(prev_calls)}
            matched_results = []
            unmatched_results = []
            for r in accumulated_results:
                if r.tool_call_id in call_order:
                    matched_results.append(r)
                else:
                    unmatched_results.append(r)

            matched_results.sort(key=lambda r: call_order[r.tool_call_id])
            sorted_results = matched_results + unmatched_results
        else:
            sorted_results = accumulated_results

        add_blocks(MessageRole.TOOL, sorted_results)
        accumulated_results = []

    if history:
        for msg in history:
            # Flush results if transitioning away from TOOL_RESULT
            if msg.role != MessageRole.TOOL or msg.type != MessageType.TOOL_RESULT:
                flush_results()

            if msg.role == MessageRole.SYSTEM:
                if resolved_system_prompt is None:
                    resolved_system_prompt = msg.content
                else:
                    notification = f"[System Notification]\n{msg.content}"
                    add_blocks(MessageRole.USER, [TextBlock(text=notification)])
                continue

            if msg.role == MessageRole.USER:
                blocks: list[LLMBlock] = [TextBlock(text=msg.content)]
                attachments = msg.metadata.get("attachments", [])
                if attachments:
                    blocks.extend(_load_attachments(attachments))
                add_blocks(MessageRole.USER, blocks)

            elif msg.role == MessageRole.ASSISTANT:
                if msg.type == MessageType.THOUGHT:
                    ts = msg.metadata.get("thought_signature")
                    add_blocks(MessageRole.ASSISTANT, [ThoughtBlock(text=msg.content, thought_signature=ts)])
                else:
                    text = msg.content
                    # Rows produced under the reply-channel contract are replayed with the marker line
                    # so the model keeps seeing the contract it followed. Older rows are left untouched.
                    if (msg.metadata or {}).get("reply_channel") == "found":
                        text = f"{REPLY_MARKER}\n{text}"
                    add_blocks(MessageRole.ASSISTANT, [TextBlock(text=text)])

            elif msg.role == MessageRole.TOOL:
                if msg.type == MessageType.TOOL_CALL:
                    tool_name = msg.metadata.get("tool_name", "unknown_tool")
                    args = msg.metadata.get("tool_arguments", {})
                    tool_call_id = msg.metadata.get("tool_call_id") or msg.id
                    ts_hex = msg.metadata.get("thought_signature")
                    add_blocks(
                        MessageRole.ASSISTANT,
                        [
                            ToolCallBlock(
                                name=tool_name,
                                arguments=args,
                                tool_call_id=tool_call_id,
                                thought_signature=ts_hex,
                            )
                        ],
                    )
                elif msg.type == MessageType.TOOL_RESULT:
                    tool_name = msg.metadata.get("tool_name", "unknown_tool")
                    if "tool_error" in msg.metadata:
                        res_str = f"Error: {msg.metadata['tool_error']}"
                        is_error = True
                    else:
                        res_str = msg.metadata.get("tool_result", msg.content)
                        is_error = False

                    tool_call_id = msg.metadata.get("tool_call_id")
                    if not tool_call_id:
                        tool_call_id = tool_call_ids.get(msg.parent_id) or msg.parent_id or msg.id or "unknown"

                    accumulated_results.append(
                        ToolResultBlock(
                            name=tool_name,
                            tool_call_id=tool_call_id,
                            result=res_str,
                            is_error=is_error,
                        )
                    )

        # Final flush
        flush_results()

    if prompt:
        add_blocks(MessageRole.USER, [TextBlock(text=prompt)])

    return turns, resolved_system_prompt


def function_to_anthropic_tool(func: Callable) -> dict[str, Any]:
    """Convert a Python function with type hints and docstrings to an Anthropic tool schema.

    Args:
        func: The Python callable function to convert.

    Returns:
        A dict matching the Anthropic tool schema format.
    """
    sig = inspect.signature(func)

    # Get description from docstring
    doc = inspect.getdoc(func) or ""
    # Use the first line of docstring as the summary description
    description = doc.split("\n\n")[0] if doc else f"Run the {func.__name__} function"

    properties = {}
    required = []

    # Map python type annotation to JSON schema types
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        dict: "object",
        list: "array",
    }

    for param_name, param in sig.parameters.items():
        if param_name == "context":
            continue  # Skip context parameter which is framework internal

        # Determine type
        param_type = "string"  # default fallback
        annotation = param.annotation

        # Handle Annotated types (e.g. Annotated[int, ...])
        origin = typing.get_origin(annotation)
        if origin is typing.Annotated:
            args = typing.get_args(annotation)
            if args:
                annotation = args[0]
                origin = typing.get_origin(annotation)

        # Handle Optional or Union types (like str | None or typing.Optional)
        if origin is typing.Union or str(origin) in ("<class 'union'>", "<class 'types.UnionType'>"):
            args = typing.get_args(annotation)
            non_none_args = [a for a in args if a is not type(None)]
            if non_none_args:
                annotation = non_none_args[0]

        if annotation in type_map:
            param_type = type_map[annotation]

        # Handle default value and required list
        param_prop = {"type": param_type}

        # Search docstring for parameter description: "param_name: description"
        param_desc = f"The {param_name} argument"
        if doc:
            pattern = rf"(?:Args:|Parameters:).*?{param_name}\s*:\s*(.*?)(?:\n\s*\w+\s*:|\n\n|\Z)"
            match = re.search(pattern, doc, re.DOTALL | re.IGNORECASE)
            if match:
                param_desc = match.group(1).strip().replace("\n", " ")

        param_prop["description"] = param_desc
        properties[param_name] = param_prop

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "name": func.__name__,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def _detect_image_mime_type(file_bytes: bytes, fallback_mime: str = "image/jpeg") -> str:
    """Detect image mime type from magic bytes.

    Returns:
        The detected mime_type string (e.g., 'image/png', 'image/jpeg').
    """
    if file_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if file_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if file_bytes.startswith(b"GIF87a") or file_bytes.startswith(b"GIF89a"):
        return "image/gif"
    if file_bytes.startswith(b"RIFF") and len(file_bytes) >= 12 and file_bytes[8:12] == b"WEBP":
        return "image/webp"
    return fallback_mime


class BaseLLM(ABC):
    """Abstract base class defining the interface for LLM providers."""

    context_window_limit: int = 1048576  # Default context window limit (1M tokens)

    async def generate(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        history: list[Message] | None = None,
        tools: list[Callable] | None = None,
        cached_content: str | None = None,
        stream: bool = False,
        on_stream_chunk: StreamCallback | None = None,
    ) -> LLMResponse:
        """Generate a response from the LLM given prompt and context.

        Args:
            prompt: The latest user prompt string or None if continuation.
            system_prompt: Optional system instructions.
            history: Optional list of prior messages in the session.
            tools: Optional list of callable Python tool functions.
            cached_content: Optional identifier for cached context content.
            stream: Whether to stream tokens via `_call_llm_stream`.
            on_stream_chunk: Optional async callback receiving `(delta_text, accumulated_text)`.

        Returns:
            An LLMResponse containing text and/or requested tool calls.
        """
        turns, resolved_system_prompt = history_to_turns(history, prompt, system_prompt)
        native_input = self._build_native_input(
            turns=turns,
            system_prompt=resolved_system_prompt,
            tools=tools,
            cached_content=cached_content,
        )
        call_start = time.perf_counter()
        first_chunk_ms: float | None = None

        async def _tracked_stream_chunk(delta: str, accumulated: str) -> None:
            nonlocal first_chunk_ms
            if first_chunk_ms is None and delta:
                first_chunk_ms = round((time.perf_counter() - call_start) * 1000.0, 2)
            if on_stream_chunk is not None:
                await on_stream_chunk(delta, accumulated)

        raw_res = await (
            self._call_llm_stream(native_input, _tracked_stream_chunk)
            if stream
            else self._call_llm(native_input)
        )
        total_call_ms = round((time.perf_counter() - call_start) * 1000.0, 2)
        parsed = self._parse_native_response(raw_res)
        if parsed.ttft_ms is None:
            parsed.ttft_ms = first_chunk_ms if (stream and first_chunk_ms is not None) else total_call_ms
        return parsed

    def _build_native_input(
        self,
        turns: list[LLMTurn],
        system_prompt: str | None,
        tools: list[Callable] | None,
        cached_content: str | None = None,
    ) -> Any:
        """Translate provider-neutral LLMTurns and tools into provider-native input structures."""
        raise NotImplementedError()

    async def _call_llm(self, native_input: Any) -> Any:
        """Call the underlying LLM client with the native input structures."""
        raise NotImplementedError()

    async def _call_llm_stream(
        self,
        native_input: Any,
        on_stream_chunk: StreamCallback | None = None,
    ) -> Any:
        """Stream from the underlying LLM client; defaults to non-streaming `_call_llm`."""
        _ = on_stream_chunk
        return await self._call_llm(native_input)

    def _parse_native_response(self, raw_response: Any) -> LLMResponse:
        """Translate the provider-native response into a standardized LLMResponse."""
        raise NotImplementedError()

    def supports_explicit_cache(self) -> bool:
        """Return True if this LLM instance supports provider-managed explicit context caching."""
        return False

    async def create_cache(
        self,
        contents: list[Message],
        system_prompt: str | None = None,
        tools: list[Callable] | None = None,
        display_name: str | None = None,
        ttl_seconds: int = 300,
    ) -> str | None:
        """Create an explicit context cache resource and return its identifier.

        Args:
            contents: Static message history prefix list to cache.
            system_prompt: Optional system instruction prompt to cache.
            tools: Optional list of callables to cache.
            display_name: Optional human-readable display label.
            ttl_seconds: Cache Time-to-Live in seconds.

        Returns:
            A string name identifier of the cache resource if supported/created, else None.
        """
        return None

    async def delete_cache(self, cache_name: str) -> None:
        """Delete a created context cache resource if supported.

        Args:
            cache_name: Resource identifier name of the cache to delete.
        """
        pass

    async def update_cache_ttl(self, cache_name: str, ttl_seconds: int = 1200) -> bool:
        """Renew Time-to-Live for an explicit context cache resource if supported.

        Args:
            cache_name: Resource identifier name of the cache to update.
            ttl_seconds: New TTL duration in seconds.

        Returns:
            True if the cache TTL was renewed successfully, False otherwise.
        """
        _ = (cache_name, ttl_seconds)
        return False

    def count_tokens(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        history: list[Message] | None = None,
        tools: list[Callable] | None = None,
    ) -> int:
        """Estimate or count the total input tokens for a generation payload."""
        return self.estimate_tokens_fallback(prompt, system_prompt, history)

    def estimate_tokens_fallback(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        history: list[Message] | None = None,
    ) -> int:
        """Fallback character-based token estimation supporting mixed ASCII/non-ASCII content."""
        total_ascii = 0
        total_non_ascii = 0

        def accumulate(text: str):
            nonlocal total_ascii, total_non_ascii
            if not text:
                return
            non_ascii = len(_NON_ASCII_RE.findall(text))
            total_ascii += len(text) - non_ascii
            total_non_ascii += non_ascii

        if prompt:
            accumulate(prompt)
        if system_prompt:
            accumulate(system_prompt)
        if history:
            for m in history:
                accumulate(m.content)

        estimated = int(total_ascii / 4 + total_non_ascii * 2.0)
        return max(1, estimated)


def _summarize_gemini_parts(parts: Sequence[Any] | None, limit: int = 16) -> list[str]:
    """Summarize the structure of Gemini response parts as run-length shape tokens.

    Shapes (telemetry only; no text content is recorded):
      - ``thought:<n>``: consecutive ``thought=True`` text parts totalling ``n`` chars.
      - ``text:<n>``: consecutive plain text parts (no signature) totalling ``n`` chars.
      - ``text+sig:<n>``: a non-empty plain text part carrying a ``thought_signature``.
      - ``sig``: an empty text part (or bare part) carrying only a ``thought_signature``.
      - ``fc:<name>`` / ``fc+sig:<name>``: a function call part, without / with signature.

    Args:
        parts: The response parts (streamed chunks or a non-streaming response).
        limit: Maximum number of shape entries; overflow is folded into a ``+<k>`` tail entry.

    Returns:
        The list of shape tokens.
    """
    # Each run is [kind, char_count, label]; only "thought" and "text" runs merge.
    runs: list[list[Any]] = []
    for part in parts or []:
        text = getattr(part, "text", None)
        has_sig = bool(getattr(part, "thought_signature", None))
        call = getattr(part, "function_call", None)
        if call:
            name = getattr(call, "name", None) or "?"
            runs.append(["fc+sig" if has_sig else "fc", 0, name])
            continue
        if isinstance(text, str):
            if bool(getattr(part, "thought", False)):
                kind = "thought"
            elif has_sig:
                kind = "text+sig" if text else "sig"
            else:
                kind = "text"
        elif has_sig:
            kind = "sig"
        else:
            continue
        n = len(text) if isinstance(text, str) else 0
        if kind in ("thought", "text") and runs and runs[-1][0] == kind:
            runs[-1][1] += n
        else:
            runs.append([kind, n, None])

    shapes: list[str] = []
    for kind, n, label in runs:
        if kind in ("fc", "fc+sig"):
            shapes.append(f"{kind}:{label}")
        elif kind == "sig":
            shapes.append("sig")
        else:
            shapes.append(f"{kind}:{n}")
    if len(shapes) > limit:
        overflow = len(shapes) - (limit - 1)
        shapes = shapes[: limit - 1] + [f"+{overflow}"]
    return shapes


class GeminiLLM(BaseLLM):
    """Google GenAI (Gemini) implementation of BaseLLM supporting API Key and Vertex AI."""

    def __init__(
        self,
        config: GeminiConfig | None = None,
        *,
        thinking_budget: int | None = None,
        temperature: float | None = None,
        response_mime_type: str | None = None,
        response_schema: Any = None,
        include_thoughts: bool = True,
    ) -> None:
        """Initialize the Gemini LLM client.

        Args:
            config: Configuration structure for Gemini backend.
            thinking_budget: Optional explicit thinking token budget (e.g. `0` to disable thinking).
            temperature: Optional sampling temperature override.
            response_mime_type: Optional response MIME type override (e.g. `"application/json"`).
            response_schema: Optional structured JSON schema enforced by Gemini constrained decoding.
            include_thoughts: Whether to request thought parts when `thinking_level` is set.
        """
        if config is None:
            config = get_config().gemini
        self.config = config
        self.model_name = config.model_name
        self._thinking_budget = thinking_budget
        self._temperature = temperature
        self._response_mime_type = response_mime_type
        self._response_schema = response_schema
        self._include_thoughts = include_thoughts
        self.context_window_limit = 1048576  # 1M tokens context limit for Gemini Flash
        logger.info(f"Using GeminiLLM backend ({self.model_name}).")
        _ensure_genai_utf8_streaming()

        try:
            timeout_secs = float(getattr(config, "request_timeout_seconds", 300.0) or 300.0)
            http_opts = types.HttpOptions(timeout=int(timeout_secs * 1000))
            if config.auth_mode == "vertex":
                logger.info(
                    f"Initializing Gemini client in Vertex AI mode "
                    f"(Project: {config.project_id}, Region: {config.location})"
                )
                self.client = genai.Client(
                    vertexai=True,
                    project=config.project_id,
                    location=config.location,
                    http_options=http_opts,
                )
            else:
                key = config.api_key or os.getenv("GEMINI_API_KEY")
                if not key:
                    logger.warning("GEMINI_API_KEY is not set. GeminiLLM calls may fail if not authenticated.")
                self.client = genai.Client(api_key=key, http_options=http_opts)
        except ImportError:
            logger.error("google-genai package is not installed.")
            raise

    def _build_native_input(
        self,
        turns: list[LLMTurn],
        system_prompt: str | None,
        tools: list[Callable] | None,
        cached_content: str | None = None,
    ) -> dict[str, Any]:
        contents: list[types.Content] = []
        last_is_tool: bool | None = None
        for turn in turns:
            # Gemini / Vertex AI only accepts "user" and "model" as Content.role
            # (function_response parts belong under role="user", matching google-genai chats).
            role = "model" if turn.role == "assistant" else "user"
            is_tool = turn.role == "tool" or any(isinstance(block, ToolResultBlock) for block in turn.blocks)

            # Gemini 3.1 models only attach the thought_signature to the first parallel function call,
            # but strict validation requires all function calls in the turn block to carry a thought_signature.
            # We copy the thought signature to all parallel function call blocks in the same turn.
            common_ts = None
            for block in turn.blocks:
                if isinstance(block, ToolCallBlock) and block.thought_signature:
                    common_ts = block.thought_signature
                    break
            if common_ts:
                for block in turn.blocks:
                    if isinstance(block, ToolCallBlock) and not block.thought_signature:
                        block.thought_signature = common_ts

            parts = []
            for block in turn.blocks:
                if isinstance(block, TextBlock):
                    parts.append(types.Part.from_text(text=block.text))
                elif isinstance(block, ThoughtBlock):
                    part = types.Part.from_text(text=block.text)
                    part.thought = True
                    parts.append(part)
                elif isinstance(block, ImageBlock):
                    parts.append(types.Part.from_bytes(data=block.data, mime_type=block.media_type))
                elif isinstance(block, DocumentBlock):
                    parts.append(types.Part.from_bytes(data=block.data, mime_type=block.media_type))
                elif isinstance(block, MediaBlock):
                    parts.append(types.Part.from_bytes(data=block.data, mime_type=block.media_type))
                elif isinstance(block, ToolCallBlock):
                    part = types.Part.from_function_call(name=block.name, args=block.arguments)
                    if block.thought_signature:
                        part.thought_signature = bytes.fromhex(block.thought_signature)
                    parts.append(part)
                elif isinstance(block, ToolResultBlock):
                    res_dict = {"error": block.result} if block.is_error else {"result": block.result}
                    part = types.Part.from_function_response(name=block.name, response=res_dict)
                    parts.append(part)

            if parts:
                # Keep function_response turns in a separate Content(role="user") from adjacent
                # plain user turns: Vertex AI Gemini 4 rejects mixed [function_response, text]
                # Content turns with 400 INVALID_ARGUMENT.
                if contents and contents[-1].role == role and last_is_tool == is_tool:
                    contents[-1].parts.extend(parts)
                else:
                    contents.append(types.Content(role=role, parts=parts))
                    last_is_tool = is_tool

        config = types.GenerateContentConfig()
        if cached_content:
            config.cached_content = cached_content
            config.automatic_function_calling = types.AutomaticFunctionCallingConfig(disable=True)
        else:
            if system_prompt:
                config.system_instruction = system_prompt
            if tools:
                config.tools = tools  # type: ignore
                config.automatic_function_calling = types.AutomaticFunctionCallingConfig(disable=True)
        if self._thinking_budget is not None:
            config.thinking_config = types.ThinkingConfig(
                thinking_budget=self._thinking_budget,
            )
        elif self.config.thinking_level is not None:
            resolved_level = _resolve_gemini_thinking_level(self.config.thinking_level)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r".*is not a valid ThinkingLevel.*", category=UserWarning)
                config.thinking_config = types.ThinkingConfig(
                    thinking_level=resolved_level,
                    include_thoughts=self._include_thoughts,
                )
        if self._temperature is not None:
            config.temperature = self._temperature
        if self._response_mime_type is not None:
            config.response_mime_type = self._response_mime_type
        if getattr(self, "_response_schema", None) is not None:
            config.response_schema = self._response_schema
        if self.config.safety_threshold is not None:
            threshold = self.config.safety_threshold.upper()
            categories = list(CONFIGURABLE_HARM_CATEGORIES)
            # Image and jailbreak categories only exist on Vertex AI; sending them to the
            # Gemini API endpoint is rejected.
            if self.config.auth_mode == "vertex":
                categories.extend(VERTEX_ONLY_HARM_CATEGORIES)
            config.safety_settings = [
                types.SafetySetting(category=category, threshold=threshold)  # type: ignore[arg-type]
                for category in categories
            ]

        return {"contents": contents, "config": config}

    def _log_request_config(self, native_input: dict[str, Any], streaming: bool) -> None:
        """Log a compact request summary at INFO; the full config (persona prompt, tool schemas) only at DEBUG."""
        kind = "streaming request" if streaming else "request"
        config = native_input.get("config")
        logger.info(f"GeminiLLM {kind} model={self.model_name} {summarize_request_config(config)}")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"GeminiLLM raw {kind} config: {config}")

    async def _call_llm(self, native_input: dict[str, Any]) -> Any:
        def _call() -> Any:
            self._log_request_config(native_input, streaming=False)
            return self.client.models.generate_content(
                model=self.model_name,
                contents=native_input["contents"],
                config=native_input["config"],
            )

        timeout_secs = float(getattr(self.config, "request_timeout_seconds", 300.0) or 300.0)
        try:
            return await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout_secs)
        except Exception as e:
            logger.error(f"GeminiLLM generation failed: {e}")
            raise

    async def _call_llm_stream(
        self,
        native_input: dict[str, Any],
        on_stream_chunk: StreamCallback | None = None,
    ) -> Any:
        """Stream a Gemini response, forwarding non-thought text deltas and assembling a synthetic response."""
        parts: list[Any] = []
        accumulated = ""
        saw_candidate = False
        last_usage: Any = None
        last_finish_reason: Any = None
        last_finish_message: Any = None
        last_safety_ratings: Any = None
        last_prompt_feedback: Any = None

        def _open_stream() -> Iterator[Any]:
            self._log_request_config(native_input, streaming=True)
            return self.client.models.generate_content_stream(
                model=self.model_name,
                contents=native_input["contents"],
                config=native_input["config"],
            )

        async def _on_chunk(chunk: Any) -> None:
            nonlocal accumulated, saw_candidate, last_usage, last_finish_reason
            nonlocal last_finish_message, last_safety_ratings, last_prompt_feedback

            usage = getattr(chunk, "usage_metadata", None)
            if usage is not None:
                last_usage = usage
            prompt_feedback = getattr(chunk, "prompt_feedback", None)
            if prompt_feedback is not None:
                last_prompt_feedback = prompt_feedback

            candidates = getattr(chunk, "candidates", None)
            if not candidates:
                return

            saw_candidate = True
            c0 = candidates[0]
            finish_reason = getattr(c0, "finish_reason", None)
            if finish_reason is not None:
                last_finish_reason = finish_reason
            finish_message = getattr(c0, "finish_message", None)
            if finish_message is not None:
                last_finish_message = finish_message
            safety_ratings = getattr(c0, "safety_ratings", None)
            if safety_ratings is not None:
                last_safety_ratings = safety_ratings

            content = getattr(c0, "content", None)
            chunk_parts = getattr(content, "parts", None) if content is not None else None
            if not chunk_parts:
                return

            for part in chunk_parts:
                # Preserve all parts verbatim (including thought=True and empty-text signature parts)
                # so `_parse_native_response` sees the exact same structure as non-streaming responses.
                parts.append(part)
                part_text = getattr(part, "text", None)
                is_thought = bool(getattr(part, "thought", False))
                if isinstance(part_text, str) and part_text and not is_thought:
                    accumulated += part_text
                    if on_stream_chunk is not None:
                        try:
                            await on_stream_chunk(part_text, accumulated)
                        except Exception as cb_err:
                            logger.warning(f"Stream chunk callback failed in GeminiLLM: {cb_err}")

        timeout_secs = float(getattr(self.config, "request_timeout_seconds", 300.0) or 300.0)
        thinking_cfg = getattr(native_input.get("config"), "thinking_config", None)
        thinking_enabled = thinking_cfg is not None and getattr(thinking_cfg, "thinking_budget", None) != 0
        raw_first_timeout = getattr(self.config, "stream_first_chunk_timeout_seconds", 90.0)
        first_chunk_timeout: float | None = None
        if (self._include_thoughts or not thinking_enabled) and raw_first_timeout and float(raw_first_timeout) > 0:
            first_chunk_timeout = min(float(raw_first_timeout), timeout_secs)

        for attempt in range(STREAM_ZERO_CHUNK_RETRIES + 1):
            parts.clear()
            accumulated = ""
            saw_candidate = False
            last_usage = None
            last_finish_reason = None
            last_finish_message = None
            last_safety_ratings = None
            last_prompt_feedback = None
            try:
                await _drain_blocking_stream(
                    _open_stream,
                    _on_chunk,
                    idle_timeout=timeout_secs,
                    first_item_timeout=first_chunk_timeout,
                )
                break
            except TimeoutError as e:
                if not parts and not saw_candidate and attempt < STREAM_ZERO_CHUNK_RETRIES:
                    eff_wait = first_chunk_timeout if first_chunk_timeout is not None else timeout_secs
                    logger.warning(
                        "Gemini stream produced no chunk in %ss; retrying once",
                        eff_wait,
                    )
                    continue
                logger.error(f"GeminiLLM streaming generation failed: {str(e) or type(e).__name__}")
                raise
            except Exception as e:
                if (
                    not parts
                    and not saw_candidate
                    and attempt < STREAM_ZERO_CHUNK_RETRIES
                    and _is_resource_exhausted(e)
                ):
                    delay = RESOURCE_EXHAUSTED_RETRY_DELAY_SEC + random.uniform(
                        0.0, RESOURCE_EXHAUSTED_RETRY_JITTER_SEC
                    )
                    logger.warning(
                        "Gemini stream hit 429 RESOURCE_EXHAUSTED with zero chunks; retrying once after %.2fs",
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.error(f"GeminiLLM streaming generation failed: {str(e) or type(e).__name__}")
                raise

        candidates_out = (
            [
                types.Candidate.model_construct(
                    content=types.Content.model_construct(role="model", parts=parts),
                    finish_reason=last_finish_reason,
                    finish_message=last_finish_message,
                    safety_ratings=last_safety_ratings,
                )
            ]
            if saw_candidate or parts
            else []
        )
        return types.GenerateContentResponse.model_construct(
            candidates=candidates_out,
            usage_metadata=last_usage,
            prompt_feedback=last_prompt_feedback,
        )

    def supports_explicit_cache(self) -> bool:
        """Return True when explicit Gemini context caching is enabled and supported by `self.model_name`."""
        return bool(
            self.config.context_caching
            and self.config.context_caching_mode != "implicit"
            and not is_explicit_cache_unsupported_model(self.model_name)
        )

    async def create_cache(
        self,
        contents: list[Message],
        system_prompt: str | None = None,
        tools: list[Callable] | None = None,
        display_name: str | None = None,
        ttl_seconds: int | None = None,
    ) -> str | None:
        """Create an explicit context cache for Gemini off the asyncio event loop.

        Args:
            contents: List of prior history messages to cache.
            system_prompt: Optional system instruction prompt to cache.
            tools: Optional list of callables to cache.
            display_name: Optional human-readable display name.
            ttl_seconds: Time-to-Live duration in seconds (defaults to configured `context_cache_ttl_seconds`).

        Returns:
            The resource name string of the created cache, or None if failed.
        """
        if is_explicit_cache_unsupported_model(self.model_name):
            return None

        effective_ttl = int(
            ttl_seconds if ttl_seconds is not None else resolve_gemini_cache_ttl(self.config)
        )

        def _create() -> Any:
            turns, resolved_system_prompt = history_to_turns(contents, None, system_prompt)
            native_input = self._build_native_input(turns, resolved_system_prompt, None)
            native_contents = native_input["contents"]
            native_tools = _transformers.t_tools(self.client._api_client, tools) if tools else None

            return self.client.caches.create(
                model=self.model_name,
                config=types.CreateCachedContentConfig(
                    display_name=display_name or "kesoku_session_cache",
                    contents=native_contents,
                    system_instruction=resolved_system_prompt,
                    tools=native_tools,
                    ttl=f"{effective_ttl}s",
                ),
            )

        try:
            cache = await asyncio.to_thread(_create)
            logger.info(f"Created Gemini context cache: {cache.name} (ttl={effective_ttl}s)")
            return cache.name
        except Exception as e:
            if _is_explicit_cache_unsupported_error(e):
                if _mark_explicit_cache_unsupported_model(self.model_name):
                    logger.info(
                        f"Model '{self.model_name}' does not support explicit context caching; "
                        "falling back to implicit caching."
                    )
                    logger.info(f"Explicit cache creation error for '{self.model_name}': {e}")
                return None
            err_lower = str(e).lower()
            if ("invalid_argument" in err_lower or "400" in err_lower) and any(
                kw in err_lower for kw in ("min", "minimum", "too small", "4096", "token")
            ):
                logger.debug(f"Skipped Gemini context cache creation below provider token floor: {e}")
            else:
                logger.warning(f"Failed to create Gemini context cache: {e}")
            return None

    async def delete_cache(self, cache_name: str) -> None:
        """Delete a created context cache resource off the asyncio event loop.

        Args:
            cache_name: Resource identifier name of the cache to delete.
        """

        def _delete() -> None:
            self.client.caches.delete(name=cache_name)

        try:
            await asyncio.to_thread(_delete)
            logger.info(f"Deleted Gemini context cache: {cache_name}")
        except Exception as e:
            err_lower = str(e).lower()
            if "404" in err_lower or "not found" in err_lower or "not_found" in err_lower:
                logger.debug(f"Gemini context cache {cache_name} already absent on delete: {e}")
            else:
                logger.warning(f"Failed to delete Gemini context cache {cache_name}: {e}")

    async def update_cache_ttl(self, cache_name: str, ttl_seconds: int | None = None) -> bool:
        """Renew Time-to-Live for an explicit Gemini context cache off the asyncio event loop.

        Args:
            cache_name: Resource identifier name of the cache to update.
            ttl_seconds: New TTL duration in seconds (defaults to configured `context_cache_ttl_seconds`).

        Returns:
            True if the cache TTL was renewed successfully, False if expired/not found or failed.
        """
        effective_ttl = int(
            ttl_seconds if ttl_seconds is not None else resolve_gemini_cache_ttl(self.config)
        )

        def _update() -> Any:
            return self.client.caches.update(
                name=cache_name,
                config=types.UpdateCachedContentConfig(ttl=f"{effective_ttl}s"),
            )

        try:
            await asyncio.to_thread(_update)
            logger.info(f"Updated Gemini context cache TTL: {cache_name} (ttl={effective_ttl}s)")
            return True
        except Exception as e:
            err_lower = str(e).lower()
            if "404" in err_lower or "not found" in err_lower or "not_found" in err_lower or "expired" in err_lower:
                logger.info(f"Gemini context cache {cache_name} expired/not found during TTL update: {e}")
            else:
                logger.warning(f"Failed to update Gemini context cache TTL for {cache_name}: {e}")
            return False

    def _parse_native_response(self, raw_response: Any) -> LLMResponse:
        tool_calls = []
        text_parts = []
        thought_parts = []

        if raw_response.parts:
            for part in raw_response.parts:
                if isinstance(part.text, str):
                    if part.thought:
                        thought_parts.append(part.text)
                    else:
                        text_parts.append(part.text)
                if part.function_call:
                    call = part.function_call
                    args_dict = dict(call.args) if call.args else {}
                    ts = part.thought_signature.hex() if part.thought_signature else None
                    tool_calls.append(ToolCallRequest(name=call.name, arguments=args_dict, thought_signature=ts))

        text_content = "".join(text_parts)
        thought_content = "".join(thought_parts) if thought_parts else None

        prompt_tokens = None
        candidates_tokens = None
        total_tokens = None
        cached_tokens = None
        thoughts_tokens = None
        if getattr(raw_response, "usage_metadata", None):
            prompt_tokens = raw_response.usage_metadata.prompt_token_count
            candidates_tokens = raw_response.usage_metadata.candidates_token_count
            total_tokens = raw_response.usage_metadata.total_token_count
            cached_tokens = getattr(raw_response.usage_metadata, "cached_content_token_count", None)
            thoughts_raw = getattr(raw_response.usage_metadata, "thoughts_token_count", None)
            thoughts_tokens = thoughts_raw if isinstance(thoughts_raw, int) else None
        part_shapes = _summarize_gemini_parts(raw_response.parts)

        # Extract the candidate finish reason so callers can distinguish a genuinely empty
        # answer from a blocked / truncated / malformed-function-call response.
        finish_reason = None
        candidate = None
        candidates = getattr(raw_response, "candidates", None)
        if candidates:
            candidate = candidates[0]
            if candidate.finish_reason is not None:
                finish_reason = str(getattr(candidate.finish_reason, "value", candidate.finish_reason))
        if finish_reason is None:
            pf = getattr(raw_response, "prompt_feedback", None)
            br = getattr(pf, "block_reason", None) if pf is not None else None
            if br is not None:
                br_name = getattr(br, "name", None)
                br_val = getattr(br, "value", None)
                if isinstance(br_name, str) and br_name:
                    br_str: str | None = br_name
                elif isinstance(br_val, str) and br_val:
                    br_str = br_val
                elif isinstance(br, str) and br:
                    br_str = br
                else:
                    br_str = None
                if br_str:
                    finish_reason = f"PROMPT_BLOCKED:{br_str}"

        if not text_content.strip() and not tool_calls:
            logger.warning(
                "Gemini returned no text and no tool calls: "
                f"finish_reason={finish_reason} "
                f"finish_message={getattr(candidate, 'finish_message', None)!r} "
                f"prompt_feedback={getattr(raw_response, 'prompt_feedback', None)} "
                f"safety_ratings={getattr(candidate, 'safety_ratings', None)} "
                f"parts=[{', '.join(part_shapes)}] "
                f"thought_chars={len(thought_content or '')} "
                f"tokens(prompt={prompt_tokens}, candidates={candidates_tokens}, thoughts={thoughts_tokens})"
            )

        return LLMResponse(
            content=text_content,
            thought=thought_content,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            candidates_tokens=candidates_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            finish_reason=finish_reason,
            raw_response=repr(raw_response),
            thoughts_tokens=thoughts_tokens,
            part_shapes=part_shapes,
        )

    def count_tokens(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        history: list[Message] | None = None,
        tools: list[Callable] | None = None,
    ) -> int:
        """Count exact input tokens of the context payload using the Gemini API."""
        try:
            turns, resolved_system_prompt = history_to_turns(history, prompt, system_prompt)
            native_input = self._build_native_input(turns, resolved_system_prompt, tools)

            if not native_input.get("contents"):
                return self.estimate_tokens_fallback(prompt, resolved_system_prompt or system_prompt, history)

            count_config = types.CountTokensConfig()
            if resolved_system_prompt:
                count_config.system_instruction = resolved_system_prompt

            res = self.client.models.count_tokens(
                model=self.model_name,
                contents=native_input["contents"],
                config=count_config,
            )
            extra_tokens = 0
            for content in native_input["contents"]:
                if content.parts:
                    for part in content.parts:
                        if part.thought_signature:
                            extra_tokens += int(len(part.thought_signature) / 3.72)
            return res.total_tokens + extra_tokens
        except Exception as e:
            logger.warning(f"Failed to count tokens via Gemini API: {e}. Falling back to estimation.")
            return self.estimate_tokens_fallback(prompt, resolved_system_prompt or system_prompt, history)


class ClaudeLLM(BaseLLM):
    """Anthropic Claude implementation of BaseLLM supporting Vertex AI."""

    def __init__(self, config: ClaudeConfig | None = None) -> None:
        """Initialize the Claude LLM client.

        Args:
            config: Configuration structure for Claude backend.
        """
        if config is None:
            config = get_config().claude
        self.config = config
        self.model_name = config.model_name
        self.context_window_limit = 200000  # 200K tokens context limit for Claude
        logger.info(f"Using ClaudeLLM backend ({self.model_name}).")

        logger.info(
            f"Initializing Claude client in Vertex AI mode (Project: {config.project_id}, Region: {config.location})"
        )
        self.client = AnthropicVertex(
            project_id=config.project_id,
            region=config.location,
        )

    def _build_native_input(
        self,
        turns: list[LLMTurn],
        system_prompt: str | None,
        tools: list[Callable] | None,
        cached_content: str | None = None,
    ) -> dict[str, Any]:
        messages = []
        anthropic_tools = []
        if tools:
            for t in tools:
                anthropic_tools.append(function_to_anthropic_tool(t))

        for turn in turns:
            role = "user" if turn.role == "tool" else turn.role
            blocks = []
            for block in turn.blocks:
                if isinstance(block, TextBlock):
                    blocks.append({"type": "text", "text": block.text})
                elif isinstance(block, ThoughtBlock):
                    if block.thought_signature:
                        blocks.append(
                            {
                                "type": "thinking",
                                "thinking": block.text,
                                "signature": block.thought_signature,
                            }
                        )
                    else:
                        blocks.append({"type": "text", "text": f"<thought>\n{block.text}\n</thought>"})
                elif isinstance(block, ImageBlock):
                    data_b64 = base64.b64encode(block.data).decode("utf-8")
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": block.media_type,
                                "data": data_b64,
                            },
                        }
                    )
                elif isinstance(block, DocumentBlock):
                    data_b64 = base64.b64encode(block.data).decode("utf-8")
                    blocks.append(
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": data_b64,
                            },
                        }
                    )
                elif isinstance(block, MediaBlock):
                    if block.media_type.startswith("image/"):
                        data_b64 = base64.b64encode(block.data).decode("utf-8")
                        blocks.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": block.media_type,
                                    "data": data_b64,
                                },
                            }
                        )
                    elif block.media_type == "application/pdf":
                        data_b64 = base64.b64encode(block.data).decode("utf-8")
                        blocks.append(
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": data_b64,
                                },
                            }
                        )
                    else:
                        logger.warning(f"Unsupported media type for Claude: {block.media_type}")
                        blocks.append(
                            {
                                "type": "text",
                                "text": (
                                    f"[Multimedia Attachment: {block.media_type} (not directly supported by Claude)]"
                                ),
                            }
                        )
                elif isinstance(block, ToolCallBlock):
                    tool_call_id = block.tool_call_id
                    if not tool_call_id.startswith("toolu_"):
                        tool_call_id = f"toolu_{tool_call_id}"
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tool_call_id,
                            "name": block.name,
                            "input": block.arguments,
                        }
                    )
                elif isinstance(block, ToolResultBlock):
                    tool_call_id = block.tool_call_id
                    if not tool_call_id.startswith("toolu_"):
                        tool_call_id = f"toolu_{tool_call_id}"
                    tc_block = {
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": block.result,
                    }
                    if block.is_error:
                        tc_block["is_error"] = True
                    blocks.append(tc_block)

            if blocks:
                if messages and messages[-1]["role"] == role:
                    messages[-1]["content"].extend(blocks)
                else:
                    messages.append({"role": role, "content": blocks})

        if not messages:
            messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]

        if messages[0]["role"] != "user":
            messages.insert(0, {"role": "user", "content": [{"type": "text", "text": "Hello"}]})

        final_messages = []
        for m in messages:
            if final_messages and final_messages[-1]["role"] == m["role"]:
                final_messages[-1]["content"].extend(m["content"])
            else:
                final_messages.append(m)

        # Estimate total input tokens to check against caching threshold
        total_ascii = 0
        total_non_ascii = 0

        def accumulate(text: str):
            nonlocal total_ascii, total_non_ascii
            if not text:
                return
            non_ascii = len(_NON_ASCII_RE.findall(text))
            total_ascii += len(text) - non_ascii
            total_non_ascii += non_ascii

        if system_prompt:
            accumulate(system_prompt)
        if tools:
            total_ascii += len(tools) * 500
        for turn in turns:
            for block in turn.blocks:
                if isinstance(block, (TextBlock, ThoughtBlock)):
                    accumulate(block.text)
                elif isinstance(block, (ImageBlock, DocumentBlock, MediaBlock)):
                    if block.data:
                        total_ascii += len(block.data) * 4
                elif isinstance(block, ToolCallBlock):
                    accumulate(block.name)
                    accumulate(json.dumps(block.arguments))
                elif isinstance(block, ToolResultBlock):
                    accumulate(block.result)
        estimated_tokens = int(total_ascii / 4 + total_non_ascii * 2.0)

        use_caching = self.config.context_caching and estimated_tokens >= self.config.context_caching_threshold

        if use_caching:
            logger.info(
                f"Estimated prompt size ({estimated_tokens} tokens) exceeds "
                f"threshold ({self.config.context_caching_threshold}). "
                f"Applying Claude prompt caching breakpoints."
            )

        kwargs = {
            "model": self.model_name,
            "messages": final_messages,
            "max_tokens": 4096,
        }

        if self.config.thinking_level is not None:
            kwargs["thinking"] = {
                "type": "adaptive",
                "display": "summarized",
            }
            kwargs["output_config"] = {
                "effort": self.config.thinking_level,
            }

        if system_prompt:
            if use_caching:
                kwargs["system"] = [
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                kwargs["system"] = system_prompt

        if anthropic_tools:
            if use_caching:
                anthropic_tools[-1]["cache_control"] = {"type": "ephemeral"}
            kwargs["tools"] = anthropic_tools

        if final_messages and use_caching:
            try:
                final_messages[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
            except (KeyError, IndexError) as e:
                logger.warning(f"Failed to set cache_control on final_messages: {e}")

        return kwargs

    async def _call_llm(self, native_input: dict[str, Any]) -> Any:
        def _call() -> Any:
            return self.client.messages.create(**native_input)

        try:
            return await asyncio.to_thread(_call)
        except Exception as e:
            logger.error(f"ClaudeLLM generation failed: {e}")
            raise

    async def _call_llm_stream(
        self,
        native_input: dict[str, Any],
        on_stream_chunk: StreamCallback | None = None,
    ) -> Any:
        """Stream an Anthropic Claude response via `messages.stream`, returning the final Message."""
        final_message: Any = None

        def _open_stream() -> Iterator[tuple[str, Any]]:
            accumulated_local = ""
            with self.client.messages.stream(**native_input) as stream_ctx:
                for ev in stream_ctx:
                    if getattr(ev, "type", None) == "text":
                        delta = getattr(ev, "text", "")
                        if isinstance(delta, str) and delta:
                            accumulated_local += delta
                            snapshot = getattr(ev, "snapshot", None)
                            acc_str = snapshot if isinstance(snapshot, str) else accumulated_local
                            yield ("text", (delta, acc_str))
                yield ("final", stream_ctx.get_final_message())

        async def _on_item(item: tuple[str, Any]) -> None:
            nonlocal final_message
            kind, payload = item
            if kind == "text":
                delta, snapshot = payload
                if on_stream_chunk is not None:
                    try:
                        await on_stream_chunk(delta, snapshot)
                    except Exception as cb_err:
                        logger.warning(f"Stream chunk callback failed in ClaudeLLM: {cb_err}")
            elif kind == "final":
                final_message = payload

        try:
            await _drain_blocking_stream(_open_stream, _on_item)
        except Exception as e:
            logger.error(f"ClaudeLLM streaming generation failed: {e}")
            raise

        return final_message

    def _parse_native_response(self, raw_response: Any) -> LLMResponse:
        tool_calls = []
        text_parts = []
        thought_parts = []
        thought_signature = None

        if raw_response.content:
            for block in raw_response.content:
                if block.type == "text":
                    text = block.text
                    thought_match = re.search(r"<thought>(.*?)</thought>", text, re.DOTALL)
                    if thought_match:
                        thought_parts.append(thought_match.group(1).strip())
                        text = re.sub(r"<thought>.*?</thought>", "", text, flags=re.DOTALL).strip()
                    text_parts.append(text)
                elif block.type == "thinking":
                    if hasattr(block, "thinking") and block.thinking:
                        thought_parts.append(block.thinking)
                    if hasattr(block, "signature") and block.signature:
                        thought_signature = block.signature
                elif block.type == "tool_use":
                    tool_calls.append(
                        ToolCallRequest(
                            name=block.name,
                            arguments=dict(block.input) if block.input else {},
                            thought_signature=None,
                            tool_call_id=block.id,
                        )
                    )

        text_content = "\n".join(text_parts).strip()
        thought_content = "\n".join(thought_parts).strip() if thought_parts else None

        prompt_tokens = None
        candidates_tokens = None
        total_tokens = None
        cached_tokens = None
        if getattr(raw_response, "usage", None):
            def _get_val(obj, field):
                val = getattr(obj, field, 0)
                if type(val).__name__ in ('MagicMock', 'Mock'):
                    return 0
                return val or 0

            read_tokens = _get_val(raw_response.usage, "cache_read_input_tokens")
            creation_tokens = _get_val(raw_response.usage, "cache_creation_input_tokens")
            input_tokens = _get_val(raw_response.usage, "input_tokens")
            output_tokens = _get_val(raw_response.usage, "output_tokens")

            cached_tokens = read_tokens if read_tokens > 0 else None
            prompt_tokens = input_tokens + read_tokens + creation_tokens
            candidates_tokens = output_tokens
            total_tokens = prompt_tokens + candidates_tokens

        raw_json = None
        try:
            if "Mock" in type(raw_response).__name__:
                raw_json = str(raw_response)
            elif hasattr(raw_response, "to_json"):
                val = raw_response.to_json()
                raw_json = val if isinstance(val, str) else str(val)
            elif hasattr(raw_response, "model_dump_json"):
                val = raw_response.model_dump_json()
                raw_json = val if isinstance(val, str) else str(val)
            else:
                raw_json = str(raw_response)
        except Exception as se:
            raw_json = f"Failed to serialize: {se}\nRaw: {repr(raw_response)}"

        return LLMResponse(
            content=text_content,
            thought=thought_content,
            thought_signature=thought_signature,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            candidates_tokens=candidates_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            raw_response=raw_json,
        )


class MockLLM(BaseLLM):
    """Mock LLM implementation for unit testing and local verification."""

    def __init__(
        self,
        responses: list[LLMResponse] | None = None,
        mock_response: str = "Hello! I am Kesoku Agent.",
        mock_tools: list[ToolCallRequest] | None = None,
    ) -> None:
        """Initialize MockLLM with canned responses."""
        self.responses = responses
        self._current_response_idx = 0
        self.mock_response = mock_response
        self.mock_tools = mock_tools or []
        self._returned_tools = False

    async def generate(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        history: list[Message] | None = None,
        tools: list[Callable] | None = None,
        cached_content: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Return canned mock response."""
        _ = kwargs
        logger.debug(
            f"MockLLM received prompt: {prompt}, history count: {len(history or [])}, cached_content: {cached_content}"
        )
        if self.responses is not None:
            if self._current_response_idx < len(self.responses):
                res = self.responses[self._current_response_idx]
                self._current_response_idx += 1
                return res
            return LLMResponse(content="No more mocked responses available.", tool_calls=[])

        if self.mock_tools and not self._returned_tools:
            self._returned_tools = True
            return LLMResponse(content=self.mock_response, tool_calls=self.mock_tools)

        return LLMResponse(content=self.mock_response, tool_calls=[])


def get_llm(
    provider: str | None = None,
    config: KesokuConfig | None = None,
    use_context_compression: bool = False,
    model_name: str | None = None,
    thinking_level: str | None = None,
) -> BaseLLM:
    """Get an LLM instance based on config or specified provider.

    Args:
        provider: Optional provider name ('gemini', 'claude', or 'mock'). If None, uses agent.llm from config.
        config: Optional configuration container. If None, uses get_config().
        use_context_compression: Whether to resolve using context compression settings.
        model_name: Optional model identifier override for the resolved provider.
        thinking_level: Optional thinking/reasoning effort override validated per provider.

    Returns:
        An instance of BaseLLM (GeminiLLM, ClaudeLLM, or MockLLM).

    Raises:
        ValueError: If an unsupported LLM provider is specified.
    """
    if config is None:
        config = get_config()
    if provider is None:
        has_ctx_llm = use_context_compression and config.agent.context_llm
        provider = config.agent.context_llm if has_ctx_llm else config.agent.llm

    provider_lower = provider.lower()
    if provider_lower == "gemini":
        gemini_cfg = config.gemini
        if model_name:
            gemini_cfg = gemini_cfg.model_copy(update={"model_name": model_name})
        elif use_context_compression and gemini_cfg.context_model_name:
            gemini_cfg = gemini_cfg.model_copy(update={"model_name": gemini_cfg.context_model_name})
        if thinking_level is not None:
            if thinking_level in GEMINI_THINKING_LEVELS:
                gemini_cfg = gemini_cfg.model_copy(update={"thinking_level": thinking_level})
            else:
                logger.warning(
                    f"Ignoring unsupported thinking_level '{thinking_level}' for Gemini "
                    f"(allowed: {sorted(GEMINI_THINKING_LEVELS)})."
                )
        return GeminiLLM(config=gemini_cfg)
    elif provider_lower == "claude":
        claude_cfg = config.claude
        if model_name:
            claude_cfg = claude_cfg.model_copy(update={"model_name": model_name})
        elif use_context_compression and claude_cfg.context_model_name:
            claude_cfg = claude_cfg.model_copy(update={"model_name": claude_cfg.context_model_name})
        if thinking_level is not None:
            if thinking_level in CLAUDE_THINKING_LEVELS:
                claude_cfg = claude_cfg.model_copy(update={"thinking_level": thinking_level})
            else:
                logger.warning(
                    f"Ignoring unsupported thinking_level '{thinking_level}' for Claude "
                    f"(allowed: {sorted(CLAUDE_THINKING_LEVELS)})."
                )
        return ClaudeLLM(config=claude_cfg)
    elif provider_lower == "mock":
        return MockLLM()
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
