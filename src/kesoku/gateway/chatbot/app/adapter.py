"""`AppChatbot`: the app channel adapter.

The engine host opens exactly one outbound WebSocket to a relay (`EngineLink`). Client requests arrive as V1
envelopes; replies and session events go back through the same link. All state (sessions, outbox, memory,
roles) stays on the engine host.
"""

from __future__ import annotations

import asyncio
import contextvars
import os
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from kesoku.agent.memory_proposals import ProposalStore
from kesoku.agent.prompt import build_sys_prompt
from kesoku.config import AppConfig, KesokuConfig
from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.db import Message
from kesoku.db.manager import DatabaseManager
from kesoku.gateway.attachment_manager import AttachmentManager
from kesoku.gateway.chatbot.app.commands import CROSS_CHANNEL_IGNORE_GLOBS, RequestHandlers
from kesoku.gateway.chatbot.app.game_state import GameStateService
from kesoku.gateway.chatbot.app.host import Reply, RequestContext, realpath_within
from kesoku.gateway.chatbot.app.lexical import extract_japanese_sentences_from_segments
from kesoku.gateway.chatbot.app.link import EngineLink
from kesoku.gateway.chatbot.app.media import MediaManager, probe_audio_duration_ms
from kesoku.gateway.chatbot.app.memory_policy import MemoryPolicyService
from kesoku.gateway.chatbot.app.outbox import Outbox
from kesoku.gateway.chatbot.app.pairing import PairingService
from kesoku.gateway.chatbot.app.persona import PersonaService
from kesoku.gateway.chatbot.app.proposals import ProposalService
from kesoku.gateway.chatbot.app.protocol import (
    LIMITS,
    SESSION_MEDIA_OBJECT_RE,
    ProtocolError,
    make_envelope,
    make_error,
    reply_type_for,
)
from kesoku.gateway.chatbot.app.segments import (
    MediaJob,
    extract_user_pick_fields,
    media_file_rev,
    new_placeholder_id,
    to_wire_segments,
)
from kesoku.gateway.chatbot.app.state_watcher import StateWatcher
from kesoku.gateway.chatbot.base import (
    Chatbot,
    DeliveryAbortedError,
    InboundMessageAttachment,
    parse_message_content,
)
from kesoku.gateway.chatbot.deferred_media import sanitize_error_reason
from kesoku.gateway.gateway import Gateway
from kesoku.logger import setup_logger
from kesoku.utils.version import get_kesoku_version

logger = setup_logger(__name__)

APP_CHANNEL_PREFIX = "app:"
MAINTENANCE_INTERVAL_SECONDS = 600.0
PAIRING_POLL_SECONDS = 1.0
TURN_EVENT_BODY_MAX_CHARS = 4000
ACTIVE_TURN_EVENTS_MAX = 30
ACTIVE_TURN_EVENT_BODY_MAX_CHARS = 500
FINALIZED_TURNS_MAX = 2048
CLIENT_MSG_CACHE_MAX = 4096
ENGINE_CONTROL_TYPES = frozenset(
    {"pair.redeem", "pair.burned", "device.registered", "engine.welcome", "engine.status", "pong", "error"}
)
TRANSLATOR_PURE_AUDIO_PROMPT = (
    "请先把这段语音完整识别成文字。若语音是待翻译的语句，则将其填入 source，按双向互译规则译入 target"
    "（母语→当前外语，外语→母语），输出 kind: translation 卡片（需要时可附 variants 或简明说明）；"
    "若语音本身是在提问或追问表达/用法/场景，则先简短标出识别内容再按翻译模式规则直接解答（按需附卡）。"
)

_CURRENT_MEDIA: contextvars.ContextVar[MediaJob | None] = contextvars.ContextVar("app_current_media", default=None)


@dataclass
class _ThrottleBucket:
    """Per-(event_type, kind) throttle window state for `_ThrottledLog`."""

    window_start: float
    emitted: int = 0
    suppressed: int = 0
    timer: asyncio.TimerHandle | None = None


class _ThrottledLog:
    """Rate-limit repetitive WARNING logs per `(event_type, kind)` with suppressed-count summaries."""

    def __init__(
        self,
        *,
        window: float = 10.0,
        burst: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize throttle parameters.

        Args:
            window: Window length in seconds.
            burst: Maximum verbatim warnings emitted per key within a single window.
            clock: Injectable monotonic clock for deterministic tests.
        """
        self._window = float(window)
        self._burst = max(1, int(burst))
        self._clock = clock
        self._buckets: dict[tuple[str, str], _ThrottleBucket] = {}

    def _emit_summary(self, key: tuple[str, str], bucket: _ThrottleBucket) -> None:
        if bucket.timer is not None:
            bucket.timer.cancel()
            bucket.timer = None
        if bucket.suppressed > 0:
            event_type, kind = key
            logger.warning(
                "... suppressed %d more '%s' %s in the last %.1fs",
                bucket.suppressed,
                event_type,
                kind,
                self._window,
            )
            bucket.suppressed = 0

    def _on_window_end(self, key: tuple[str, str]) -> None:
        bucket = self._buckets.get(key)
        if bucket is None:
            return
        bucket.timer = None
        if bucket.suppressed > 0:
            self._emit_summary(key, bucket)
        self._buckets.pop(key, None)

    def warning(self, event_type: str, kind: str, message: str) -> None:
        """Emit `message` as WARNING up to `burst` times per `window`, summarizing suppressed repeats."""
        now = self._clock()
        key = (event_type, kind)
        bucket = self._buckets.get(key)
        if bucket is not None and (now - bucket.window_start) >= self._window:
            self._emit_summary(key, bucket)
            bucket = None
        if bucket is None:
            bucket = _ThrottleBucket(window_start=now)
            self._buckets[key] = bucket

        if bucket.emitted < self._burst:
            logger.warning(message)
            bucket.emitted += 1
            return

        bucket.suppressed += 1
        if bucket.timer is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                delay = max(0.0, self._window - (now - bucket.window_start))
                bucket.timer = loop.call_later(delay, self._on_window_end, key)

    def flush(self, *, force: bool = False) -> None:
        """Flush expired throttle buckets (or all buckets when `force=True`)."""
        now = self._clock()
        for key in list(self._buckets):
            bucket = self._buckets.get(key)
            if bucket is None:
                continue
            if force or (now - bucket.window_start) >= self._window:
                self._emit_summary(key, bucket)
                self._buckets.pop(key, None)


class AppChatbot(Chatbot):
    """Channel adapter serving app clients through an outbound relay link."""

    supports_deferred_media = True
    _voice_inline_wait_sec = 0.0

    def __init__(
        self,
        chatbot_id: str,
        gateway: Gateway,
        app_config: AppConfig,
        *,
        link: Any | None = None,
        token: str | None = None,
    ) -> None:
        """Initialize the adapter.

        Args:
            chatbot_id: Unique chatbot identifier (usually "app").
            gateway: Gateway broker.
            app_config: `[[chatbots.app]]` configuration.
            link: Optional pre-built relay link (tests); default builds an `EngineLink` from config.
            token: Optional relay engine token (default: read from `app_config.engine_token_env`).
        """
        self.stream_min_interval_sec = float(app_config.stream_min_interval_sec)
        super().__init__(chatbot_id, gateway)
        self.app_config = app_config
        ctx = gateway.context
        self.outbox = Outbox(ctx.sync_db, app_config.outbox_max_per_session, app_config.outbox_retention_days)
        self.link: Any | None = link
        self.media = MediaManager(lambda: self.link if self.link is not None and self.link.connected else None)
        self.state_watcher = StateWatcher(self._staging_dir_for, self._emit_state_sync)
        self.pairing = PairingService(ctx.sync_db, self.send_raw, lambda t, p: make_envelope(t, p))
        self.policy = MemoryPolicyService(ctx.sync_db, app_config, self._staging_dir_for_sync, self.broadcast)
        listeners = getattr(ctx, "memory_proposal_listeners", None)
        if not isinstance(listeners, list):
            listeners = []
            ctx.memory_proposal_listeners = listeners
        self.proposal_store = ProposalStore(ctx.sync_db, ctx.config, listeners=listeners)
        self.proposals = ProposalService(self.proposal_store, self.emit_session_event)
        if self.proposals.on_staged not in listeners:
            listeners.append(self.proposals.on_staged)
        self.persona = PersonaService(self)
        self.game_state = GameStateService(self, scan_state=self.state_watcher.scan)
        self.requests = RequestHandlers(self)
        self.attachment_manager = AttachmentManager(sessions_dir=self.sessions_dir)

        ctx.memory_policy_override_provider = self.policy.resolve_override
        ctx.memory_mode_provider = self.policy.current_mode
        gateway.register_stream_handler(chatbot_id, self._on_stream)

        self._active_turns: dict[str, dict[str, Any]] = {}
        self._finalized_turns: OrderedDict[str, None] = OrderedDict()
        self._tool_calls: dict[str, dict[str, Any]] = {}
        self._client_msgs: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[Any]] = set()
        self._last_inbound_id: str | None = None
        self._stopping = False
        self._throttled_log = _ThrottledLog(window=10.0, burst=3)
        self._handlers = self._build_handlers()

        if self.link is None and app_config.relay_url:
            eff_token = token if token is not None else os.environ.get(app_config.engine_token_env, "")
            if not eff_token:
                logger.error(
                    f"App channel '{chatbot_id}': relay token env '{app_config.engine_token_env}' is not set; "
                    "the relay link stays offline."
                )
            else:
                self.link = EngineLink(
                    app_config.relay_url,
                    eff_token,
                    on_frame=self._on_frame,
                    on_connected=self._on_link_connected,
                    on_disconnected=self._on_link_disconnected,
                    on_rotated=self._on_link_rotated,
                    hello_extra=self._hello_extra,
                    engine_version=get_kesoku_version(),
                )

    # ------------------------------------------------------------------ AppHost surface
    @property
    def kconfig(self) -> KesokuConfig:
        """Active Kesoku configuration."""
        return self.gateway.context.config

    @property
    def sync_db(self) -> DatabaseManager:
        """Synchronous database manager."""
        return self.gateway.context.sync_db

    @property
    def awd(self) -> str:
        """Absolute agent working directory."""
        return os.path.abspath(self.kconfig.agent_working_dir or os.getcwd())

    def _abs_workspace_path(self, value: str) -> str:
        if not os.path.isabs(value):
            value = os.path.join(self.awd, value)
        return os.path.abspath(value)

    @property
    def roles_dir(self) -> str:
        """Absolute roles directory."""
        return self._abs_workspace_path(self.kconfig.workspace.roles_dir)

    @property
    def sessions_dir(self) -> str:
        """Absolute session staging root."""
        return self._abs_workspace_path(self.kconfig.workspace.sessions_dir)

    def channel_for(self, session_id: str) -> str:
        """Return the app channel id bound to a session (one channel per session)."""
        return f"{APP_CHANNEL_PREFIX}{session_id}"

    def _staging_dir_for_sync(self, session_id: str) -> str | None:
        if not session_id or "/" in session_id or session_id.startswith("."):
            return None
        return os.path.join(self.sessions_dir, session_id)

    async def _staging_dir_for(self, session_id: str) -> str | None:
        session = await self.gateway.db.get_session(session_id)
        if session is None:
            return None
        return os.path.join(self.sessions_dir, session.workspace_name)

    async def send_raw(self, envelope: dict[str, Any]) -> bool:
        """Send a pre-built envelope over the relay link (False when offline)."""
        if self.link is None:
            return False
        try:
            return bool(await self.link.send(envelope))
        except Exception as e:
            logger.warning(f"App channel send failed ({envelope.get('type')}): {e}")
            return False

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        """Send an unsequenced event to every connected device."""
        await self.send_raw(make_envelope(event_type, payload))

    async def send_to_device(
        self,
        device_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        reply_to: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Unicast an event to one device."""
        await self.send_raw(
            make_envelope(event_type, payload, reply_to=reply_to, device_id=device_id, session_id=session_id)
        )

    async def emit_session_event(self, session_id: str, event_type: str, payload: dict[str, Any]) -> int:
        """Persist a sequenced session event, broadcast it, and return its `seq`."""
        env = await self.outbox.append(session_id, event_type, payload)
        await self.send_raw(env)
        return int(env["seq"])

    async def _emit_state_sync(self, session_id: str, payload: dict[str, Any]) -> None:
        await self.emit_session_event(session_id, "state.sync", payload)

    def active_turn_snapshot(self, session_id: str) -> dict[str, Any] | None:
        """Return a snapshot of the session's in-flight turn (timing, preview text, events), if any."""
        turn = self._active_turns.get(session_id)
        if not turn:
            return None
        elapsed_ms = max(0, int((time.monotonic() - float(turn["started_mono"])) * 1000))
        snap: dict[str, Any] = {
            "turn_id": turn["turn_id"],
            "round_id": turn["round_id"],
            "preview_text": turn["text"],
            "started_at": float(turn["started_at"]),
            "elapsed_ms": elapsed_ms,
        }
        if turn.get("thinking_ms") is not None:
            snap["thinking_ms"] = int(turn["thinking_ms"])
        if turn.get("events"):
            snap["events"] = [dict(e) for e in turn["events"]]
        return snap

    def forget_session(self, session_id: str) -> None:
        """Drop in-memory state of a deleted session."""
        self._active_turns.pop(session_id, None)
        self.state_watcher.forget(session_id)
        self._session_locks.pop(session_id, None)

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    # ------------------------------------------------------------------ lifecycle
    def _hello_extra(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        try:
            extra["revoked_device_ids"] = self.sync_db.list_revoked_app_device_ids()
        except Exception as e:
            logger.warning(f"Failed listing revoked devices for engine.hello: {e}")
            extra["revoked_device_ids"] = []
        if self._last_inbound_id:
            extra["last_inbound_id"] = self._last_inbound_id
        return extra

    async def _on_link_connected(self) -> None:
        self.pairing.reset_link_state()
        logger.info(f"App channel '{self.chatbot_id}' connected to relay")

    async def _on_link_rotated(self, reason: str) -> None:
        if reason == "status_probe":
            self.pairing.reset_link_state()
            logger.info(f"App channel '{self.chatbot_id}' rotated onto active relay instance; reset pairing sync state")

    async def _on_link_disconnected(self) -> None:
        logger.warning(f"App channel '{self.chatbot_id}' lost its relay connection; reconnecting")

    def _should_prewarm_lexical(self) -> bool:
        """Return True when proactive lexical pre-warming should run on `message.final`."""
        return not self._stopping and bool(self.app_config.lexical_prewarm) and self.requests._can_prewarm_lexical()

    def _spawn(self, coro: Awaitable[Any], name: str) -> asyncio.Task[Any]:
        task = asyncio.ensure_future(coro)
        task.set_name(name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def start(self) -> None:
        """Run the outbound subscriber, the relay link and maintenance loops until cancelled."""
        await asyncio.to_thread(self.policy.seed_defaults_sync)
        await self.outbox.prune()
        subscriber = self.spawn_subscriber_task()
        workers: list[asyncio.Task[Any]] = [subscriber]
        if self.link is not None:
            workers.append(self._spawn(self.link.run(), f"app-{self.chatbot_id}-link"))
        else:
            logger.warning(f"App channel '{self.chatbot_id}' has no relay link configured (relay_url / token)")
        workers.append(self._spawn(self._pairing_loop(), f"app-{self.chatbot_id}-pairing"))
        workers.append(self._spawn(self._maintenance_loop(), f"app-{self.chatbot_id}-maintenance"))
        try:
            await self.persona.start()
        except Exception as e:
            logger.warning(f"Persona service failed to start: {e}")
        try:
            await asyncio.gather(*workers)
        finally:
            await self.shutdown()

    async def shutdown(self) -> None:
        """Stop background work (idempotent)."""
        if self._stopping:
            return
        self._stopping = True
        try:
            await self.persona.stop()
        except Exception as e:
            logger.debug(f"Persona service stop failed: {e}")
        if self.link is not None:
            try:
                await self.link.stop()
            except Exception as e:
                logger.debug(f"Relay link stop failed: {e}")
        self.requests.cancel_prewarm()
        self._throttled_log.flush(force=True)
        for task in list(self._tasks):
            task.cancel()
        Chatbot.stop(self)

    async def _pairing_loop(self) -> None:
        while not self._stopping:
            try:
                if self.link is not None and self.link.connected:
                    await self.pairing.poll_once()
            except Exception as e:
                logger.warning(f"Pairing poll failed: {e}")
            await asyncio.sleep(PAIRING_POLL_SECONDS)

    async def run_maintenance_once(self) -> None:
        """Prune the outbox, expire proposals and revoke long-inactive devices."""
        await self.outbox.prune()
        try:
            await self.proposals.expire_due()
        except Exception as e:
            logger.warning(f"Proposal expiry failed: {e}")
        try:
            await self.pairing.revoke_inactive()
        except Exception as e:
            logger.warning(f"Inactive device revocation failed: {e}")

    async def _maintenance_loop(self) -> None:
        while not self._stopping:
            await self.run_maintenance_once()
            await asyncio.sleep(MAINTENANCE_INTERVAL_SECONDS)

    # ------------------------------------------------------------------ inbound frames
    def _build_handlers(self) -> dict[str, Callable[[RequestContext, dict[str, Any]], Awaitable[Any]]]:
        r = self.requests
        p = self.persona
        g = self.game_state
        return {
            "sync.replay": r.handle_sync_replay,
            "session.list": r.handle_session_list,
            "session.create": r.handle_session_create,
            "session.open": r.handle_session_open,
            "session.rename": r.handle_session_rename,
            "session.delete": r.handle_session_delete,
            "session.search": r.handle_session_search,
            "history.page": r.handle_history_page,
            "message.send": r.handle_message_send,
            "ui.pick": r.handle_ui_pick,
            "turn.stop": r.handle_turn_stop,
            "mode.start": r.handle_mode_start,
            "mode.stop": r.handle_mode_stop,
            "mode.prefs.set": r.handle_mode_prefs_set,
            "mode.defaults.get": r.handle_mode_defaults_get,
            "mode.defaults.set": r.handle_mode_defaults_set,
            "llm.defaults.set": r.handle_llm_defaults_set,
            "character.list": g.handle_character_list,
            "roster.update": g.handle_roster_update,
            "roster.delete": g.handle_roster_delete,
            "party.update": g.handle_party_update,
            "shop.action": g.handle_shop_action,
            "rules.update": g.handle_rules_update,
            "model.set": r.handle_model_set,
            "role.set": r.handle_role_set,
            "memory.list": r.handle_memory_list,
            "memory.get": r.handle_memory_get,
            "memory.put": r.handle_memory_put,
            "memory.pin": r.handle_memory_pin,
            "memory.proposal.list": self.proposals.handle_list,
            "memory.proposal.resolve": self.proposals.handle_resolve,
            "memory.policy.list": self.policy.handle_list,
            "memory.policy.set": self.policy.handle_set,
            "persona.list": p.handle_persona_list,
            "persona.get": p.handle_persona_get,
            "persona.upsert": p.handle_persona_upsert,
            "persona.delete": p.handle_persona_delete,
            "voice.preview": p.handle_voice_preview,
            "user_profile.get": p.handle_user_profile_get,
            "user_profile.put": p.handle_user_profile_put,
            "avatar.generate": p.handle_avatar_generate,
            "avatar.apply": p.handle_avatar_apply,
            "media.hydrate": r.handle_media_hydrate,
            "media.info": r.handle_media_info,
            "lexical.explain": r.handle_lexical_explain,
            "workspace.list": r.handle_workspace_list,
            "workspace.read": r.handle_workspace_read,
            "workspace.write": r.handle_workspace_write,
            "workspace.mkdir": r.handle_workspace_mkdir,
            "workspace.delete": r.handle_workspace_delete,
            "workspace.download": r.handle_workspace_download,
            "device.list": r.handle_device_list,
            "device.revoke": r.handle_device_revoke,
            "ping": r.handle_ping,
        }

    async def _on_frame(self, env: dict[str, Any]) -> None:
        """Entry point for every frame received from the relay (called sequentially by the link)."""
        event_type = str(env.get("type") or "")
        payload = env.get("payload") if isinstance(env.get("payload"), dict) else {}
        if event_type in ENGINE_CONTROL_TYPES:
            await self._handle_control(event_type, payload)
            return
        if event_type not in self._handlers:
            device_id = env.get("device_id")
            if isinstance(device_id, str) and device_id:
                await self.send_raw(
                    make_error("BAD_REQUEST", f"unknown request type '{event_type}'", reply_to=env.get("id"),
                               device_id=device_id)
                )
            else:
                logger.debug(f"Ignoring unexpected relay frame type '{event_type}'")
            return
        self._last_inbound_id = str(env.get("id") or "") or self._last_inbound_id
        self._spawn(self.dispatch_request(env), f"app-req-{event_type}")

    async def _handle_control(self, event_type: str, payload: dict[str, Any]) -> None:
        try:
            if event_type == "pair.redeem":
                await self.pairing.handle_redeem(payload)
            elif event_type == "pair.burned":
                await self.pairing.handle_burned(payload)
            elif event_type == "device.registered":
                await self.pairing.handle_registered(payload)
            elif event_type == "error":
                logger.warning(f"Relay reported error: {payload.get('code')}: {payload.get('message')}")
        except Exception as e:
            logger.warning(f"Failed handling relay control frame '{event_type}': {e}")

    async def dispatch_request(self, env: dict[str, Any]) -> None:
        """Authorize, run and reply to one client request envelope."""
        event_type = str(env.get("type") or "")
        req_id = str(env.get("id") or "")
        device_id = env.get("device_id")
        payload = env.get("payload") if isinstance(env.get("payload"), dict) else {}
        if not isinstance(device_id, str) or not device_id or len(device_id) > 64:
            logger.warning(f"Dropping '{event_type}' request without an authenticated device id")
            return
        try:
            device = await self.pairing.ensure_device(device_id)
        except Exception as e:
            logger.warning(f"Device lookup failed for {device_id}: {e}")
            device = None
        if device is None:
            await self.send_raw(make_error("UNAUTHORIZED", "device revoked", reply_to=req_id, device_id=device_id))
            await self.send_raw(make_envelope("device.revoked", {"device_ids": [device_id]}))
            return
        ctx = RequestContext(
            device_id=device_id,
            request_id=req_id,
            request_type=event_type,
            session_id=env.get("session_id") if isinstance(env.get("session_id"), str) else None,
            envelope=env,
        )
        handler = self._handlers[event_type]
        try:
            result = await handler(ctx, payload)
        except ProtocolError as e:
            if e.code == "NOT_FOUND" and event_type == "workspace.read":
                logger.debug("App request '%s' rejected (%s): %s", event_type, e.code, e.message)
            elif e.quiet:
                logger.info("App request '%s' rejected (%s): %s", event_type, e.code, e.message)
            else:
                logger.warning("App request '%s' rejected (%s): %s", event_type, e.code, e.message)
            await self.send_raw(
                make_error(e.code, e.message, reply_to=req_id, device_id=device_id, details=e.details)
            )
            return
        except TimeoutError as e:
            # Expected under relay / engine stalls: log one line (no traceback rendering on the event loop). Only
            # existing wire error codes are used (relay / clients validate them).
            self._throttled_log.warning(
                event_type,
                "timeouts",
                f"App request '{event_type}' timed out: {str(e) or 'no reply'}",
            )
            await self.send_raw(make_error("INTERNAL", "request timed out", reply_to=req_id, device_id=device_id))
            return
        except ConnectionError as e:
            self._throttled_log.warning(
                event_type,
                "connection errors",
                f"App request '{event_type}' failed, relay link unavailable: {str(e) or type(e).__name__}",
            )
            await self.send_raw(
                make_error("ENGINE_OFFLINE", "relay link is not connected", reply_to=req_id, device_id=device_id)
            )
            return
        except Exception as e:
            logger.error(f"App request '{event_type}' failed: {e}", exc_info=True)
            await self.send_raw(make_error("INTERNAL", "internal error", reply_to=req_id, device_id=device_id))
            return
        if result is None:
            return
        if isinstance(result, Reply):
            reply_type, reply_payload, sid = result.type, result.payload, result.session_id
        else:
            reply_type, reply_payload = reply_type_for(event_type), result
            sid = reply_payload.get("session_id") if isinstance(reply_payload.get("session_id"), str) else None
        await self.send_to_device(device_id, reply_type, reply_payload, reply_to=req_id, session_id=sid)

    # ------------------------------------------------------------------ inbound messages
    async def ingest_app_message(
        self,
        *,
        session_id: str,
        device_id: str,
        client_msg_id: str,
        text: str,
        attachments: list[Any],
        llm_override: dict[str, Any] | None,
        extra_metadata: dict[str, Any] | None = None,
        mode_hint: str | None = None,
    ) -> dict[str, Any]:
        """Persist a user message from a device, echo it as `message.user`, and hand it to the agent.

        Cross-channel sessions (originating on another chatbot) get an additional `app` binding without
        touching the original binding, and the message carries the generic plain-chat fallback metadata.

        Returns:
            The `message.ack` payload `{client_msg_id, message_id, seq}`.
        """
        key = (session_id, client_msg_id)
        cached = self._client_msgs.get(key)
        if cached is not None:
            return {**cached, "duplicate": True}
        async with self._session_lock(session_id):
            cached = self._client_msgs.get(key)
            if cached is not None:
                return {**cached, "duplicate": True}
            session = await self.gateway.db.get_session(session_id)
            if session is None:
                raise ProtocolError("NOT_FOUND", "session not found")
            channel_id = self.channel_for(session_id)
            bindings = await asyncio.to_thread(self.sync_db.list_channel_bindings, session_id)
            other_channels = [b[0] for b in bindings if b[0] != self.chatbot_id]
            prefs = await asyncio.to_thread(self.sync_db.get_app_session_prefs, session_id) or {}
            origin = prefs.get("origin_channel") or (other_channels[0] if other_channels else self.chatbot_id)
            cross_channel = origin != self.chatbot_id
            if cross_channel and await self._session_turn_in_progress(session_id):
                recent = await asyncio.to_thread(self.sync_db.get_messages_page, session_id, None, 10, True)
                last_user = next((m for m in reversed(recent) if m.role == MessageRole.USER), None)
                if last_user is None or last_user.chatbot_id != self.chatbot_id:
                    raise ProtocolError("TURN_BUSY", "a turn is in progress on the original channel")
            if not any(b == (self.chatbot_id, channel_id) for b in bindings):
                await asyncio.to_thread(self.sync_db.bind_channel_session_if_absent, self.chatbot_id, channel_id,
                                        session_id)
            if not prefs:
                await asyncio.to_thread(
                    self.sync_db.upsert_app_session_prefs,
                    session_id,
                    origin_channel=origin,
                    created_by_device=device_id if not cross_channel else None,
                )

            saved = await self._download_attachments(session, attachments)
            device = await asyncio.to_thread(self.sync_db.get_app_device, device_id)
            sender_name = (device or {}).get("name") or device_id
            llm_text = text
            pending_mode = prefs.get("pending_mode")
            if isinstance(pending_mode, str) and pending_mode and not cross_channel:
                await asyncio.to_thread(self.sync_db.upsert_app_session_prefs, session_id, pending_mode=None)
                if mode_hint is None and pending_mode != "chat":
                    pmode = self.app_config.get_mode(pending_mode)
                    if pmode is not None:
                        mode_hint = pending_mode
                        launch_prompt = pmode.launch_prompt
                        if pending_mode == "translator":
                            launch_prompt = await self._translator_launch_prompt(session_id) or launch_prompt
                        if launch_prompt:
                            llm_text = (
                                f"{launch_prompt}\n\n{text}".strip()
                                if text.strip() and launch_prompt not in text
                                else (text.strip() or launch_prompt)
                            )
            if (
                not text.strip()
                and not cross_channel
                and any((a.mime_type or "").lower().startswith("audio/") for a, _, _ in saved)
            ):
                # Pure-audio turns in translator mode keep the user's bubble clean (`display_text == text`)
                # while instructing the LLM to transcribe `source` and translate into `target`.
                eff_mode = (
                    mode_hint
                    or (pending_mode if isinstance(pending_mode, str) and pending_mode else None)
                    or await asyncio.to_thread(self.policy.current_mode, session_id)
                )
                if eff_mode == "translator":
                    llm_text = (
                        f"{llm_text.strip()}\n\n{TRANSLATOR_PURE_AUDIO_PROMPT}"
                        if llm_text.strip()
                        else TRANSLATOR_PURE_AUDIO_PROMPT
                    )
            pending_events = await asyncio.to_thread(self.sync_db.pop_pending_session_events, session_id)
            metadata: dict[str, Any] = {
                **(extra_metadata or {}),
                "client_msg_id": client_msg_id,
                "device_id": device_id,
                "sender_name": sender_name,
                "display_text": text,
                "attachments": [a.model_dump() | {"object": o, "bytes": n} for a, o, n in saved],
            }
            if pending_events:
                metadata["client_events"] = pending_events
            eff_override = llm_override if llm_override is not None else prefs.get("llm_override")
            if eff_override is None:
                await self.requests.ensure_llm_defaults_loaded()
                eff_mode_for_llm = (
                    "chat"
                    if cross_channel
                    else (
                        mode_hint
                        or (pending_mode if isinstance(pending_mode, str) and pending_mode else None)
                        or await asyncio.to_thread(self.policy.current_mode, session_id)
                    )
                )
                eff_override = self.requests.mode_default_llms().get(str(eff_mode_for_llm or ""))
                if eff_override is None:
                    eff_override = self.requests.stored_default_llm_override()
            if eff_override:
                metadata["llm_override"] = eff_override
            if prefs.get("mode_prefs"):
                metadata["mode_prefs"] = prefs["mode_prefs"]
            if mode_hint:
                metadata["mode_hint"] = mode_hint
            if cross_channel:
                metadata["origin_channel"] = origin
                metadata.setdefault("mode_hint", "chat")
                metadata["ignore_context_globs"] = list(CROSS_CHANNEL_IGNORE_GLOBS)
            # The reply channel is a server-side mode setting: never trust a client-supplied key, and stamp it
            # only from the mode resolved here for the session. (On user rows the key is a bool switch; on
            # assistant TEXT rows the turn executor records the outcome "found" / "missing" / "found_off".)
            metadata.pop("reply_channel", None)
            rc_mode_id = metadata.get("mode_hint") or await asyncio.to_thread(self.policy.current_mode, session_id)
            rc_mode = self.app_config.get_mode(rc_mode_id) if isinstance(rc_mode_id, str) else None
            if rc_mode is not None and rc_mode.reply_channel:
                metadata["reply_channel"] = True

            content = self._format_inbound_content_parts(llm_text, [a for a, _, _ in saved])
            msg = Message(
                session_id=session_id,
                chatbot_id=self.chatbot_id,
                channel_id=channel_id,
                sender=device_id,
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content=content,
                timestamp=time.time(),
                status=MessageStatus.PENDING_AGENT,
                metadata=metadata,
            )
            user_event_payload: dict[str, Any] = {
                "message_id": msg.id,
                "client_msg_id": client_msg_id,
                "text": text,
                "attachments": [
                    {"ref": a.path, "mime": a.mime_type, "filename": a.filename, "object": o, "bytes": n}
                    for a, o, n in saved
                ],
                "ts": msg.timestamp,
                "sender": {"kind": "user", "id": device_id, "name": sender_name, "device_id": device_id},
            }
            user_event_payload.update(extract_user_pick_fields(metadata))
            seq = await self.emit_session_event(
                session_id,
                "message.user",
                user_event_payload,
            )
            msg.metadata["app_seq"] = seq
            # Register the turn as in-flight right away so every device (and snapshots / resumes) can show a
            # typing indicator before the first token arrives (also when streaming is disabled).
            self._active_turns[session_id] = self._make_active_turn(msg.id, started_at=float(msg.timestamp))
            await self.send_raw(
                make_envelope("stream.clear", {"turn_id": msg.id, "round_id": 0}, session_id=session_id)
            )
            await self.gateway.db.update_session_updated_at(session_id, float(msg.timestamp))
            if not cross_channel:
                role = session.role_name or self.app_config.default_role
                await self.gateway.db.update_session_system_prompt(
                    session_id, build_sys_prompt(session=session, role=role)
                )
            await self.gateway.post(msg)
            ack = {"client_msg_id": client_msg_id, "message_id": msg.id, "seq": seq, "session_id": session_id}
            self._client_msgs[key] = ack
            while len(self._client_msgs) > CLIENT_MSG_CACHE_MAX:
                self._client_msgs.popitem(last=False)
            return ack

    def _format_inbound_content_parts(self, text: str, attachments: list[InboundMessageAttachment]) -> str:
        from kesoku.gateway.chatbot.base import InboundMessageDTO

        return self._format_inbound_content(
            InboundMessageDTO(sender_id="app", channel_id="app", text=text, attachments=attachments)
        )

    async def _download_attachments(
        self, session: Any, attachments: list[Any]
    ) -> list[tuple[InboundMessageAttachment, str, int]]:
        """Fetch client-uploaded objects into the session staging dir (validated object names and sizes)."""
        saved: list[tuple[InboundMessageAttachment, str, int]] = []
        for raw in attachments:
            if not isinstance(raw, dict):
                raise ProtocolError("BAD_REQUEST", "attachment must be an object")
            obj = raw.get("object")
            if not isinstance(obj, str) or not SESSION_MEDIA_OBJECT_RE.match(obj):
                raise ProtocolError("BAD_REQUEST", "invalid attachment object")
            if not obj.startswith(f"media/{session.id}/"):
                raise ProtocolError("BAD_REQUEST", "attachment does not belong to this session")
            declared = raw.get("bytes")
            if isinstance(declared, (int, float)) and declared > LIMITS["MESSAGE_MEDIA_MAX_BYTES"]:
                raise ProtocolError("BAD_REQUEST", "attachment too large")
            mime = raw.get("mime") if isinstance(raw.get("mime"), str) else "application/octet-stream"
            filename = raw.get("filename") if isinstance(raw.get("filename"), str) else os.path.basename(obj)
            try:
                data, _ = await self.media.fetch_object(obj, LIMITS["MESSAGE_MEDIA_MAX_BYTES"])
            except ProtocolError:
                raise
            except Exception as e:
                logger.warning(f"Failed fetching attachment {obj}: {e}")
                raise ProtocolError("BAD_REQUEST", "attachment could not be fetched") from e
            info = await self.attachment_manager.save_attachment(
                filename=self.sanitize_filename(filename[:120]) or "attachment",
                workspace_name=session.workspace_name,
                data=data,
                collision_id=obj.rsplit("/", 1)[-1][:8],
            )
            saved.append((InboundMessageAttachment(path=info["path"], mime_type=mime[:100], filename=filename[:200]),
                          obj, len(data)))
        return saved

    # ------------------------------------------------------------------ modes / roles
    async def prepare_mode(
        self, session_id: str, mode_id: str, prefs: dict[str, Any] | None = None
    ) -> None:
        """Record a pending mode (and its prefs / LLM override) on `session_id` without triggering an LLM turn.

        The mode's `launch_prompt` is attached automatically when the user sends their first message in the session.
        """
        mode = self.app_config.get_mode(mode_id)
        if mode is None:
            raise ProtocolError("BAD_REQUEST", "unknown mode")
        seed_prefs = await self.requests.resolve_mode_seed_prefs(session_id, mode_id, prefs)
        if seed_prefs:
            await self.requests.apply_mode_prefs(session_id, seed_prefs)
        if mode_id == "translator":
            await self._translator_launch_prompt(session_id)
        fields: dict[str, Any] = {"pending_mode": mode_id if mode_id != "chat" else None}
        await asyncio.to_thread(self.sync_db.upsert_app_session_prefs, session_id, **fields)

    async def start_mode(
        self,
        session_id: str,
        mode_id: str,
        device_id: str,
        prefs: dict[str, Any] | None = None,
        *,
        defer: bool = False,
        llm_override: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Inject the configured mode launch prompt as a user message (or defer until the first user message).

        Args:
            session_id: Target session.
            mode_id: Configured mode id.
            device_id: Requesting device.
            prefs: Optional `mode.start{prefs}` merged (validated) into the stored session `mode_prefs` first.
            defer: When True, record `pending_mode` without sending a standalone message turn.
            llm_override: Optional caller-supplied LLM override that takes precedence over `mode.llm_override`.
        """
        mode = self.app_config.get_mode(mode_id)
        if mode is None:
            raise ProtocolError("BAD_REQUEST", "unknown mode")
        if defer:
            await self.prepare_mode(session_id, mode_id, prefs)
            await self.emit_session_event(
                session_id,
                "session.updated",
                {"session_id": session_id, "mode_id": mode_id, "updated_at": time.time()},
            )
            return {"deferred": True}
        seed_prefs = await self.requests.resolve_mode_seed_prefs(session_id, mode_id, prefs)
        if seed_prefs:
            await self.requests.apply_mode_prefs(session_id, seed_prefs)
        current = await asyncio.to_thread(self.policy.current_mode, session_id)
        if not mode.launch_prompt:
            if current != mode_id and current != "chat":
                return await self.stop_mode(session_id, device_id, None)
            stored = await asyncio.to_thread(self.sync_db.get_app_session_prefs, session_id) or {}
            if stored.get("pending_mode"):
                await asyncio.to_thread(self.sync_db.upsert_app_session_prefs, session_id, pending_mode=None)
            return None
        if current != mode_id:
            await self._notify_mode_exit(session_id, current)
        stored = await asyncio.to_thread(self.sync_db.get_app_session_prefs, session_id) or {}
        fields: dict[str, Any] = {}
        if stored.get("pending_mode"):
            fields["pending_mode"] = None
        if llm_override is not None:
            fields["llm_override"] = llm_override
        if fields:
            await asyncio.to_thread(self.sync_db.upsert_app_session_prefs, session_id, **fields)
        launch_prompt = mode.launch_prompt
        if mode_id == "translator":
            launch_prompt = await self._translator_launch_prompt(session_id) or launch_prompt
        return await self.ingest_app_message(
            session_id=session_id,
            device_id=device_id,
            client_msg_id=f"mode-{mode_id}-{int(time.time() * 1000)}",
            text=launch_prompt,
            attachments=[],
            llm_override=llm_override,
            mode_hint=mode_id,
        )

    async def _translator_launch_prompt(self, session_id: str) -> str | None:
        """Build the translator launch prompt from the session's native / foreign language prefs (None = default).

        Also mirrors the prefs into staging (`05-app-prefs.md`, `game/translator.json`) before launch so the game
        rules see the same language pair as the prompt.
        """
        stored = (await asyncio.to_thread(self.sync_db.get_app_session_prefs, session_id) or {}).get("mode_prefs")
        prefs: dict[str, Any] = stored if isinstance(stored, dict) else {}

        def _s(key: str) -> str:
            value = prefs.get(key)
            return value.strip() if isinstance(value, str) else ""

        native, src, dst = _s("native_lang"), _s("src_lang"), _s("dst_lang")
        if not native and not (src or dst):
            return None
        native = native or "zh-CN"
        foreign_raw = prefs.get("foreign_langs")
        if isinstance(foreign_raw, str):
            foreign_raw = foreign_raw.split(",")
        foreigns = [
            f.strip() for f in (foreign_raw if isinstance(foreign_raw, list) else [])
            if isinstance(f, str) and f.strip() and f.strip().lower() != native.lower()
        ]
        pair_foreign = [x for x in (src, dst) if x and x.lower() != native.lower()]
        if len(pair_foreign) == 2:
            pair = f"母语 {native}，当前外语对 {pair_foreign[0]} ⇄ {pair_foreign[1]}"
        else:
            fallback = [x for x in ("ja", "en") if x != native.lower()]
            pair = f"母语 {native} ⇄ 常用外语 {(pair_foreign or foreigns or fallback)[0]}"
        extra = f"（常用外语：{'、'.join(foreigns)}）" if len(foreigns) > 1 else ""
        await self.requests._sync_mode_prefs_to_staging(session_id, prefs)
        return f"进入通用极速翻译模式：{pair}{extra}，零寒暄。"

    async def stop_mode(
        self, session_id: str, device_id: str, instance_id: str | None, *, defer: bool = False
    ) -> dict[str, Any] | None:
        """Inject the stop prompt of the session's current mode (or clear `pending_mode` when deferred)."""
        if defer:
            await self.prepare_mode(session_id, "chat", None)
            await self.emit_session_event(
                session_id,
                "session.updated",
                {"session_id": session_id, "mode_id": "chat", "updated_at": time.time()},
            )
            return {"deferred": True, "mode_id": "chat"}
        current = await asyncio.to_thread(self.policy.current_mode, session_id)
        await self._notify_mode_exit(session_id, current)
        mode = self.app_config.get_mode(current)
        text = (mode.stop_prompt if mode and mode.stop_prompt else None) or self.app_config.mode_stop_prompt
        if instance_id:
            text = f"{text} ({instance_id})"
        prefs = await asyncio.to_thread(self.sync_db.get_app_session_prefs, session_id) or {}
        fields: dict[str, Any] = {}
        if prefs.get("pending_mode"):
            fields["pending_mode"] = None
        if fields:
            await asyncio.to_thread(self.sync_db.upsert_app_session_prefs, session_id, **fields)
        return await self.ingest_app_message(
            session_id=session_id,
            device_id=device_id,
            client_msg_id=f"mode-stop-{int(time.time() * 1000)}",
            text=text,
            attachments=[],
            llm_override=None,
            mode_hint="chat",
        )

    async def _notify_mode_exit(self, session_id: str, previous_mode: str | None) -> None:
        """Extract the finished lesson/game once (T2 `mode_exit`) when leaving a non-chat interactive mode."""
        if not previous_mode or previous_mode == "chat":
            return
        consolidator = getattr(self.gateway.context, "memory_consolidator", None)
        if consolidator is None or not hasattr(consolidator, "notify_close"):
            return
        try:
            await consolidator.notify_close(session_id, reason="mode_exit")
        except Exception as e:
            logger.warning(f"Failed to notify memory consolidator on mode exit ({previous_mode}): {e}")

    async def set_session_role(self, session_id: str, role: str) -> None:
        """Rebind a session's persona in place (one session per app channel)."""
        agent = self.gateway.agent
        if agent is not None:
            await agent.stop_session_worker(session_id, immediate=True)
        session = await self.gateway.db.get_session(session_id)
        old_role = session.role_name if session else None
        consolidator = getattr(self.gateway.context, "memory_consolidator", None)
        if consolidator is not None and hasattr(consolidator, "notify_close") and old_role and old_role != role:
            try:
                await consolidator.notify_close(session_id, role=old_role, reason="role_switch")
            except Exception as e:
                logger.warning(f"Failed to notify memory consolidator on role switch: {e}")
        await self.gateway.db.set_channel_role(self.chatbot_id, self.channel_for(session_id), role)
        await asyncio.to_thread(self.sync_db.update_session_role, session_id, role)
        session = await self.gateway.db.get_session(session_id)
        if session is not None:
            await self.gateway.db.update_session_system_prompt(session_id, build_sys_prompt(session=session, role=role))

    # ------------------------------------------------------------------ streaming
    def _turn_finalized(self, turn_id: str) -> bool:
        return turn_id in self._finalized_turns

    def _mark_finalized(self, session_id: str, turn_id: str) -> None:
        self._finalized_turns[turn_id] = None
        while len(self._finalized_turns) > FINALIZED_TURNS_MAX:
            self._finalized_turns.popitem(last=False)
        # Always clear: a self-healing retry finalizes under a different turn id than the one registered.
        self._active_turns.pop(session_id, None)

    @staticmethod
    def _make_active_turn(turn_id: str, *, started_at: float | None = None) -> dict[str, Any]:
        return {
            "turn_id": turn_id,
            "round_id": 0,
            "text": "",
            "started_at": float(started_at) if started_at is not None else time.time(),
            "started_mono": time.monotonic(),
            "thinking_ms": None,
            "events": [],
        }

    def _record_active_turn_event(self, session_id: str, turn_id: str, payload: dict[str, Any]) -> None:
        active = self._active_turns.get(session_id)
        if active is None or active.get("turn_id") != turn_id:
            return
        events: list[dict[str, Any]] = active.setdefault("events", [])
        entry = dict(payload)
        if isinstance(entry.get("body"), str) and len(entry["body"]) > ACTIVE_TURN_EVENT_BODY_MAX_CHARS:
            entry["body"] = entry["body"][:ACTIVE_TURN_EVENT_BODY_MAX_CHARS]
        msg_id = entry.get("message_id")
        kind = entry.get("kind")
        if msg_id:
            for i, existing in enumerate(events):
                if existing.get("message_id") == msg_id and existing.get("kind") == kind:
                    events[i] = entry
                    return
        events.append(entry)
        if len(events) > ACTIVE_TURN_EVENTS_MAX:
            del events[:-ACTIVE_TURN_EVENTS_MAX]

    def _ensure_active_turn(self, session_id: str, turn_id: str) -> None:
        if not self._turn_finalized(turn_id) and session_id not in self._active_turns:
            self._active_turns[session_id] = self._make_active_turn(turn_id)

    async def _on_stream(self, channel_id: str, session_id: str, turn_id: str, text: str | None) -> None:
        """Convert cumulative preview updates into `stream.delta` / `stream.clear` (unsequenced)."""
        if self._turn_finalized(turn_id):
            return
        active = self._active_turns.get(session_id)
        if active is None or active["turn_id"] != turn_id:
            active = self._make_active_turn(turn_id)
            self._active_turns[session_id] = active
        if text is None:
            await self.send_raw(
                make_envelope(
                    "stream.clear", {"turn_id": turn_id, "round_id": active["round_id"]}, session_id=session_id
                )
            )
            active["round_id"] += 1
            active["text"] = ""
            active["thinking_ms"] = None
            return
        prev = active["text"]
        if text.startswith(prev):
            offset, delta = len(prev), text[len(prev):]
        else:
            offset, delta = 0, text
        active["text"] = text
        if text.strip() and active.get("thinking_ms") is None:
            active["thinking_ms"] = max(0, int((time.monotonic() - float(active["started_mono"])) * 1000))
        if not delta and offset:
            return
        payload: dict[str, Any] = {
            "turn_id": turn_id,
            "round_id": active["round_id"],
            "offset": offset,
            "delta": delta,
            "phase": "text",
        }
        if active.get("thinking_ms") is not None:
            payload["thinking_ms"] = int(active["thinking_ms"])
        await self.send_raw(make_envelope("stream.delta", payload, session_id=session_id))

    # ------------------------------------------------------------------ outbound messages
    def supports_intermediate_messages(self) -> bool:
        """Thoughts / tool calls are rendered as `turn.event`."""
        return True

    def get_max_text_length(self) -> int:
        """App finals are sent whole (no chunking)."""
        return 10**6

    async def handle_message(self, message: Message) -> None:
        """Process one outgoing gateway message for this channel."""
        await self.render_outgoing_message(message)

    async def render_outgoing_message(self, message: Message) -> None:
        """Map gateway messages to `turn.event` / `message.final` / `media.*` events."""
        try:
            if message.type == MessageType.SESSION_RENAME:
                await self._emit_session_rename(message)
                await self.gateway.db.update_message_status(message.id, MessageStatus.DELIVERED)
                return
            if self.is_intermediate_message(message):
                await self._emit_turn_event(message)
                await self.gateway.db.update_message_status(message.id, MessageStatus.DELIVERED)
                return
            if message.role == MessageRole.TOOL and message.type != MessageType.TOOL_CALL:
                await self._emit_tool_result(message)
                await self.gateway.db.update_message_status(message.id, MessageStatus.DELIVERED)
                await self.state_watcher.scan(message.session_id)
                return
            await self._deliver_final(message)
            await self.gateway.db.update_message_status(message.id, MessageStatus.DELIVERED)
            await self.on_message_delivered(message)
        except DeliveryAbortedError as e:
            # Self-healing retry is already in flight: hide the broken attempt instead of failing delivery.
            logger.info(f"App delivery aborted for message {message.id}: {e}")
            await self.gateway.db.update_message_status(message.id, MessageStatus.ERROR)
        except Exception as e:
            logger.error(f"App delivery failed for message {message.id}: {e}", exc_info=True)
            self._active_turns.pop(message.session_id, None)
            await self.on_message_delivery_failed(message, e)

    async def on_message_delivered(self, message: Message) -> None:
        """Scan staging state after each delivered final message."""
        await self.state_watcher.scan(message.session_id)

    async def _emit_session_rename(self, message: Message) -> None:
        """Announce an automatic session title as a sequenced `session.updated` event."""
        session = await self.gateway.db.get_session(message.session_id)
        payload: dict[str, Any] = {
            "session_id": message.session_id,
            "title": (message.content or "").strip() or (session.title if session else ""),
            "updated_at": float(message.timestamp),
        }
        if session is not None and session.role_name:
            payload["role"] = session.role_name
        await self.emit_session_event(message.session_id, "session.updated", payload)

    def _turn_id_of(self, message: Message) -> str:
        if message.role == MessageRole.TOOL and message.type != MessageType.TOOL_CALL and message.parent_id:
            info = self._tool_calls.get(message.parent_id)
            if info is not None:
                return str(info["turn_id"])
        return str(message.parent_id or message.id)

    async def _emit_turn_event(self, message: Message) -> None:
        meta = message.metadata or {}
        body = message.content or ""
        if message.type == MessageType.THOUGHT:
            kind, title, status = "thought", (body.strip().splitlines() or [""])[0][:80], None
        elif message.type == MessageType.TOOL_CALL:
            kind, title, status = "tool_call", str(meta.get("tool_name") or message.sender or "tool"), "running"
            self._tool_calls[message.id] = {
                "turn_id": message.parent_id or message.id,
                "title": title,
                "started": time.monotonic(),
            }
            while len(self._tool_calls) > 1024:
                self._tool_calls.pop(next(iter(self._tool_calls)))
        else:
            kind, title, status = "system", (body.strip().splitlines() or [""])[0][:80], None
        turn_id = self._turn_id_of(message)
        self._ensure_active_turn(message.session_id, turn_id)
        if message.type == MessageType.TOOL_CALL:
            active = self._active_turns.get(message.session_id)
            if active is not None and active.get("turn_id") == turn_id:
                active["thinking_ms"] = None
        payload: dict[str, Any] = {
            "turn_id": turn_id,
            "kind": kind,
            "message_id": message.id,
            "title": title,
            "body": body[:TURN_EVENT_BODY_MAX_CHARS],
            "ts": float(message.timestamp),
        }
        if status:
            payload["status"] = status
        self._record_active_turn_event(message.session_id, turn_id, payload)
        await self.emit_session_event(message.session_id, "turn.event", payload)

    async def _emit_tool_result(self, message: Message) -> None:
        meta = message.metadata or {}
        info = self._tool_calls.get(message.parent_id or "") or {}
        turn_id = self._turn_id_of(message)
        self._ensure_active_turn(message.session_id, turn_id)
        payload: dict[str, Any] = {
            "turn_id": turn_id,
            "kind": "tool_result",
            "message_id": message.id,
            "tool_call_message_id": message.parent_id,
            "title": str(meta.get("tool_name") or info.get("title") or message.sender or "tool"),
            "body": (message.content or "")[:TURN_EVENT_BODY_MAX_CHARS],
            "status": "error" if meta.get("tool_error") else "ok",
            "ts": float(message.timestamp),
        }
        if info.get("started") is not None:
            payload["elapsed_ms"] = int((time.monotonic() - float(info["started"])) * 1000)
        self._record_active_turn_event(message.session_id, turn_id, payload)
        await self.emit_session_event(message.session_id, "turn.event", payload)

    async def _deliver_final(self, message: Message) -> None:
        segments = parse_message_content(message.content or "", rich_blocks=True)
        session = await self.gateway.db.get_session(message.session_id)
        staging_dir: str | None = None
        if session is not None and session.workspace_name:
            cand = os.path.join(self.sessions_dir, session.workspace_name)
            if realpath_within(self.sessions_dir, cand):
                staging_dir = cand
        wire, jobs = to_wire_segments(
            segments,
            message_id=message.id,
            live=True,
            workspace_dir=str(self.awd),
            staging_dir=staging_dir,
        )
        turn_id = str(message.parent_id or message.id)
        role_id = (session.role_name if session else None) or self.app_config.default_role
        sender: dict[str, Any] = {"kind": "assistant", "name": message.sender, "role_id": role_id}
        if message.sender != "Notification":
            display_name = await self._role_display_name(role_id)
            if display_name:
                sender["display_name"] = display_name
        payload: dict[str, Any] = {
            "message_id": message.id,
            "turn_id": turn_id,
            "segments": wire,
            "raw_markdown": message.content or "",
            "ts": float(message.timestamp),
            "sender": sender,
        }
        await self._preflight_self_healing(message, jobs)
        if self.supports_deferred_media and jobs:
            # Announce still-generating attachments BEFORE `message.final`, so clients never render a placeholder
            # without store state (which used to flash "failed" before "generating").
            await self._announce_pending_media_jobs(message, jobs, wire)
        if message.sender != "Notification":
            active = self._active_turns.get(message.session_id)
            if active is not None and (
                active.get("turn_id") == turn_id or await self._is_self_healing_retry(message)
            ):
                thinking_ms = active.get("thinking_ms")
                if thinking_ms is None:
                    thinking_ms = max(0, int((time.monotonic() - float(active["started_mono"])) * 1000))
                payload["thinking_ms"] = int(thinking_ms)
        await self.emit_session_event(message.session_id, "message.final", payload)
        if message.sender != "Notification" and self._should_prewarm_lexical():
            jp_sentences = extract_japanese_sentences_from_segments(wire)
            if jp_sentences:
                self._spawn(
                    self.requests.prewarm_lexical_sentences(jp_sentences),
                    f"app-{self.chatbot_id}-lex-prewarm",
                )
        final_ts = max(float(session.updated_at) if session else 0.0, float(message.timestamp))
        await self.gateway.db.update_session_updated_at(message.session_id, final_ts)
        if message.sender != "Notification":
            self._mark_finalized(message.session_id, turn_id)
        for job in jobs:
            await self._deliver_media_job(message, job)

    async def _announce_pending_media_jobs(
        self, message: Message, jobs: list[MediaJob], wire: list[dict[str, Any]]
    ) -> None:
        """Emit `media.pending` for every job whose deferred sidecar is still generating and flag its wire segment.

        Runs strictly before `message.final`, regardless of job order, so a slow upload of an earlier ready job never
        delays the pending announcement of a later one. Jobs announced here skip the duplicate `media.pending` that
        `send_deferred_placeholder` would otherwise emit when deferred tracking starts.
        """
        by_pid: dict[str, dict[str, Any]] = {}
        for seg in wire:
            stype = seg.get("type")
            if stype in ("file", "voice") and seg.get("placeholder_id"):
                by_pid[str(seg["placeholder_id"])] = seg
            elif stype == "bilingual" and isinstance(seg.get("voice"), dict) and seg["voice"].get("placeholder_id"):
                by_pid[str(seg["voice"]["placeholder_id"])] = seg["voice"]
        for job in jobs:
            try:
                deferred = await self._resolve_deferred(job.ref, message.session_id)
            except Exception as e:  # noqa: BLE001 - announcement is best effort; delivery re-inspects the sidecar
                logger.debug(f"Pending pre-announcement check failed for {job.ref}: {e}")
                continue
            if deferred is None or deferred[0] != "pending":
                continue
            await self.emit_session_event(
                message.session_id,
                "media.pending",
                {
                    "placeholder_id": job.placeholder_id,
                    "message_id": message.id,
                    "kind": "voice" if job.kind == "voice" else "file",
                    "label": os.path.basename(job.ref),
                    "ref": job.ref,
                },
            )
            job.pending_announced = True
            seg = by_pid.get(job.placeholder_id)
            if seg is not None:
                seg["pending"] = True
                seg.pop("rev", None)

    async def _standard_media_available(self, message: Message, ref: str) -> tuple[bool, str]:
        """Return `(available, resolved_path)` via the base delivery path: a ready file or any deferred sidecar."""
        if self.supports_deferred_media:
            try:
                if await self._resolve_deferred(ref, message.session_id) is not None:
                    return True, ref
            except Exception as e:  # noqa: BLE001 - fall back to plain path resolution
                logger.debug(f"Deferred pre-flight check failed for {ref}: {e}")
        resolved = await self.resolve_outbound_path(ref, message.session_id)
        return bool(resolved) and await asyncio.to_thread(os.path.isfile, resolved), resolved

    async def _hydrated_media_path(self, message: Message, ref: str) -> str | None:
        """Resolve `ref` through the jailed `media.hydrate` roots (`pkmn/` artwork, roles, characters, games...)."""
        try:
            staging = await self._staging_dir_for(message.session_id)
            if staging:
                return await asyncio.to_thread(self.requests._resolve_hydrate_candidate, staging, ref)
            return await asyncio.to_thread(self.requests._resolve_local_ref, ref, None)
        except Exception as e:  # noqa: BLE001 - hydration lookup is best effort
            logger.debug(f"Hydration lookup failed for {ref}: {e}")
            return None

    async def _media_job_available(self, message: Message, job: MediaJob) -> tuple[bool, str]:
        """Return `(available, resolved_path)`: base delivery can send it, or the client-side hydrator can."""
        available, resolved = await self._standard_media_available(message, job.ref)
        if available:
            return True, resolved
        hydrated = await self._hydrated_media_path(message, job.ref)
        return (True, hydrated) if hydrated else (False, resolved)

    async def _preflight_self_healing(self, message: Message, jobs: list[MediaJob]) -> None:
        """Abort a first-attempt final whose media refs are missing on disk BEFORE `message.final` is emitted.

        Otherwise the broken reply reaches the client and the self-healing retry renders as a duplicate bubble.

        Raises:
            DeliveryAbortedError: When a referenced attachment is missing and self-healing was injected.
        """
        if not jobs or await self._is_self_healing_retry(message):
            return
        for job in jobs:
            available, resolved = await self._media_job_available(message, job)
            if available:
                continue
            logger.info(f"Pre-flight: attachment '[{job.kind}: {job.ref}]' missing; initiating self-healing.")
            await self._on_stream(message.channel_id, message.session_id, str(message.parent_id or message.id), None)
            await self._inject_self_healing_notification(
                {"type": job.kind, "path": job.ref}, job.ref, resolved, message, FileNotFoundError(job.ref)
            )
            raise DeliveryAbortedError(f"Self-healing initiated for failed attachment: {job.ref}")

    async def _role_display_name(self, role_id: str | None) -> str | None:
        """Return the persona display name for `role_id` (None when unknown or unreadable)."""
        if not role_id:
            return None
        try:
            summary = await asyncio.to_thread(self.persona.registry.get, role_id)
        except Exception as e:  # noqa: BLE001 - a broken role.json must never block delivery
            logger.debug(f"Persona lookup failed for role {role_id}: {e}")
            return None
        name = (summary or {}).get("display_name")
        return name if isinstance(name, str) and name.strip() else None

    async def _deliver_media_job(self, message: Message, job: MediaJob) -> None:
        token = _CURRENT_MEDIA.set(job)
        try:
            available, _ = await self._standard_media_available(message, job.ref)
            hydrated = None if available else await self._hydrated_media_path(message, job.ref)
            if hydrated:
                # Only resolvable via hydration roots (e.g. `pkmn/0987.webp`): upload directly, never self-heal.
                kind = "voice" if job.kind == "voice" else "file"
                await self._upload_and_announce(message, hydrated, kind, job.placeholder_id, job.ref)
                return
            await self._attempt_send_attachment({"type": job.kind, "path": job.ref}, message)
        except DeliveryAbortedError as e:
            await self._emit_media_failed(message, job.placeholder_id, str(e), ref=job.ref)
        except Exception as e:
            logger.warning(f"Media delivery failed for {job.ref}: {e}")
            await self._emit_media_failed(message, job.placeholder_id, str(e), ref=job.ref)
        finally:
            _CURRENT_MEDIA.reset(token)

    async def _emit_media_failed(
        self, message: Message, placeholder_id: str, reason: str, ref: str | None = None
    ) -> None:
        payload: dict[str, Any] = {
            "placeholder_id": placeholder_id,
            "message_id": message.id,
            "reason": sanitize_error_reason(reason, default="附件发送失败"),
        }
        if ref:
            payload["ref"] = ref
        await self.emit_session_event(message.session_id, "media.failed", payload)

    def _jailed_media_rev(self, path: str) -> str | None:
        """Compute `media_file_rev` only when `path` is jailed inside `awd`, `sessions_dir`, or `roles_dir`."""
        if any(os.path.isdir(r) and realpath_within(r, path) for r in (self.awd, self.sessions_dir, self.roles_dir)):
            return media_file_rev(os.path.realpath(path))
        return None

    async def _upload_and_announce(
        self, message: Message, file_path: str, kind: str, placeholder_id: str, ref: str | None
    ) -> None:
        rev_before = await asyncio.to_thread(self._jailed_media_rev, file_path) if kind != "voice" else None
        uploaded = await self.media.upload_file(file_path, purpose="message", session_id=message.session_id)
        payload: dict[str, Any] = {
            "placeholder_id": placeholder_id,
            "message_id": message.id,
            "kind": kind,
            "object": uploaded["object"],
            "url": uploaded["url"],
            "mime": uploaded.get("mime"),
            "bytes": uploaded.get("bytes"),
            "expires_at": uploaded.get("expires_at"),
            "name": os.path.basename(file_path),
        }
        if ref:
            payload["ref"] = ref
        if kind == "voice":
            duration_ms = await asyncio.to_thread(probe_audio_duration_ms, file_path)
            if duration_ms is not None:
                payload["duration_ms"] = duration_ms
        elif rev_before and not str(uploaded.get("mime") or "").startswith("audio/"):
            rev_after = await asyncio.to_thread(self._jailed_media_rev, file_path)
            if rev_after == rev_before:
                payload["rev"] = rev_before
        await self.emit_session_event(message.session_id, "media.ready", payload)

    async def send_file_segment(self, channel_id: str, file_path: str, message: Message) -> None:
        """Upload a ready file and emit `media.ready`."""
        job = _CURRENT_MEDIA.get()
        if not await asyncio.to_thread(os.path.isfile, file_path):
            raise FileNotFoundError(file_path)
        await self._upload_and_announce(
            message, file_path, "file", job.placeholder_id if job else new_placeholder_id(), job.ref if job else None
        )

    async def send_voice_segment(self, channel_id: str, file_path: str, message: Message) -> None:
        """Upload a ready voice clip and emit `media.ready{kind:"voice"}` (clients play only on tap)."""
        job = _CURRENT_MEDIA.get()
        if not await asyncio.to_thread(os.path.isfile, file_path):
            raise FileNotFoundError(file_path)
        await self._upload_and_announce(
            message, file_path, "voice", job.placeholder_id if job else new_placeholder_id(), job.ref if job else None
        )

    async def send_deferred_placeholder(
        self, channel_id: str, segment: dict[str, Any], message: Message, marker: dict[str, Any]
    ) -> Any:
        """Announce a pending deferred attachment as `media.pending`; the handle carries the placeholder id."""
        job = _CURRENT_MEDIA.get()
        placeholder_id = job.placeholder_id if job else new_placeholder_id()
        kind = "voice" if segment.get("type") == "voice" else "file"
        ref = str(segment.get("path") or "")
        handle = {"placeholder_id": placeholder_id, "kind": kind, "ref": ref}
        if job is not None and job.pending_announced:
            # Already announced ahead of `message.final`; never emit a duplicate `media.pending`.
            return handle
        payload: dict[str, Any] = {
            "placeholder_id": placeholder_id,
            "message_id": message.id,
            "kind": kind,
            "label": os.path.basename(ref),
        }
        if ref:
            payload["ref"] = ref
        await self.emit_session_event(message.session_id, "media.pending", payload)
        return handle

    def serialize_deferred_handle(self, handle: Any) -> dict[str, Any] | None:
        """Persist the placeholder handle for restart recovery."""
        return dict(handle) if isinstance(handle, dict) else None

    async def restore_deferred_handle(self, raw_handle: dict[str, Any] | None) -> Any:
        """Restore a persisted placeholder handle."""
        return dict(raw_handle) if isinstance(raw_handle, dict) else None

    async def deliver_deferred_attachment(
        self, channel_id: str, file_path: str, message: Message, handle: Any, kind: str
    ) -> None:
        """Upload a completed deferred attachment and emit `media.ready` for its placeholder."""
        placeholder_id = (handle or {}).get("placeholder_id") if isinstance(handle, dict) else None
        await self._upload_and_announce(
            message,
            file_path,
            "voice" if kind == "voice" else "file",
            placeholder_id or new_placeholder_id(),
            (handle or {}).get("ref") if isinstance(handle, dict) else None,
        )

    async def fail_deferred_attachment(
        self, handle: Any, reason: str, message: Message, segment: dict[str, Any]
    ) -> None:
        """Emit `media.failed` for a deferred attachment."""
        placeholder_id = (handle or {}).get("placeholder_id") if isinstance(handle, dict) else None
        if placeholder_id is None:
            job = _CURRENT_MEDIA.get()
            placeholder_id = job.placeholder_id if job else new_placeholder_id()
        ref = (handle or {}).get("ref") if isinstance(handle, dict) else None
        await self._emit_media_failed(message, placeholder_id, reason, ref=ref or segment.get("path"))

    async def send_text_chunks(self, channel_id: str, chunks: list[str], message: Message) -> None:
        """Out-of-band notices from the shared delivery pipeline become `turn.event{kind:"system"}`."""
        text = "\n".join(c for c in chunks if c and c.strip())
        if not text:
            return
        await self.emit_session_event(
            message.session_id,
            "turn.event",
            {
                "turn_id": str(message.parent_id or message.id),
                "kind": "system",
                "message_id": message.id,
                "title": text.splitlines()[0][:80],
                "body": text[:TURN_EVENT_BODY_MAX_CHARS],
            },
        )

    async def send_question_segment(self, *args: Any, **kwargs: Any) -> None:
        """Questions are part of `message.final` segments; nothing extra to send."""
        return None

    async def is_dm_channel(self, channel_id: str) -> bool:
        """App channels are private."""
        return True
