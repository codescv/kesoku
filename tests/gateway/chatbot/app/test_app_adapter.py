"""End-to-end tests of the app channel adapter's wire protocol (fake relay link, real SQLite + gateway)."""

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

import kesoku.config
import kesoku.gateway.chatbot.app.commands as commands_mod
import kesoku.gateway.chatbot.app.media as media_mod
from kesoku.agent.history import prepare_history_for_llm
from kesoku.agent.turn_executor import TurnExecutor
from kesoku.config import AppConfig, AppModeConfig, KesokuConfig, WorkspaceConfig
from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.context import KesokuContext
from kesoku.db import DatabaseManager, Message
from kesoku.gateway.chatbot.app.adapter import TRANSLATOR_PURE_AUDIO_PROMPT, AppChatbot
from kesoku.gateway.chatbot.app.protocol import (
    LIMITS,
    ProtocolError,
    decode_binary_frame,
    encode_binary_frame,
    make_envelope,
    new_id,
    parse_envelope,
    reply_type_for,
)
from kesoku.gateway.chatbot.app.segments import (
    MediaJob,
    media_file_rev,
    message_to_record,
    user_attachments,
    user_display_text,
)
from kesoku.gateway.chatbot.base import DeliveryAbortedError
from kesoku.gateway.gateway import Gateway


class FakeLink:
    """In-memory stand-in for `EngineLink` + relay media endpoints."""

    def __init__(self) -> None:
        self.connected = True
        self.sent: list[dict[str, Any]] = []
        self.objects: dict[str, dict[str, Any]] = {}

    async def send(self, envelope: dict[str, Any]) -> bool:
        self.sent.append(envelope)
        return True

    async def request(self, envelope: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        payload = envelope["payload"]
        if envelope["type"] == "media.sign":
            obj = payload["object"]
            info = self.objects.get(obj)
            if info is None:
                raise ProtocolError("NOT_FOUND", "no such object")
            return {
                "type": "media.signed",
                "payload": {
                    "object": obj,
                    "url": f"https://store.invalid/{obj}?sig=1",
                    "expires_at": time.time() + 900,
                    "issued_device_id": info.get("device"),
                    "issued_at": info.get("issued_at"),
                },
            }
        if envelope["type"] == "media.upload.ticket":
            obj = f"media/{payload.get('session_id') or 'asset'}/{uuid.uuid4()}.bin"
            return {
                "type": "media.ticket.ok",
                "payload": {
                    "object": obj,
                    "put_url": f"https://store.invalid/put/{obj}",
                    "expires_at": time.time() + 600,
                    "max_bytes": payload["bytes"],
                    "get_url": f"https://store.invalid/{obj}",
                    "get_expires_at": time.time() + 900,
                },
            }
        raise AssertionError(f"unexpected request {envelope['type']}")

    async def request_binary(self, frame: bytes, request_id: str, timeout: float | None = None) -> dict[str, Any]:
        header, data = decode_binary_frame(frame)
        ext = os.path.splitext(header.get("filename") or "x.bin")[1].lstrip(".") or "bin"
        obj = f"media/{header.get('session_id') or 'asset'}/{uuid.uuid4()}.{ext}"
        self.objects[obj] = {"data": data}
        return {
            "type": "media.put.ok",
            "reply_to": request_id,
            "payload": {
                "object": obj,
                "url": f"https://store.invalid/{obj}",
                "expires_at": time.time() + 900,
                "mime": header["mime"],
                "bytes": len(data),
            },
        }

    async def run(self) -> None:
        await asyncio.Event().wait()

    async def stop(self) -> None:
        self.connected = False

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.sent if e.get("type") == event_type]


@pytest.fixture
async def env(tmp_path, monkeypatch):
    """Build a gateway + AppChatbot wired to a FakeLink on temp directories."""
    db_path = str(tmp_path / "kesoku.db")
    cfg = KesokuConfig(
        workspace=WorkspaceConfig(
            db_path=db_path,
            roles_dir=str(tmp_path / "roles"),
            sessions_dir=str(tmp_path / "sessions"),
            skills_dir=str(tmp_path / "skills"),
        )
    )
    cfg.agent_working_dir = str(tmp_path)
    app_cfg = AppConfig(
        enabled=True,
        default_role="helper",
        lexical_prewarm=False,
        allowed_models=["model-a", "model-b"],
        modes=[
            AppModeConfig(id="chat", title="Chat"),
            AppModeConfig(
                id="quiz",
                title="Quiz",
                launch_prompt="start the quiz",
                llm_override={"llm": "gemini", "model_name": "model-b", "thinking_level": "low", "stream": True},
                prefs_schema={"level": ["easy", "hard"], "focus": "string"},
            ),
            AppModeConfig(id="story", title="Story", launch_prompt="start the story"),
        ],
    )
    cfg.chatbots.app = [app_cfg]
    monkeypatch.setattr(kesoku.config, "_global_config", cfg)
    DatabaseManager(db_path).init_tables()
    for role in ("helper", "default", "other_role"):
        (tmp_path / "roles" / role).mkdir(parents=True)
        (tmp_path / "roles" / role / "intro.md").write_text(f"# {role}\nA test role.\n", encoding="utf-8")
    ctx = KesokuContext(config=cfg)
    gw = Gateway(context=ctx)
    link = FakeLink()
    bot = AppChatbot("app", gw, app_cfg, link=link)
    await asyncio.to_thread(bot.policy.seed_defaults_sync)
    yield {"bot": bot, "link": link, "gw": gw, "cfg": cfg, "ctx": ctx, "tmp": tmp_path}


async def rpc(e: dict[str, Any], event_type: str, payload: dict[str, Any], device: str = "dev-1") -> dict[str, Any]:
    """Dispatch a client request and return its reply envelope."""
    req = make_envelope(event_type, payload, device_id=device, event_id=new_id("req"))
    await e["bot"].dispatch_request(req)
    replies = [s for s in e["link"].sent if s.get("reply_to") == req["id"]]
    assert replies, f"no reply for {event_type}"
    return replies[-1]


async def create_session(e: dict[str, Any], **payload: Any) -> str:
    reply = await rpc(e, "session.create", payload)
    assert reply["type"] == "session.snapshot", reply
    return reply["payload"]["session_id"]


# ---------------------------------------------------------------------------------------------- protocol


def test_protocol_envelope_and_binary_frames() -> None:
    env = make_envelope("ping", {}, device_id="d1", event_id="req_1")
    assert parse_envelope(json.dumps(env))["device_id"] == "d1"
    with pytest.raises(ProtocolError):
        parse_envelope('{"v": 2, "type": "x", "id": "1", "payload": {}}')
    with pytest.raises(ProtocolError):
        parse_envelope('{"v": 1, "type": "x", "id": "1", "payload": []}')
    with pytest.raises(ProtocolError):
        parse_envelope("not json")
    header, data = decode_binary_frame(encode_binary_frame({"type": "media.put", "id": "r"}, b"\x00\x01"))
    assert header["type"] == "media.put" and data == b"\x00\x01"
    with pytest.raises(ProtocolError):
        encode_binary_frame({"type": "media.put"}, b"x" * (1024 * 1024))
    assert reply_type_for("session.open") == "session.snapshot"
    assert reply_type_for("message.send") == "message.ack"
    assert reply_type_for("memory.policy.list") == "memory.policy.list.result"
    assert reply_type_for("mode.defaults.get") == "mode.defaults.get.result"
    assert reply_type_for("mode.defaults.set") == "mode.defaults.set.result"
    assert reply_type_for("character.list") == "character.list.result"
    assert reply_type_for("roster.update") == "roster.update.result"
    assert reply_type_for("roster.delete") == "roster.delete.result"
    assert reply_type_for("party.update") == "party.update.result"
    assert reply_type_for("rules.update") == "rules.update.result"
    assert LIMITS["MODE_PREFS_MAX_BYTES"] == 4096
    assert LIMITS["RULE_TEXT_MAX_BYTES"] == 600
    assert "SESSION_NOTES_MAX_BYTES" not in LIMITS


def test_stream_interval_registration(env) -> None:
    gw = env["gw"]
    assert gw.get_stream_min_interval("app") == pytest.approx(0.05)
    assert gw.get_stream_min_interval("discord") == pytest.approx(1.5)


# ---------------------------------------------------------------------------------------------- sessions


async def test_session_create_open_list_rename_and_reply_routing(env) -> None:
    sid = await create_session(env, title="First", role="other_role")
    reply = await rpc(env, "session.open", {"session_id": sid})
    snap = reply["payload"]
    assert reply["device_id"] == "dev-1" and reply["session_id"] == sid
    assert snap["session"]["role"] == "other_role"
    assert snap["session"]["mode_id"] == "chat"
    assert snap["session"]["app_bound"] is True
    assert snap["origin_channel"] == "app"
    assert snap["head_seq"] >= 1  # session.updated from create

    upd = [s for s in env["link"].of_type("session.updated") if s["session_id"] == sid]
    assert upd and upd[0]["seq"] == 1

    for i in range(3):
        await create_session(env, title=f"S{i}")
    page1 = (await rpc(env, "session.list", {"limit": 2}))["payload"]
    assert len(page1["sessions"]) == 2 and page1["next_cursor"]
    page2 = (await rpc(env, "session.list", {"limit": 10, "cursor": page1["next_cursor"]}))["payload"]
    ids = {s["session_id"] for s in page1["sessions"]} | {s["session_id"] for s in page2["sessions"]}
    assert len(ids) == 4

    renamed = await rpc(env, "session.rename", {"session_id": sid, "title": "Renamed"})
    assert renamed["type"] == "session.rename.result"
    assert renamed["payload"]["ok"] is True
    assert (await env["gw"].db.get_session(sid)).title == "Renamed"

    missing = await rpc(env, "session.open", {"session_id": "deadbeef"})
    assert missing["type"] == "error" and missing["payload"]["code"] == "NOT_FOUND"
    bad_role = await rpc(env, "session.create", {"role": "../etc"})
    assert bad_role["payload"]["code"] == "BAD_REQUEST"


async def test_unknown_device_auto_registered_and_revoked_device_rejected(env) -> None:
    await rpc(env, "device.list", {}, device="dev-new")
    db = env["bot"].sync_db
    assert db.get_app_device("dev-new") is not None
    listed = (await rpc(env, "device.list", {}, device="dev-new"))["payload"]["devices"]
    assert any(d["device_id"] == "dev-new" and d["current"] for d in listed)

    revoke = await rpc(env, "device.revoke", {"device_id": "dev-new"}, device="dev-1")
    assert revoke["payload"]["revoked"] is True
    assert env["link"].of_type("device.revoked")[-1]["payload"]["device_ids"] == ["dev-new"]
    listed_active = (await rpc(env, "device.list", {}, device="dev-1"))["payload"]["devices"]
    assert all(d["device_id"] != "dev-new" for d in listed_active)
    listed_with_revoked = (
        await rpc(env, "device.list", {"include_revoked": True}, device="dev-1")
    )["payload"]["devices"]
    assert any(d["device_id"] == "dev-new" and d["revoked_at"] is not None for d in listed_with_revoked)
    denied = await rpc(env, "device.list", {}, device="dev-new")
    assert denied["type"] == "error" and denied["payload"]["code"] == "UNAUTHORIZED"


async def test_unknown_request_type_and_handler_errors(env) -> None:
    req = make_envelope("nope.nothing", {}, device_id="dev-1", event_id=new_id("req"))
    await env["bot"]._on_frame(req)
    err = [s for s in env["link"].sent if s.get("reply_to") == req["id"]]
    assert err and err[0]["payload"]["code"] == "BAD_REQUEST"


# ---------------------------------------------------------------------------------------------- messages


async def test_message_send_ack_echo_idempotency_and_llm_override(env) -> None:
    sid = await create_session(env)
    posted: list[Message] = []
    orig_post = env["gw"].post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    env["gw"].post = capture
    ack = await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "c1", "text": "hello", "llm_override": {"model_name": "model-a"}},
    )
    assert ack["type"] == "message.ack"
    echo = [s for s in env["link"].of_type("message.user") if s["session_id"] == sid][-1]
    assert echo["seq"] == ack["payload"]["seq"] == 2
    assert echo["payload"]["message_id"] == ack["payload"]["message_id"]
    assert posted[-1].metadata["llm_override"] == {"model_name": "model-a"}
    assert posted[-1].metadata["app_seq"] == 2
    assert posted[-1].channel_id == f"app:{sid}" and posted[-1].status == MessageStatus.PENDING_AGENT

    again = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "c1", "text": "hello"})
    assert again["payload"]["message_id"] == ack["payload"]["message_id"]
    assert len(posted) == 1

    bad = await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "c2", "text": "x", "llm_override": {"model_name": "z"}},
    )
    assert bad["payload"]["code"] == "BAD_REQUEST"
    empty = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "c3", "text": "  "})
    assert empty["payload"]["code"] == "BAD_REQUEST"


async def test_message_send_attachment_download_and_validation(env) -> None:
    sid = await create_session(env)
    bot, link = env["bot"], env["link"]
    obj = f"media/{sid}/{uuid.uuid4()}.png"
    link.objects[obj] = {"data": b"\x89PNG fake", "device": "dev-1", "issued_at": time.time()}

    async def fake_get(url: str, max_bytes: int) -> bytes:
        key = url.split("store.invalid/", 1)[1].split("?", 1)[0]
        return link.objects[key]["data"]

    bot.media._http_get = fake_get
    ack = await rpc(
        env,
        "message.send",
        {
            "session_id": sid,
            "client_msg_id": "att-1",
            "text": "look",
            "attachments": [{"object": obj, "mime": "image/png", "filename": "../../evil name.png", "bytes": 9}],
        },
    )
    assert ack["type"] == "message.ack", ack
    msg = await env["gw"].db.get_message(ack["payload"]["message_id"])
    saved = msg.metadata["attachments"][0]["path"]
    assert os.path.realpath(saved).startswith(os.path.realpath(str(env["tmp"] / "sessions" / sid)) + os.sep)
    assert open(saved, "rb").read() == b"\x89PNG fake"

    foreign = await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "att-2", "text": "x",
         "attachments": [{"object": f"media/abcdef12/{uuid.uuid4()}.png", "mime": "image/png", "filename": "a.png",
                          "bytes": 1}]},
    )
    assert foreign["payload"]["code"] == "BAD_REQUEST"
    traversal = await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "att-3", "text": "x",
         "attachments": [{"object": "media/../../etc/passwd", "mime": "text/plain", "filename": "p", "bytes": 1}]},
    )
    assert traversal["payload"]["code"] == "BAD_REQUEST"


async def test_cross_channel_plain_chat_fallback(env) -> None:
    gw = env["gw"]
    sess = await gw.create_session(
        title="From another channel", chatbot_id="discord", channel_id="chan-1", role="helper"
    )
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    gw.post = capture
    listed_app_only = (await rpc(env, "session.list", {}))["payload"]["sessions"]
    assert all(s["session_id"] != sess.id for s in listed_app_only)
    listed_all = (await rpc(env, "session.list", {"all_channels": True}))["payload"]["sessions"]
    entry = next(s for s in listed_all if s["session_id"] == sess.id)
    assert entry["origin_channel"] == "discord" and entry["app_bound"] is False

    ack = await rpc(env, "message.send", {"session_id": sess.id, "client_msg_id": "x1", "text": "just chatting"})
    assert ack["type"] == "message.ack", ack
    meta = posted[-1].metadata
    assert meta["ignore_context_globs"] == ["game-*"]
    assert meta["mode_hint"] == "chat" and meta["origin_channel"] == "discord"
    bindings = env["bot"].sync_db.list_channel_bindings(sess.id)
    assert ("discord", "chan-1") in bindings and ("app", f"app:{sess.id}") in bindings
    assert (await gw.db.get_session_by_channel("discord", "chan-1")).id == sess.id

    deleted = await rpc(env, "session.delete", {"session_id": sess.id})
    assert deleted["payload"]["code"] == "BAD_REQUEST"


async def test_cross_channel_turn_busy(env) -> None:
    gw = env["gw"]
    sess = await gw.create_session(title="busy", chatbot_id="discord", channel_id="chan-2", role="helper")
    await gw.db.save_message(
        Message(session_id=sess.id, chatbot_id="discord", channel_id="chan-2", sender="u", role=MessageRole.USER,
                type=MessageType.TEXT, content="playing", status=MessageStatus.PENDING_AGENT)
    )
    busy = await rpc(env, "message.send", {"session_id": sess.id, "client_msg_id": "b1", "text": "hi"})
    assert busy["payload"]["code"] == "TURN_BUSY"


# ---------------------------------------------------------------------------------------------- outbox replay


async def test_sync_replay_done_and_reset(env) -> None:
    bot, link = env["bot"], env["link"]
    sid = await create_session(env)
    for i in range(3):
        await bot.emit_session_event(sid, "turn.event", {"turn_id": "t", "kind": "system", "message_id": f"m{i}",
                                                         "title": str(i)})
    head = await bot.outbox.head(sid)
    assert head == 4
    req = make_envelope("sync.replay", {"session_id": sid, "after_seq": 1, "limit": 2}, device_id="dev-1",
                        event_id=new_id("req"))
    originals = {e["seq"]: e["id"] for e in link.sent if e.get("session_id") == sid and "seq" in e}
    link.sent.clear()
    await bot.dispatch_request(req)
    replayed = [e for e in link.sent if e.get("type") == "turn.event"]
    assert [e["seq"] for e in replayed] == [2, 3]
    assert all(e["device_id"] == "dev-1" for e in replayed)
    assert [e["id"] for e in replayed] == [originals[2], originals[3]]
    done = link.of_type("sync.done")[-1]
    assert done["reply_to"] == req["id"]
    assert done["payload"] == {"session_id": sid, "replayed_through_seq": 3, "head_seq": 4, "has_more": True}

    bot.sync_db.prune_app_outbox(1, time.time() + 10)
    assert bot.sync_db.get_app_outbox_bounds(sid) == (4, 4)
    req2 = make_envelope("sync.replay", {"session_id": sid, "after_seq": 1}, device_id="dev-1", event_id=new_id("req"))
    await bot.dispatch_request(req2)
    reset = link.of_type("sync.reset")[-1]
    assert reset["payload"] == {"session_id": sid, "reason": "OUTBOX_PRUNED", "head_seq": 4}
    nxt = await bot.emit_session_event(sid, "turn.event", {"turn_id": "t", "kind": "system", "message_id": "m",
                                                           "title": "x"})
    assert nxt == 5


# ---------------------------------------------------------------------------------------------- streaming & finals


async def test_stream_delta_clear_offsets_and_late_frames_dropped(env) -> None:
    bot, link = env["bot"], env["link"]
    sid = "abcd1234"
    await bot._on_stream("app:x", sid, "turn-1", "Hel")
    await bot._on_stream("app:x", sid, "turn-1", "Hello 世界")
    deltas = link.of_type("stream.delta")
    assert [d["payload"]["offset"] for d in deltas] == [0, 3]
    assert deltas[1]["payload"]["delta"] == "lo 世界"
    assert "seq" not in deltas[0]
    snap = bot.active_turn_snapshot(sid)
    assert snap is not None
    assert snap["turn_id"] == "turn-1"
    assert snap["round_id"] == 0
    assert snap["preview_text"] == "Hello 世界"
    assert isinstance(snap["started_at"], float)
    assert isinstance(snap["elapsed_ms"], int) and snap["elapsed_ms"] >= 0
    assert isinstance(snap["thinking_ms"], int) and snap["thinking_ms"] >= 0
    await bot._on_stream("app:x", sid, "turn-1", None)
    clear = link.of_type("stream.clear")[-1]["payload"]
    assert clear == {"turn_id": "turn-1", "round_id": 0}
    await bot._on_stream("app:x", sid, "turn-1", "Round two")
    assert link.of_type("stream.delta")[-1]["payload"]["round_id"] == 1
    assert link.of_type("stream.delta")[-1]["payload"]["offset"] == 0
    bot._mark_finalized(sid, "turn-1")
    n = len(link.sent)
    await bot._on_stream("app:x", sid, "turn-1", "Round two more")
    assert len(link.sent) == n
    assert bot.active_turn_snapshot(sid) is None


async def test_final_message_segments_media_and_turn_events(env) -> None:
    bot, link, gw = env["bot"], env["link"], env["gw"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "scene.png").write_bytes(b"\x89PNG data")
    # A failed deferred job (error sidecar) passes the pre-flight check and surfaces as `media.failed`.
    (staging / "missing_file.png.error.json").write_text(json.dumps({"error": "render failed"}), encoding="utf-8")
    user = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="dev-1", role=MessageRole.USER,
                   content="hi", status=MessageStatus.PROCESSED)
    await gw.db.save_message(user)

    tc = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="Kesoku", role=MessageRole.TOOL,
                 type=MessageType.TOOL_CALL, content="call", parent_id=user.id,
                 metadata={"tool_name": "run_shell", "tool_arguments": {}}, status=MessageStatus.RESPONDED)
    await gw.db.save_message(tc)
    await bot.render_outgoing_message(tc)
    tr = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="run_shell", role=MessageRole.TOOL,
                 type=MessageType.TOOL_RESULT, content="ok output", parent_id=tc.id, status=MessageStatus.PENDING)
    await gw.db.save_message(tr)
    await bot.render_outgoing_message(tr)
    events = [e for e in link.of_type("turn.event") if e["session_id"] == sid]
    assert [e["payload"]["kind"] for e in events] == ["tool_call", "tool_result"]
    assert all(e["payload"]["turn_id"] == user.id for e in events)
    assert events[1]["payload"]["status"] == "ok"

    content = (
        "Intro text\n"
        "```bilingual\nspeaker: Hana\nja: 今日(きょう)は晴(は)れ\nzh: 今天晴天\n```\n"
        "```card\nkind: info_card\ntitle: Weather\nimage: \"[file: scene.png]\"\n```\n"
        f"[file: {staging / 'scene.png'}]\n"
        "[file: missing_file.png]\n"
        "```ui\ntype: select\nprompt: Next?\noptions:\n  - A\n  - B\n```"
    )
    final = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="Kesoku",
                    role=MessageRole.ASSISTANT, content=content, parent_id=user.id, status=MessageStatus.PENDING)
    await gw.db.save_message(final)
    await bot.render_outgoing_message(final)

    fin = [e for e in link.of_type("message.final") if e["session_id"] == sid][-1]
    segs = fin["payload"]["segments"]
    assert fin["payload"]["turn_id"] == user.id
    assert [s["type"] for s in segs] == ["text", "bilingual", "card", "file", "file", "question"]
    assert segs[1]["ruby_parts"][0] == {"base": "今日", "rt": "きょう"}
    assert segs[2]["kind"] == "info_card" and "image" in segs[2]["media"]
    assert segs[5]["question_message_id"] == final.id
    ready = [e for e in link.of_type("media.ready") if e["session_id"] == sid]
    ready_ids = {e["payload"]["placeholder_id"] for e in ready}
    assert segs[3]["placeholder_id"] in ready_ids
    assert segs[2]["media"]["image"] in ready_ids
    failed = [e for e in link.of_type("media.failed") if e["session_id"] == sid]
    assert segs[4]["placeholder_id"] in {e["payload"]["placeholder_id"] for e in failed}
    seqs = [e["seq"] for e in link.sent if e.get("session_id") == sid and "seq" in e]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))
    assert (await gw.db.get_message(final.id)).status == MessageStatus.DELIVERED

    hist = (await rpc(env, "history.page", {"session_id": sid}))["payload"]["messages"]
    assistant = [m for m in hist if m["role"] == "assistant"][-1]
    assert assistant["segments"][3]["ref"].endswith("scene.png") and "placeholder_id" not in assistant["segments"][3]


async def test_media_hydrate_jail(env) -> None:
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "voice.wav").write_bytes(b"RIFF....WAVE")
    (env["tmp"] / "secret.txt").write_text("secret", encoding="utf-8")
    ok = await rpc(env, "media.hydrate", {"session_id": sid, "message_id": "m1", "ref": "voice.wav"})
    assert ok["type"] == "media.ready" and ok["payload"]["object"].startswith(f"media/{sid}/")
    for ref in ("../../secret.txt", str(env["tmp"] / "secret.txt"), "[file: ../../secret.txt]"):
        bad = await rpc(env, "media.hydrate", {"session_id": sid, "ref": ref})
        assert bad["type"] == "error" and bad["payload"]["code"] == "NOT_FOUND", ref
    os.symlink(env["tmp"] / "secret.txt", staging / "link.txt")
    sym = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "link.txt"})
    assert sym["payload"]["code"] == "NOT_FOUND"
    no_session = await rpc(env, "media.hydrate", {"ref": "voice.wav"})
    assert no_session["payload"]["code"] == "BAD_REQUEST"


async def test_state_sync_watcher(env) -> None:
    bot, link = env["bot"], env["link"]
    sid = await create_session(env)
    game = env["tmp"] / "sessions" / sid / "game"
    ctxd = env["tmp"] / "sessions" / sid / "context"
    game.mkdir(parents=True, exist_ok=True)
    ctxd.mkdir(parents=True, exist_ok=True)
    (game / "party.json").write_text(json.dumps({"hp": 10}), encoding="utf-8")
    (ctxd / "20-scene.md").write_text("x" * 9000, encoding="utf-8")
    payload = await bot.state_watcher.scan(sid)
    assert payload["files"]["game/party.json"] == {"hp": 10}
    assert len(payload["files"]["context/20-scene.md"]) == 8192
    assert await bot.state_watcher.scan(sid) is None
    (game / "broken.json").write_text("{not json", encoding="utf-8")
    assert await bot.state_watcher.scan(sid) is None
    os.remove(game / "party.json")
    removal = await bot.state_watcher.scan(sid)
    assert removal["removed"] == ["game/party.json"] and removal["staging_rev"] == 2
    syncs = [e for e in link.of_type("state.sync") if e["session_id"] == sid]
    assert len(syncs) == 2 and all("seq" in e for e in syncs)
    snap = (await rpc(env, "session.open", {"session_id": sid}))["payload"]
    assert "context/20-scene.md" in snap["state_files"]


# ---------------------------------------------------------------------------------------------- modes & prefs


async def test_mode_start_prefs_model_and_role(env) -> None:
    bot, gw = env["bot"], env["gw"]
    sid = await create_session(env)
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    gw.post = capture
    started = await rpc(env, "mode.start", {"session_id": sid, "mode_id": "quiz"})
    assert started["type"] == "mode.start.result"
    assert posted[-1].content == "start the quiz"
    assert posted[-1].metadata["mode_hint"] == "quiz"
    assert posted[-1].metadata["llm_override"]["model_name"] == "model-b"
    unknown = await rpc(env, "mode.start", {"session_id": sid, "mode_id": "nope"})
    assert unknown["payload"]["code"] == "BAD_REQUEST"

    prefs = await rpc(env, "mode.prefs.set", {"session_id": sid, "prefs": {"level": "hard", "focus": "verbs"}})
    assert prefs["payload"]["prefs"] == {"level": "hard", "focus": "verbs"}
    bad = await rpc(env, "mode.prefs.set", {"session_id": sid, "prefs": {"level": "insane"}})
    assert bad["payload"]["code"] == "BAD_REQUEST"
    bad_key = await rpc(env, "mode.prefs.set", {"session_id": sid, "prefs": {"unknown": "x"}})
    assert bad_key["payload"]["code"] == "BAD_REQUEST"
    await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "p1", "text": "q"})
    assert posted[-1].metadata["mode_prefs"] == {"level": "hard", "focus": "verbs"}

    model = await rpc(env, "model.set", {"session_id": sid, "llm_override": {"model_name": "model-a"}})
    assert model["payload"]["llm_override"] == {"model_name": "model-a"}
    rejected = await rpc(env, "model.set", {"session_id": sid, "llm_override": {"model_name": "nope"}})
    assert rejected["payload"]["code"] == "BAD_REQUEST"

    role = await rpc(env, "role.set", {"session_id": sid, "role": "other_role"})
    assert role["payload"]["role"] == "other_role"
    assert (await gw.db.get_session(sid)).role_name == "other_role"
    assert (await gw.db.get_session_by_channel("app", f"app:{sid}")).id == sid


# ---------------------------------------------------------------------------------------------- memory policy


def _write_games(tmp, sid: str, instances: Any) -> None:
    game = tmp / "sessions" / sid / "game"
    game.mkdir(parents=True, exist_ok=True)
    (game / "games.json").write_text(json.dumps(instances), encoding="utf-8")


async def test_memory_policy_list_set_and_override_provider(env) -> None:
    bot, link = env["bot"], env["link"]
    listed = (await rpc(env, "memory.policy.list", {}))["payload"]
    assert listed["policies"] == {"chat": "full", "quiz": "confirm_only", "story": "confirm_only"}
    assert listed["defaults"] == listed["policies"]
    res = await rpc(env, "memory.policy.set", {"mode_id": "quiz", "memory_policy": "isolated"})
    assert res["payload"]["memory_policy"] == "isolated"
    upd = link.of_type("memory.policy.updated")[-1]["payload"]
    assert upd["changed"] == ["quiz"] and upd["policies"]["quiz"] == "isolated"
    assert "seq" not in link.of_type("memory.policy.updated")[-1]
    assert (await rpc(env, "memory.policy.set", {"mode_id": "nope", "memory_policy": "full"}))["payload"][
        "code"
    ] == "BAD_REQUEST"
    assert (await rpc(env, "memory.policy.set", {"mode_id": "chat", "memory_policy": "real_facts_only"}))["payload"][
        "code"
    ] == "BAD_REQUEST"
    # Re-seeding never overrides the user's change.
    await asyncio.to_thread(bot.policy.seed_defaults_sync)
    assert bot.sync_db.get_app_mode_memory_policy("quiz") == "isolated"

    sid = await create_session(env)
    assert bot.policy.resolve_override(sid) == "full"
    _write_games(env["tmp"], sid, [{"id": "quiz#1", "game": "quiz", "active": True}])
    assert bot.policy.current_mode(sid) == "quiz"
    assert bot.policy.resolve_override(sid) == "isolated"
    _write_games(env["tmp"], sid, {"instances": [
        {"id": "quiz#1", "game": "quiz", "active": True},
        {"id": "story#1", "game": "story", "active": True, "parent": "quiz#1"},
    ]})
    assert bot.policy.current_mode(sid) == "quiz"
    _write_games(env["tmp"], sid, [{"id": "q#1", "game": "quiz", "active": False}])
    assert bot.policy.current_mode(sid) == "chat"
    _write_games(env["tmp"], sid, [{"id": "x#1", "game": "unconfigured_mode", "active": True}])
    assert bot.policy.resolve_override(sid) is None
    (env["tmp"] / "sessions" / sid / "game" / "games.json").write_text("{broken", encoding="utf-8")
    assert bot.policy.current_mode(sid) == "chat"


async def _run_context_injection(env, sid: str, frontmatter_policy: str, metadata: dict[str, Any]) -> tuple[str, str]:
    """Run the real per-turn context injection and return (effective policy, injected user content)."""
    staging = env["tmp"] / "sessions" / sid
    (staging / "context").mkdir(parents=True, exist_ok=True)
    (staging / "context" / "10-game-quiz#1.md").write_text(
        f"---\nmemory_policy: {frontmatter_policy}\n---\nQUIZ BLOCK BODY\n", encoding="utf-8"
    )
    (staging / "context" / "20-scene.md").write_text("SCENE BLOCK BODY\n", encoding="utf-8")
    _write_games(env["tmp"], sid, [{"id": "quiz#1", "game": "quiz", "active": True}])
    msg = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="dev-1", role=MessageRole.USER,
                  content="hello", metadata=metadata, status=MessageStatus.PROCESSING)
    await env["gw"].db.save_message(msg)
    tool_runner = type("TR", (), {"tool_context": type("TC", (), {})()})()
    te = TurnExecutor(sid, env["gw"], tool_runner, context=env["ctx"])
    history = [msg]
    await te._inject_context_and_trigger_consolidation(
        history, msg, env["ctx"].get_llm, session_staging_dir=str(staging)
    )
    return te._turn_context_policy, history[0].content


async def test_user_mode_policy_overrides_static_frontmatter(env) -> None:
    """frontmatter `isolated` + user pref `full` => `full`; frontmatter `full` + user `isolated` => `isolated`."""
    bot = env["bot"]
    sid = await create_session(env)
    bot.sync_db.set_app_mode_memory_policy("quiz", "full")
    policy, _ = await _run_context_injection(env, sid, "isolated", {})
    assert policy == "full"
    bot.sync_db.set_app_mode_memory_policy("quiz", "isolated")
    policy, _ = await _run_context_injection(env, sid, "full", {})
    assert policy == "isolated"
    bot.sync_db.set_app_mode_memory_policy("quiz", "confirm_only")
    policy, _ = await _run_context_injection(env, sid, "real_facts_only", {})
    assert policy == "confirm_only"
    # Without a provider the static rank-merge applies.
    env["ctx"].memory_policy_override_provider = None
    policy, _ = await _run_context_injection(env, sid, "isolated", {})
    assert policy == "isolated"


async def test_ignore_context_globs_and_mode_prefs_injection(env) -> None:
    sid = await create_session(env)
    env["bot"].sync_db.set_app_mode_memory_policy("quiz", "confirm_only")
    policy, content = await _run_context_injection(
        env, sid, "isolated", {"ignore_context_globs": ["game-*"], "mode_prefs": {"level": "hard"}}
    )
    assert "QUIZ BLOCK BODY" not in content and "SCENE BLOCK BODY" in content
    assert '<context name="app-prefs">' in content and '"level":"hard"' in content
    # Policy still derived from the current mode, not degraded by the hidden block.
    assert policy == "confirm_only"
    _, content2 = await _run_context_injection(env, sid, "isolated", {})
    assert "QUIZ BLOCK BODY" in content2 and "app-prefs" not in content2


# ---------------------------------------------------------------------------------------------- proposals


async def test_memory_proposal_events_and_resolution(env) -> None:
    bot, link = env["bot"], env["link"]
    sid = await create_session(env)
    proposal = await asyncio.to_thread(
        bot.proposal_store.stage_sync,
        session_id=sid,
        role="helper",
        ops=[{"op": "upsert_bullet", "file": "user/profile.md", "section": "Diet", "text": "Allergic to peanuts",
              "tags": ["#direct"]}],
        message_id="m1",
        source_mode="quiz",
    )
    await bot.proposal_store.notify(proposal)
    ev = [e for e in link.of_type("memory.proposal") if e["session_id"] == sid][-1]
    assert ev["payload"]["proposal_id"] == proposal["proposal_id"] and "seq" in ev
    assert ev["payload"]["ops"] == [{"file": "user/profile.md", "section": "Diet", "text": "Allergic to peanuts",
                                     "tags": ["#direct"]}]
    listed = (await rpc(env, "memory.proposal.list", {"status": "pending"}))["payload"]["proposals"]
    assert [p["proposal_id"] for p in listed] == [proposal["proposal_id"]]

    profile = env["tmp"] / "roles" / "helper" / "memories" / "user" / "profile.md"
    assert not profile.exists()
    res = await rpc(env, "memory.proposal.resolve", {"proposal_id": proposal["proposal_id"], "action": "confirm"})
    assert res["payload"]["status"] == "applied" and res["payload"]["ok"] is True
    assert "Allergic to peanuts" in profile.read_text(encoding="utf-8")
    resolved = [e for e in link.of_type("memory.proposal.resolved") if e["session_id"] == sid][-1]
    assert resolved["payload"]["status"] == "applied" and "seq" in resolved and "device_id" not in resolved
    again = await rpc(env, "memory.proposal.resolve", {"proposal_id": proposal["proposal_id"], "action": "dismiss"})
    assert again["payload"]["code"] == "PROPOSAL_NOT_PENDING"
    missing = await rpc(env, "memory.proposal.resolve", {"proposal_id": "mp_nope", "action": "confirm"})
    assert missing["payload"]["code"] == "NOT_FOUND"


# ---------------------------------------------------------------------------------------------- memory files


async def test_memory_files_put_get_list_pin_and_traversal(env) -> None:
    put = await rpc(env, "memory.put", {"role": "helper", "rel_path": "topics/plan.md", "content": "# Plan\n- a\n"})
    assert put["type"] == "memory.put.result"
    got = await rpc(env, "memory.get", {"role": "helper", "rel_path": "topics/plan.md"})
    assert got["payload"]["content"].startswith("# Plan")
    listed = (await rpc(env, "memory.list", {"role": "helper"}))["payload"]["files"]
    assert [f["rel_path"] for f in listed] == ["topics/plan.md"]
    for rel in ("../../escape.md", "/etc/passwd", "topics/../../x.md", ".hidden.md"):
        bad = await rpc(env, "memory.put", {"role": "helper", "rel_path": rel, "content": "x"})
        assert bad["type"] == "error" and bad["payload"]["code"] == "BAD_REQUEST", rel
    bad_role = await rpc(env, "memory.list", {"role": "../roles"})
    assert bad_role["payload"]["code"] == "BAD_REQUEST"
    pinned_bad = await rpc(env, "memory.pin", {"role": "helper", "rel_path": "topics/plan.md", "pinned": True})
    assert pinned_bad["payload"]["code"] == "BAD_REQUEST"
    await rpc(env, "memory.put", {"role": "helper", "rel_path": "user/profile.md", "content": "- likes tea\n"})
    pin = await rpc(env, "memory.pin", {"role": "helper", "rel_path": "user/profile.md", "pinned": True})
    assert pin["payload"]["pinned"] is True
    text = (env["tmp"] / "roles" / "helper" / "memories" / "user" / "profile.md").read_text(encoding="utf-8")
    assert text.startswith("---\nvisibility: PINNED\n---\n")


# ---------------------------------------------------------------------------------------------- pairing


async def test_pairing_offer_redeem_burn_and_hash(env) -> None:
    from kesoku.gateway.chatbot.app.pairing import create_pairing_offer, hash_pairing_code

    bot, link = env["bot"], env["link"]
    offer = create_pairing_offer(bot.sync_db, "Phone")
    assert len(offer["code"]) == 6 and offer["code"].isdigit()
    assert offer["code_hash"] == hash_pairing_code(offer["code"], offer["salt"])
    await bot.pairing.poll_once()
    sent = link.of_type("pair.offer")[-1]["payload"]
    assert sent["code_hash"] == offer["code_hash"] and offer["code"] not in json.dumps(sent)
    await bot.pairing.poll_once()
    assert len(link.of_type("pair.offer")) == 1
    await bot._on_frame(make_envelope("pair.redeem", {"device_id": "dev-paired", "name": "Phone", "platform": "ios"}))
    assert bot.sync_db.get_app_device("dev-paired")["kind"] == "pair"
    assert bot.sync_db.get_app_pairing(offer["code_hash"])["redeemed_device_id"] == "dev-paired"

    offer2 = create_pairing_offer(bot.sync_db, "Tablet")
    await bot._on_frame(make_envelope("pair.burned", {"code_hash": offer2["code_hash"], "attempts": 5}))
    assert bot.sync_db.get_app_pairing(offer2["code_hash"]) is None

    await bot._on_frame(make_envelope("device.registered", {"device_id": "dev-web", "kind": "google",
                                                            "email": "owner@example.com", "platform": "web"}))
    assert bot.sync_db.get_app_device("dev-web")["name"] == "owner@example.com"
    bot.sync_db.revoke_app_device("dev-web")
    await bot.pairing.poll_once()
    assert "dev-web" in link.of_type("device.revoked")[-1]["payload"]["device_ids"]
    assert "dev-web" in bot._hello_extra()["revoked_device_ids"]


async def test_pairing_redeem_prefers_custom_offer_name_over_generic_client_name(env) -> None:
    from kesoku.gateway.chatbot.app.pairing import create_pairing_offer

    bot = env["bot"]
    # 1. Custom offer name overrides generic client fallbacks ("Android", "iPhone", "", "device").
    offer_android = create_pairing_offer(bot.sync_db, "Chii Pixel 9")
    await bot._on_frame(
        make_envelope("pair.redeem", {"device_id": "dev-pixel", "name": "Android", "platform": "android"})
    )
    assert bot.sync_db.get_app_device("dev-pixel")["name"] == "Chii Pixel 9"
    assert bot.sync_db.get_app_pairing(offer_android["code_hash"])["redeemed_device_id"] == "dev-pixel"

    offer_iphone = create_pairing_offer(bot.sync_db, "Chii iPhone 17")
    await bot._on_frame(
        make_envelope("pair.redeem", {"device_id": "dev-iphone", "name": "iPhone", "platform": "ios"})
    )
    assert bot.sync_db.get_app_device("dev-iphone")["name"] == "Chii iPhone 17"
    assert bot.sync_db.get_app_pairing(offer_iphone["code_hash"])["redeemed_device_id"] == "dev-iphone"

    # 2. Custom non-generic client name is preserved even when offer has a custom name.
    create_pairing_offer(bot.sync_db, "Offer Tablet")
    await bot._on_frame(
        make_envelope("pair.redeem", {"device_id": "dev-custom", "name": "Studio iPad Pro", "platform": "ios"})
    )
    assert bot.sync_db.get_app_device("dev-custom")["name"] == "Studio iPad Pro"

    # 3. Default offer name ("device") falls back to the client-provided platform name.
    create_pairing_offer(bot.sync_db, "device")
    await bot._on_frame(
        make_envelope("pair.redeem", {"device_id": "dev-default", "name": "Android", "platform": "android"})
    )
    assert bot.sync_db.get_app_device("dev-default")["name"] == "Android"


async def test_auto_session_rename_emits_session_updated_not_turn_event(env) -> None:
    bot, link, gw = env["bot"], env["link"], env["gw"]
    sid = await create_session(env, role="other_role")
    rename = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="Kesoku",
                     role=MessageRole.SYSTEM, type=MessageType.SESSION_RENAME, content="Weekend plans",
                     status=MessageStatus.PENDING)
    await gw.db.save_message(rename)
    before_turn_events = len(link.of_type("turn.event"))
    await bot.render_outgoing_message(rename)
    upd = [e for e in link.of_type("session.updated") if e["session_id"] == sid][-1]
    assert upd["payload"]["title"] == "Weekend plans" and upd["payload"]["role"] == "other_role"
    assert upd["payload"]["session_id"] == sid and "seq" in upd
    assert len(link.of_type("turn.event")) == before_turn_events
    assert (await gw.db.get_message(rename.id)).status == MessageStatus.DELIVERED


async def test_memory_proposal_event_carries_turn_id(env) -> None:
    bot, link = env["bot"], env["link"]
    sid = await create_session(env)
    proposal = await asyncio.to_thread(
        bot.proposal_store.stage_sync, session_id=sid, role="helper",
        ops=[{"op": "upsert_bullet", "file": "user/profile.md", "text": "Owns a bicycle"}], message_id="user-msg-1",
    )
    await bot.proposals.on_staged(proposal)
    ev = [e for e in link.of_type("memory.proposal") if e["session_id"] == sid][-1]["payload"]
    assert ev["message_id"] == "user-msg-1" and ev["turn_id"] == "user-msg-1"


def _write_test_wav(path, seconds: float = 0.75, rate: int = 8000) -> None:
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


async def test_final_message_and_history_carry_persona_display_name(env) -> None:
    bot, link, gw = env["bot"], env["link"], env["gw"]
    registry = bot.persona.registry
    meta = registry.load_meta("helper") or {}
    meta["display_name"] = "Hana Example"
    registry.write_meta("helper", meta)
    sid = await create_session(env)
    final = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="Kesoku",
                    role=MessageRole.ASSISTANT, content="こんにちは", status=MessageStatus.PENDING)
    await gw.db.save_message(final)
    await bot.render_outgoing_message(final)
    fin = [e for e in link.of_type("message.final") if e["session_id"] == sid][-1]
    assert fin["payload"]["sender"] == {
        "kind": "assistant", "name": "Kesoku", "role_id": "helper", "display_name": "Hana Example",
    }

    hist = (await rpc(env, "history.page", {"session_id": sid}))["payload"]["messages"]
    assistant = [m for m in hist if m["role"] == "assistant"][-1]
    assert assistant["sender"]["role_id"] == "helper" and assistant["sender"]["display_name"] == "Hana Example"
    snap = (await rpc(env, "session.open", {"session_id": sid}))["payload"]
    last = [m for m in snap["last_messages"] if m["role"] == "assistant"][-1]
    assert last["sender"]["display_name"] == "Hana Example" and last["sender"]["name"] == "Kesoku"


async def test_notification_final_has_no_persona_display_name(env) -> None:
    bot, link, gw = env["bot"], env["link"], env["gw"]
    sid = await create_session(env)
    note = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="Notification",
                   role=MessageRole.ASSISTANT, content="reminder", status=MessageStatus.PENDING)
    await gw.db.save_message(note)
    await bot.render_outgoing_message(note)
    fin = [e for e in link.of_type("message.final") if e["session_id"] == sid][-1]
    assert "display_name" not in fin["payload"]["sender"]


async def test_voice_media_ready_and_hydrate_carry_duration(env) -> None:
    bot, link = env["bot"], env["link"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    wav = staging / "line.wav"
    _write_test_wav(wav, 0.75)
    msg = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="Kesoku",
                  role=MessageRole.ASSISTANT, content=f"[voice: {wav}]")
    await bot._upload_and_announce(msg, str(wav), "voice", "ph_voice", None)
    ready = [e for e in link.of_type("media.ready") if e["payload"].get("placeholder_id") == "ph_voice"][-1]
    assert ready["payload"]["kind"] == "voice" and ready["payload"]["duration_ms"] == 750

    (staging / "note.txt").write_text("plain", encoding="utf-8")
    await bot._upload_and_announce(msg, str(staging / "note.txt"), "file", "ph_file", None)
    plain = [e for e in link.of_type("media.ready") if e["payload"].get("placeholder_id") == "ph_file"][-1]
    assert "duration_ms" not in plain["payload"]

    hyd = await rpc(env, "media.hydrate", {"session_id": sid, "message_id": msg.id, "ref": "line.wav"})
    assert hyd["type"] == "media.ready" and hyd["payload"]["duration_ms"] == 750
    (staging / "broken.wav").write_bytes(b"RIFF....WAVE")
    broken = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "broken.wav"})
    assert broken["type"] == "media.ready" and "duration_ms" not in broken["payload"]


async def test_mistakes_synthesis_character_hydrate_prefs_sync_and_lexical_token(env) -> None:
    from kesoku.gateway.chatbot.app.commands import _parse_lexical_token

    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)
    (staging / "game" / "lesson.json").write_text(json.dumps({"book": "初级", "lesson": 10}), encoding="utf-8")
    (staging / "game" / "pokemon.json").write_text(json.dumps({"game_version": "sv"}), encoding="utf-8")

    # 1. Global mistakes.json synthesis via StateWatcher
    g_dir = env["tmp"] / "games" / "jp_classroom" / "data"
    g_dir.mkdir(parents=True, exist_ok=True)
    (g_dir / "mistakes.json").write_text(
        json.dumps(
            {
                "next_id": 2,
                "active": [
                    {"id": 1, "created": "2026-01-01", "point": "助词に", "next_due": "2026-01-01"},
                ],
                "archived": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    snap = (await rpc(env, "session.open", {"session_id": sid}))["payload"]
    m_state = snap["state_files"].get("game/mistakes.json")
    assert isinstance(m_state, dict) and m_state["due_count"] == 1
    assert m_state["due"][0]["point"] == "助词に"

    # 2. mode.prefs.set syncs to context/05-app-prefs.md and game/pokemon.json
    env["bot"].app_config.modes[0].prefs_schema = {"game_version": ["sv", "za"], "pinned_context": "string"}
    await rpc(env, "mode.prefs.set", {"session_id": sid, "prefs": {"game_version": "za", "pinned_context": "快龙"}})
    assert "za" in (staging / "context" / "05-app-prefs.md").read_text(encoding="utf-8")
    pkmn_updated = json.loads((staging / "game" / "pokemon.json").read_text(encoding="utf-8"))
    assert pkmn_updated["game_version"] == "za" and pkmn_updated["pinned_context"] == "快龙"

    # 3. Character registry media.hydrate by character name
    char_dir = env["tmp"] / "characters" / "cast"
    char_dir.mkdir(parents=True, exist_ok=True)
    (char_dir / "heroine.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (char_dir / "characters.json").write_text(
        json.dumps([{"name": "Heroine Alpha", "trigger": "主角A", "image": "heroine.png"}]),
        encoding="utf-8",
    )
    ch_hyd = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "Heroine Alpha"})
    assert ch_hyd["type"] == "media.ready" and ch_hyd["payload"]["kind"] == "file"

    # 4. _parse_lexical_token structured YAML parsing
    tok = _parse_lexical_token(
        "行こう",
        "```yaml\nreading: いこう\npos: 五段动词\ngloss_zh: 走吧、去吧\nlemma: 行く\nconj: 意向形\n```",
    )
    assert tok["surface"] == "行こう"
    assert tok["reading"] == "いこう"
    assert tok["lemma"] == "行く"
    assert tok["gloss_zh"] == "走吧、去吧"


async def test_workspace_list_and_read_jailed(env) -> None:
    tmp = env["tmp"]
    (tmp / "README.md").write_text("# Agent Workspace\nHello world\n", encoding="utf-8")
    (tmp / ".env").write_text("SECRET=123", encoding="utf-8")
    (tmp / "roles" / "helper" / "avatar.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    root_list = (await rpc(env, "workspace.list", {}))["payload"]
    assert root_list["rel_path"] == ""
    names = [e["name"] for e in root_list["entries"]]
    assert "roles" in names and "README.md" in names
    assert ".env" not in names and "kesoku.db" not in names

    sub_list = (await rpc(env, "workspace.list", {"rel_path": "roles/helper"}))["payload"]
    assert sub_list["rel_path"] == "roles/helper"
    assert any(e["name"] == "intro.md" for e in sub_list["entries"])

    read_md = (await rpc(env, "workspace.read", {"rel_path": "README.md"}))["payload"]
    assert read_md["kind"] == "text" and "# Agent Workspace" in read_md["content"]

    read_img = (await rpc(env, "workspace.read", {"rel_path": "roles/helper/avatar.png"}))["payload"]
    assert read_img["kind"] == "media" and read_img["url"].startswith("https://store.invalid/")

    for forbidden in ("../outside.txt", ".env", "kesoku.db", "/etc/passwd"):
        err = await rpc(env, "workspace.read", {"rel_path": forbidden})
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST"


async def test_workspace_write_mkdir_delete_download_crud(env) -> None:
    import base64 as _b64

    tmp = env["tmp"]
    (tmp / "README.md").write_text("# Agent Workspace\n", encoding="utf-8")

    # read exposes `writable` for complete text files
    read_md = (await rpc(env, "workspace.read", {"rel_path": "README.md"}))["payload"]
    assert read_md["writable"] is True

    # text write (creates parent dirs) + overwrite in place
    w = await rpc(env, "workspace.write", {"path": "notes/todo.md", "content": "- 买牛奶\n"})
    assert w["type"] == "workspace.write.result", w
    assert w["payload"]["path"] == "notes/todo.md" and w["payload"]["name"] == "todo.md"
    assert w["payload"]["kind"] == "text" and w["payload"]["size"] == len("- 买牛奶\n".encode())
    assert (tmp / "notes" / "todo.md").read_text(encoding="utf-8") == "- 买牛奶\n"
    w2 = (await rpc(env, "workspace.write", {"path": "notes/todo.md", "content": "done"}))["payload"]
    assert w2["size"] == 4 and (tmp / "notes" / "todo.md").read_text(encoding="utf-8") == "done"
    no_over = await rpc(env, "workspace.write", {"path": "notes/todo.md", "content": "x", "overwrite": False})
    assert no_over["type"] == "error" and no_over["payload"]["code"] == "BAD_REQUEST"

    # base64 binary upload + chunked append
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
    up = (await rpc(env, "workspace.write", {"path": "uploads/pic.png", "base64": _b64.b64encode(png[:100]).decode()}))
    assert up["payload"]["kind"] == "media"
    chunk2 = _b64.b64encode(png[100:]).decode()
    await rpc(env, "workspace.write", {"path": "uploads/pic.png", "base64": chunk2, "append": True})
    assert (tmp / "uploads" / "pic.png").read_bytes() == png
    bad_b64 = await rpc(env, "workspace.write", {"path": "uploads/x.bin", "base64": "@@not-base64@@"})
    assert bad_b64["type"] == "error"

    # mkdir (idempotent) and writing onto a directory is rejected
    mk = (await rpc(env, "workspace.mkdir", {"path": "projects/new_dir"}))
    assert mk["type"] == "workspace.mkdir.result"
    assert mk["payload"] == {"path": "projects/new_dir", "name": "new_dir", "kind": "dir"}
    assert (tmp / "projects" / "new_dir").is_dir()
    assert (await rpc(env, "workspace.mkdir", {"path": "projects/new_dir"}))["type"] == "workspace.mkdir.result"
    on_dir = await rpc(env, "workspace.write", {"path": "projects/new_dir", "content": "x"})
    assert on_dir["type"] == "error"

    # download inlines base64
    dl = await rpc(env, "workspace.download", {"path": "uploads/pic.png"})
    assert dl["type"] == "workspace.download.result"
    assert dl["payload"]["mime_type"] == "image/png" and dl["payload"]["size"] == len(png)
    assert _b64.b64decode(dl["payload"]["base64"]) == png
    assert (await rpc(env, "workspace.download", {"path": "projects"}))["type"] == "error"
    missing = await rpc(env, "workspace.download", {"path": "nope.txt"})
    assert missing["payload"]["code"] == "NOT_FOUND"

    # delete file + recursive user folder; root / protected top-level dirs are refused
    d1 = await rpc(env, "workspace.delete", {"path": "notes/todo.md"})
    assert d1["type"] == "workspace.delete.result" and d1["payload"] == {"path": "notes/todo.md", "deleted": True}
    assert not (tmp / "notes" / "todo.md").exists()
    (tmp / "projects" / "new_dir" / "a.txt").write_text("a", encoding="utf-8")
    assert (await rpc(env, "workspace.delete", {"path": "projects"}))["payload"]["deleted"] is True
    assert not (tmp / "projects").exists()
    for protected in ("roles", "skills", "instructions", "", "/"):
        err = await rpc(env, "workspace.delete", {"path": protected})
        assert err["type"] == "error", protected
    assert (tmp / "roles" / "helper" / "intro.md").exists()
    # files inside protected top-level dirs remain editable / deletable
    assert (await rpc(env, "workspace.delete", {"path": "roles/other_role/intro.md"}))["payload"]["deleted"] is True
    # a folder hiding a database is not recursively deleted
    (tmp / "data").mkdir()
    (tmp / "data" / "cache.sqlite3").write_bytes(b"x")
    assert (await rpc(env, "workspace.delete", {"path": "data"}))["type"] == "error"
    assert (tmp / "data" / "cache.sqlite3").exists()


async def test_workspace_mutations_reject_traversal_and_hidden(env) -> None:
    tmp = env["tmp"]
    (tmp / ".env").write_text("SECRET=1", encoding="utf-8")
    cases = ("../outside.txt", "notes/../../outside.txt", "/etc/passwd", ".env", ".env.local", "kesoku.db",
             "kesoku.db-wal", "backup/kesoku.db.bak", ".git/config", "__pycache__/x.pyc", "id.pem")
    for bad in cases:
        for rpc_type, extra in (
            ("workspace.write", {"content": "x"}),
            ("workspace.mkdir", {}),
            ("workspace.delete", {}),
            ("workspace.download", {}),
        ):
            err = await rpc(env, rpc_type, {"path": bad, **extra})
            assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", (rpc_type, bad, err)
    assert (tmp / ".env").read_text(encoding="utf-8") == "SECRET=1"
    assert (tmp / "kesoku.db").exists()
    assert not (tmp.parent / "outside.txt").exists()
    # symlink escaping the workspace is refused
    outside = tmp.parent / f"{tmp.name}_outside"
    outside.mkdir()
    (tmp / "escape").symlink_to(outside, target_is_directory=True)
    err = await rpc(env, "workspace.write", {"path": "escape/pwn.txt", "content": "x"})
    assert err["type"] == "error"
    assert not (outside / "pwn.txt").exists()
    # oversize payload
    big = await rpc(env, "workspace.write", {"path": "big.txt", "content": "x" * (10 * 1024 * 1024 + 1)})
    assert big["type"] == "error"


async def test_workspace_id_and_read_raw_sha256(env) -> None:
    import hashlib
    import re

    tmp = env["tmp"]
    # Root list exposes persistent workspace_id and workspace_cas flag; subdirs do not.
    root_list = (await rpc(env, "workspace.list", {}))["payload"]
    ws_id = root_list["workspace_id"]
    assert re.fullmatch(r"ws_[0-9a-f]{32}", ws_id)
    assert root_list["workspace_cas"] is True

    sub_list = (await rpc(env, "workspace.list", {"rel_path": "roles/helper"}))["payload"]
    assert "workspace_id" not in sub_list
    assert "workspace_cas" not in sub_list

    # Simulating reconnect / restart with a fresh RequestHandlers instance preserves workspace_id.
    env["bot"].requests = commands_mod.RequestHandlers(env["bot"])
    env["bot"]._handlers = env["bot"]._build_handlers()
    root_list_2 = (await rpc(env, "workspace.list", {}))["payload"]
    assert root_list_2["workspace_id"] == ws_id

    # Raw-byte sha256 is computed BEFORE lossy UTF-8 decoding.
    raw_invalid_utf8 = b"header\xff\xfetail\r\n"
    (tmp / "raw.txt").write_bytes(raw_invalid_utf8)
    read_raw = (await rpc(env, "workspace.read", {"rel_path": "raw.txt"}))["payload"]
    expected_raw_sha = hashlib.sha256(raw_invalid_utf8).hexdigest()
    decoded_sha = hashlib.sha256(read_raw["content"].encode("utf-8")).hexdigest()
    assert expected_raw_sha != decoded_sha
    assert read_raw["truncated"] is False
    assert read_raw["sha256"] == expected_raw_sha

    # Truncated text files omit sha256 (or return None).
    (tmp / "huge.txt").write_bytes(b"a" * (commands_mod.WORKSPACE_TEXT_MAX_BYTES + 10))
    read_huge = (await rpc(env, "workspace.read", {"rel_path": "huge.txt"}))["payload"]
    assert read_huge["truncated"] is True
    assert read_huge.get("sha256") is None


async def test_workspace_write_cas_semantics_and_validation(env) -> None:
    import hashlib

    tmp = env["tmp"]

    # 1. expected_sha256=None: create-only succeeds when absent.
    w1 = (
        await rpc(env, "workspace.write", {"path": "cas/log.json", "content": '{"v":1}', "expected_sha256": None})
    )["payload"]
    sha1 = hashlib.sha256(b'{"v":1}').hexdigest()
    assert w1["cas"] is True
    assert w1["sha256"] == sha1
    assert "conflict" not in w1

    # 2. expected_sha256=None: conflicts when file already exists without overwriting.
    c1 = (
        await rpc(env, "workspace.write", {"path": "cas/log.json", "content": '{"v":99}', "expected_sha256": None})
    )["payload"]
    assert c1["conflict"] is True
    assert c1["cas"] is True
    assert c1["path"] == "cas/log.json"
    assert c1["sha256"] == sha1
    assert isinstance(c1["mtime"], float)
    assert (tmp / "cas" / "log.json").read_text(encoding="utf-8") == '{"v":1}'

    # 3. expected_sha256=<matching>: succeeds and updates sha256.
    w2 = (
        await rpc(env, "workspace.write", {"path": "cas/log.json", "content": '{"v":2}', "expected_sha256": sha1})
    )["payload"]
    sha2 = hashlib.sha256(b'{"v":2}').hexdigest()
    assert w2["cas"] is True
    assert w2["sha256"] == sha2
    assert (tmp / "cas" / "log.json").read_text(encoding="utf-8") == '{"v":2}'

    # 4. expected_sha256=<stale>: conflicts without overwriting.
    c2 = (
        await rpc(env, "workspace.write", {"path": "cas/log.json", "content": '{"v":3}', "expected_sha256": sha1})
    )["payload"]
    assert c2["conflict"] is True
    assert c2["cas"] is True
    assert c2["sha256"] == sha2
    assert (tmp / "cas" / "log.json").read_text(encoding="utf-8") == '{"v":2}'

    # 5. expected_sha256=<hex> on missing file: conflicts with sha256=None, mtime=None.
    c3 = (
        await rpc(env, "workspace.write", {"path": "cas/missing.json", "content": "{}", "expected_sha256": sha1})
    )["payload"]
    assert c3 == {"conflict": True, "cas": True, "path": "cas/missing.json", "sha256": None, "mtime": None}
    assert not (tmp / "cas" / "missing.json").exists()

    # 6. Raw-byte CAS works even when disk file has invalid UTF-8 bytes.
    raw_bytes = b"bad\xffbytes"
    (tmp / "cas" / "raw.txt").write_bytes(raw_bytes)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    bad_utf8_sha = hashlib.sha256(raw_bytes.decode("utf-8", errors="replace").encode("utf-8")).hexdigest()
    c_raw = (
        await rpc(env, "workspace.write", {"path": "cas/raw.txt", "content": "ok", "expected_sha256": bad_utf8_sha})
    )["payload"]
    assert c_raw["conflict"] is True and c_raw["sha256"] == raw_sha
    w_raw = (
        await rpc(env, "workspace.write", {"path": "cas/raw.txt", "content": "ok", "expected_sha256": raw_sha})
    )["payload"]
    assert w_raw["cas"] is True and w_raw["sha256"] == hashlib.sha256(b"ok").hexdigest()

    # 7. Validation: expected_sha256 + append is forbidden; malformed hashes are rejected.
    for bad_payload in (
        {"path": "cas/log.json", "content": "x", "append": True, "expected_sha256": None},
        {"path": "cas/log.json", "content": "x", "append": True, "expected_sha256": sha2},
        {"path": "cas/log.json", "content": "x", "expected_sha256": ""},
        {"path": "cas/log.json", "content": "x", "expected_sha256": "A" * 64},
        {"path": "cas/log.json", "content": "x", "expected_sha256": "a" * 63},
        {"path": "cas/log.json", "content": "x", "expected_sha256": "g" * 64},
        {"path": "cas/log.json", "content": "x", "expected_sha256": 12345},
        {"path": "cas/log.json", "content": "x", "expected_sha256": True},
    ):
        err = await rpc(env, "workspace.write", bad_payload)
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", (bad_payload, err)

    # 8. append=True returns sha256 of the complete post-append bytes and cas=True.
    a1 = (await rpc(env, "workspace.write", {"path": "cas/app.txt", "content": "hello "}))["payload"]
    assert a1["cas"] is True and a1["sha256"] == hashlib.sha256(b"hello ").hexdigest()
    a2 = (await rpc(env, "workspace.write", {"path": "cas/app.txt", "content": "world", "append": True}))["payload"]
    assert a2["cas"] is True and a2["sha256"] == hashlib.sha256(b"hello world").hexdigest()


async def test_workspace_concurrent_cas_and_path_lock_serialization(env, monkeypatch) -> None:
    import hashlib
    import threading

    tmp = env["tmp"]
    handlers = env["bot"].requests

    # Case A: Two concurrent create-only CAS writes (expected_sha256=None) -> strictly 1 succeeds, 1 conflicts.
    r1, r2 = await asyncio.gather(
        rpc(env, "workspace.write", {"path": "race/create.json", "content": '{"who":"A"}', "expected_sha256": None}),
        rpc(env, "workspace.write", {"path": "race/create.json", "content": '{"who":"B"}', "expected_sha256": None}),
    )
    payloads = [r1["payload"], r2["payload"]]
    winners = [p for p in payloads if not p.get("conflict")]
    losers = [p for p in payloads if p.get("conflict")]
    assert len(winners) == 1 and len(losers) == 1
    assert losers[0]["cas"] is True
    assert losers[0]["sha256"] == winners[0]["sha256"]
    assert hashlib.sha256((tmp / "race" / "create.json").read_bytes()).hexdigest() == winners[0]["sha256"]

    # Case B: Two concurrent CAS writes with the same expected_sha256 -> strictly 1 succeeds, 1 conflicts.
    base_sha = winners[0]["sha256"]
    r3, r4 = await asyncio.gather(
        rpc(
            env,
            "workspace.write",
            {"path": "race/create.json", "content": '{"who":"C"}', "expected_sha256": base_sha},
        ),
        rpc(
            env,
            "workspace.write",
            {"path": "race/create.json", "content": '{"who":"D"}', "expected_sha256": base_sha},
        ),
    )
    payloads2 = [r3["payload"], r4["payload"]]
    winners2 = [p for p in payloads2 if not p.get("conflict")]
    losers2 = [p for p in payloads2 if p.get("conflict")]
    assert len(winners2) == 1 and len(losers2) == 1
    assert losers2[0]["sha256"] == winners2[0]["sha256"]
    assert hashlib.sha256((tmp / "race" / "create.json").read_bytes()).hexdigest() == winners2[0]["sha256"]

    # Case C: Non-CAS write, CAS write, and delete share the exact same per-canonical-path lock (zero overlap).
    (tmp / "race" / "shared.txt").write_text("init", encoding="utf-8")
    init_sha = hashlib.sha256(b"init").hexdigest()
    active_lock = threading.Lock()
    active_count = 0
    max_concurrent = 0
    real_replace = os.replace
    real_unlink = os.unlink

    def tracked_replace(src: str, dst: str) -> None:
        nonlocal active_count, max_concurrent
        if dst.endswith("shared.txt"):
            with active_lock:
                active_count += 1
                max_concurrent = max(max_concurrent, active_count)
            try:
                time.sleep(0.05)
                real_replace(src, dst)
            finally:
                with active_lock:
                    active_count -= 1
        else:
            real_replace(src, dst)

    def tracked_unlink(p: str) -> None:
        nonlocal active_count, max_concurrent
        if str(p).endswith("shared.txt"):
            with active_lock:
                active_count += 1
                max_concurrent = max(max_concurrent, active_count)
            try:
                time.sleep(0.05)
                real_unlink(p)
            finally:
                with active_lock:
                    active_count -= 1
        else:
            real_unlink(p)

    monkeypatch.setattr(os, "replace", tracked_replace)
    monkeypatch.setattr(os, "unlink", tracked_unlink)

    await asyncio.gather(
        rpc(env, "workspace.write", {"path": "race/shared.txt", "content": "non-cas"}),
        rpc(env, "workspace.write", {"path": "race/shared.txt", "content": "cas", "expected_sha256": init_sha}),
        rpc(env, "workspace.delete", {"path": "race/shared.txt"}),
    )
    assert max_concurrent == 1
    # Ref-counted path lock map must not leak entries after operations complete.
    assert handlers._workspace_locks == {}


async def test_workspace_list_survives_workspace_id_db_error(env, monkeypatch) -> None:
    tmp = env["tmp"]
    (tmp / "README.md").write_text("hi", encoding="utf-8")
    handlers = env["bot"].requests
    handlers._workspace_id = None

    def boom() -> str:
        raise RuntimeError("sqlite locked")

    monkeypatch.setattr(env["bot"].sync_db, "get_or_create_workspace_id", boom)
    res = await rpc(env, "workspace.list", {})
    assert res["type"] == "workspace.list.result"
    payload = res["payload"]
    assert any(e["name"] == "README.md" for e in payload["entries"])
    assert "workspace_id" not in payload
    assert "workspace_cas" not in payload


async def test_workspace_path_lock_held_until_cancelled_thread_finishes(env, monkeypatch) -> None:
    import threading

    tmp = env["tmp"]
    handlers = env["bot"].requests
    (tmp / "cancel.txt").write_text("v0", encoding="utf-8")

    entered = threading.Event()
    release = threading.Event()
    overlap = False
    in_flight = False
    state_lock = threading.Lock()
    real_replace = os.replace

    def slow_replace(src: str, dst: str) -> None:
        nonlocal overlap, in_flight
        if dst.endswith("cancel.txt"):
            with state_lock:
                if in_flight:
                    overlap = True
                in_flight = True
            entered.set()
            try:
                release.wait(timeout=2.0)
                real_replace(src, dst)
            finally:
                with state_lock:
                    in_flight = False
        else:
            real_replace(src, dst)

    monkeypatch.setattr(os, "replace", slow_replace)

    ctx = commands_mod.RequestContext(device_id="dev1", request_id="req1", request_type="workspace.write")
    t1 = asyncio.create_task(handlers.handle_workspace_write(ctx, {"path": "cancel.txt", "content": "v1"}))
    await asyncio.to_thread(entered.wait, 2.0)
    assert entered.is_set()

    # Cancel t1 while its worker thread is still inside os.replace; start a second write on the same path.
    t1.cancel()
    t2 = asyncio.create_task(handlers.handle_workspace_write(ctx, {"path": "cancel.txt", "content": "v2"}))
    await asyncio.sleep(0.05)
    # Lock must still be held (t2 cannot finish while t1's thread is blocked).
    assert not t2.done()
    assert not overlap

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await t1
    r2 = await t2
    assert r2["cas"] is True
    assert not overlap
    assert (tmp / "cancel.txt").read_text(encoding="utf-8") == "v2"
    assert handlers._workspace_locks == {}


async def test_mode_stop_triggers_mode_exit_extraction(env, monkeypatch) -> None:
    bot = env["bot"]
    calls: list[tuple[str, str]] = []

    class FakeConsolidator:
        async def notify_close(self, session_id: str, role: str | None = None, reason: str = "close") -> bool:
            calls.append((session_id, reason))
            return True

    env["gw"].context.memory_consolidator = FakeConsolidator()
    sent: list[str] = []

    async def fake_ingest(**kw: Any) -> dict[str, Any]:
        sent.append(kw["text"])
        return {"ok": True}

    monkeypatch.setattr(bot, "ingest_app_message", fake_ingest)
    monkeypatch.setattr(bot.policy, "current_mode", lambda sid: "quiz")
    await bot.stop_mode("s1", "dev-1", None)
    assert calls == [("s1", "mode_exit")] and sent

    calls.clear()
    monkeypatch.setattr(bot.policy, "current_mode", lambda sid: "chat")
    await bot.stop_mode("s1", "dev-1", None)
    assert calls == []

    # Switching from one interactive mode straight into another also closes out the previous one.
    sid = await create_session(env)
    monkeypatch.setattr(bot.policy, "current_mode", lambda sid: "story")
    await bot.start_mode(sid, "quiz", "dev-1")
    assert calls == [(sid, "mode_exit")]


# ---------------------------------------------------------------------------------------------- v0.3.6


class _SentenceLLM:
    def __init__(self, content: str) -> None:
        self.content = content
        self.prompts: list[str] = []

    async def generate(self, prompt: str, **_: Any) -> Any:
        self.prompts.append(prompt)
        await asyncio.sleep(0.05)
        return type("Res", (), {"content": self.content})()


_SENTENCE_YAML = """```yaml
- surface: こんにちは
  reading: こんにちは
  pos: 寒暄语
  gloss_zh: 你好
- surface: 今日
  reading: きょう
  pos: 名词
  gloss_zh: 今天
- surface: よろしくね
  reading: よろしくね
  pos: 惯用表达
  gloss_zh: 请多关照哦
  lemma: よろしく
```"""


async def test_lexical_explain_analyzes_whole_sentence_once(env, monkeypatch) -> None:
    sid = await create_session(env)
    llm = _SentenceLLM(_SENTENCE_YAML)
    monkeypatch.setattr(env["ctx"], "get_llm", lambda *a, **k: llm)
    text = "こんにちは！今日もよろしくね。"

    first = await rpc(env, "lexical.explain", {"session_id": sid, "text": text, "token": "今日"})
    assert first["type"] != "error", first
    body = first["payload"]
    assert body["token"]["surface"] == "今日" and body["token"]["reading"] == "きょう"
    assert [t["surface"] for t in body["tokens"]] == ["こんにちは", "今日", "よろしくね"]
    assert "こんにちは！今日もよろしくね。" in llm.prompts[0]
    assert "自然意群" in llm.prompts[0]
    assert "JSON" in llm.prompts[0]
    assert "**今日**" in body["explanation_markdown"]
    assert body["cached"] is False

    # Another word of the same sentence: served from the sentence cache, zero extra LLM calls.
    second = await rpc(env, "lexical.explain", {"session_id": sid, "text": text, "token": "よろしくね"})
    assert second["payload"]["token"]["gloss_zh"] == "请多关照哦"
    # A sub-span of a cached chunk is answered from its chunk (surface is the tapped token).
    sub = await rpc(env, "lexical.explain", {"session_id": sid, "text": text, "token": "よろしく"})
    assert sub["payload"]["token"]["surface"] == "よろしく"
    assert "よろしくね" in sub["payload"]["token"]["note"]
    assert len(llm.prompts) == 1

    # Concurrent taps on a new sentence share one in-flight analysis.
    text2 = "今日はよろしくね"
    replies = await asyncio.gather(
        rpc(env, "lexical.explain", {"session_id": sid, "text": text2, "token": "今日"}),
        rpc(env, "lexical.explain", {"session_id": sid, "text": text2, "token": "よろしくね"}),
    )
    assert all(r["type"] != "error" for r in replies)
    assert len(llm.prompts) == 2


def test_parse_lexical_tokens_guarantees_target_entry() -> None:
    from kesoku.gateway.chatbot.app.commands import _parse_lexical_tokens

    toks = _parse_lexical_tokens("行こう", "- surface: 行こうよ\n  reading: いこうよ\n  gloss_zh: 走吧\n")
    assert toks[-1]["surface"] == "行こう" and toks[-1]["gloss_zh"] == "走吧"
    wrapped = _parse_lexical_tokens("猫", "tokens:\n  - surface: 猫\n    reading: ねこ\n")
    assert wrapped == [{"surface": "猫", "reading": "ねこ"}]
    single = _parse_lexical_tokens("犬", "reading: いぬ\ngloss_zh: 狗\n")
    assert single[-1]["surface"] == "犬" and single[-1]["reading"] == "いぬ"


async def test_media_hydrate_pkmn_art_and_staging_refs(env) -> None:
    sid = await create_session(env)
    tmp = env["tmp"]
    art = tmp / "games" / "pokemon_assistant" / "data" / "art"
    art.mkdir(parents=True)
    (art / "0987.webp").write_bytes(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
    ok = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "[file:pkmn/0987.webp]"})
    assert ok["type"] == "media.ready", ok
    ok2 = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "games/pokemon_assistant/data/art/0987.webp"})
    assert ok2["type"] == "media.ready", ok2

    staging = tmp / "sessions" / sid
    (staging / "out").mkdir(parents=True, exist_ok=True)
    (staging / "out" / "card.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    st = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "out/card.png"})
    assert st["type"] == "media.ready", st

    (tmp / "secret.txt").write_text("s", encoding="utf-8")
    for ref in ("pkmn/../../../../secret.txt", "pkmn/missing.webp", "games/../secret.txt", "pkmn/\x00.webp"):
        bad = await rpc(env, "media.hydrate", {"session_id": sid, "ref": ref})
        assert bad["type"] == "error" and bad["payload"]["code"] in ("NOT_FOUND", "BAD_REQUEST"), ref


_LISTING = (
    "\n\nAttachments:\n"
    "[Attachment: voice.m4a (audio/mp4) saved at /ws/s1/uploads/voice.m4a — image/audio attachments are already "
    "visible to you in this message; do not call analyze_media on them]\n"
    "[Attachment: menu.jpg (image/jpeg) saved at /ws/s1/uploads/menu.jpg — image/audio attachments are already "
    "visible to you in this message; do not call analyze_media on them]"
)


def _user(content: str, metadata: dict | None = None) -> Message:
    return Message(
        session_id="s1", chatbot_id="app", channel_id="app:s1", sender="dev-1", role=MessageRole.USER,
        content=content, metadata=metadata or {},
    )


# origin: tests/gateway/chatbot/app/test_v037_user_attachments.py
def test_record_exposes_structured_attachments_and_clean_text() -> None:
    meta = {
        "display_text": "帮我听听",
        "attachments": [
            {"path": "/ws/s1/uploads/voice.m4a", "mime_type": "audio/mp4", "filename": "voice.m4a",
             "object": "media/s1/voice.m4a", "bytes": 1234},
        ],
    }
    rec = message_to_record(_user("帮我听听" + _LISTING, meta), "app")
    assert rec["text"] == "帮我听听"
    assert rec["attachments"] == [
        {"ref": "/ws/s1/uploads/voice.m4a", "mime": "audio/mp4", "filename": "voice.m4a",
         "object": "media/s1/voice.m4a", "bytes": 1234},
    ]


# origin: tests/gateway/chatbot/app/test_v037_user_attachments.py
def test_listing_is_stripped_and_parsed_without_metadata() -> None:
    """Cross-channel / legacy rows without `attachments` metadata: strip the listing and recover the pills."""
    msg = _user("这是什么？" + _LISTING)
    assert user_display_text(msg) == "这是什么？"
    atts = user_attachments(msg)
    assert [(a["filename"], a["mime"], a["ref"]) for a in atts] == [
        ("voice.m4a", "audio/mp4", "/ws/s1/uploads/voice.m4a"),
        ("menu.jpg", "image/jpeg", "/ws/s1/uploads/menu.jpg"),
    ]
    rec = message_to_record(msg, "app")
    assert "saved at" not in rec["text"] and "Attachments:" not in rec["text"]
    assert len(rec["attachments"]) == 2


# origin: tests/gateway/chatbot/app/test_v037_user_attachments.py
def test_attachment_only_message_has_empty_text() -> None:
    msg = _user("Attachments:\n[Attachment: rec.webm (audio/webm) saved at /ws/s1/uploads/rec.webm]")
    rec = message_to_record(msg, "app")
    assert rec["text"] == ""
    assert rec["attachments"][0]["mime"] == "audio/webm" and rec["attachments"][0]["object"] == ""


# origin: tests/gateway/chatbot/app/test_v037_user_attachments.py
def test_metadata_mime_fallback_from_extension() -> None:
    msg = _user("hi", {"attachments": [{"path": "/ws/a/clip.wav"}]})
    assert user_attachments(msg)[0]["mime"] == "audio/x-wav" or user_attachments(msg)[0]["mime"].startswith("audio/")


# origin: tests/gateway/chatbot/app/test_v037_user_attachments.py
def test_plain_text_mentioning_attachments_is_untouched() -> None:
    msg = _user("Attachments: none today")
    assert user_display_text(msg) == "Attachments: none today"
    assert user_attachments(msg) == []


TRANSLATOR_DEFAULT_PROMPT = "进入通用极速翻译模式：日语⇄简中，零寒暄。"


@pytest.fixture
async def translator_env(tmp_path, monkeypatch):
    """Gateway + AppChatbot (FakeLink) with a translator mode using the v0.3.7 prefs schema."""
    db_path = str(tmp_path / "kesoku.db")
    cfg = KesokuConfig(
        workspace=WorkspaceConfig(
            db_path=db_path,
            roles_dir=str(tmp_path / "roles"),
            sessions_dir=str(tmp_path / "sessions"),
            skills_dir=str(tmp_path / "skills"),
        )
    )
    cfg.agent_working_dir = str(tmp_path)
    app_cfg = AppConfig(
        enabled=True,
        default_role="helper",
        lexical_prewarm=False,
        allowed_models=["model-a"],
        modes=[
            AppModeConfig(id="chat", title="Chat"),
            AppModeConfig(
                id="translator",
                title="通用翻译",
                launch_prompt=TRANSLATOR_DEFAULT_PROMPT,
                prefs_schema={
                    "native_lang": "string",
                    "foreign_langs": "list",
                    "src_lang": "string",
                    "dst_lang": "string",
                    "formality": ["polite", "casual"],
                },
            ),
        ],
    )
    cfg.chatbots.app = [app_cfg]
    monkeypatch.setattr(kesoku.config, "_global_config", cfg)
    DatabaseManager(db_path).init_tables()
    (tmp_path / "roles" / "helper").mkdir(parents=True)
    (tmp_path / "roles" / "helper" / "intro.md").write_text("# helper\nA test role.\n", encoding="utf-8")
    ctx = KesokuContext(config=cfg)
    gw = Gateway(context=ctx)
    link = FakeLink()
    bot = AppChatbot("app", gw, app_cfg, link=link)
    await asyncio.to_thread(bot.policy.seed_defaults_sync)
    yield {"bot": bot, "link": link, "gw": gw, "cfg": cfg, "ctx": ctx, "tmp": tmp_path}


def _msg(sid: str, role: MessageRole, content: str, **kw: Any) -> Message:
    return Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", content=content, role=role,
                   type=MessageType.TEXT, **kw)


def _finals(link: FakeLink, sid: str) -> list[dict[str, Any]]:
    return [e for e in link.of_type("message.final") if e["session_id"] == sid]


async def _start_translator(translator_env, monkeypatch, sid: str, prefs: dict[str, Any] | None = None) -> str:
    sent: list[str] = []

    async def fake_ingest(**kw: Any) -> dict[str, Any]:
        sent.append(kw["text"])
        return {"ok": True}

    monkeypatch.setattr(translator_env["bot"], "ingest_app_message", fake_ingest)
    payload: dict[str, Any] = {"session_id": sid, "mode_id": "translator"}
    if prefs is not None:
        payload["prefs"] = prefs
    reply = await rpc(translator_env, "mode.start", payload)
    assert reply["type"] == "mode.start.result", reply
    return sent[-1]


async def _send(translator_env: dict[str, Any], sid: str, cid: str, text: str = "hi") -> str:
    ack = await rpc(translator_env, "message.send", {"session_id": sid, "client_msg_id": cid, "text": text})
    assert ack["type"] == "message.ack", ack
    return str(ack["payload"]["message_id"])


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_missing_voice_first_attempt_self_heals_without_duplicate_final(translator_env) -> None:
    bot, link, gw = translator_env["bot"], translator_env["link"], translator_env["gw"]
    sid = await create_session(translator_env)
    staging = translator_env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    gw.post = capture
    user = _msg(sid, MessageRole.USER, "穿毛衣", sender="dev-1", status=MessageStatus.PROCESSED)
    await gw.db.save_message(user)

    broken = _msg(sid, MessageRole.ASSISTANT, "哼，才不是为你穿的！\n[voice: sweater_tsun.wav]", sender="Kesoku",
                  parent_id=user.id, status=MessageStatus.PENDING)
    await gw.db.save_message(broken)
    await bot.render_outgoing_message(broken)

    # The broken first attempt is never shown: no message.final, no media.failed, status ERROR.
    assert _finals(link, sid) == []
    assert not [e for e in link.of_type("media.failed") if e["session_id"] == sid]
    assert (await gw.db.get_message(broken.id)).status == MessageStatus.ERROR
    assert link.of_type("stream.clear")[-1]["payload"]["turn_id"] == user.id
    healing = [m for m in posted if (m.metadata or {}).get("is_self_healing_retry")]
    assert len(healing) == 1 and healing[0].role == MessageRole.SYSTEM
    assert healing[0].metadata["failed_path"] == "sweater_tsun.wav"
    assert "[voice: sweater_tsun.wav]" in healing[0].content
    # Not reported as a generic delivery failure (no user-facing error text was sent).
    assert not [m for m in posted if m.role == MessageRole.ASSISTANT]

    # Healed retry: the voice clip now exists -> exactly one message.final + media.ready.
    (staging / "sweater_tsun.wav").write_bytes(b"RIFF....WAVEfmt ")
    healed = _msg(sid, MessageRole.ASSISTANT, "哼，才不是为你穿的！\n[voice: sweater_tsun.wav]", sender="Kesoku",
                  parent_id=healing[0].id, status=MessageStatus.PENDING)
    await gw.db.save_message(healed)
    await bot.render_outgoing_message(healed)
    finals = _finals(link, sid)
    assert [f["payload"]["message_id"] for f in finals] == [healed.id]
    assert [e for e in link.of_type("media.ready") if e["payload"]["message_id"] == healed.id]
    assert (await gw.db.get_message(healed.id)).status == MessageStatus.DELIVERED

    hist = (await rpc(translator_env, "history.page", {"session_id": sid}))["payload"]["messages"]
    ids = [m["message_id"] for m in hist]
    assert broken.id not in ids and healed.id in ids and user.id in ids


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_self_healing_retry_with_still_missing_media_is_delivered_once(translator_env) -> None:
    bot, link, gw = translator_env["bot"], translator_env["link"], translator_env["gw"]
    sid = await create_session(translator_env)
    healing = _msg(sid, MessageRole.SYSTEM, "File transmission failed", sender="System",
                   status=MessageStatus.PROCESSED, metadata={"is_self_healing_retry": True, "failed_path": "x.wav"})
    await gw.db.save_message(healing)
    retry = _msg(sid, MessageRole.ASSISTANT, "again\n[voice: still_missing.wav]", sender="Kesoku",
                 parent_id=healing.id, status=MessageStatus.PENDING)
    await gw.db.save_message(retry)
    await bot.render_outgoing_message(retry)
    # Retry turns skip the pre-flight (no infinite healing loop): the final is shown once.
    assert [f["payload"]["message_id"] for f in _finals(link, sid)] == [retry.id]
    assert (await gw.db.get_message(retry.id)).status == MessageStatus.DELIVERED


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_preflight_accepts_existing_files_and_deferred_sidecars(translator_env) -> None:
    bot, gw = translator_env["bot"], translator_env["gw"]
    sid = await create_session(translator_env)
    staging = translator_env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "ok.png").write_bytes(b"\x89PNG")
    (staging / "failed.wav.error.json").write_text(json.dumps({"error": "tts down"}), encoding="utf-8")
    user = _msg(sid, MessageRole.USER, "hi", sender="dev-1", status=MessageStatus.PROCESSED)
    await gw.db.save_message(user)
    msg = _msg(sid, MessageRole.ASSISTANT, "x", sender="Kesoku", parent_id=user.id, status=MessageStatus.PENDING)
    await gw.db.save_message(msg)
    await bot._preflight_self_healing(msg, [])
    await bot._preflight_self_healing(
        msg,
        [MediaJob(placeholder_id="ph_1", kind="file", ref="ok.png"),
         MediaJob(placeholder_id="ph_2", kind="voice", ref="failed.wav")],
    )
    with pytest.raises(DeliveryAbortedError):
        await bot._preflight_self_healing(msg, [MediaJob(placeholder_id="ph_3", kind="file", ref="nope.png")])


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_card_ref_resolvable_only_via_hydration_roots_never_aborts(translator_env) -> None:
    bot, link, gw = translator_env["bot"], translator_env["link"], translator_env["gw"]
    sid = await create_session(translator_env)
    art = translator_env["tmp"] / "games" / "pokemon_assistant" / "data" / "art"
    art.mkdir(parents=True, exist_ok=True)
    (art / "0987.webp").write_bytes(b"RIFF....WEBP")
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    gw.post = capture
    user = _msg(sid, MessageRole.USER, "show", sender="dev-1", status=MessageStatus.PROCESSED)
    await gw.db.save_message(user)
    content = "```card\nkind: info_card\ntitle: Flutter Mane\nimage: \"[file: pkmn/0987.webp]\"\n```"
    final = _msg(sid, MessageRole.ASSISTANT, content, sender="Kesoku", parent_id=user.id,
                 status=MessageStatus.PENDING)
    await gw.db.save_message(final)
    await bot.render_outgoing_message(final)

    finals = _finals(link, sid)
    assert [f["payload"]["message_id"] for f in finals] == [final.id]
    pid = finals[0]["payload"]["segments"][0]["media"]["image"]
    ready = [e for e in link.of_type("media.ready") if e["payload"]["placeholder_id"] == pid]
    assert ready and ready[0]["payload"]["ref"] == "pkmn/0987.webp"
    assert not [e for e in link.of_type("media.failed") if e["session_id"] == sid]
    assert not [m for m in posted if (m.metadata or {}).get("is_self_healing_retry")]
    assert (await gw.db.get_message(final.id)).status == MessageStatus.DELIVERED

    # An artwork ref that the hydrator cannot find either still triggers the pre-flight self-healing.
    missing = _msg(sid, MessageRole.ASSISTANT, content.replace("0987", "9999"), sender="Kesoku", parent_id=user.id,
                   status=MessageStatus.PENDING)
    await gw.db.save_message(missing)
    await bot.render_outgoing_message(missing)
    assert len(_finals(link, sid)) == 1
    assert (await gw.db.get_message(missing.id)).status == MessageStatus.ERROR


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_history_page_hides_error_assistant_but_keeps_error_user_messages(translator_env) -> None:
    gw = translator_env["gw"]
    sid = await create_session(translator_env)
    u = _msg(sid, MessageRole.USER, "user text", sender="dev-1", status=MessageStatus.ERROR)
    a_err = _msg(sid, MessageRole.ASSISTANT, "aborted", sender="Kesoku", status=MessageStatus.ERROR)
    a_ok = _msg(sid, MessageRole.ASSISTANT, "fine", sender="Kesoku", status=MessageStatus.DELIVERED)
    for m in (u, a_err, a_ok):
        await gw.db.save_message(m)
    visible = [m.id for m in translator_env["bot"].sync_db.get_messages_page(sid, visible_only=True)]
    assert u.id in visible and a_ok.id in visible and a_err.id not in visible
    everything = [m.id for m in translator_env["bot"].sync_db.get_messages_page(sid, visible_only=False)]
    assert a_err.id in everything


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_prefs_schema_list_rule(translator_env) -> None:
    sid = await create_session(translator_env)
    ok = await rpc(translator_env, "mode.prefs.set", {"session_id": sid,
                                           "prefs": {"native_lang": "zh-CN", "foreign_langs": ["ja", "en", "ko"]}})
    assert ok["payload"]["prefs"] == {"native_lang": "zh-CN", "foreign_langs": ["ja", "en", "ko"]}
    for bad in ("ja,en", ["x" * 41], [f"l{i}" for i in range(17)], ["ja", 3]):
        err = await rpc(translator_env, "mode.prefs.set", {"session_id": sid, "prefs": {"foreign_langs": bad}})
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad
    edge = await rpc(translator_env, "mode.prefs.set", {"session_id": sid, "prefs": {"foreign_langs": ["y" * 40] * 16}})
    assert edge["type"] == "mode.prefs.set.result", edge
    bad_formality = await rpc(translator_env, "mode.prefs.set", {"session_id": sid, "prefs": {"formality": "rude"}})
    assert bad_formality["payload"]["code"] == "BAD_REQUEST"


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_prefs_sync_updates_translator_json(translator_env) -> None:
    sid = await create_session(translator_env)
    game = translator_env["tmp"] / "sessions" / sid / "game"
    game.mkdir(parents=True, exist_ok=True)
    (game / "translator.json").write_text(json.dumps({"src_lang": "ja", "dst_lang": "zh-CN", "turns": 3}),
                                          encoding="utf-8")
    prefs = {"native_lang": "en", "foreign_langs": ["ja", "fr"], "src_lang": "fr", "dst_lang": "en",
             "formality": "casual"}
    await rpc(translator_env, "mode.prefs.set", {"session_id": sid, "prefs": prefs})
    data = json.loads((game / "translator.json").read_text(encoding="utf-8"))
    assert data == {**prefs, "turns": 3}
    md = (translator_env["tmp"] / "sessions" / sid / "context" / "05-app-prefs.md").read_text(encoding="utf-8")
    assert "`native_lang`: en" in md


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_prefs_sync_does_not_create_translator_json(translator_env) -> None:
    sid = await create_session(translator_env)
    await rpc(translator_env, "mode.prefs.set", {"session_id": sid, "prefs": {"native_lang": "ja"}})
    assert not (translator_env["tmp"] / "sessions" / sid / "game" / "translator.json").exists()


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_translator_start_uses_default_prompt_without_language_prefs(translator_env, monkeypatch) -> None:
    sid = await create_session(translator_env)
    assert await _start_translator(translator_env, monkeypatch, sid) == TRANSLATOR_DEFAULT_PROMPT


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_translator_start_builds_prompt_from_stored_prefs_and_syncs_staging(translator_env, monkeypatch) -> None:
    sid = await create_session(translator_env)
    game = translator_env["tmp"] / "sessions" / sid / "game"
    game.mkdir(parents=True, exist_ok=True)
    (game / "translator.json").write_text(json.dumps({"src_lang": "ja", "dst_lang": "zh-CN"}), encoding="utf-8")
    await asyncio.to_thread(
        translator_env["bot"].sync_db.upsert_app_session_prefs, sid,
        mode_prefs={"native_lang": "zh-CN", "foreign_langs": ["en", "ja"], "src_lang": "zh-CN", "dst_lang": "ko"},
    )
    prompt = await _start_translator(translator_env, monkeypatch, sid)
    assert prompt == "进入通用极速翻译模式：母语 zh-CN ⇄ 常用外语 ko（常用外语：en、ja），零寒暄。"
    data = json.loads((game / "translator.json").read_text(encoding="utf-8"))
    assert data["dst_lang"] == "ko" and data["native_lang"] == "zh-CN" and data["foreign_langs"] == ["en", "ja"]


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_translator_start_payload_prefs_override_and_persist(translator_env, monkeypatch) -> None:
    sid = await create_session(translator_env)
    prompt = await _start_translator(translator_env, monkeypatch, sid, {"native_lang": "ja", "foreign_langs": ["en"]})
    assert prompt == "进入通用极速翻译模式：母语 ja ⇄ 常用外语 en，零寒暄。"
    stored = translator_env["bot"].sync_db.get_app_session_prefs(sid)["mode_prefs"]
    assert stored == {"native_lang": "ja", "foreign_langs": ["en"]}
    md = (translator_env["tmp"] / "sessions" / sid / "context" / "05-app-prefs.md").read_text(encoding="utf-8")
    assert "`native_lang`: ja" in md

    # Explicit foreign<->foreign pair (neither side is the native language).
    prompt = await _start_translator(translator_env, monkeypatch, sid, {"src_lang": "en", "dst_lang": "fr"})
    assert prompt == "进入通用极速翻译模式：母语 ja，当前外语对 en ⇄ fr，零寒暄。"

    for bad_prefs in ({"formality": "rude"}, {"unknown_key": "x"}, {"foreign_langs": "ja"}):
        bad = await rpc(translator_env, "mode.start", {"session_id": sid, "mode_id": "translator", "prefs": bad_prefs})
        assert bad["type"] == "error" and bad["payload"]["code"] == "BAD_REQUEST", bad_prefs
    not_obj = await rpc(translator_env, "mode.start", {"session_id": sid, "mode_id": "translator", "prefs": ["x"]})
    assert not_obj["payload"]["code"] == "BAD_REQUEST"
    # Rejected prefs never overwrite the stored ones.
    assert translator_env["bot"].sync_db.get_app_session_prefs(sid)["mode_prefs"]["native_lang"] == "ja"


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_translator_start_src_dst_only_defaults_native(translator_env, monkeypatch) -> None:
    sid = await create_session(translator_env)
    prompt = await _start_translator(translator_env, monkeypatch, sid, {"src_lang": "ja", "dst_lang": "zh-CN"})
    assert prompt == "进入通用极速翻译模式：母语 zh-CN ⇄ 常用外语 ja，零寒暄。"


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_translator_native_only_prompt_avoids_native_as_foreign(translator_env, monkeypatch) -> None:
    sid = await create_session(translator_env)
    prompt = await _start_translator(translator_env, monkeypatch, sid, {"native_lang": "ja"})
    assert prompt == "进入通用极速翻译模式：母语 ja ⇄ 常用外语 en，零寒暄。"


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_session_create_with_translator_mode_and_prefs(translator_env, monkeypatch) -> None:
    bot, gw = translator_env["bot"], translator_env["gw"]
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    monkeypatch.setattr(gw, "post", capture)
    prefs = {"native_lang": "zh-CN", "foreign_langs": ["ja", "en", "ko"], "src_lang": "ja", "dst_lang": "zh-CN"}
    # Default session.create defers the mode launch prompt until the user's first message so no turn is wasted.
    sid = await create_session(translator_env, mode="translator", prefs=prefs)
    stored = bot.sync_db.get_app_session_prefs(sid)
    assert stored["mode_prefs"] == prefs
    assert stored["pending_mode"] == "translator"
    assert bot.policy.current_mode(sid) == "translator"
    assert posted == []

    # When the user sends their first message, the mode launch prompt is automatically prepended to the LLM content
    # while display_text preserves only what the user typed.
    await rpc(translator_env, "message.send", {"session_id": sid, "client_msg_id": "m1", "text": "すみません"})
    assert len(posted) == 1
    assert "进入通用极速翻译模式：母语 zh-CN ⇄ 常用外语 ja（常用外语：ja、en、ko），零寒暄。" in posted[0].content
    assert "すみません" in posted[0].content
    assert posted[0].metadata["display_text"] == "すみません"
    assert posted[0].metadata["mode_hint"] == "translator"
    assert bot.sync_db.get_app_session_prefs(sid)["pending_mode"] is None

    # Switching mode before any message is sent (defer=True) updates pending_mode without posting a message.
    sid_defer = await create_session(translator_env)
    d_res = await rpc(
        translator_env, "mode.start", {"session_id": sid_defer, "mode_id": "translator", "prefs": prefs, "defer": True}
    )
    assert d_res["payload"]["deferred"] is True
    assert bot.policy.current_mode(sid_defer) == "translator"
    assert len(posted) == 1
    s_res = await rpc(translator_env, "mode.stop", {"session_id": sid_defer, "defer": True})
    assert s_res["payload"]["deferred"] is True
    assert bot.policy.current_mode(sid_defer) == "chat"

    # chat-mode session.create just persists prefs.
    sid2 = await create_session(translator_env, prefs={"native_lang": "en"})
    assert bot.sync_db.get_app_session_prefs(sid2)["mode_prefs"] == {"native_lang": "en"}
    assert len(posted) == 1

    # Invalid prefs are rejected before any session is created.
    before = len((await rpc(translator_env, "session.list", {"limit": 50}))["payload"]["sessions"])
    bad = await rpc(translator_env, "session.create", {"mode": "translator", "prefs": {"formality": "rude"}})
    assert bad["type"] == "error" and bad["payload"]["code"] == "BAD_REQUEST"
    assert len((await rpc(translator_env, "session.list", {"limit": 50}))["payload"]["sessions"]) == before


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_v038_turn_active_immediately_after_ingest_and_cleared_on_final(translator_env) -> None:
    bot, link, gw = translator_env["bot"], translator_env["link"], translator_env["gw"]
    sid = await create_session(translator_env)
    mid = await _send(translator_env, sid, "t1")
    # Active before any token: snapshot / resume can show the typing indicator, and devices got a stream.clear.
    active_snap = bot.active_turn_snapshot(sid)
    assert active_snap is not None
    assert active_snap["turn_id"] == mid
    assert active_snap["round_id"] == 0
    assert active_snap["preview_text"] == ""
    assert isinstance(active_snap["started_at"], float)
    assert isinstance(active_snap["elapsed_ms"], int) and active_snap["elapsed_ms"] >= 0
    assert "thinking_ms" not in active_snap
    clear = [e for e in link.of_type("stream.clear") if e["session_id"] == sid][-1]
    assert clear["payload"] == {"turn_id": mid, "round_id": 0}
    assert "seq" not in clear
    user_seq = [e for e in link.of_type("message.user") if e["session_id"] == sid][-1]["seq"]
    assert link.sent.index(clear) > link.sent.index(
        next(e for e in link.sent if e.get("type") == "message.user" and e.get("seq") == user_seq)
    )
    snap = await rpc(translator_env, "session.open", {"session_id": sid})
    assert snap["type"] == "session.snapshot", snap
    assert snap["payload"]["active_turn"]["turn_id"] == mid
    done = await rpc(translator_env, "sync.replay", {"session_id": sid, "after_seq": 0})
    assert done["type"] == "sync.done" and done["payload"]["active_turn"]["turn_id"] == mid

    reply = _msg(sid, MessageRole.ASSISTANT, "hello", sender="Kesoku", parent_id=mid, status=MessageStatus.PENDING)
    await gw.db.save_message(reply)
    await bot.render_outgoing_message(reply)
    assert bot.active_turn_snapshot(sid) is None
    done = await rpc(translator_env, "sync.replay", {"session_id": sid, "after_seq": 0})
    # Explicit null on the last page so devices drop a stale typing indicator.
    assert "active_turn" in done["payload"] and done["payload"]["active_turn"] is None


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_v038_turn_events_reactivate_and_self_healing_final_clears(translator_env) -> None:
    bot, link, gw = translator_env["bot"], translator_env["link"], translator_env["gw"]
    sid = await create_session(translator_env)
    mid = await _send(translator_env, sid, "t2", "穿毛衣")
    bot._active_turns.pop(sid)  # e.g. engine restarted mid-turn
    thought = _msg(sid, MessageRole.ASSISTANT, "thinking…", sender="Kesoku", parent_id=mid,
                   status=MessageStatus.PENDING)
    thought.type = MessageType.THOUGHT
    await bot._emit_turn_event(thought)
    assert bot.active_turn_snapshot(sid)["turn_id"] == mid

    broken = _msg(sid, MessageRole.ASSISTANT, "哼！\n[voice: sweater.wav]", sender="Kesoku", parent_id=mid,
                  status=MessageStatus.PENDING)
    await gw.db.save_message(broken)
    await bot.render_outgoing_message(broken)
    assert _finals(link, sid) == []
    assert bot.active_turn_snapshot(sid) is not None  # still typing while the self-healing retry runs
    healing_msg = _msg(sid, MessageRole.SYSTEM, "File transmission failed", sender="System",
                       status=MessageStatus.PROCESSED, metadata={"is_self_healing_retry": True})
    await gw.db.save_message(healing_msg)
    healed = _msg(sid, MessageRole.ASSISTANT, "哼！", sender="Kesoku", parent_id=healing_msg.id,
                  status=MessageStatus.PENDING)
    await gw.db.save_message(healed)
    await bot.render_outgoing_message(healed)
    assert [f["payload"]["turn_id"] for f in _finals(link, sid)] == [healing_msg.id]
    # The retry finalized under a different turn id, yet the session is no longer marked as typing.
    assert bot.active_turn_snapshot(sid) is None


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_v038_notification_final_keeps_turn_and_turn_stop_clears(translator_env) -> None:
    bot, gw = translator_env["bot"], translator_env["gw"]
    sid = await create_session(translator_env)
    mid = await _send(translator_env, sid, "t3")
    note = _msg(sid, MessageRole.ASSISTANT, "📌 note", sender="Notification", parent_id=mid,
                status=MessageStatus.PENDING)
    await gw.db.save_message(note)
    await bot.render_outgoing_message(note)
    assert bot.active_turn_snapshot(sid) is not None
    stop = await rpc(translator_env, "turn.stop", {"session_id": sid})
    assert stop["payload"]["stopped"] is True
    assert bot.active_turn_snapshot(sid) is None


# origin: tests/gateway/chatbot/app/test_app_v037_delivery_translator.py
async def test_v038_delivery_failure_clears_active_turn(translator_env, monkeypatch) -> None:
    bot, gw = translator_env["bot"], translator_env["gw"]
    sid = await create_session(translator_env)
    mid = await _send(translator_env, sid, "t4")

    async def boom(message: Message) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(bot, "_deliver_final", boom)
    reply = _msg(sid, MessageRole.ASSISTANT, "x", sender="Kesoku", parent_id=mid, status=MessageStatus.PENDING)
    await gw.db.save_message(reply)
    await bot.render_outgoing_message(reply)
    assert bot.active_turn_snapshot(sid) is None


# ---------------------------------------------------------------------------- v0.3.13 session notes & translator voice


async def test_session_notes_rpcs_removed_and_manage_rules_tool_result_triggers_state_sync(env) -> None:
    """Removed `session.notes.*` RPCs return error, and `manage_rules` TOOL_RESULT triggers live `state.sync`."""
    from kesoku.agent.rules_store import mutate_rules

    bot, link = env["bot"], env["link"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid

    # Legacy session.notes.get / session.notes.put are retired (rejected by `_on_frame` as unknown request types).
    assert "SESSION_NOTES_MAX_BYTES" not in LIMITS
    for retired_type, payload in (
        ("session.notes.get", {"session_id": sid}),
        ("session.notes.put", {"session_id": sid, "content": "hi"}),
    ):
        req = make_envelope(retired_type, payload, device_id="dev-1", event_id=new_id("req"))
        await bot._on_frame(req)
        err = link.sent[-1]
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST"
        assert "unknown request type" in err["payload"]["message"]

    # Simulate a `manage_rules` tool execution + outgoing TOOL_RESULT delivery pushing live `state.sync`.
    mutate_rules(str(staging), action="add", text="Always respond concisely", require_visible_scope=False)
    tool_res = Message(
        id="tr_rules_1",
        session_id=sid,
        chatbot_id=bot.chatbot_id,
        channel_id=f"app:{sid}",
        sender="manage_rules",
        role=MessageRole.TOOL,
        type=MessageType.TOOL_RESULT,
        content='{"ok": true, "action": "add"}',
        metadata={"tool_name": "manage_rules"},
    )
    await env["gw"].db.save_message(tool_res)
    await bot.render_outgoing_message(tool_res)

    syncs = [e for e in link.of_type("state.sync") if e["session_id"] == sid]
    assert syncs
    last_files = syncs[-1]["payload"]["files"]
    assert last_files["game/rules.json"]["counter"] == 1
    assert "Always respond concisely" in last_files["context/50-rules.md"]


async def test_translator_pure_audio_inbound_prompt_preserves_clean_user_bubble(translator_env, monkeypatch) -> None:
    bot, link, gw = translator_env["bot"], translator_env["link"], translator_env["gw"]
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    monkeypatch.setattr(gw, "post", capture)

    async def fake_get(url: str, max_bytes: int) -> bytes:
        key = url.split("store.invalid/", 1)[1].split("?", 1)[0]
        return link.objects[key]["data"]

    bot.media._http_get = fake_get

    def _stage_blob(sid: str, ext: str, data: bytes = b"FAKEAUDIO") -> str:
        obj = f"media/{sid}/{uuid.uuid4()}.{ext}"
        link.objects[obj] = {"data": data, "device": "dev-1", "issued_at": time.time()}
        return obj

    # 1. Deferred translator session (`pending_mode == "translator"`): first message is pure audio (`text == ""`).
    prefs = {"native_lang": "zh-CN", "foreign_langs": ["ja", "en"], "src_lang": "ja", "dst_lang": "zh-CN"}
    sid = await create_session(translator_env, mode="translator", prefs=prefs)
    obj1 = _stage_blob(sid, "webm")
    ack1 = await rpc(
        translator_env,
        "message.send",
        {
            "session_id": sid,
            "client_msg_id": "aud-1",
            "text": "",
            "attachments": [{"object": obj1, "mime": "audio/webm;codecs=opus", "filename": "voice1.webm", "bytes": 9}],
        },
    )
    assert ack1["type"] == "message.ack", ack1
    msg1 = posted[-1]
    assert "进入通用极速翻译模式：母语 zh-CN ⇄ 常用外语 ja（常用外语：ja、en），零寒暄。" in msg1.content
    assert TRANSLATOR_PURE_AUDIO_PROMPT in msg1.content
    assert "Attachments:\n[Attachment: voice1.webm" in msg1.content
    assert msg1.metadata["display_text"] == ""
    user_evt1 = [e for e in link.of_type("message.user") if e["session_id"] == sid][-1]["payload"]
    assert user_evt1["text"] == ""
    assert len(user_evt1["attachments"]) == 1
    hist1 = (await rpc(translator_env, "history.page", {"session_id": sid}))["payload"]["messages"]
    assert hist1[-1]["text"] == "" and len(hist1[-1]["attachments"]) == 1

    # 2. Active translator session (`game/games.json` active, `pending_mode` already cleared): pure audio turn.
    game_dir = translator_env["tmp"] / "sessions" / sid / "game"
    game_dir.mkdir(parents=True, exist_ok=True)
    (game_dir / "games.json").write_text(json.dumps([{"game": "translator", "active": True}]), encoding="utf-8")
    obj2 = _stage_blob(sid, "m4a")
    ack2 = await rpc(
        translator_env,
        "message.send",
        {
            "session_id": sid,
            "client_msg_id": "aud-2",
            "text": "",
            "attachments": [{"object": obj2, "mime": "AUDIO/MP4", "filename": "voice2.m4a", "bytes": 9}],
        },
    )
    assert ack2["type"] == "message.ack", ack2
    msg2 = posted[-1]
    assert msg2.content.startswith(f"{TRANSLATOR_PURE_AUDIO_PROMPT}\n\nAttachments:\n")
    assert "进入通用极速翻译模式" not in msg2.content
    assert msg2.metadata["display_text"] == ""
    user_evt2 = [e for e in link.of_type("message.user") if e["session_id"] == sid][-1]["payload"]
    assert user_evt2["text"] == ""

    # 3. Audio WITH explicit text in translator mode keeps user text without injecting the pure-audio prompt.
    obj3 = _stage_blob(sid, "wav")
    await rpc(
        translator_env,
        "message.send",
        {
            "session_id": sid,
            "client_msg_id": "aud-3",
            "text": "请翻成敬语",
            "attachments": [{"object": obj3, "mime": "audio/wav", "filename": "voice3.wav", "bytes": 9}],
        },
    )
    assert posted[-1].content.startswith("请翻成敬语\n\nAttachments:\n")
    assert TRANSLATOR_PURE_AUDIO_PROMPT not in posted[-1].content
    assert posted[-1].metadata["display_text"] == "请翻成敬语"

    # 4. Pure image attachment in translator mode does NOT inject the pure-audio prompt.
    obj4 = _stage_blob(sid, "jpg", b"\xff\xd8\xff")
    await rpc(
        translator_env,
        "message.send",
        {
            "session_id": sid,
            "client_msg_id": "img-1",
            "text": "",
            "attachments": [{"object": obj4, "mime": "image/jpeg", "filename": "menu.jpg", "bytes": 3}],
        },
    )
    assert posted[-1].content.startswith("Attachments:\n")
    assert TRANSLATOR_PURE_AUDIO_PROMPT not in posted[-1].content

    # 5. Pure audio in plain `chat` mode (and in a cross-channel session) does NOT inject the translator prompt.
    sid_chat = await create_session(translator_env)
    obj5 = _stage_blob(sid_chat, "webm")
    await rpc(
        translator_env,
        "message.send",
        {
            "session_id": sid_chat,
            "client_msg_id": "chat-aud-1",
            "text": "",
            "attachments": [{"object": obj5, "mime": "audio/webm", "filename": "chat.webm", "bytes": 9}],
        },
    )
    assert posted[-1].content.startswith("Attachments:\n")
    assert TRANSLATOR_PURE_AUDIO_PROMPT not in posted[-1].content

    cross_sess = await gw.create_session(title="Cross", chatbot_id="discord", channel_id="d-chan", role="helper")
    cross_game = translator_env["tmp"] / "sessions" / cross_sess.workspace_name / "game"
    cross_game.mkdir(parents=True, exist_ok=True)
    (cross_game / "games.json").write_text(json.dumps([{"game": "translator", "active": True}]), encoding="utf-8")
    obj6 = _stage_blob(cross_sess.id, "webm")
    await rpc(
        translator_env,
        "message.send",
        {
            "session_id": cross_sess.id,
            "client_msg_id": "cross-aud-1",
            "text": "",
            "attachments": [{"object": obj6, "mime": "audio/webm", "filename": "cross.webm", "bytes": 9}],
        },
    )
    assert posted[-1].content.startswith("Attachments:\n")
    assert TRANSLATOR_PURE_AUDIO_PROMPT not in posted[-1].content


# ---------------------------------------------------------------------------------------------- v0.3.14


async def test_session_create_and_rename_lock_manual_titles(env) -> None:
    """Custom create titles and renames are stored with `title_source = "manual"`; defaults stay unlocked."""
    db = env["gw"].db
    default_sid = await create_session(env)
    assert (await db.get_session(default_sid)).title_source == ""
    placeholder_sid = await create_session(env, title="新对话")
    assert (await db.get_session(placeholder_sid)).title_source == ""
    custom_sid = await create_session(env, title="  My Trip  ")
    sess = await db.get_session(custom_sid)
    assert (sess.title, sess.title_source) == ("My Trip", "manual")

    reply = await rpc(env, "session.rename", {"session_id": default_sid, "title": "Renamed"})
    assert reply["payload"]["title"] == "Renamed"
    sess = await db.get_session(default_sid)
    assert (sess.title, sess.title_source) == ("Renamed", "manual")


async def test_media_hydrate_reuses_uploads_across_sessions(env, monkeypatch) -> None:
    """Repeated hydration of an unchanged file re-signs the cached object instead of re-uploading bytes."""
    link: FakeLink = env["link"]
    sid1 = await create_session(env)
    sid2 = await create_session(env)
    avatar = env["tmp"] / "characters" / "roster" / "images" / "a.png"
    avatar.parent.mkdir(parents=True)
    avatar.write_bytes(b"\x89PNG avatar")
    ref = "characters/roster/images/a.png"

    first = (await rpc(env, "media.hydrate", {"session_id": sid1, "ref": ref}))["payload"]
    assert len(link.objects) == 1
    second = (await rpc(env, "media.hydrate", {"session_id": sid2, "ref": ref, "placeholder_id": "ph1"}))["payload"]
    assert len(link.objects) == 1
    assert second["object"] == first["object"] and second["url"].endswith("?sig=1")
    assert second["mime"] == "image/png" and second["bytes"] == len(b"\x89PNG avatar")
    assert second["session_id"] == sid2 and second["placeholder_id"] == "ph1"

    # A changed file (new size/mtime) is uploaded again.
    avatar.write_bytes(b"\x89PNG avatar v2!")
    third = (await rpc(env, "media.hydrate", {"session_id": sid1, "ref": ref}))["payload"]
    assert third["object"] != first["object"] and len(link.objects) == 2

    # Expired entries and objects that can no longer be signed fall back to a fresh upload.
    # Hydrate reuse lives in the MediaManager's single LRU under a session-independent scope.
    cache = env["bot"].media._upload_cache
    assert all(k[3] == commands_mod.HYDRATE_CACHE_SCOPE for k in cache)
    key = list(cache)[-1]  # most recently used = the current file version
    cache[key]["uploaded_at"] = time.time() - commands_mod.HYDRATE_UPLOAD_CACHE_TTL_SECONDS - 1
    await rpc(env, "media.hydrate", {"session_id": sid2, "ref": ref})
    assert len(link.objects) == 3
    link.objects.clear()
    healed = (await rpc(env, "media.hydrate", {"session_id": sid2, "ref": ref}))["payload"]
    assert healed["object"] in link.objects and cache[key]["object"] == healed["object"]

    # The cache is a bounded LRU.
    monkeypatch.setattr(media_mod, "UPLOAD_CACHE_MAX_ENTRIES", 2)
    staging = env["tmp"] / "sessions" / sid1
    staging.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        (staging / f"f{i}.png").write_bytes(b"x" * (i + 1))
        await rpc(env, "media.hydrate", {"session_id": sid1, "ref": f"f{i}.png"})
    assert len(cache) == 2 and all(k[0].endswith(("f1.png", "f2.png")) for k in cache)


async def test_history_question_choice_items_from_workspace_registry(env) -> None:
    """Session history enriches character-candidate questions with avatar cards from `$AWD/characters`."""
    tmp = env["tmp"]
    reg = tmp / "characters" / "roster"
    (reg / "images").mkdir(parents=True)
    (reg / "images" / "a.jpg").write_bytes(b"a")
    (reg / "images" / "b.jpg").write_bytes(b"b")
    (reg / "characters.json").write_text(
        json.dumps(
            [
                {"name": "Alpha One", "aliases": ["阿尔法"], "image": "characters/roster/images/a.jpg"},
                {"name": "Beta Two", "aliases": ["贝塔"], "image": "characters/roster/images/b.jpg"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    sid = await create_session(env)
    gw = env["gw"]
    await gw.db.save_message(
        Message(
            session_id=sid,
            chatbot_id="app",
            channel_id=f"app:{sid}",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            content=(
                "```ui\ntype: select\nprompt: 选谁？\noptions:\n"
                "  - 阿尔法（队长）\n  - 贝塔（副手）\n  - 换一批\n```"
            ),
            status=MessageStatus.DELIVERED,
        )
    )
    hist = (await rpc(env, "history.page", {"session_id": sid}))["payload"]["messages"]
    q = next(s for m in hist if m["role"] == "assistant" for s in m["segments"] if s["type"] == "question")
    assert q["layout"] == "cards"
    assert q["choice_items"][0]["avatar"] == "characters/roster/images/a.jpg"
    assert q["choice_items"][2] == {"value": "换一批", "name": "换一批"}


async def test_reply_channel_stamped_server_side_from_resolved_mode(env) -> None:
    """The adapter stamps `metadata.reply_channel` only from the server-resolved mode; client keys are dropped."""
    bot, gw = env["bot"], env["gw"]
    bot.app_config.modes.append(
        AppModeConfig(id="guided", title="Guided", launch_prompt="begin guided", reply_channel=True)
    )
    sid = await create_session(env)
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    gw.post = capture

    # Chat mode: a client-supplied key is dropped, and an llm_override carrying it is rejected outright.
    await bot.ingest_app_message(
        session_id=sid, device_id="dev-1", client_msg_id="c-chat", text="hello", attachments=[],
        llm_override=None, extra_metadata={"reply_channel": True},
    )
    assert "reply_channel" not in posted[-1].metadata
    bad = await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "c-ovr", "text": "x", "llm_override": {"reply_channel": True}},
    )
    assert bad["payload"]["code"] == "BAD_REQUEST"
    rejected = await rpc(env, "model.set", {"session_id": sid, "llm_override": {"reply_channel": False}})
    assert rejected["payload"]["code"] == "BAD_REQUEST"

    # Launching the opted-in mode stamps the flag on the launch message.
    await rpc(env, "mode.start", {"session_id": sid, "mode_id": "guided"})
    assert posted[-1].metadata["mode_hint"] == "guided"
    assert posted[-1].metadata["reply_channel"] is True

    # While the mode is active, every message is stamped; a model switch or client key cannot turn it off.
    _write_games(env["tmp"], sid, [{"id": "guided#1", "game": "guided", "active": True}])
    await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "c-g1", "text": "next", "llm_override": {"model_name": "model-a"}},
    )
    assert posted[-1].metadata["reply_channel"] is True
    assert posted[-1].metadata["llm_override"] == {"model_name": "model-a"}
    await bot.ingest_app_message(
        session_id=sid, device_id="dev-1", client_msg_id="c-g2", text="again", attachments=[],
        llm_override=None, extra_metadata={"reply_channel": False},
    )
    assert posted[-1].metadata["reply_channel"] is True

    # Stopping the mode (mode_hint="chat") turns it off again.
    await rpc(env, "mode.stop", {"session_id": sid})
    assert posted[-1].metadata["mode_hint"] == "chat"
    assert "reply_channel" not in posted[-1].metadata


# ---------------------------------------------------------------------------------------------- audit fixes


class _RecordCollector(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.parametrize(
    ("exc", "code", "message"),
    [
        (TimeoutError(), "INTERNAL", "request timed out"),
        (ConnectionError("engine link lost"), "ENGINE_OFFLINE", "relay link is not connected"),
    ],
)
async def test_expected_request_failures_map_to_codes_without_traceback(env, monkeypatch, exc, code, message) -> None:
    """Timeouts / link loss reply with an existing wire code and log one WARNING line without exc_info."""
    bot = env["bot"]

    async def failing(ctx, payload):
        raise exc

    monkeypatch.setitem(bot._handlers, "session.list", failing)
    collector = _RecordCollector()
    adapter_logger = logging.getLogger("kesoku.gateway.chatbot.app.adapter")
    adapter_logger.addHandler(collector)
    try:
        reply = await rpc(env, "session.list", {})
    finally:
        adapter_logger.removeHandler(collector)
    assert reply["type"] == "error"
    assert reply["payload"]["code"] == code and reply["payload"]["message"] == message
    assert [r.levelno for r in collector.records] == [logging.WARNING]
    assert collector.records[0].exc_info is None


async def test_unexpected_request_failure_keeps_error_traceback(env, monkeypatch) -> None:
    bot = env["bot"]

    async def failing(ctx, payload):
        raise RuntimeError("boom")

    monkeypatch.setitem(bot._handlers, "session.list", failing)
    collector = _RecordCollector()
    adapter_logger = logging.getLogger("kesoku.gateway.chatbot.app.adapter")
    adapter_logger.addHandler(collector)
    try:
        reply = await rpc(env, "session.list", {})
    finally:
        adapter_logger.removeHandler(collector)
    assert reply["payload"]["code"] == "INTERNAL" and reply["payload"]["message"] == "internal error"
    assert [r.levelno for r in collector.records] == [logging.ERROR]
    assert collector.records[0].exc_info is not None


async def test_media_hydrate_single_flight_shares_one_upload(env, monkeypatch) -> None:
    """N concurrent hydrates of the same unchanged file perform exactly one upload."""
    link: FakeLink = env["link"]
    sids = [await create_session(env) for _ in range(3)]
    art = env["tmp"] / "characters" / "roster" / "images" / "shared.png"
    art.parent.mkdir(parents=True)
    art.write_bytes(b"\x89PNG shared")
    gate = asyncio.Event()
    uploads: list[str] = []
    real_binary = link.request_binary

    async def slow_binary(frame: bytes, request_id: str, timeout: float | None = None) -> dict[str, Any]:
        uploads.append(request_id)
        await gate.wait()
        return await real_binary(frame, request_id, timeout)

    monkeypatch.setattr(link, "request_binary", slow_binary)
    ref = "characters/roster/images/shared.png"
    tasks = [
        asyncio.create_task(rpc(env, "media.hydrate", {"session_id": sids[i % 3], "ref": ref})) for i in range(6)
    ]
    await asyncio.sleep(0.2)
    assert len(uploads) == 1
    gate.set()
    replies = await asyncio.gather(*tasks)
    assert len(uploads) == 1 and len(link.objects) == 1
    assert all(r["type"] == "media.ready" for r in replies)
    assert {r["payload"]["object"] for r in replies} == set(link.objects)
    assert env["bot"].requests._hydrate_inflight == {}


async def test_media_hydrate_single_flight_survives_waiter_cancellation(env, monkeypatch) -> None:
    link: FakeLink = env["link"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "c.png").write_bytes(b"c")
    gate = asyncio.Event()
    real_binary = link.request_binary

    async def slow_binary(frame: bytes, request_id: str, timeout: float | None = None) -> dict[str, Any]:
        await gate.wait()
        return await real_binary(frame, request_id, timeout)

    monkeypatch.setattr(link, "request_binary", slow_binary)
    first = asyncio.create_task(rpc(env, "media.hydrate", {"session_id": sid, "ref": "c.png"}))
    await asyncio.sleep(0.1)
    second = asyncio.create_task(rpc(env, "media.hydrate", {"session_id": sid, "ref": "c.png"}))
    await asyncio.sleep(0.1)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    gate.set()
    reply = await second
    assert reply["type"] == "media.ready" and len(link.objects) == 1


async def test_media_hydrate_uploads_are_bounded(env, monkeypatch) -> None:
    """At most `HYDRATE_MAX_CONCURRENCY` distinct hydrate uploads run concurrently."""
    link: FakeLink = env["link"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        (staging / f"b{i}.png").write_bytes(b"y" * (i + 1))
    active = 0
    peak = 0
    real_binary = link.request_binary

    async def tracked_binary(frame: bytes, request_id: str, timeout: float | None = None) -> dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.05)
            return await real_binary(frame, request_id, timeout)
        finally:
            active -= 1

    monkeypatch.setattr(link, "request_binary", tracked_binary)
    replies = await asyncio.gather(
        *(rpc(env, "media.hydrate", {"session_id": sid, "ref": f"b{i}.png"}) for i in range(10))
    )
    assert all(r["type"] == "media.ready" for r in replies)
    assert len(link.objects) == 10
    assert peak == commands_mod.HYDRATE_MAX_CONCURRENCY


async def test_media_hydrate_offline_fails_fast(env) -> None:
    link: FakeLink = env["link"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "o.png").write_bytes(b"o")
    link.connected = False
    reply = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "o.png"})
    assert reply["type"] == "error" and reply["payload"]["code"] == "ENGINE_OFFLINE"


async def test_session_list_ordered_by_updated_at_after_final_and_cross_channel_send(env) -> None:
    bot, gw = env["bot"], env["gw"]
    s_old = await create_session(env, title="Old")
    s_new = await create_session(env, title="New")
    await gw.db.update_session_updated_at(s_old, 100.0)
    await gw.db.update_session_updated_at(s_new, 200.0)

    # Assistant final delivery bumps updated_at so s_old moves ahead of s_new.
    final = Message(
        session_id=s_old,
        chatbot_id="app",
        channel_id=f"app:{s_old}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="reply",
        timestamp=300.0,
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(final)
    await bot.render_outgoing_message(final)
    listed = (await rpc(env, "session.list", {}))["payload"]["sessions"]
    assert [s["session_id"] for s in listed[:2]] == [s_old, s_new]
    assert listed[0]["updated_at"] == pytest.approx(300.0)

    # Cross-channel session replied to from app also bumps updated_at to the top.
    cross = await gw.create_session(title="Discord", chatbot_id="discord", channel_id="chan-upd", role="helper")
    await gw.db.update_session_updated_at(cross.id, 50.0)
    ack = await rpc(env, "message.send", {"session_id": cross.id, "client_msg_id": "xc1", "text": "bump"})
    assert ack["type"] == "message.ack"
    listed_all = (await rpc(env, "session.list", {"all_channels": True}))["payload"]["sessions"]
    assert listed_all[0]["session_id"] == cross.id
    assert listed_all[0]["updated_at"] > 300.0


# ---------------------------------------------------------------------------------- hydrate, mode defaults & roster


async def test_character_hydrate_prefers_avatar_and_awd_relative_paths(env) -> None:
    tmp = env["tmp"]
    sid = await create_session(env)
    (tmp / "secret.png").write_bytes(b"SECRET")

    # Malformed subdir must not break valid subdirs.
    bad_dir = tmp / "characters" / "00_broken"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "characters.json").write_text("{broken json", encoding="utf-8")

    group_dir = tmp / "characters" / "01_cast"
    group_dir.mkdir(parents=True, exist_ok=True)
    (group_dir / "hero_avatar.jpg").write_bytes(b"AVATAR_BYTES")
    (group_dir / "hero_full.png").write_bytes(b"FULL_IMAGE_BYTES")
    (group_dir / "legacy.png").write_bytes(b"LEGACY_SUBDIR_BYTES")
    os.symlink(tmp / "secret.png", group_dir / "escape.png")

    (group_dir / "characters.json").write_text(
        json.dumps(
            [
                {
                    "name": "Heroine Alpha",
                    "trigger": "Alpha Trigger",
                    "aliases": ["Alpha"],
                    "avatar": "characters/01_cast/hero_avatar.jpg",
                    "image": "characters/01_cast/hero_full.png",
                },
                {
                    "name": "Legacy Hero",
                    "avatar": "characters/01_cast/missing.jpg",
                    "image": "legacy.png",
                },
                {
                    "name": "Evil Traversal",
                    "avatar": "../../secret.png",
                    "image": "escape.png",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1. Prefers `avatar` resolved against `$AWD` first.
    res_avatar = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "Alpha"})
    assert res_avatar["type"] == "media.ready"
    obj_avatar = res_avatar["payload"]["object"]
    assert env["link"].objects[obj_avatar]["data"] == b"AVATAR_BYTES"

    # 2. Falls back to `image` resolved against `characters/<sub>` when `avatar` is missing.
    res_legacy = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "Legacy Hero"})
    assert res_legacy["type"] == "media.ready"
    obj_legacy = res_legacy["payload"]["object"]
    assert env["link"].objects[obj_legacy]["data"] == b"LEGACY_SUBDIR_BYTES"

    # 3. Path traversal and escaping symlinks are rejected.
    res_evil = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "Evil Traversal"})
    assert res_evil["type"] == "error" and res_evil["payload"]["code"] == "NOT_FOUND"


async def test_prefs_schema_text_rule_and_4kib_cap(env) -> None:
    sid = await create_session(env)
    env["bot"].app_config.modes.append(
        AppModeConfig(
            id="theater",
            title="Theater",
            launch_prompt="start theater",
            prefs_schema={"policy": "text", "short_tag": "string", "extra_a": "text", "extra_b": "text"},
        )
    )

    # 600 Chinese chars = 1800 UTF-8 bytes fits cleanly under "text" and 4 KiB cap.
    cn_600 = "角" * 600
    ok = await rpc(env, "mode.prefs.set", {"session_id": sid, "prefs": {"policy": cn_600, "short_tag": "x" * 200}})
    assert ok["type"] == "mode.prefs.set.result"
    assert ok["payload"]["prefs"]["policy"] == cn_600

    # "text" rejects >600 chars, non-string, and NUL bytes.
    for bad in ("角" * 601, 123, "ok\x00bad"):
        err = await rpc(env, "mode.prefs.set", {"session_id": sid, "prefs": {"policy": bad}})
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad

    # "string" stays capped at 200 chars.
    err_str = await rpc(env, "mode.prefs.set", {"session_id": sid, "prefs": {"short_tag": "x" * 201}})
    assert err_str["type"] == "error" and err_str["payload"]["code"] == "BAD_REQUEST"

    # Combined prefs exceeding 4096 UTF-8 bytes are rejected (3 * 600 * 3 = 5400 bytes > 4096).
    err_cap = await rpc(
        env,
        "mode.prefs.set",
        {"session_id": sid, "prefs": {"policy": "角" * 600, "extra_a": "角" * 600, "extra_b": "角" * 600}},
    )
    assert err_cap["type"] == "error" and err_cap["payload"]["code"] == "BAD_REQUEST"


async def test_mode_defaults_crud_and_autoseed(env, monkeypatch) -> None:
    bot, gw = env["bot"], env["gw"]
    bot.app_config.modes.append(
        AppModeConfig(
            id="theater",
            title="Theater",
            launch_prompt="start theater",
            prefs_schema={"casting_policy": "text", "tone": ["light", "dark"]},
        )
    )

    # Empty initially (plus engine default LLM metadata).
    init_all = await rpc(env, "mode.defaults.get", {})
    assert init_all["type"] == "mode.defaults.get.result"
    assert init_all["payload"]["defaults"] == {}
    assert "default_llm" in init_all["payload"]
    assert "mode_default_llms" in init_all["payload"]
    init_one = await rpc(env, "mode.defaults.get", {"mode_id": "theater"})
    assert init_one["payload"]["defaults"] == {}
    assert "default_llm" in init_one["payload"]
    assert "mode_default_llms" in init_one["payload"]

    # Validation errors on set / get.
    assert (await rpc(env, "mode.defaults.set", {"mode_id": "unknown", "prefs": {"tone": "light"}}))["payload"][
        "code"
    ] == "BAD_REQUEST"
    assert (await rpc(env, "mode.defaults.set", {"mode_id": "theater", "prefs": "bad"}))["payload"][
        "code"
    ] == "BAD_REQUEST"
    assert (await rpc(env, "mode.defaults.set", {"mode_id": "theater", "prefs": {"tone": "invalid"}}))["payload"][
        "code"
    ] == "BAD_REQUEST"
    assert (await rpc(env, "mode.defaults.set", {"mode_id": "theater", "prefs": {"level": "hard"}}))["payload"][
        "code"
    ] == "BAD_REQUEST"
    assert (await rpc(env, "mode.defaults.get", {"mode_id": "../bad"}))["payload"]["code"] == "BAD_REQUEST"

    # Set defaults for two modes and query both filtered and unfiltered.
    set_t = await rpc(
        env,
        "mode.defaults.set",
        {"mode_id": "theater", "prefs": {"casting_policy": "ask_all", "tone": "dark"}},
    )
    assert set_t["type"] == "mode.defaults.set.result"
    assert set_t["payload"] == {"mode_id": "theater", "prefs": {"casting_policy": "ask_all", "tone": "dark"}}
    await rpc(env, "mode.defaults.set", {"mode_id": "quiz", "prefs": {"level": "hard"}})

    got_all = (await rpc(env, "mode.defaults.get", {}))["payload"]["defaults"]
    assert got_all == {"theater": {"casting_policy": "ask_all", "tone": "dark"}, "quiz": {"level": "hard"}}
    got_t = (await rpc(env, "mode.defaults.get", {"mode_id": "theater"}))["payload"]["defaults"]
    assert got_t == {"theater": {"casting_policy": "ask_all", "tone": "dark"}}

    # Merge + None deletion.
    merged_t = await rpc(env, "mode.defaults.set", {"mode_id": "theater", "prefs": {"tone": None}})
    assert merged_t["payload"] == {"mode_id": "theater", "prefs": {"casting_policy": "ask_all"}}

    # 1. Auto-seed on session.create (deferred mode, default).
    create_reply = await rpc(env, "session.create", {"mode": "theater"})
    assert create_reply["type"] == "session.snapshot"
    sid_defer = create_reply["payload"]["session_id"]
    assert create_reply["payload"]["mode_prefs"] == {"casting_policy": "ask_all"}
    prefs_md = (env["tmp"] / "sessions" / sid_defer / "context" / "05-app-prefs.md").read_text(encoding="utf-8")
    assert "`casting_policy`: ask_all" in prefs_md

    # 2. Explicit prefs on session.create override stored defaults while preserving other default keys.
    await rpc(env, "mode.defaults.set", {"mode_id": "theater", "prefs": {"tone": "dark"}})
    create_override = await rpc(env, "session.create", {"mode": "theater", "prefs": {"tone": "light"}})
    assert create_override["payload"]["mode_prefs"] == {"casting_policy": "ask_all", "tone": "light"}

    # 3. Auto-seed on mode.start (both immediate and deferred) without clobbering existing session prefs.
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    monkeypatch.setattr(gw, "post", capture)

    sid_start = await create_session(env)
    await rpc(env, "mode.start", {"session_id": sid_start, "mode_id": "theater", "defer": False})
    assert posted[-1].metadata["mode_prefs"] == {"casting_policy": "ask_all", "tone": "dark"}
    assert "`casting_policy`: ask_all" in (
        env["tmp"] / "sessions" / sid_start / "context" / "05-app-prefs.md"
    ).read_text(encoding="utf-8")

    # Deferred mode.start on an existing session with custom `tone` preserves `tone` and fills missing `casting_policy`.
    sid_partial = await create_session(env)
    await rpc(env, "mode.prefs.set", {"session_id": sid_partial, "prefs": {"tone": "light"}})
    await rpc(env, "mode.start", {"session_id": sid_partial, "mode_id": "theater", "defer": True})
    assert bot.sync_db.get_app_session_prefs(sid_partial)["mode_prefs"] == {
        "casting_policy": "ask_all",
        "tone": "light",
    }


async def test_character_list_and_roster_update(env) -> None:
    import fcntl
    import threading

    tmp = env["tmp"]
    (tmp / "outside.png").write_bytes(b"OUTSIDE")

    # Set up character registry with two groups, avatar/image priority, and security traps.
    g_b = tmp / "characters" / "group_b"
    g_b.mkdir(parents=True, exist_ok=True)
    (g_b / "beta_img.png").write_bytes(b"BETA")
    (g_b / "characters.json").write_text(
        json.dumps(
            [
                {"name": "Scout Beta", "aliases": ["Beta"], "image": "beta_img.png"},
                {"name": "No Asset", "trigger": "NoAssetRef", "group": "custom_group", "avatar": "../../outside.png"},
            ]
        ),
        encoding="utf-8",
    )

    g_a = tmp / "characters" / "group_a"
    g_a.mkdir(parents=True, exist_ok=True)
    (g_a / "alpha_av.jpg").write_bytes(b"ALPHA_AV")
    (g_a / "alpha_img.png").write_bytes(b"ALPHA_IMG")
    (g_a / "characters.json").write_text(
        json.dumps(
            [
                {
                    "name": "Heroine Alpha",
                    "trigger": "Alpha Canonical",
                    "aliases": ["Alpha", "主角A"],
                    "group": "A-Team",
                    "avatar": "characters/group_a/alpha_av.jpg",
                    "image": "characters/group_a/alpha_img.png",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1. character.list deterministic & jailed.
    listed = await rpc(env, "character.list", {})
    assert listed["type"] == "character.list.result"
    chars = listed["payload"]["characters"]
    assert [c["name"] for c in chars] == ["Heroine Alpha", "No Asset", "Scout Beta"]
    assert chars[0] == {
        "name": "Heroine Alpha",
        "ref": "Alpha Canonical",
        "aliases": ["Alpha", "主角A"],
        "group": "A-Team",
        "avatar": "characters/group_a/alpha_av.jpg",
        "avatar_rev": media_file_rev(str(g_a / "alpha_av.jpg")),
    }
    assert chars[1]["avatar"] == "" and "avatar_rev" not in chars[1]
    assert chars[1]["group"] == "custom_group" and chars[1]["ref"] == "NoAssetRef"
    assert chars[2]["avatar"] == "characters/group_b/beta_img.png" and chars[2]["group"] == "group_b"
    assert chars[2]["avatar_rev"] == media_file_rev(str(g_b / "beta_img.png"))

    # 2. roster.update on base & transformed members + 60-roster.md sync + state.sync.
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)

    # Missing roster.json -> NOT_FOUND.
    missing_file = await rpc(env, "roster.update", {"session_id": sid, "key": "Lead", "ref": "Alpha"})
    assert missing_file["type"] == "error" and missing_file["payload"]["code"] == "NOT_FOUND"

    roster_data = {
        "members": {
            "Lead": {"name": "Lead", "prompt": "old look", "ref": ""},
            "Fox": {
                "name": "Fox",
                "form_state": "transformed",
                "ref": "OldRef",
                "prompt": "old fox form",
                "base_appearance": {"prompt": "human base", "ref": "OldRef"},
                "transformed_appearance": {"prompt": "old fox form", "ref": "OldRef"},
            },
        }
    }
    roster_path = staging / "game" / "roster.json"
    roster_path.write_text(json.dumps(roster_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Update base member: resolves alias -> canonical trigger, escapes pipe/newlines in 60-roster.md, sets fusion.
    upd = await rpc(
        env,
        "roster.update",
        {
            "session_id": sid,
            "key": "Lead",
            "ref": "alpha",
            "prompt": "silver coat | scarf\nwarm smile",
            "fusion": True,
        },
    )
    assert upd["type"] == "roster.update.result"
    member = upd["payload"]["member"]
    assert member["ref"] == "Alpha Canonical"
    assert member["base_appearance"] == {"prompt": "silver coat | scarf\nwarm smile", "ref": "Alpha Canonical"}
    assert member["prompt"] == "silver coat | scarf\nwarm smile"
    assert member["fusion"] is True

    roster_md = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert "# 登场角色与形象设定 (Roster)" in roster_md
    assert "| 角色名称 (Name) | 参考图绑定 (Ref) | 形态 | 当前形象与设定 Prompt | 基础外表 |" in roster_md
    assert r"silver coat \| scarf warm smile" in roster_md
    assert len(roster_md.splitlines()) <= 40

    # state.sync emitted immediately with updated roster.json and 60-roster.md.
    syncs = [e for e in env["link"].of_type("state.sync") if e["session_id"] == sid]
    assert syncs and syncs[-1]["payload"]["files"]["game/roster.json"]["members"]["Lead"]["ref"] == "Alpha Canonical"
    assert "context/60-roster.md" in syncs[-1]["payload"]["files"]

    # Clear ref + unset fusion.
    cleared = await rpc(env, "roster.update", {"session_id": sid, "key": "Lead", "ref": "  ", "fusion": False})
    assert cleared["payload"]["member"]["ref"] == ""
    assert cleared["payload"]["member"]["base_appearance"]["ref"] == ""
    assert "fusion" not in cleared["payload"]["member"]

    # Non-transformed member with only transform_prompt -> BAD_REQUEST.
    bad_tf = await rpc(env, "roster.update", {"session_id": sid, "key": "Lead", "transform_prompt": "cat form"})
    assert bad_tf["type"] == "error" and bad_tf["payload"]["code"] == "BAD_REQUEST"

    # Transformed member: update ref, base prompt, and transform_prompt.
    upd_tf = await rpc(
        env,
        "roster.update",
        {
            "session_id": sid,
            "key": "Fox",
            "ref": "Custom Unregistered Ref",
            "prompt": "updated human base",
            "transform_prompt": "fluffy white fox",
        },
    )
    assert upd_tf["type"] == "roster.update.result"
    fox = upd_tf["payload"]["member"]
    assert fox["ref"] == "Custom Unregistered Ref"
    assert fox["base_appearance"] == {"prompt": "updated human base", "ref": "Custom Unregistered Ref"}
    assert fox["transformed_appearance"] == {
        "prompt": "fluffy white fox",
        "ref": "Custom Unregistered Ref",
        "rendered": True,
    }
    assert fox["prompt"] == "fluffy white fox"
    roster_md_tf = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert "| Fox | Custom Unregistered Ref | 🔮已变身 | fluffy white fox | updated human base |" in roster_md_tf

    # Regression: stale outfit is cleared when prompt changes; preserved when suffix still matches;
    # registered-form metadata is dropped on transform_prompt edit, empty transform_prompt rejected,
    # and another member's rendered directive in `prompt` is preserved in `60-roster.md`.
    roster_reg = {
        "members": {
            "Styled": {
                "name": "Styled",
                "outfit": "red cloak",
                "prompt": "tall figure，red cloak",
                "base_appearance": {"prompt": "tall figure，red cloak", "ref": ""},
            },
            "RegForm": {
                "name": "RegForm",
                "form_state": "transformed",
                "ref": "OldRef",
                "prompt": "【形态：星辰】（生图用 OldRef 设计图）",
                "base_appearance": {"prompt": "normal look", "ref": "OldRef"},
                "transformed_appearance": {
                    "prompt": "星辰",
                    "ref": "OldRef",
                    "form_key": "star",
                    "form_ref": "design",
                    "form_extra": "extra",
                    "aliases": ["st"],
                },
            },
            "OtherTf": {
                "name": "OtherTf",
                "form_state": "transformed",
                "ref": "KeepRef",
                "prompt": "【变形术：白猫】（保留 KeepRef 五官）",
                "base_appearance": {"prompt": "human", "ref": "KeepRef"},
                "transformed_appearance": {"prompt": "白猫", "ref": "KeepRef"},
            },
        }
    }
    roster_path.write_text(json.dumps(roster_reg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Editing Styled with matching outfit suffix preserves outfit; changing it clears stale outfit.
    keep_out = await rpc(env, "roster.update", {"session_id": sid, "key": "Styled", "prompt": "short hair，red cloak"})
    assert keep_out["payload"]["member"]["outfit"] == "red cloak"
    drop_out = await rpc(env, "roster.update", {"session_id": sid, "key": "Styled", "prompt": "blue armor"})
    assert "outfit" not in drop_out["payload"]["member"]

    # OtherTf's directive in `m["prompt"]` is preserved in 60-roster.md when another member is edited.
    md_keep = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert "【变形术：白猫】（保留 KeepRef 五官）" in md_keep

    # Empty/whitespace transform_prompt is rejected.
    empty_tf = await rpc(env, "roster.update", {"session_id": sid, "key": "RegForm", "transform_prompt": "   "})
    assert empty_tf["type"] == "error" and empty_tf["payload"]["code"] == "BAD_REQUEST"

    # Editing transform_prompt on registered form marks rendered=True and drops stale form_* metadata.
    edit_reg = await rpc(
        env,
        "roster.update",
        {"session_id": sid, "key": "RegForm", "transform_prompt": "custom glowing phoenix"},
    )
    assert edit_reg["type"] == "roster.update.result"
    reg_mem = edit_reg["payload"]["member"]
    assert reg_mem["prompt"] == "custom glowing phoenix"
    assert reg_mem["transformed_appearance"] == {
        "prompt": "custom glowing phoenix",
        "ref": "OldRef",
        "rendered": True,
    }

    # 3. Verify exclusive flock on <staging>/game/.gm.lock blocks concurrent update until released.
    lock_path = staging / "game" / ".gm.lock"
    assert lock_path.is_file()
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    released = threading.Event()
    try:
        task = asyncio.create_task(
            rpc(env, "roster.update", {"session_id": sid, "key": "Styled", "prompt": "after lock"})
        )
        await asyncio.sleep(0.05)
        assert not task.done(), "roster.update must wait while .gm.lock is exclusively locked"
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        released.set()
        res_locked = await asyncio.wait_for(task, timeout=2.0)
        assert res_locked["type"] == "roster.update.result"
        assert res_locked["payload"]["member"]["prompt"] == "after lock"
    finally:
        if not released.is_set():
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    # 4. Large roster (>40 members) stays <= 40 lines with omitted footer.
    big_members = {f"Char{i:02d}": {"name": f"Char{i:02d}", "ref": f"Ref{i:02d}", "prompt": "look"} for i in range(45)}
    roster_path.write_text(json.dumps({"members": big_members}), encoding="utf-8")
    big_res = await rpc(env, "roster.update", {"session_id": sid, "key": "Char00", "prompt": "updated"})
    assert big_res["type"] == "roster.update.result"
    big_md = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert len(big_md.splitlines()) <= 40
    assert "未列出" in big_md

    # 5. Security & input validation edge cases.
    for bad_payload in (
        {"session_id": sid, "key": "Char00"},
        {"session_id": sid, "key": "", "ref": "x"},
        {"session_id": sid, "key": "k" * 121, "ref": "x"},
        {"session_id": sid, "key": "bad\x00key", "ref": "x"},
        {"session_id": sid, "key": "Char00", "ref": "r" * 161},
        {"session_id": sid, "key": "Char00", "ref": "a\x00b"},
        {"session_id": sid, "key": "Char00", "prompt": "p" * 2001},
        {"session_id": sid, "key": "Char00", "prompt": "a\x00b"},
        {"session_id": sid, "key": "Char00", "transform_prompt": "t" * 2001},
        {"session_id": sid, "key": "Char00", "transform_prompt": "a\x00b"},
        {"session_id": sid, "key": "Char00", "fusion": "yes"},
    ):
        err = await rpc(env, "roster.update", bad_payload)
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad_payload

    not_found_key = await rpc(env, "roster.update", {"session_id": sid, "key": "NoSuchChar", "ref": "x"})
    assert not_found_key["type"] == "error" and not_found_key["payload"]["code"] == "NOT_FOUND"

    # Symlinked roster.json escaping staging is refused.
    outside_roster = tmp / "outside_roster.json"
    outside_roster.write_text(json.dumps({"members": {"Char00": {"name": "Char00"}}}), encoding="utf-8")
    roster_path.unlink()
    os.symlink(outside_roster, roster_path)
    sym_err = await rpc(env, "roster.update", {"session_id": sid, "key": "Char00", "ref": "x"})
    assert sym_err["type"] == "error" and sym_err["payload"]["code"] == "NOT_FOUND"


async def test_roster_delete_and_gm_render_delegation(env) -> None:
    """`roster.delete` validates input/channel/jail, locks .gm.lock, delegates render, and notifies next turn."""
    import fcntl
    import threading

    tmp = env["tmp"]
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)
    roster_path = staging / "game" / "roster.json"

    # 1. Missing roster.json -> NOT_FOUND.
    missing_file = await rpc(env, "roster.delete", {"session_id": sid, "key": "Lead"})
    assert missing_file["type"] == "error" and missing_file["payload"]["code"] == "NOT_FOUND"

    # 2. Validation errors.
    for bad_payload in (
        {"session_id": sid},
        {"session_id": sid, "key": ""},
        {"session_id": sid, "key": "   "},
        {"session_id": sid, "key": "k" * 121},
        {"session_id": sid, "key": "bad\x00key"},
    ):
        err = await rpc(env, "roster.delete", bad_payload)
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad_payload

    # 3. Fallback delete (no gm.py) removes member, updates 60-roster.md, emits state.sync, and queues event.
    roster_path.write_text(
        json.dumps(
            {
                "members": {
                    "Lead": {"name": "Lead<tag>;1", "ref": "Alpha", "prompt": "silver coat"},
                    "Side": {"name": "Side", "ref": "", "prompt": "sidekick"},
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    not_found_key = await rpc(env, "roster.delete", {"session_id": sid, "key": "NoSuchChar"})
    assert not_found_key["type"] == "error" and not_found_key["payload"]["code"] == "NOT_FOUND"

    del_res = await rpc(env, "roster.delete", {"session_id": sid, "key": "Lead"})
    assert del_res["type"] == "roster.delete.result"
    assert del_res["payload"] == {"ok": True, "session_id": sid, "key": "Lead", "deleted": True}

    stored = json.loads(roster_path.read_text(encoding="utf-8"))
    assert list(stored["members"].keys()) == ["Side"]
    md_after = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert "| Lead" not in md_after and "| Side |" in md_after

    syncs = [e for e in env["link"].of_type("state.sync") if e["session_id"] == sid]
    assert syncs and list(syncs[-1]["payload"]["files"]["game/roster.json"]["members"].keys()) == ["Side"]

    prefs = env["bot"].sync_db.get_app_session_prefs(sid)
    assert prefs and prefs["pending_events"]
    assert prefs["pending_events"][-1]["kind"] == "roster.delete"
    assert "Lead＜tag＞,1" in prefs["pending_events"][-1]["summary"]

    # 4. gm.py roster render delegation + .gm.lock serialization + empty-roster render.
    gm_dir = tmp / "skills" / "gm"
    gm_dir.mkdir(parents=True, exist_ok=True)
    gm_py = gm_dir / "gm.py"
    gm_py.write_text(
        """
import json, sys
from pathlib import Path

args = sys.argv[1:]
idx = args.index("--staging-dir")
staging_dir = Path(args[idx + 1])
data = json.loads((staging_dir / "game" / "roster.json").read_text(encoding="utf-8"))
ctx_dir = staging_dir / "context"
ctx_dir.mkdir(parents=True, exist_ok=True)
names = list(data["members"].keys())
(ctx_dir / "60-roster.md").write_text("# GM-RENDERED\\n" + (",".join(names) or "EMPTY") + "\\n", encoding="utf-8")
print(json.dumps({"ok": True}))
""",
        encoding="utf-8",
    )

    lock_path = staging / "game" / ".gm.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    released = threading.Event()
    try:
        task = asyncio.create_task(rpc(env, "roster.delete", {"session_id": sid, "key": "Side"}))
        await asyncio.sleep(0.05)
        assert not task.done(), "roster.delete must wait while .gm.lock is exclusively locked"
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        released.set()
        res_last = await asyncio.wait_for(task, timeout=2.0)
        assert res_last["type"] == "roster.delete.result"
    finally:
        if not released.is_set():
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    assert json.loads(roster_path.read_text(encoding="utf-8"))["members"] == {}
    assert "EMPTY" in (staging / "context" / "60-roster.md").read_text(encoding="utf-8")

    # 5. Foreign-channel read-only session is rejected.
    foreign_sid = "ff001122"
    await env["gw"].create_session(
        session_id=foreign_sid,
        title="WeChat Story",
        chatbot_id="wechat",
        channel_id="wx-room",
        role="helper",
    )
    f_staging = tmp / "sessions" / foreign_sid
    (f_staging / "game").mkdir(parents=True, exist_ok=True)
    (f_staging / "game" / "roster.json").write_text(
        json.dumps({"members": {"Lead": {"name": "Lead"}}}),
        encoding="utf-8",
    )
    foreign_err = await rpc(env, "roster.delete", {"session_id": foreign_sid, "key": "Lead"})
    assert foreign_err["type"] == "error" and foreign_err["payload"]["code"] == "BAD_REQUEST"
    assert "Lead" in json.loads((f_staging / "game" / "roster.json").read_text(encoding="utf-8"))["members"]

    # 6. Symlinked roster.json escaping staging is refused.
    outside_roster = tmp / "outside_roster_del.json"
    outside_roster.write_text(json.dumps({"members": {"Lead": {"name": "Lead"}}}), encoding="utf-8")
    roster_path.unlink()
    os.symlink(outside_roster, roster_path)
    sym_err = await rpc(env, "roster.delete", {"session_id": sid, "key": "Lead"})
    assert sym_err["type"] == "error" and sym_err["payload"]["code"] == "NOT_FOUND"

    # 7. Symlinked staging directory inside sessions_dir is refused.
    sym_sid = "aa112233"
    await env["gw"].create_session(
        session_id=sym_sid,
        title="Sym Staging",
        chatbot_id="app",
        channel_id="app:sym",
        role="helper",
    )
    sym_staging = tmp / "sessions" / sym_sid
    if sym_staging.exists():
        import shutil

        shutil.rmtree(sym_staging)
    os.symlink(tmp / "sessions" / foreign_sid, sym_staging)
    sym_stg_err = await rpc(env, "roster.delete", {"session_id": sym_sid, "key": "Lead"})
    assert sym_stg_err["type"] == "error" and sym_stg_err["payload"]["code"] == "BAD_REQUEST"

    # 8. Taken-over foreign-channel session (app bound alongside wechat) allows roster.delete,
    #    whitespace-only `name` falls back to `key` (capped), and pending_events delivers to next turn.
    from kesoku.agent.history import prepare_history_for_llm

    await asyncio.to_thread(
        env["bot"].sync_db.set_active_session_for_channel,
        "app",
        "app:takeover",
        foreign_sid,
    )
    (f_staging / "game" / "roster.json").write_text(
        json.dumps({"members": {"FallbackKey": {"name": "   ", "prompt": "npc"}}}),
        encoding="utf-8",
    )
    takeover_del = await rpc(env, "roster.delete", {"session_id": foreign_sid, "key": "FallbackKey"})
    assert takeover_del["type"] == "roster.delete.result" and takeover_del["payload"]["deleted"] is True

    ack = await rpc(
        env,
        "message.send",
        {"session_id": foreign_sid, "client_msg_id": "rd-msg-1", "text": "继续演戏"},
    )
    assert ack["type"] == "message.ack"
    msg = await env["gw"].db.get_message(ack["payload"]["message_id"])
    assert msg is not None
    prepared = prepare_history_for_llm([msg])
    assert (
        "<delivery_report>client state updates before this message: "
        "roster.delete: removed FallbackKey</delivery_report>"
    ) in prepared[0].content


async def test_roster_update_gm_render_delegation_and_fallbacks(env, monkeypatch) -> None:
    """`roster.update` delegates context refresh to `gm.py roster render` and falls back cleanly on absence/errors."""
    from kesoku.gateway.chatbot.app import game_state as app_game_state

    tmp = env["tmp"]
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)
    roster_path = staging / "game" / "roster.json"

    def write_roster(prompt: str = "initial look", ref: str = "OldRef") -> None:
        roster_path.write_text(
            json.dumps(
                {
                    "members": {
                        "Lead": {
                            "name": "Lead",
                            "ref": ref,
                            "prompt": prompt,
                            "base_appearance": {"prompt": prompt, "ref": ref},
                        },
                        "HiddenNpc": {
                            "name": "HiddenNpc",
                            "ref": "",
                            "prompt": "stale npc",
                            "base_appearance": {"prompt": "stale npc", "ref": ""},
                        },
                    }
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # 1. Absent skills/gm/gm.py -> falls back to in-process `_render_roster_markdown`.
    write_roster()
    res_absent = await rpc(env, "roster.update", {"session_id": sid, "key": "Lead", "prompt": "fallback look"})
    assert res_absent["type"] == "roster.update.result"
    md_absent = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert "| Lead |" in md_absent and "fallback look" in md_absent and "| HiddenNpc |" in md_absent

    # 2. Symlinked gm.py escaping awd is NOT executed; falls back cleanly to `_render_roster_markdown`.
    gm_dir = tmp / "skills" / "gm"
    gm_dir.mkdir(parents=True, exist_ok=True)
    outside_gm = tmp / "outside_roster_gm.py"
    outside_gm.write_text("raise RuntimeError('must not execute outside symlink')\n", encoding="utf-8")
    gm_py = gm_dir / "gm.py"
    os.symlink(outside_gm, gm_py)
    res_sym = await rpc(env, "roster.update", {"session_id": sid, "key": "Lead", "prompt": "symlink fallback"})
    assert res_sym["type"] == "roster.update.result"
    assert "symlink fallback" in (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    gm_py.unlink()

    # 3. Delegation: valid gm.py supporting `roster render` is invoked after releasing `.gm.lock`
    #    with `GM_DIRECTOR=0`, no `USER_TURN`, and its rendered `60-roster.md` + `20-scene.md` are kept.
    record_file = tmp / "roster_gm_calls.jsonl"
    gm_py.write_text(
        f"""
import fcntl, json, os, sys
from pathlib import Path

rec_path = Path({json.dumps(str(record_file))})
args = sys.argv[1:]
idx = args.index("--staging-dir")
staging_dir = Path(args[idx + 1])
lock_path = staging_dir / "game" / ".gm.lock"
lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
try:
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock_free = True
    fcntl.flock(lock_fd, fcntl.LOCK_UN)
except BlockingIOError:
    lock_free = False
finally:
    os.close(lock_fd)

data = json.loads((staging_dir / "game" / "roster.json").read_text(encoding="utf-8"))
lead = data["members"]["Lead"]
with rec_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "argv": args,
        "gm_director": os.environ.get("GM_DIRECTOR"),
        "has_user_turn": "USER_TURN" in os.environ,
        "lock_free": lock_free,
        "lead_ref": lead.get("ref"),
        "lead_prompt": lead.get("prompt"),
    }}) + "\\n")

ctx = staging_dir / "context"
ctx.mkdir(parents=True, exist_ok=True)
(ctx / "60-roster.md").write_text(
    "---\\nmemory_policy: real_facts_only\\n---\\n# GM-RENDERED\\n"
    f"| Lead | {{lead['ref']}} | 基础形态 | {{lead['prompt']}} | （同左） |\\n"
    "（另有 1 人未列出：HiddenNpc；再出场前先 `roster show`）\\n",
    encoding="utf-8",
)
(ctx / "20-scene.md").write_text(
    f"---\\nmemory_policy: real_facts_only\\n---\\n# Scene\\n- Lead ({{lead['ref']}})\\n",
    encoding="utf-8",
)
print(json.dumps({{"ok": True, "rendered": ["60-roster.md", "20-scene.md"]}}))
""",
        encoding="utf-8",
    )

    write_roster()
    os.environ["USER_TURN"] = "99"
    try:
        res_del = await rpc(
            env,
            "roster.update",
            {"session_id": sid, "key": "Lead", "ref": "NewRef", "prompt": "delegated look"},
        )
    finally:
        os.environ.pop("USER_TURN", None)
    assert res_del["type"] == "roster.update.result"
    assert res_del["payload"]["member"]["ref"] == "NewRef"

    calls = [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls) == 1
    assert calls[0]["argv"] == ["--staging-dir", str(staging), "--games-dir", str(tmp / "games"), "roster", "render"]
    assert calls[0]["gm_director"] == "0"
    assert calls[0]["has_user_turn"] is False
    assert calls[0]["lock_free"] is True
    assert calls[0]["lead_ref"] == "NewRef"
    assert calls[0]["lead_prompt"] == "delegated look"

    md_del = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert "# GM-RENDERED" in md_del
    assert "| HiddenNpc |" not in md_del
    assert "roster show" in md_del
    scene_del = (staging / "context" / "20-scene.md").read_text(encoding="utf-8")
    assert "Lead (NewRef)" in scene_del
    syncs = [e for e in env["link"].of_type("state.sync") if e["session_id"] == sid]
    assert syncs and "context/20-scene.md" in syncs[-1]["payload"]["files"]

    # 4. Older band gm.py exiting 2 (unknown `render` subcommand) -> falls back cleanly to `_render_roster_markdown`.
    gm_py.write_text(
        'import json, sys\nprint(json.dumps({"ok": False, "error": "invalid choice: \'render\'"}))\nsys.exit(2)\n',
        encoding="utf-8",
    )
    (staging / "context" / "60-roster.md").unlink()
    res_rc2 = await rpc(env, "roster.update", {"session_id": sid, "key": "Lead", "prompt": "rc2 fallback"})
    assert res_rc2["type"] == "roster.update.result"
    md_rc2 = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert "| Lead |" in md_rc2 and "rc2 fallback" in md_rc2 and "| HiddenNpc |" in md_rc2

    # 5. Unexpected subprocess failure (exit 1) -> logs warning and still writes `60-roster.md` via fallback.
    gm_py.write_text('import sys\nsys.stderr.write("boom\\n")\nsys.exit(1)\n', encoding="utf-8")
    (staging / "context" / "60-roster.md").unlink()
    warn_msgs: list[str] = []
    monkeypatch.setattr(
        app_game_state.logger,
        "warning",
        lambda msg, *a, **_kw: warn_msgs.append(msg % a if a else str(msg)),
    )
    res_rc1 = await rpc(env, "roster.update", {"session_id": sid, "key": "Lead", "prompt": "rc1 fallback"})
    assert res_rc1["type"] == "roster.update.result"
    md_rc1 = (staging / "context" / "60-roster.md").read_text(encoding="utf-8")
    assert "| Lead |" in md_rc1 and "rc1 fallback" in md_rc1
    assert any("roster render failed" in m and "rc=1" in m and "boom" in m for m in warn_msgs)


async def test_party_update_fallback_and_gm_delegation(env) -> None:
    import fcntl
    import sys
    import threading

    tmp = env["tmp"]
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)

    # 1. Missing party.json -> NOT_FOUND.
    missing_file = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Ally1"})
    assert missing_file["type"] == "error" and missing_file["payload"]["code"] == "NOT_FOUND"

    def write_party(members: dict[str, dict[str, Any]]) -> None:
        (staging / "game" / "party.json").write_text(
            json.dumps({"members": members, "enemies": {}}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # 2. Fallback path (skills/gm/gm.py absent): deploy, bench, swap, validation & .gm.lock.
    write_party(
        {
            "Lead": {"name": "Lead", "role": "player", "hp": 20, "max_hp": 20},
            "Ally1": {"name": "Ally1", "role": "active", "hp": 18, "max_hp": 18},
            "Ally2": {"name": "Ally2", "role": "active", "hp": 18, "max_hp": 18},
            "Reserve1": {"name": "Reserve1", "role": "reserve", "hp": 16, "max_hp": 16},
            "Support1": {"name": "Support1", "role": "support", "hp": 15, "max_hp": 15},
            "Host": {"name": "Host", "role": "narrator"},
        }
    )

    # Deploy reserve when slots are free (<4 combatants).
    dep_ok = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Reserve1"})
    assert dep_ok["type"] == "party.update.result"
    assert dep_ok["payload"]["ok"] is True
    assert dep_ok["payload"]["members"]["Reserve1"]["role"] == "active"
    assert dep_ok["payload"]["active_party"] == ["Lead", "Ally1", "Ally2", "Reserve1"]
    assert dep_ok["payload"]["reserve_party"] == []
    syncs = [e for e in env["link"].of_type("state.sync") if e["session_id"] == sid]
    assert syncs and syncs[-1]["payload"]["files"]["game/party.json"]["members"]["Reserve1"]["role"] == "active"

    # Deploying an already-active member is an idempotent no-op.
    dep_noop = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Ally1"})
    assert dep_noop["type"] == "party.update.result"
    assert dep_noop["payload"]["members"]["Ally1"]["role"] == "active"

    # Deploying support when 4/4 combat slots are full fails with BAD_REQUEST.
    dep_full = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Support1"})
    assert dep_full["type"] == "error" and dep_full["payload"]["code"] == "BAD_REQUEST"

    # Deploying narrator fails with BAD_REQUEST.
    dep_narr = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Host"})
    assert dep_narr["type"] == "error" and dep_narr["payload"]["code"] == "BAD_REQUEST"

    # Swap Support1 in for Ally2 with to_role='support'.
    sw_ok = await rpc(
        env,
        "party.update",
        {"session_id": sid, "action": "swap", "member": "Support1", "replace_member": "Ally2", "to_role": "support"},
    )
    assert sw_ok["type"] == "party.update.result"
    assert sw_ok["payload"]["members"]["Support1"]["role"] == "active"
    assert sw_ok["payload"]["members"]["Ally2"]["role"] == "support"
    assert sw_ok["payload"]["support_party"] == ["Ally2"]

    # Invalid swap checks: player leave, non-active leave, already-active join, self-swap.
    for bad_swap in (
        {"session_id": sid, "action": "swap", "member": "Ally2", "replace_member": "Lead"},
        {"session_id": sid, "action": "swap", "member": "Ally2", "replace_member": "Host"},
        {"session_id": sid, "action": "swap", "member": "Ally2", "replace_member": "Ally2"},
        {"session_id": sid, "action": "swap", "member": "Ally1", "replace_member": "Reserve1"},
    ):
        err = await rpc(env, "party.update", bad_swap)
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad_swap

    # Bench active member to reserve & support; reject player/narrator bench.
    b_res = await rpc(env, "party.update", {"session_id": sid, "action": "bench", "member": "Support1"})
    assert b_res["type"] == "party.update.result"
    assert b_res["payload"]["members"]["Support1"]["role"] == "reserve"
    assert b_res["payload"]["reserve_party"] == ["Support1"]

    b_sup = await rpc(
        env,
        "party.update",
        {"session_id": sid, "action": "bench", "member": "Reserve1", "to_role": "support"},
    )
    assert b_sup["type"] == "party.update.result"
    assert b_sup["payload"]["members"]["Reserve1"]["role"] == "support"

    for bad_bench in ("Lead", "Host"):
        err = await rpc(env, "party.update", {"session_id": sid, "action": "bench", "member": bad_bench})
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST"

    # Malformed payloads & missing members.
    for bad_payload in (
        {"session_id": sid, "action": "invalid", "member": "Ally1"},
        {"session_id": sid, "action": "deploy", "member": ""},
        {"session_id": sid, "action": "deploy", "member": "m" * 121},
        {"session_id": sid, "action": "deploy", "member": "a\x00b"},
        {"session_id": sid, "action": "deploy", "member": "Ally1", "replace_member": "Reserve1"},
        {"session_id": sid, "action": "bench", "member": "Ally1", "to_role": "active"},
        {"session_id": sid, "action": "swap", "member": "Ally1"},
    ):
        err = await rpc(env, "party.update", bad_payload)
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad_payload

    not_found = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Ghost"})
    assert not_found["type"] == "error" and not_found["payload"]["code"] == "NOT_FOUND"

    # Exclusive .gm.lock blocks fallback write until released.
    lock_path = staging / "game" / ".gm.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    released = threading.Event()
    try:
        task = asyncio.create_task(
            rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Support1"})
        )
        await asyncio.sleep(0.05)
        assert not task.done(), "party.update must wait while .gm.lock is exclusively locked"
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        released.set()
        locked_res = await asyncio.wait_for(task, timeout=2.0)
        assert locked_res["type"] == "party.update.result"
        assert locked_res["payload"]["members"]["Support1"]["role"] == "active"
    finally:
        if not released.is_set():
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    # 3. Symlinked party.json escaping staging is refused.
    outside_party = tmp / "outside_party.json"
    outside_party.write_text(json.dumps({"members": {"Ally1": {"role": "reserve"}}}), encoding="utf-8")
    party_path = staging / "game" / "party.json"
    party_path.unlink()
    os.symlink(outside_party, party_path)
    sym_party_err = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Ally1"})
    assert sym_party_err["type"] == "error" and sym_party_err["payload"]["code"] == "NOT_FOUND"
    party_path.unlink()

    # 4. gm.py delegation path + symlink jail check on gm.py itself.
    write_party(
        {
            "Lead": {"name": "Lead", "role": "player"},
            "Ally1": {"name": "Ally1", "role": "active"},
            "Sub1": {"name": "Sub1", "role": "reserve"},
        }
    )
    gm_dir = tmp / "skills" / "gm"
    gm_dir.mkdir(parents=True, exist_ok=True)
    record_file = tmp / "gm_calls.jsonl"
    outside_gm = tmp / "outside_gm.py"
    outside_gm.write_text("import sys; raise RuntimeError('must not execute outside symlink')\n", encoding="utf-8")
    gm_py = gm_dir / "gm.py"
    os.symlink(outside_gm, gm_py)
    # Symlinked gm.py escaping awd must NOT be executed; falls back cleanly to in-process mutator.
    fallback_when_sym = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Sub1"})
    assert fallback_when_sym["type"] == "party.update.result"
    assert fallback_when_sym["payload"]["members"]["Sub1"]["role"] == "active"

    gm_py.unlink()
    gm_py.write_text(
        f"""
import json, os, sys
from pathlib import Path

rec_path = Path({json.dumps(str(record_file))})
args = sys.argv[1:]
with rec_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "argv": args,
        "gm_director": os.environ.get("GM_DIRECTOR"),
        "has_user_turn": "USER_TURN" in os.environ,
    }}) + "\\n")

idx = args.index("--staging-dir")
staging = Path(args[idx + 1])
party_file = staging / "game" / "party.json"
data = json.loads(party_file.read_text(encoding="utf-8"))
pos_sep = args.index("--")
action = args[args.index("party") + 1]
pos = args[pos_sep + 1 :]
if pos[0] == "FailMe":
    print(json.dumps({{"ok": False, "error": "模拟 gm 错误：无法换人"}}))
    sys.exit(2)
if action == "swap":
    leave_role = "support" if "--support" in args else "reserve"
    data["members"][pos[1]]["role"] = leave_role
    data["members"][pos[0]]["role"] = "active"
elif action == "bench":
    data["members"][pos[0]]["role"] = "support" if "--support" in args else "reserve"
elif action == "deploy":
    data["members"][pos[0]]["role"] = "active"
party_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({{"ok": True}}))
""",
        encoding="utf-8",
    )

    write_party(
        {
            "Lead": {"name": "Lead", "role": "player"},
            "Ally1": {"name": "Ally1", "role": "active"},
            "Sub1": {"name": "Sub1", "role": "reserve"},
            "FailMe": {"name": "FailMe", "role": "reserve"},
        }
    )
    os.environ["USER_TURN"] = "42"
    try:
        gm_swap = await rpc(
            env,
            "party.update",
            {"session_id": sid, "action": "swap", "member": "Sub1", "replace_member": "Ally1", "to_role": "support"},
        )
    finally:
        os.environ.pop("USER_TURN", None)
    assert gm_swap["type"] == "party.update.result"
    assert gm_swap["payload"]["members"]["Sub1"]["role"] == "active"
    assert gm_swap["payload"]["members"]["Ally1"]["role"] == "support"

    calls = [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls) == 1
    assert calls[0]["gm_director"] == "0"
    assert calls[0]["has_user_turn"] is False
    argv = calls[0]["argv"]
    assert argv[:4] == ["--staging-dir", str(staging), "--games-dir", str(tmp / "games")]
    assert "party" in argv and "swap" in argv
    assert "--support" in argv and "--no-image" in argv and "--no-flip" in argv
    assert argv[argv.index("--") + 1 :] == ["Sub1", "Ally1"]

    # JSON error emitted by gm.py on exit != 0 is surfaced cleanly as BAD_REQUEST.
    gm_err = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "FailMe"})
    assert gm_err["type"] == "error" and gm_err["payload"]["code"] == "BAD_REQUEST"
    assert "模拟 gm 错误" in gm_err["payload"]["message"]
    assert sys.executable  # keeps import used cleanly


async def test_party_update_dismiss_fallback_sells_gear_and_queues_event(env) -> None:
    """`party.update{action: dismiss}` fallback: off-field only, sells gear into `gold`, removes member + combos."""
    tmp = env["tmp"]
    db: DatabaseManager = env["bot"].sync_db
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)
    party_path = staging / "game" / "party.json"

    def write_party(extra: dict[str, Any] | None = None) -> None:
        data: dict[str, Any] = {
            "members": {
                "Lead": {"name": "Lead", "role": "player"},
                "Ally1": {"name": "Ally1", "role": "active"},
                "Hero2": {"name": "Hero2", "role": "reserve", "protagonist": True},
                "Host": {"name": "Host", "role": "narrator"},
                "Res<1>": {
                    "name": "Res<1>",
                    "role": "reserve",
                    "level": 3,
                    "equip": {
                        "accessory": {"name": "Charm", "hit": 1, "on_crit": "sparkle"},
                        "weapon": {"name": "Blade", "dmg": "1d8+2", "cost": 120},
                        "armor": {"name": "Coat", "ac": "2"},
                        "trinket": {"name": ""},
                    },
                },
                "Sup1": {"name": "Sup1", "role": "support"},
            },
            "enemies": {},
            "combos": [
                {"name": "Twin Strike", "members": ["Lead", "Res<1>"]},
                {"name": "Pair Guard", "members": ["Lead", "Ally1"]},
            ],
            "gold": 30,
        }
        data.update(extra or {})
        party_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    write_party()
    # Rejections: player, protagonist flag, on-field member, narrator, unknown member, stray replace_member.
    for bad, code in (
        ("Lead", "BAD_REQUEST"),
        ("Hero2", "BAD_REQUEST"),
        ("Ally1", "BAD_REQUEST"),
        ("Host", "BAD_REQUEST"),
        ("Ghost", "NOT_FOUND"),
    ):
        err = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": bad})
        assert err["type"] == "error" and err["payload"]["code"] == code, bad
    stray = await rpc(
        env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Sup1", "replace_member": "Ally1"}
    )
    assert stray["type"] == "error" and stray["payload"]["code"] == "BAD_REQUEST"

    # Combat guards: a living enemy, or an active instance in `phase=combat`.
    write_party({"enemies": {"Slime": {"name": "Slime", "hp": 3}}})
    err = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Sup1"})
    assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST" and "combat" in err["payload"]["message"]
    write_party({"enemies": {"Slime": {"name": "Slime", "hp": 0}}})
    games_path = staging / "game" / "games.json"
    games_path.write_text(json.dumps([{"id": "g#1", "game": "g", "slots": {"phase": "combat"}}]), encoding="utf-8")
    err = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Sup1"})
    assert err["type"] == "error" and "combat" in err["payload"]["message"]
    games_path.write_text(
        json.dumps({"instances": [{"id": "g#1", "game": "g", "slots": {"phase": {"value": "Combat"}}}]}),
        encoding="utf-8",
    )
    err = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Sup1"})
    assert err["type"] == "error" and "combat" in err["payload"]["message"]
    games_path.write_text(
        json.dumps({"instances": [{"id": "g#1", "game": "g", "slots": {"phase": "camp"}}]}), encoding="utf-8"
    )
    assert "Sup1" in json.loads(party_path.read_text(encoding="utf-8"))["members"]
    assert db.get_app_session_prefs(sid) is None or not db.get_app_session_prefs(sid).get("pending_events")

    # Success: gear sold (cost 120 -> 60, Coat (20+10*2)*2 = 80, Charm (20+10*3)*2 = 100), credited once.
    ok = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Res<1>"})
    assert ok["type"] == "party.update.result", ok
    pl = ok["payload"]
    assert pl["action"] == "dismiss" and pl["member"] == "Res<1>"
    assert pl["sold_items"] == [
        {"slot": "weapon", "name": "Blade", "price": 60},
        {"slot": "armor", "name": "Coat", "price": 80},
        {"slot": "accessory", "name": "Charm", "price": 100},
    ]
    assert pl["gold_gained"] == 240 and pl["gold_total"] == 270
    assert "Res<1>" not in pl["members"] and "Res<1>" not in pl["reserve_party"]
    assert pl["reserve_party"] == ["Hero2"] and pl["support_party"] == ["Sup1"]
    saved = json.loads(party_path.read_text(encoding="utf-8"))
    assert saved["gold"] == 270 and "Res<1>" not in saved["members"]
    assert [c["name"] for c in saved["combos"]] == ["Pair Guard"]
    syncs = [e for e in env["link"].of_type("state.sync") if e["session_id"] == sid]
    assert syncs and "Res<1>" not in syncs[-1]["payload"]["files"]["game/party.json"]["members"]

    # Gear-less support member: nothing credited, `gold` unchanged.
    ok2 = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Sup1"})
    assert ok2["type"] == "party.update.result"
    assert ok2["payload"]["sold_items"] == [] and ok2["payload"]["gold_gained"] == 0
    assert ok2["payload"]["gold_total"] == 270

    queued = db.get_app_session_prefs(sid)["pending_events"]
    assert [e["summary"] for e in queued] == [
        "party.update: dismissed Res＜1＞ (sold Blade 60, Coat 80, Charm 100 for +240 gold, total 270,"
        " already credited).",
        "party.update: dismissed Sup1 (no equipped gear to sell).",
    ]

    # No `gold` key and no gear: the field is not invented.
    party_path.write_text(json.dumps({"members": {"Solo": {"name": "Solo", "role": "support"}}}), encoding="utf-8")
    ok3 = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Solo"})
    assert ok3["payload"]["gold_total"] is None
    assert "gold" not in json.loads(party_path.read_text(encoding="utf-8"))


async def test_party_update_dismiss_delegates_to_gm_and_relays_receipt(env) -> None:
    """With `skills/gm/gm.py` present, dismiss delegates to `party dismiss --no-image --no-flip` and relays the sale."""
    tmp = env["tmp"]
    db: DatabaseManager = env["bot"].sync_db
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)
    party_path = staging / "game" / "party.json"
    party_path.write_text(
        json.dumps(
            {
                "members": {
                    "Lead": {"name": "Lead", "role": "player"},
                    "Sub1": {"name": "Sub1", "role": "reserve", "equip": {"weapon": {"name": "Rod", "cost": 10}}},
                    "Odd": {"name": "Odd", "role": "support"},
                    "FailMe": {"name": "FailMe", "role": "reserve"},
                },
                "enemies": {},
            }
        ),
        encoding="utf-8",
    )
    gm_dir = tmp / "skills" / "gm"
    gm_dir.mkdir(parents=True, exist_ok=True)
    record_file = tmp / "gm_dismiss_calls.jsonl"
    (gm_dir / "gm.py").write_text(
        f"""
import json, sys
from pathlib import Path

args = sys.argv[1:]
with Path({json.dumps(str(record_file))}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
staging = Path(args[args.index("--staging-dir") + 1])
party_file = staging / "game" / "party.json"
data = json.loads(party_file.read_text(encoding="utf-8"))
name = args[args.index("--") + 1]
if name == "FailMe":
    print(json.dumps({{"ok": False, "error": "simulated engine refusal"}}))
    sys.exit(2)
data["members"].pop(name)
party_file.write_text(json.dumps(data), encoding="utf-8")
if name == "Odd":
    print(json.dumps({{"ok": True, "sold_items": "bad", "gold_gained": float("nan"), "gold_total": True}}))
else:
    print(json.dumps({{
        "ok": True,
        "sold_items": [{{"slot": "weapon", "name": "Rod;x", "price": 5}}, {{"name": ""}}, "junk"],
        "gold_gained": 5,
        "gold_total": 105,
        "currency": "coin",
        "gm_note": "engine-provided note;\\nkeep short",
    }}))
""",
        encoding="utf-8",
    )

    res = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Sub1"})
    assert res["type"] == "party.update.result", res
    pl = res["payload"]
    assert pl["sold_items"] == [{"slot": "weapon", "name": "Rod;x", "price": 5}]
    assert pl["gold_gained"] == 5 and pl["gold_total"] == 105 and pl["currency"] == "coin"
    assert "note" not in pl and "Sub1" not in pl["members"]
    calls = [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert calls[-1][calls[-1].index("party") :] == ["party", "dismiss", "--no-image", "--no-flip", "--", "Sub1"]

    # Malformed receipt fields are normalized safely (no NaN / bool totals leak to the client).
    odd = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Odd"})
    assert odd["type"] == "party.update.result"
    assert odd["payload"]["sold_items"] == [] and odd["payload"]["gold_gained"] == 0
    assert odd["payload"]["gold_total"] is None

    # Engine refusal surfaces as BAD_REQUEST and queues nothing.
    err = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "FailMe"})
    assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST"
    assert "simulated engine refusal" in err["payload"]["message"]

    queued = db.get_app_session_prefs(sid)["pending_events"]
    assert [e["summary"] for e in queued] == [
        "party.update: dismissed Sub1 (sold Rod,x 5 for +5 coin, total 105, already credited)."
        " note: engine-provided note, keep short",
        "party.update: dismissed Odd (no equipped gear to sell).",
    ]


def test_set_app_mode_defaults_preserves_begin_immediate_error(tmp_path) -> None:
    import sqlite3

    db = DatabaseManager(str(tmp_path / "lock_test.db"))
    db.init_tables()

    class _FailingConn:
        in_transaction = False
        isolation_level: str | None = ""

        def execute(self, sql: str, params: Any = ()) -> Any:
            if sql == "BEGIN IMMEDIATE":
                raise sqlite3.OperationalError("database is locked")
            if sql == "ROLLBACK":
                raise AssertionError("ROLLBACK must not be called when no transaction is active")
            return None

    class _Provider:
        def connection(self) -> Any:
            import contextlib

            return contextlib.nullcontext(_FailingConn())

    db.connection_provider = _Provider()  # type: ignore[assignment]
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        db.set_app_mode_defaults_for("quiz", {"level": "hard"})


async def test_ok_flag_on_mutation_replies_and_protocol_error_warning(env, caplog, monkeypatch) -> None:
    sid = await create_session(env, title="Initial")

    renamed = await rpc(env, "session.rename", {"session_id": sid, "title": "Updated"})
    assert renamed["type"] == "session.rename.result"
    assert renamed["payload"]["ok"] is True
    assert renamed["payload"]["session_id"] == sid
    assert renamed["payload"]["title"] == "Updated"

    stopped = await rpc(env, "turn.stop", {"session_id": sid})
    assert stopped["type"] == "turn.stop.result"
    assert stopped["payload"]["ok"] is True

    started = await rpc(env, "mode.start", {"session_id": sid, "mode_id": "quiz", "defer": True})
    assert started["type"] == "mode.start.result"
    assert started["payload"]["ok"] is True

    mode_stopped = await rpc(env, "mode.stop", {"session_id": sid, "defer": True})
    assert mode_stopped["type"] == "mode.stop.result"
    assert mode_stopped["payload"]["ok"] is True

    prefs = await rpc(env, "mode.prefs.set", {"session_id": sid, "prefs": {"level": "hard"}})
    assert prefs["type"] == "mode.prefs.set.result"
    assert prefs["payload"]["ok"] is True

    model = await rpc(env, "model.set", {"session_id": sid, "llm_override": {"model_name": "model-a"}})
    assert model["type"] == "model.set.result"
    assert model["payload"]["ok"] is True

    role = await rpc(env, "role.set", {"session_id": sid, "role": "other_role"})
    assert role["type"] == "role.set.result"
    assert role["payload"]["ok"] is True

    mem_put = await rpc(env, "memory.put", {"role": "helper", "rel_path": "user/profile.md", "content": "- tea\n"})
    assert mem_put["type"] == "memory.put.result"
    assert mem_put["payload"]["ok"] is True

    mem_pin = await rpc(env, "memory.pin", {"role": "helper", "rel_path": "user/profile.md", "pinned": True})
    assert mem_pin["type"] == "memory.pin.result"
    assert mem_pin["payload"]["ok"] is True

    await rpc(env, "device.list", {}, device="dev-temp")
    revoked = await rpc(env, "device.revoke", {"device_id": "dev-temp"}, device="dev-1")
    assert revoked["type"] == "device.revoke.result"
    assert revoked["payload"]["ok"] is True

    deleted = await rpc(env, "session.delete", {"session_id": sid})
    assert deleted["type"] == "session.delete.result"
    assert deleted["payload"]["ok"] is True
    assert deleted["payload"]["deleted"] is True

    # ProtocolError in dispatch_request logs a WARNING record.
    adapter_logger = logging.getLogger("kesoku.gateway.chatbot.app.adapter")
    monkeypatch.setattr(adapter_logger, "propagate", True)
    with caplog.at_level(logging.WARNING, logger="kesoku.gateway.chatbot.app.adapter"):
        err = await rpc(env, "session.rename", {"session_id": "deadbeef", "title": "Nope"})
    assert err["type"] == "error" and err["payload"]["code"] == "NOT_FOUND"
    assert any(
        rec.levelno == logging.WARNING
        and "session.rename" in rec.getMessage()
        and "NOT_FOUND" in rec.getMessage()
        and "session not found" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------------------------- thinking timer


async def test_active_turn_snapshot_timing_and_events_with_dedupe_and_cap(env) -> None:
    bot, link, gw = env["bot"], env["link"], env["gw"]
    sid = await create_session(env)
    ack = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "tm-1", "text": "hi"})
    turn_id = ack["payload"]["message_id"]
    user_msg = await gw.db.get_message(turn_id)
    assert user_msg is not None

    # Simulate 2.4s of thinking elapsed since turn start.
    bot._active_turns[sid]["started_mono"] -= 2.4

    thought = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        type=MessageType.THOUGHT,
        content="first thought",
        parent_id=turn_id,
        timestamp=user_msg.timestamp + 0.5,
        status=MessageStatus.PENDING,
    )
    await bot._emit_turn_event(thought)

    # Same (message_id, kind) updates in-place instead of duplicating.
    thought_upd = Message(
        id=thought.id,
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        type=MessageType.THOUGHT,
        content="updated thought",
        parent_id=turn_id,
        timestamp=user_msg.timestamp + 0.8,
        status=MessageStatus.PENDING,
    )
    await bot._emit_turn_event(thought_upd)

    tc = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.TOOL,
        type=MessageType.TOOL_CALL,
        content="call",
        parent_id=turn_id,
        timestamp=user_msg.timestamp + 1.0,
        metadata={"tool_name": "web_search"},
        status=MessageStatus.RESPONDED,
    )
    await bot._emit_turn_event(tc)

    tr = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="web_search",
        role=MessageRole.TOOL,
        type=MessageType.TOOL_RESULT,
        content="search ok",
        parent_id=tc.id,
        timestamp=user_msg.timestamp + 1.6,
        status=MessageStatus.PENDING,
    )
    await bot._emit_tool_result(tr)

    snap = bot.active_turn_snapshot(sid)
    assert snap is not None
    assert snap["turn_id"] == turn_id
    assert snap["started_at"] == pytest.approx(float(user_msg.timestamp))
    assert snap["elapsed_ms"] >= 2350
    assert "thinking_ms" not in snap
    assert len(snap["events"]) == 3
    assert [e["kind"] for e in snap["events"]] == ["thought", "tool_call", "tool_result"]
    assert snap["events"][0]["body"] == "updated thought"
    assert snap["events"][0]["ts"] == pytest.approx(user_msg.timestamp + 0.8)
    assert snap["events"][1]["ts"] == pytest.approx(user_msg.timestamp + 1.0)
    assert snap["events"][2]["ts"] == pytest.approx(user_msg.timestamp + 1.6)

    # Wire turn.event envelopes also include ts.
    wire_events = [e["payload"] for e in link.of_type("turn.event") if e["session_id"] == sid]
    assert all("ts" in ev and isinstance(ev["ts"], float) for ev in wire_events)

    # Snapshot events are capped at the last 30 entries, bodies clipped to 500 chars (while live wire events keep
    # full bodies), returned as copies, and total UTF-8 JSON size stays well under 64 KiB even for 4000-char CJK.
    long_cjk = "测" * 4000
    for i in range(35):
        ev = Message(
            session_id=sid,
            chatbot_id="app",
            channel_id=f"app:{sid}",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            type=MessageType.THOUGHT,
            content=f"step {i}:{long_cjk}",
            parent_id=turn_id,
            timestamp=user_msg.timestamp + 2.0 + i * 0.01,
            status=MessageStatus.PENDING,
        )
        await bot._emit_turn_event(ev)
    latest_wire = [e["payload"] for e in link.of_type("turn.event") if e["session_id"] == sid][-1]
    assert len(latest_wire["body"]) == 4000
    capped = bot.active_turn_snapshot(sid)
    assert capped is not None
    assert len(capped["events"]) == 30
    assert capped["events"][-1]["body"].startswith("step 34:")
    assert len(capped["events"][-1]["body"]) == 500
    assert len(json.dumps(capped, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) < 64 * 1024
    capped["events"][-1]["body"] = "mutated"
    assert bot.active_turn_snapshot(sid)["events"][-1]["body"].startswith("step 34:")


async def test_stream_thinking_ms_freeze_clear_tool_reset_and_final(env) -> None:
    bot, link, gw = env["bot"], env["link"], env["gw"]
    sid = await create_session(env)
    ack = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "tm-2", "text": "explain"})
    turn_id = ack["payload"]["message_id"]

    # Whitespace-only stream chunks must NOT freeze thinking_ms.
    bot._active_turns[sid]["started_mono"] -= 1.5
    await bot._on_stream(f"app:{sid}", sid, turn_id, "   \n\t ")
    ws_delta = link.of_type("stream.delta")[-1]["payload"]
    assert "thinking_ms" not in ws_delta
    assert "thinking_ms" not in bot.active_turn_snapshot(sid)

    # First non-whitespace chunk freezes thinking_ms in stream.delta and snapshot.
    bot._active_turns[sid]["started_mono"] -= 1.0  # ~2.5s elapsed
    await bot._on_stream(f"app:{sid}", sid, turn_id, "   \n\t Hello")
    d1 = link.of_type("stream.delta")[-1]["payload"]
    assert "thinking_ms" in d1 and d1["thinking_ms"] >= 2450
    frozen_r0 = d1["thinking_ms"]
    snap_r0 = bot.active_turn_snapshot(sid)
    assert snap_r0["thinking_ms"] == frozen_r0

    # Subsequent chunks keep the exact same frozen thinking_ms even as elapsed_ms grows.
    bot._active_turns[sid]["started_mono"] -= 3.0  # ~5.5s elapsed
    await bot._on_stream(f"app:{sid}", sid, turn_id, "   \n\t Hello world")
    d2 = link.of_type("stream.delta")[-1]["payload"]
    assert d2["thinking_ms"] == frozen_r0
    snap_after = bot.active_turn_snapshot(sid)
    assert snap_after["thinking_ms"] == frozen_r0
    assert snap_after["elapsed_ms"] >= 5450

    # stream.clear (text=None) resets thinking_ms back to None for the next round.
    await bot._on_stream(f"app:{sid}", sid, turn_id, None)
    snap_cleared = bot.active_turn_snapshot(sid)
    assert snap_cleared["round_id"] == 1
    assert snap_cleared["preview_text"] == ""
    assert "thinking_ms" not in snap_cleared

    # Freeze again in round 1, then a TOOL_CALL resets thinking_ms back to None.
    await bot._on_stream(f"app:{sid}", sid, turn_id, "Drafting...")
    frozen_r1 = link.of_type("stream.delta")[-1]["payload"]["thinking_ms"]
    assert frozen_r1 >= 5450
    assert bot.active_turn_snapshot(sid)["thinking_ms"] == frozen_r1

    tc = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.TOOL,
        type=MessageType.TOOL_CALL,
        content="call",
        parent_id=turn_id,
        metadata={"tool_name": "lookup"},
        status=MessageStatus.RESPONDED,
    )
    await bot._emit_turn_event(tc)
    assert "thinking_ms" not in bot.active_turn_snapshot(sid)

    # Freeze final round output and verify message.final carries the frozen thinking_ms.
    bot._active_turns[sid]["started_mono"] -= 2.0  # ~7.5s elapsed
    await bot._on_stream(f"app:{sid}", sid, turn_id, "Final answer")
    frozen_final = link.of_type("stream.delta")[-1]["payload"]["thinking_ms"]
    assert frozen_final >= 7450

    # Additional time before final delivery must not alter the frozen thinking_ms.
    bot._active_turns[sid]["started_mono"] -= 4.0
    final = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="Final answer",
        parent_id=turn_id,
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(final)
    await bot.render_outgoing_message(final)
    fin = [e for e in link.of_type("message.final") if e["session_id"] == sid][-1]
    assert fin["payload"]["thinking_ms"] == frozen_final
    assert bot.active_turn_snapshot(sid) is None


async def test_message_final_thinking_ms_fallback_for_non_streaming_and_notification(env) -> None:
    bot, link, gw = env["bot"], env["link"], env["gw"]
    sid = await create_session(env)
    ack = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "tm-3", "text": "non-stream"})
    turn_id = ack["payload"]["message_id"]

    bot._active_turns[sid]["started_mono"] -= 1.8

    # Notification final must not attach thinking_ms or clear the active turn.
    note = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Notification",
        role=MessageRole.ASSISTANT,
        content="Heads up",
        parent_id=turn_id,
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(note)
    await bot.render_outgoing_message(note)
    note_fin = [e for e in link.of_type("message.final") if e["session_id"] == sid][-1]
    assert "thinking_ms" not in note_fin["payload"]
    assert bot.active_turn_snapshot(sid) is not None

    # Non-streaming final falls back to total monotonic elapsed ms.
    final = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="Done without streaming",
        parent_id=turn_id,
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(final)
    await bot.render_outgoing_message(final)
    fin = [e for e in link.of_type("message.final") if e["session_id"] == sid][-1]
    assert isinstance(fin["payload"]["thinking_ms"], int)
    assert fin["payload"]["thinking_ms"] >= 1750
    assert bot.active_turn_snapshot(sid) is None


async def test_deliver_final_thinking_ms_turn_id_mismatch_and_self_healing_retry(env) -> None:
    bot, link, gw = env["bot"], env["link"], env["gw"]
    sid = await create_session(env)
    ack_a = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "tm-a", "text": "turn A"})
    turn_a = ack_a["payload"]["message_id"]
    ack_b = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "tm-b", "text": "turn B"})
    turn_b = ack_b["payload"]["message_id"]
    assert bot.active_turn_snapshot(sid)["turn_id"] == turn_b

    # A late final for turn A while turn B is active must NOT be stamped with turn B's elapsed time.
    bot._active_turns[sid]["started_mono"] -= 0.2
    late_a = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="Late reply for A",
        parent_id=turn_a,
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(late_a)
    await bot.render_outgoing_message(late_a)
    fin_a = [e for e in link.of_type("message.final") if e["session_id"] == sid][-1]
    assert fin_a["payload"]["turn_id"] == turn_a
    assert "thinking_ms" not in fin_a["payload"]

    # Self-healing retry finalizes under a different turn_id (system retry message) and DOES inherit thinking_ms.
    ack_c = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "tm-c", "text": "turn C"})
    turn_c = ack_c["payload"]["message_id"]
    assert bot.active_turn_snapshot(sid)["turn_id"] == turn_c
    bot._active_turns[sid]["started_mono"] -= 2.2
    healing_msg = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="System",
        role=MessageRole.SYSTEM,
        type=MessageType.TEXT,
        content="Retry attachment",
        status=MessageStatus.PROCESSED,
        metadata={"is_self_healing_retry": True},
    )
    await gw.db.save_message(healing_msg)
    healed = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="Healed reply",
        parent_id=healing_msg.id,
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(healed)
    await bot.render_outgoing_message(healed)
    fin_healed = [e for e in link.of_type("message.final") if e["session_id"] == sid][-1]
    assert fin_healed["payload"]["turn_id"] == healing_msg.id
    assert isinstance(fin_healed["payload"]["thinking_ms"], int)
    assert fin_healed["payload"]["thinking_ms"] >= 2150


async def test_default_llm_and_mode_default_llms_in_snapshot_and_mode_defaults(env) -> None:
    cfg = env["cfg"]
    bot = env["bot"]

    # Configure Gemini default + translator mode + a mode with xhigh thinking_level (must be sanitized out).
    cfg.agent.llm = "gemini"
    cfg.gemini.model_name = "gemini-4-neon"
    cfg.gemini.thinking_level = "low"
    cfg.gemini.stream = True
    bot.app_config.modes.append(
        AppModeConfig(
            id="translator",
            title="Translator",
            launch_prompt="start translator",
            llm_override={"llm": "gemini", "model_name": "model-a", "thinking_level": "minimal", "stream": True},
        )
    )
    bot.app_config.modes.append(
        AppModeConfig(
            id="deep",
            title="Deep",
            llm_override={"llm": "claude", "model_name": "model-b", "thinking_level": "xhigh", "stream": False},
        )
    )

    expected_gemini = {"llm": "gemini", "model_name": "gemini-4-neon", "thinking_level": "low", "stream": True}
    expected_mode_llms = {
        "quiz": {"llm": "gemini", "model_name": "model-b", "thinking_level": "low", "stream": True},
        "translator": {"llm": "gemini", "model_name": "model-a", "thinking_level": "minimal", "stream": True},
        "deep": {"llm": "claude", "model_name": "model-b", "stream": False},
    }

    created = await rpc(env, "session.create", {"title": "Default check"})
    assert created["type"] == "session.snapshot"
    sid = created["payload"]["session_id"]
    assert created["payload"]["llm_override"] is None
    assert created["payload"]["default_llm"] == expected_gemini
    assert created["payload"]["mode_default_llms"] == expected_mode_llms

    opened = await rpc(env, "session.open", {"session_id": sid})
    assert opened["payload"]["default_llm"] == expected_gemini
    assert opened["payload"]["mode_default_llms"] == expected_mode_llms

    mdefs_all = (await rpc(env, "mode.defaults.get", {}))["payload"]
    assert mdefs_all["default_llm"] == expected_gemini
    assert mdefs_all["mode_default_llms"] == expected_mode_llms

    mdefs_one = (await rpc(env, "mode.defaults.get", {"mode_id": "translator"}))["payload"]
    assert mdefs_one["default_llm"] == expected_gemini
    assert mdefs_one["mode_default_llms"] == expected_mode_llms

    # Gemini with thinking_level="xhigh" or None omits thinking_level to keep client schema strict.
    cfg.gemini.thinking_level = "xhigh"
    mdefs_xhigh = (await rpc(env, "mode.defaults.get", {}))["payload"]
    assert mdefs_xhigh["default_llm"] == {"llm": "gemini", "model_name": "gemini-4-neon", "stream": True}

    cfg.gemini.thinking_level = None
    mdefs_none = (await rpc(env, "mode.defaults.get", {}))["payload"]
    assert mdefs_none["default_llm"] == {"llm": "gemini", "model_name": "gemini-4-neon", "stream": True}

    # Switch active default provider to Claude.
    cfg.agent.llm = "claude"
    cfg.claude.model_name = "claude-opus-4-6"
    cfg.claude.thinking_level = "medium"
    cfg.claude.stream = False
    expected_claude = {"llm": "claude", "model_name": "claude-opus-4-6", "thinking_level": "medium", "stream": False}
    snap_claude = (await rpc(env, "session.open", {"session_id": sid}))["payload"]
    assert snap_claude["default_llm"] == expected_claude
    mdefs_claude = (await rpc(env, "mode.defaults.get", {}))["payload"]
    assert mdefs_claude["default_llm"] == expected_claude

    cfg.claude.thinking_level = "max"
    mdefs_claude_max = (await rpc(env, "mode.defaults.get", {}))["payload"]
    assert mdefs_claude_max["default_llm"] == {"llm": "claude", "model_name": "claude-opus-4-6", "stream": False}


async def test_session_create_with_llm_override_and_validation(env) -> None:
    bot, gw = env["bot"], env["gw"]
    override = {"llm": "gemini", "model_name": "model-a", "thinking_level": "medium", "stream": True}

    # 1. Plain session.create with valid llm_override persists to app_session_prefs and snapshot.
    plain = await rpc(env, "session.create", {"title": "Picked", "llm_override": override})
    assert plain["type"] == "session.snapshot", plain
    sid_plain = plain["payload"]["session_id"]
    assert plain["payload"]["llm_override"] == override
    assert plain["payload"]["prefs"]["llm_override"] == override
    assert bot.sync_db.get_app_session_prefs(sid_plain)["llm_override"] == override

    # 2. Deferred mode session.create: explicit Launchpad override wins over mode.llm_override ("model-b").
    deferred = await rpc(
        env,
        "session.create",
        {"mode": "quiz", "defer_mode": True, "llm_override": override},
    )
    assert deferred["type"] == "session.snapshot", deferred
    sid_deferred = deferred["payload"]["session_id"]
    assert deferred["payload"]["llm_override"] == override
    prefs_deferred = bot.sync_db.get_app_session_prefs(sid_deferred)
    assert prefs_deferred["pending_mode"] == "quiz"
    assert prefs_deferred["llm_override"] == override

    # 3. Non-deferred mode session.create: explicit override applies to launch message and snapshot.
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    gw.post = capture
    immediate = await rpc(
        env,
        "session.create",
        {"mode": "quiz", "defer_mode": False, "llm_override": override},
    )
    assert immediate["type"] == "session.snapshot", immediate
    assert immediate["payload"]["llm_override"] == override
    assert posted and posted[-1].metadata["llm_override"] == override
    gw.post = orig_post

    # 4. Invalid / disallowed llm_override rejects with BAD_REQUEST without creating stray sessions.
    before_ids = {s["session_id"] for s in (await rpc(env, "session.list", {"limit": 50}))["payload"]["sessions"]}
    for bad_override in (
        {"model_name": "disallowed-model"},
        {"llm": "openai", "model_name": "model-a"},
        {"model_name": "model-a", "unknown_key": 1},
        {},
        "not-a-dict",
    ):
        err = await rpc(env, "session.create", {"title": "ShouldFail", "llm_override": bad_override})
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad_override
    after_ids = {s["session_id"] for s in (await rpc(env, "session.list", {"limit": 50}))["payload"]["sessions"]}
    assert after_ids == before_ids


async def test_media_rev_in_live_history_hydrate_and_character_list(env) -> None:
    """Live finals, history, `media.ready`, `media.hydrate` and `character.list` emit and refresh `rev`/`avatar_rev`."""
    bot, link, gw, tmp = env["bot"], env["link"], env["gw"], env["tmp"]
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)

    sticker = tmp / "roles" / "helper" / "stickers" / "01_wave.gif"
    sticker.parent.mkdir(parents=True, exist_ok=True)
    sticker.write_bytes(b"GIF89a-v1")

    scene = staging / "scene.png"
    scene.write_bytes(b"\x89PNG-scene-v1")

    wav = staging / "voice.wav"
    _write_test_wav(wav, 0.25)

    # 1. Live delivery emits matching `rev` on message.final file segments and media.ready (never on voice).
    msg = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="[file: roles/helper/stickers/01_wave.gif]\n[file: scene.png]\n[voice: voice.wav]",
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(msg)
    await bot.render_outgoing_message(msg)

    fin = [e for e in link.of_type("message.final") if e["payload"]["message_id"] == msg.id][-1]
    wire_by_ref = {(s["type"], s["ref"]): s for s in fin["payload"]["segments"]}
    sticker_rev_v1 = media_file_rev(str(sticker))
    scene_rev_v1 = media_file_rev(str(scene))
    assert sticker_rev_v1 and scene_rev_v1
    assert wire_by_ref[("file", "roles/helper/stickers/01_wave.gif")]["rev"] == sticker_rev_v1
    assert wire_by_ref[("file", "scene.png")]["rev"] == scene_rev_v1
    assert "rev" not in wire_by_ref[("voice", "voice.wav")]

    ready_by_ref = {
        e["payload"].get("ref"): e["payload"]
        for e in link.of_type("media.ready")
        if e["payload"].get("message_id") == msg.id
    }
    assert ready_by_ref["roles/helper/stickers/01_wave.gif"]["rev"] == sticker_rev_v1
    assert ready_by_ref["scene.png"]["rev"] == scene_rev_v1
    assert "rev" not in ready_by_ref["voice.wav"]

    # 2. Replace sticker in-place -> session.open, history.page, and media.hydrate all return the new rev.
    st = sticker.stat()
    sticker.write_bytes(b"GIF89a-v2-replaced")
    os.utime(sticker, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    sticker_rev_v2 = media_file_rev(str(sticker))
    assert sticker_rev_v2 and sticker_rev_v2 != sticker_rev_v1

    snap = (await rpc(env, "session.open", {"session_id": sid}))["payload"]
    snap_msg = next(m for m in snap["last_messages"] if m["message_id"] == msg.id)
    snap_by_ref = {(s["type"], s["ref"]): s for s in snap_msg["segments"]}
    assert snap_by_ref[("file", "roles/helper/stickers/01_wave.gif")]["rev"] == sticker_rev_v2
    assert snap_by_ref[("file", "scene.png")]["rev"] == scene_rev_v1
    assert "rev" not in snap_by_ref[("voice", "voice.wav")]

    hist = (await rpc(env, "history.page", {"session_id": sid, "limit": 10}))["payload"]
    hist_msg = next(m for m in hist["messages"] if m["message_id"] == msg.id)
    hist_by_ref = {(s["type"], s["ref"]): s for s in hist_msg["segments"]}
    assert hist_by_ref[("file", "roles/helper/stickers/01_wave.gif")]["rev"] == sticker_rev_v2
    assert hist_by_ref[("file", "scene.png")]["rev"] == scene_rev_v1
    assert "rev" not in hist_by_ref[("voice", "voice.wav")]

    hyd_sticker = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "roles/helper/stickers/01_wave.gif"})
    assert hyd_sticker["type"] == "media.ready" and hyd_sticker["payload"]["rev"] == sticker_rev_v2
    hyd_voice = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "voice.wav"})
    assert hyd_voice["type"] == "media.ready" and "rev" not in hyd_voice["payload"]

    # Path traversal is rejected by media.hydrate.
    outside = tmp.parent / f"outside_{tmp.name}.png"
    outside.write_bytes(b"OUTSIDE")
    try:
        err_trav = await rpc(env, "media.hydrate", {"session_id": sid, "ref": f"../../{outside.name}"})
        assert err_trav["type"] == "error" and err_trav["payload"]["code"] == "NOT_FOUND"
    finally:
        outside.unlink(missing_ok=True)

    # 3. character.list & character-name media.hydrate refresh avatar_rev / rev when avatar is replaced in-place.
    cdir = tmp / "characters" / "cast"
    cdir.mkdir(parents=True, exist_ok=True)
    av = cdir / "lead.webp"
    av.write_bytes(b"WEBP-cast-v1")
    (cdir / "characters.json").write_text(
        json.dumps([{"name": "Cast Lead", "avatar": "characters/cast/lead.webp"}]),
        encoding="utf-8",
    )
    list1 = (await rpc(env, "character.list", {}))["payload"]["characters"]
    assert list1[0]["avatar_rev"] == media_file_rev(str(av))
    hyd_cast1 = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "Cast Lead"})
    assert hyd_cast1["type"] == "media.ready" and hyd_cast1["payload"]["rev"] == list1[0]["avatar_rev"]

    st_av = av.stat()
    av.write_bytes(b"WEBP-cast-v2-replaced")
    os.utime(av, ns=(st_av.st_atime_ns, st_av.st_mtime_ns + 5_000_000))
    list2 = (await rpc(env, "character.list", {}))["payload"]["characters"]
    assert list2[0]["avatar_rev"] == media_file_rev(str(av)) and list2[0]["avatar_rev"] != list1[0]["avatar_rev"]
    hyd_cast2 = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "Cast Lead"})
    assert hyd_cast2["type"] == "media.ready" and hyd_cast2["payload"]["rev"] == list2[0]["avatar_rev"]


async def test_media_hydrate_avatar_ref_re_emits_and_refreshes_rev(env) -> None:
    """`AVATAR_REF_RE` refs (`roles/<id>/avatar.webp`, `user/avatar.webp`) emit `rev` and refresh on replace."""
    tmp = env["tmp"]
    role_av = tmp / "roles" / "helper" / "avatar.webp"
    role_av.write_bytes(b"WEBP-role-v1")
    user_av = tmp / "user" / "avatar.webp"
    user_av.parent.mkdir(parents=True, exist_ok=True)
    user_av.write_bytes(b"WEBP-user-v1")

    for ref, path in (("roles/helper/avatar.webp", role_av), ("user/avatar.webp", user_av)):
        r1 = await rpc(env, "media.hydrate", {"ref": ref})
        rev1 = media_file_rev(str(path))
        assert r1["type"] == "media.ready" and r1["payload"]["rev"] == rev1

        st = path.stat()
        path.write_bytes(b"WEBP-replaced-in-place")
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        rev2 = media_file_rev(str(path))
        assert rev2 and rev2 != rev1

        r2 = await rpc(env, "media.hydrate", {"ref": ref})
        assert r2["type"] == "media.ready" and r2["payload"]["rev"] == rev2


async def test_media_rev_omitted_when_file_mutated_mid_upload(env, monkeypatch) -> None:
    """If a file is replaced while uploading, `media.ready` omits `rev` so stale bytes are never pinned to new rev."""
    bot, link, tmp = env["bot"], env["link"], env["tmp"]
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)

    f_hyd = staging / "race_hydrate.png"
    f_hyd.write_bytes(b"\x89PNG-old-hyd")
    f_live = staging / "race_live.png"
    f_live.write_bytes(b"\x89PNG-old-live")

    real_upload = bot.media.upload_file

    async def mutating_upload(path: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        uploaded = await real_upload(path, *args, **kwargs)
        st = os.stat(path)
        with open(path, "wb") as f:
            f.write(b"\x89PNG-new-after-upload-bytes")
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        return uploaded

    monkeypatch.setattr(bot.media, "upload_file", mutating_upload)

    # 1. media.hydrate path
    hyd = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "race_hydrate.png"})
    assert hyd["type"] == "media.ready"
    assert "rev" not in hyd["payload"]
    assert hyd["payload"].get("rev") != media_file_rev(str(f_hyd))

    # 2. live _upload_and_announce path
    msg = Message(
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="[file: race_live.png]",
    )
    await bot._upload_and_announce(msg, str(f_live), "file", "ph_race", "race_live.png")
    ready = [e for e in link.of_type("media.ready") if e["payload"].get("placeholder_id") == "ph_race"][-1]
    assert "rev" not in ready["payload"]
    assert ready["payload"].get("rev") != media_file_rev(str(f_live))


async def test_message_send_picked_choices_persistence_broadcast_history_and_validation(env) -> None:
    """`message.send` validates `picked_choices`, persists `ui_pick`, and emits it live and in history."""
    sid = await create_session(env)

    # 1. Valid `reply_to_question` + `picked_choices` (whitespace trimmed) persists `ui_pick` and emits on wire.
    ack = await rpc(
        env,
        "message.send",
        {
            "session_id": sid,
            "client_msg_id": "pick-send-1",
            "text": "选择：选项A；选项B\n\n附言",
            "reply_to_question": "q-msg-42",
            "picked_choices": ["  选项A  ", "选项B"],
        },
    )
    assert ack["type"] == "message.ack", ack
    msg_id = ack["payload"]["message_id"]

    stored = await env["gw"].db.get_message(msg_id)
    assert stored is not None
    assert stored.metadata["reply_to_question"] == "q-msg-42"
    assert stored.metadata["ui_pick"] == {"question_message_id": "q-msg-42", "choices": ["选项A", "选项B"]}

    user_evt = [e for e in env["link"].of_type("message.user") if e["payload"].get("message_id") == msg_id][-1]
    assert user_evt["payload"]["picked_choices"] == ["选项A", "选项B"]
    assert user_evt["payload"]["reply_to_question"] == "q-msg-42"

    hist = await rpc(env, "history.page", {"session_id": sid, "limit": 20})
    assert hist["type"] == "history.page.result"
    rec = next(m for m in hist["payload"]["messages"] if m["message_id"] == msg_id)
    assert rec["picked_choices"] == ["选项A", "选项B"]
    assert rec["reply_to_question"] == "q-msg-42"

    snap = await rpc(env, "session.open", {"session_id": sid})
    snap_rec = next(m for m in snap["payload"]["last_messages"] if m["message_id"] == msg_id)
    assert snap_rec["picked_choices"] == ["选项A", "选项B"]
    assert snap_rec["reply_to_question"] == "q-msg-42"

    # 2. `ui.pick` also emits `picked_choices` & `reply_to_question` in live `message.user` and history.
    pick_ack = await rpc(
        env,
        "ui.pick",
        {"session_id": sid, "question_message_id": "q-msg-99", "choices": ["甲", "乙"]},
    )
    assert pick_ack["type"] == "message.ack"
    pick_id = pick_ack["payload"]["message_id"]
    pick_evt = [e for e in env["link"].of_type("message.user") if e["payload"].get("message_id") == pick_id][-1]
    assert pick_evt["payload"]["picked_choices"] == ["甲", "乙"]
    assert pick_evt["payload"]["reply_to_question"] == "q-msg-99"

    # 3. `picked_choices` without non-empty `reply_to_question` does NOT write `ui_pick`.
    no_qid_ack = await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "pick-send-no-qid", "text": "hello", "picked_choices": ["A"]},
    )
    assert no_qid_ack["type"] == "message.ack"
    no_qid_msg = await env["gw"].db.get_message(no_qid_ack["payload"]["message_id"])
    assert no_qid_msg is not None and "ui_pick" not in no_qid_msg.metadata
    no_qid_evt = [
        e for e in env["link"].of_type("message.user") if e["payload"].get("message_id") == no_qid_msg.id
    ][-1]
    assert "picked_choices" not in no_qid_evt["payload"]

    # 4. Invalid `picked_choices` rejected with BAD_REQUEST (even without `reply_to_question`).
    for idx, bad_choices in enumerate(
        (
            [],
            "not-a-list",
            [123],
            ["   "],
            ["a" * 501],
            [f"opt-{i}" for i in range(21)],
        )
    ):
        err = await rpc(
            env,
            "message.send",
            {
                "session_id": sid,
                "client_msg_id": f"pick-bad-{idx}",
                "text": "hello",
                "reply_to_question": "q-1",
                "picked_choices": bad_choices,
            },
        )
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad_choices
        assert "picked_choices must be a non-empty list of strings" in err["payload"]["message"]


async def test_party_update_pending_events_drain_and_delivery_report(env) -> None:
    """Non-noop `party.update` queues pending events, drains once into `client_events`, and renders report."""
    tmp = env["tmp"]
    db: DatabaseManager = env["bot"].sync_db
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)
    (staging / "game" / "party.json").write_text(
        json.dumps(
            {
                "members": {
                    "Lead": {"name": "Lead", "role": "player"},
                    "Ally1": {"name": "Ally1", "role": "active"},
                    "Ally2": {"name": "Ally2", "role": "active"},
                    "Reserve1": {"name": "Reserve1", "role": "reserve"},
                    "Support<1>\nX": {"name": "Support<1>\nX", "role": "support"},
                },
                "enemies": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1. deploy -> queued
    r_dep = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Reserve1"})
    assert r_dep["type"] == "party.update.result"
    # 2. idempotent no-op deploy -> NOT queued
    r_noop = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Ally1"})
    assert r_noop["type"] == "party.update.result"
    # 3. swap -> queued (with sanitized member name)
    r_swap = await rpc(
        env,
        "party.update",
        {
            "session_id": sid,
            "action": "swap",
            "member": "Support<1>\nX",
            "replace_member": "Ally2",
            "to_role": "support",
        },
    )
    assert r_swap["type"] == "party.update.result"
    # 4. bench -> queued
    r_bench = await rpc(env, "party.update", {"session_id": sid, "action": "bench", "member": "Reserve1"})
    assert r_bench["type"] == "party.update.result"
    # 5. idempotent no-op bench -> NOT queued
    r_bench_noop = await rpc(env, "party.update", {"session_id": sid, "action": "bench", "member": "Reserve1"})
    assert r_bench_noop["type"] == "party.update.result"

    prefs_before = db.get_app_session_prefs(sid)
    assert prefs_before is not None
    queued = prefs_before["pending_events"]
    assert isinstance(queued, list) and len(queued) == 3
    assert [e["kind"] for e in queued] == ["party.update", "party.update", "party.update"]
    assert queued[0]["summary"] == "party.update: deployed Reserve1 (active)"
    assert queued[1]["summary"] == "party.update: swapped Support＜1＞ X (active) in for Ally2 (support)"
    assert queued[2]["summary"] == "party.update: benched Reserve1 (reserve)"

    # 6. Next `message.send` drains pending_events ONCE without touching display_text or bubble text.
    ack1 = await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "pu-msg-1", "text": "继续探索"},
    )
    assert ack1["type"] == "message.ack"
    msg1 = await env["gw"].db.get_message(ack1["payload"]["message_id"])
    assert msg1 is not None
    assert msg1.content == "继续探索"
    assert msg1.metadata["display_text"] == "继续探索"
    assert len(msg1.metadata["client_events"]) == 3
    assert db.get_app_session_prefs(sid)["pending_events"] is None

    # Bubble text in live event and history.page stays completely clean.
    evt1 = [e for e in env["link"].of_type("message.user") if e["payload"].get("message_id") == msg1.id][-1]
    assert evt1["payload"]["text"] == "继续探索"
    hist = await rpc(env, "history.page", {"session_id": sid, "limit": 20})
    rec1 = next(m for m in hist["payload"]["messages"] if m["message_id"] == msg1.id)
    assert rec1["text"] == "继续探索"

    # 7. `prepare_history_for_llm` renders `<delivery_report>` from `metadata["client_events"]`.
    prepared = prepare_history_for_llm([msg1])
    assert len(prepared) == 1
    assert (
        "<delivery_report>client state updates before this message: "
        "party.update: deployed Reserve1 (active); "
        "party.update: swapped Support＜1＞ X (active) in for Ally2 (support); "
        "party.update: benched Reserve1 (reserve)</delivery_report>"
    ) in prepared[0].content
    assert "继续探索" in prepared[0].content

    # 8. Subsequent `message.send` has NO `client_events` (drained once).
    ack2 = await rpc(
        env,
        "message.send",
        {"session_id": sid, "client_msg_id": "pu-msg-2", "text": "第二句"},
    )
    msg2 = await env["gw"].db.get_message(ack2["payload"]["message_id"])
    assert msg2 is not None and "client_events" not in msg2.metadata

    # 9. `party.update` followed by `ui.pick` also drains into `ui.pick` message's `metadata["client_events"]`.
    r_dep2 = await rpc(env, "party.update", {"session_id": sid, "action": "deploy", "member": "Reserve1"})
    assert r_dep2["type"] == "party.update.result"
    pick_ack = await rpc(
        env,
        "ui.pick",
        {"session_id": sid, "question_message_id": "q-after-party", "choices": ["出发"]},
    )
    assert pick_ack["type"] == "message.ack"
    pick_msg = await env["gw"].db.get_message(pick_ack["payload"]["message_id"])
    assert pick_msg is not None
    assert pick_msg.metadata["display_text"] == "出发"
    assert [e["summary"] for e in pick_msg.metadata["client_events"]] == ["party.update: deployed Reserve1 (active)"]
    assert db.get_app_session_prefs(sid)["pending_events"] is None

    # 10. `append_pending_session_event` respects `max_events` FIFO cap and `pop` clears atomically.
    for i in range(5):
        db.append_pending_session_event(sid, {"kind": "test", "summary": f"ev-{i}", "ts": float(i)}, max_events=3)
    popped = db.pop_pending_session_events(sid)
    assert [e["summary"] for e in popped] == ["ev-2", "ev-3", "ev-4"]
    assert db.pop_pending_session_events(sid) == []


def test_app_session_prefs_pending_events_idempotent_migration(tmp_path) -> None:
    """Legacy DB missing `pending_events` column on `app_session_prefs` migrates cleanly and idempotently."""
    db_path = str(tmp_path / "legacy_prefs.db")
    db = DatabaseManager(db_path)
    db.init_tables()
    with db.connection_provider.connection() as conn:
        with conn:
            conn.execute("DROP TABLE app_session_prefs")
            conn.execute(
                """
                CREATE TABLE app_session_prefs (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                    llm_override TEXT,
                    mode_prefs TEXT,
                    origin_channel TEXT,
                    created_by_device TEXT,
                    updated_at REAL NOT NULL
                )
                """
            )
    # Re-running init_tables must add both pending_mode and pending_events without error.
    db.init_tables()
    db.init_tables()
    with db.connection_provider.connection() as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(app_session_prefs)").fetchall()}
    assert "pending_mode" in cols
    assert "pending_events" in cols


async def test_media_hydrate_not_found_logs_ref_basename(
    env, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`media.hydrate` NOT_FOUND keeps the wire error unchanged while logging the requested ref basename."""
    sid = await create_session(env)
    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.app.commands"), "propagate", True)
    with caplog.at_level(logging.WARNING, logger="kesoku.gateway.chatbot.app.commands"):
        res = await rpc(
            env,
            "media.hydrate",
            {"session_id": sid, "ref": "[file: $STAGING_DIR/nested/missing_clip.png]"},
        )
    assert res["type"] == "error"
    assert res["payload"]["code"] == "NOT_FOUND"
    assert res["payload"]["message"] == "media not available"
    warns = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "media.hydrate" in r.getMessage()
    ]
    assert any("missing_clip.png" in msg for msg in warns), warns
    assert all("$STAGING_DIR" not in msg and "/nested/" not in msg for msg in warns), warns


async def test_media_hydrate_pending_sidecar_and_workspace_read_not_found_are_quiet(
    env, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V10: pending sidecar returns quiet NOT_FOUND with details.pending=True; workspace.read NOT_FOUND is quiet."""
    sid = await create_session(env)
    session = await env["gw"].db.get_session(sid)
    assert session is not None
    staging = Path(env["bot"].sessions_dir) / session.workspace_name
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "generating_art.png.pending.json").write_text('{"job_id":"j1"}', encoding="utf-8")

    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.app.commands"), "propagate", True)
    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.app.adapter"), "propagate", True)

    with caplog.at_level(logging.WARNING):
        res_pending = await rpc(
            env,
            "media.hydrate",
            {"session_id": sid, "ref": "[file: generating_art.png]"},
        )
    assert res_pending["type"] == "error"
    assert res_pending["payload"]["code"] == "NOT_FOUND"
    assert res_pending["payload"]["message"] == "media generating"
    assert res_pending["payload"].get("details") == {"pending": True}
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    # `workspace.read` on a missing file logs at DEBUG only (neither INFO nor WARNING)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="kesoku.gateway.chatbot.app.adapter"):
        res_ws = await rpc(env, "workspace.read", {"rel_path": "notes.md"})
    assert res_ws["type"] == "error"
    assert res_ws["payload"]["code"] == "NOT_FOUND"
    assert not [r for r in caplog.records if r.levelno >= logging.INFO]
    assert any(r.levelno == logging.DEBUG and "workspace.read" in r.getMessage() for r in caplog.records)


async def test_media_hydrate_retry_budget_and_single_flight(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """K2: hydrate enforces 50s total budget, retries TimeoutError once, and preserves single-flight."""
    bot = env["bot"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)

    # 1. Injected clock verifies 25.0s first attempt, min(25, remaining) retry attempt, <=50s total budget,
    #    and 50 concurrent waiters share exactly 2 upload_file calls and all succeed.
    f1 = staging / "shared_avatar.png"
    f1.write_bytes(b"\x89PNG shared")
    now = [1000.0]
    bot.requests._clock = lambda: now[0]
    seen_timeouts: list[float | None] = []
    call_count = 0
    gate1 = asyncio.Event()
    attached1 = 0
    all_attached1 = asyncio.Event()
    orig_hydrate = bot.requests._hydrate_upload

    async def _counting_hydrate_1(path: str, session_id: str | None) -> dict[str, Any]:
        nonlocal attached1
        task = asyncio.create_task(orig_hydrate(path, session_id))
        attached1 += 1
        if attached1 >= 50:
            all_attached1.set()
        return await task

    async def _timeout_then_ok(path: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        seen_timeouts.append(kwargs.get("request_timeout"))
        if call_count == 1:
            await gate1.wait()
            now[0] += 30.0  # leaves 20.0s remaining (< 25.0s attempt cap, >= 5.0s retry floor)
            raise TimeoutError("relay stalled")
        return {
            "object": "media/message/ok1",
            "url": "https://store.invalid/ok1",
            "expires_at": 9999999999,
            "mime": "image/png",
            "bytes": 11,
        }

    monkeypatch.setattr(bot.media, "upload_file", _timeout_then_ok)
    monkeypatch.setattr(bot.requests, "_hydrate_upload", _counting_hydrate_1)
    tasks1 = [
        asyncio.create_task(rpc(env, "media.hydrate", {"session_id": sid, "ref": "shared_avatar.png"}))
        for _ in range(50)
    ]
    await asyncio.wait_for(all_attached1.wait(), timeout=5.0)
    # Give every waiter a tick to finish `os.realpath`/`os.stat` and attach to `_hydrate_inflight`.
    while len(bot.requests._hydrate_inflight) == 0:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.1)
    gate1.set()
    replies = await asyncio.gather(*tasks1)
    assert all(r["type"] == "media.ready" for r in replies)
    assert call_count == 2
    assert seen_timeouts == [25.0, 20.0]
    assert sum(t or 0.0 for t in seen_timeouts) <= commands_mod.HYDRATE_TOTAL_BUDGET_SECONDS

    # 2. Both attempts time out -> all 50 concurrent waiters receive INTERNAL request timed out, only 2 upload calls.
    f2 = staging / "always_timeout.png"
    f2.write_bytes(b"\x89PNG fail")
    now[0] = 2000.0
    call_count = 0
    seen_timeouts.clear()
    gate2 = asyncio.Event()
    attached2 = 0
    all_attached2 = asyncio.Event()

    async def _counting_hydrate_2(path: str, session_id: str | None) -> dict[str, Any]:
        nonlocal attached2
        task = asyncio.create_task(orig_hydrate(path, session_id))
        attached2 += 1
        if attached2 >= 50:
            all_attached2.set()
        return await task

    async def _always_timeout(path: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        seen_timeouts.append(kwargs.get("request_timeout"))
        if call_count == 1:
            await gate2.wait()
        now[0] += 25.0
        raise TimeoutError("relay hung")

    monkeypatch.setattr(bot.media, "upload_file", _always_timeout)
    monkeypatch.setattr(bot.requests, "_hydrate_upload", _counting_hydrate_2)
    tasks2 = [
        asyncio.create_task(rpc(env, "media.hydrate", {"session_id": sid, "ref": "always_timeout.png"}))
        for _ in range(50)
    ]
    await asyncio.wait_for(all_attached2.wait(), timeout=5.0)
    while len(bot.requests._hydrate_inflight) == 0:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.1)
    gate2.set()
    replies_fail = await asyncio.gather(*tasks2)
    monkeypatch.setattr(bot.requests, "_hydrate_upload", orig_hydrate)
    assert all(r["type"] == "error" and r["payload"]["code"] == "INTERNAL" for r in replies_fail)
    assert call_count == 2
    assert seen_timeouts == [25.0, 25.0]

    # 3. Remaining budget < 5s after attempt 1 -> NO retry.
    f3 = staging / "low_budget.png"
    f3.write_bytes(b"\x89PNG low")
    now[0] = 3000.0
    call_count = 0

    async def _slow_46s(path: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        now[0] += 46.0  # remaining = 4.0 < 5.0
        raise TimeoutError("too slow")

    monkeypatch.setattr(bot.media, "upload_file", _slow_46s)
    r_low = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "low_budget.png"})
    assert r_low["type"] == "error" and r_low["payload"]["code"] == "INTERNAL"
    assert call_count == 1

    # 4. Non-TimeoutError (e.g. ProtocolError) is NOT retried.
    f4 = staging / "proto_err.png"
    f4.write_bytes(b"\x89PNG proto")
    now[0] = 4000.0
    call_count = 0

    async def _proto_fail(path: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        raise ProtocolError("ENGINE_OFFLINE", "link down")

    monkeypatch.setattr(bot.media, "upload_file", _proto_fail)
    r_proto = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "proto_err.png"})
    assert r_proto["type"] == "error" and r_proto["payload"]["code"] == "ENGINE_OFFLINE"
    assert call_count == 1

    # 5. File removed before retry -> NO retry.
    f5 = staging / "vanished.png"
    f5.write_bytes(b"\x89PNG gone")
    now[0] = 5000.0
    call_count = 0

    async def _timeout_and_unlink(path: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        os.unlink(path)
        now[0] += 10.0
        raise TimeoutError("timed out as file vanished")

    monkeypatch.setattr(bot.media, "upload_file", _timeout_and_unlink)
    r_vanished = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "vanished.png"})
    assert r_vanished["type"] == "error" and r_vanished["payload"]["code"] == "INTERNAL"
    assert call_count == 1


async def test_throttled_log_suppresses_timeout_burst(
    env, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """K2: 100 TimeoutErrors in one window produce <=4 WARNING logs including `suppressed 97`."""
    from kesoku.gateway.chatbot.app.adapter import _ThrottledLog

    bot = env["bot"]
    now = [100.0]
    bot._throttled_log = _ThrottledLog(window=10.0, burst=3, clock=lambda: now[0])

    async def _always_timeout(_ctx, _payload):
        raise TimeoutError("no reply")

    monkeypatch.setitem(bot._handlers, "media.hydrate", _always_timeout)
    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.app.adapter"), "propagate", True)

    with caplog.at_level(logging.WARNING, logger="kesoku.gateway.chatbot.app.adapter"):
        for _ in range(100):
            reply = await rpc(env, "media.hydrate", {})
            assert reply["type"] == "error" and reply["payload"]["code"] == "INTERNAL"
        # Advance past window and flush to emit the suppressed summary.
        now[0] += 10.5
        bot._throttled_log.flush()

    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) <= 4, warns
    assert any("suppressed 97" in m and "media.hydrate" in m for m in warns), warns


async def test_media_hydrate_multi_rpc_attempt_capped_by_total_budget(
    env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """K2: an attempt running 2 sequential RPCs (each < request_timeout) is still cut off within the total budget."""
    bot = env["bot"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    f = staging / "multi_rpc.png"
    f.write_bytes(b"\x89PNG multi")

    monkeypatch.setattr(commands_mod, "HYDRATE_TOTAL_BUDGET_SECONDS", 0.25)
    monkeypatch.setattr(commands_mod, "HYDRATE_ATTEMPT_TIMEOUT_SECONDS", 0.12)
    monkeypatch.setattr(commands_mod, "HYDRATE_MIN_RETRY_REMAINING_SECONDS", 0.03)

    attempts = 0
    second_rpc_completed = 0

    async def _two_sequential_rpcs(path: str, *, request_timeout: float | None = None, **kwargs: Any) -> dict[str, Any]:
        nonlocal attempts, second_rpc_completed
        _ = (path, kwargs)
        attempts += 1
        per_rpc = float(request_timeout or 0.12) * 0.85
        # RPC 1 (e.g. media.upload.ticket or cached sign) finishes just under request_timeout.
        await asyncio.sleep(per_rpc)
        # RPC 2 (e.g. follow-up sign or fallback media.put) would exceed attempt_timeout if not capped.
        await asyncio.sleep(per_rpc)
        second_rpc_completed += 1
        return {"object": "media/message/late", "url": "https://store.invalid/late", "mime": "image/png", "bytes": 10}

    monkeypatch.setattr(bot.media, "upload_file", _two_sequential_rpcs)

    t0 = time.monotonic()
    reply = await rpc(env, "media.hydrate", {"session_id": sid, "ref": "multi_rpc.png"})
    elapsed = time.monotonic() - t0

    assert reply["type"] == "error" and reply["payload"]["code"] == "INTERNAL"
    assert attempts == 2
    assert second_rpc_completed == 0
    assert elapsed < 0.34, f"multi-RPC hydrate exceeded bounded budget: {elapsed:.3f}s"


# ------------------------------------------------------------------- deferred media: pending before final


async def _wait_for(pred, timeout: float = 4.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met in time")


def _write_pending(target: Path, job_id: str = "j1") -> Path:
    marker = Path(f"{target}.pending.json")
    marker.write_text(json.dumps({"v": 1, "job_id": job_id, "created_at": time.time(), "pid": 0}), encoding="utf-8")
    return marker


def _session_events(link: FakeLink, sid: str) -> list[dict[str, Any]]:
    return [e for e in link.sent if e.get("session_id") == sid and "seq" in e]


async def _post_final(env: dict[str, Any], sid: str, content: str) -> Message:
    gw = env["gw"]
    user = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="dev-1", role=MessageRole.USER,
                   content="draw", status=MessageStatus.PROCESSED)
    await gw.db.save_message(user)
    final = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", sender="Kesoku",
                    role=MessageRole.ASSISTANT, content=content, parent_id=user.id, status=MessageStatus.PENDING)
    await gw.db.save_message(final)
    await env["bot"].render_outgoing_message(final)
    return final


async def test_media_pending_emitted_before_message_final_without_duplicates(env) -> None:
    """A still-generating image is announced (with `ref`) strictly before `message.final`, exactly once."""
    bot, link = env["bot"], env["link"]
    bot._deferred_poll_initial_sec = 0.02
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / "yoda_ice_trap.png"
    marker = _write_pending(target)

    final = await _post_final(env, sid, "Here you go\n[file: yoda_ice_trap.png]")
    events = _session_events(link, sid)
    types = [e["type"] for e in events]
    assert types.count("media.pending") == 1
    assert types.index("media.pending") < types.index("message.final")
    pending = next(e for e in events if e["type"] == "media.pending")["payload"]
    fin = next(e for e in events if e["type"] == "message.final")["payload"]
    seg = [s for s in fin["segments"] if s["type"] == "file"][0]
    assert pending == {
        "placeholder_id": seg["placeholder_id"],
        "message_id": final.id,
        "kind": "file",
        "label": "yoda_ice_trap.png",
        "ref": "yoda_ice_trap.png",
    }
    assert seg["pending"] is True and "rev" not in seg

    # Reload/reconnect while still generating: history keeps the flag.
    hist = (await rpc(env, "history.page", {"session_id": sid}))["payload"]["messages"]
    hseg = [s for s in [m for m in hist if m["role"] == "assistant"][-1]["segments"] if s["type"] == "file"][0]
    assert hseg["pending"] is True and "placeholder_id" not in hseg

    # Producer finishes: `media.ready` for the same placeholder, still no duplicate `media.pending`.
    target.write_bytes(b"\x89PNG-fresh")
    marker.unlink()
    await _wait_for(lambda: [e for e in link.of_type("media.ready") if e.get("session_id") == sid])
    ready = [e for e in link.of_type("media.ready") if e.get("session_id") == sid][0]["payload"]
    assert ready["placeholder_id"] == seg["placeholder_id"] and ready["ref"] == "yoda_ice_trap.png"
    assert [e["type"] for e in _session_events(link, sid)].count("media.pending") == 1

    hist = (await rpc(env, "history.page", {"session_id": sid}))["payload"]["messages"]
    hseg = [s for s in [m for m in hist if m["role"] == "assistant"][-1]["segments"] if s["type"] == "file"][0]
    assert "pending" not in hseg and hseg["rev"] == media_file_rev(str(target))


async def test_pending_job_after_ready_job_is_announced_before_final(env) -> None:
    """A ready job ahead of a pending one never delays the pending announcement past `message.final`."""
    bot, link = env["bot"], env["link"]
    bot._deferred_poll_initial_sec = 0.02
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "wave.png").write_bytes(b"\x89PNG-sticker")
    target = staging / "scene_cg.png"
    marker = _write_pending(target)

    await _post_final(env, sid, "[file: wave.png]\ntext\n[file: scene_cg.png]")
    events = _session_events(link, sid)
    types = [e["type"] for e in events]
    fin_idx = types.index("message.final")
    fin = events[fin_idx]["payload"]
    files = [s for s in fin["segments"] if s["type"] == "file"]
    assert "pending" not in files[0] and files[1]["pending"] is True
    pendings = [e for e in events if e["type"] == "media.pending"]
    assert [p["payload"]["placeholder_id"] for p in pendings] == [files[1]["placeholder_id"]]
    assert types.index("media.pending") < fin_idx
    readies = [i for i, e in enumerate(events) if e["type"] == "media.ready"]
    assert readies and all(i > fin_idx for i in readies)
    assert events[readies[0]]["payload"]["placeholder_id"] == files[0]["placeholder_id"]

    target.write_bytes(b"\x89PNG-cg")
    marker.unlink()
    await _wait_for(lambda: len([e for e in link.of_type("media.ready") if e.get("session_id") == sid]) == 2)
    assert [e["type"] for e in _session_events(link, sid)].count("media.pending") == 1


@pytest.mark.parametrize("outcome", ["ready", "failed"])
async def test_pre_announced_job_resolving_right_after_final_emits_terminal_event(env, monkeypatch, outcome) -> None:
    """A job announced pending that finishes/fails before delivery inspects it emits `media.ready`/`media.failed`."""
    bot, link = env["bot"], env["link"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / "quick.png"
    _write_pending(target, job_id="jq")
    orig = bot._announce_pending_media_jobs

    async def announce_then_resolve(message, jobs, wire):
        await orig(message, jobs, wire)
        assert all(j.pending_announced for j in jobs)
        if outcome == "ready":
            target.write_bytes(b"\x89PNG-quick")
        else:
            Path(f"{target}.error.json").write_text(json.dumps({"job_id": "jq", "error": "quota"}), encoding="utf-8")

    monkeypatch.setattr(bot, "_announce_pending_media_jobs", announce_then_resolve)
    final = await _post_final(env, sid, "[file: quick.png]")
    events = _session_events(link, sid)
    types = [e["type"] for e in events]
    assert types.count("media.pending") == 1 and types.index("media.pending") < types.index("message.final")
    pid = next(e for e in events if e["type"] == "media.pending")["payload"]["placeholder_id"]
    if outcome == "ready":
        ready = [e["payload"] for e in events if e["type"] == "media.ready"]
        assert [r["placeholder_id"] for r in ready] == [pid] and ready[0]["ref"] == "quick.png"
        assert not [e for e in events if e["type"] == "media.failed"]
    else:
        failed = [e["payload"] for e in events if e["type"] == "media.failed"]
        assert failed == [{"placeholder_id": pid, "message_id": final.id, "reason": "quota", "ref": "quick.png"}]
        assert not [e for e in events if e["type"] == "media.ready"]


async def test_media_failed_and_unannounced_pending_payloads_carry_ref(env) -> None:
    bot, link = env["bot"], env["link"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "broken.png.error.json").write_text(json.dumps({"error": "render failed"}), encoding="utf-8")
    final = await _post_final(env, sid, "[file: broken.png]")
    failed = [e["payload"] for e in link.of_type("media.failed") if e.get("session_id") == sid]
    assert len(failed) == 1 and failed[0]["ref"] == "broken.png" and failed[0]["message_id"] == final.id
    assert not [e for e in link.of_type("media.pending") if e.get("session_id") == sid]

    # Deferred tracking started outside a pre-announced job still announces itself, now with `ref`.
    handle = await bot.send_deferred_placeholder(f"app:{sid}", {"type": "voice", "path": "line.wav"}, final, {})
    pending = [e["payload"] for e in link.of_type("media.pending") if e.get("session_id") == sid]
    assert pending == [{"placeholder_id": handle["placeholder_id"], "message_id": final.id, "kind": "voice",
                        "label": "line.wav", "ref": "line.wav"}]
    assert handle == {"placeholder_id": handle["placeholder_id"], "kind": "voice", "ref": "line.wav"}

    # A pre-announced job never re-emits `media.pending` from deferred tracking.
    from kesoku.gateway.chatbot.app import adapter as adapter_mod

    job = MediaJob(placeholder_id="ph_pre", kind="file", ref="cg.png", pending_announced=True)
    token = adapter_mod._CURRENT_MEDIA.set(job)
    try:
        handle2 = await bot.send_deferred_placeholder(f"app:{sid}", {"type": "file", "path": "cg.png"}, final, {})
    finally:
        adapter_mod._CURRENT_MEDIA.reset(token)
    assert handle2 == {"placeholder_id": "ph_pre", "kind": "file", "ref": "cg.png"}
    assert len([e for e in link.of_type("media.pending") if e.get("session_id") == sid]) == 1

    # `fail_deferred_attachment` forwards the handle ref (falling back to the segment path).
    await bot.fail_deferred_attachment(handle2, "boom", final, {"type": "file", "path": "cg.png"})
    await bot.fail_deferred_attachment(None, "boom", final, {"type": "file", "path": "other.png"})
    failed = [e["payload"] for e in link.of_type("media.failed") if e.get("session_id") == sid]
    assert [f.get("ref") for f in failed[1:]] == ["cg.png", "other.png"]
    assert failed[1]["placeholder_id"] == "ph_pre"


async def test_mode_defaults_get_includes_server_engine_config(env) -> None:
    """`mode.defaults.get` returns server-driven `engine_config` (models, roles, presets, modes, limits)."""
    from kesoku.config import AppModelMetadata, AppVoicePreset

    bot = env["bot"]
    bot.app_config.allowed_models = [
        "gemini-4-hydrogen",
        "gemini-helium",
        "gemini-helium",  # duplicate skipped
        "claude-sonnet-5-5",
        "gemini-5-lithium",
    ]
    bot.app_config.model_metadata = {
        "gemini-5-lithium": AppModelMetadata(
            label="Lithium Preview",
            short_label="Lithium",
            thinking_levels=["minimal", "low", "high"],
            supports_explicit_cache=False,
        )
    }
    bot.app_config.default_role = "guide_role"
    bot.app_config.avatar_style_presets = ["anime_clean", "oil_painting"]
    bot.app_config.voice_presets = [AppVoicePreset(id="guide_v2", label="Guide v2")]

    reply = await rpc(env, "mode.defaults.get", {})
    assert reply["type"] == "mode.defaults.get.result"
    ec = reply["payload"]["engine_config"]

    # 1. Models in configured order, deduplicated, with per-model thinking_levels & metadata overrides.
    models = ec["models"]
    assert [m["model_name"] for m in models] == [
        "gemini-4-hydrogen",
        "gemini-helium",
        "claude-sonnet-5-5",
        "gemini-5-lithium",
    ]
    by_name = {m["model_name"]: m for m in models}
    assert by_name["gemini-4-hydrogen"]["thinking_levels"] == ["low", "medium", "high"]
    assert by_name["gemini-4-hydrogen"]["supports_explicit_cache"] is False
    assert by_name["gemini-helium"]["thinking_levels"] == ["minimal", "low", "medium", "high"]
    assert by_name["gemini-helium"]["label"] == "Helium"
    assert by_name["claude-sonnet-5-5"]["llm"] == "claude"
    assert by_name["claude-sonnet-5-5"]["short_label"] == "Sonnet"
    assert by_name["claude-sonnet-5-5"]["thinking_levels"] == ["low", "medium", "high"]
    assert by_name["gemini-5-lithium"]["label"] == "Lithium Preview"
    assert by_name["gemini-5-lithium"]["short_label"] == "Lithium"
    assert by_name["gemini-5-lithium"]["thinking_levels"] == ["minimal", "low", "high"]

    # 2–6. Default role, avatar styles, voice presets, modes, and protocol limits.
    assert ec["default_role"] == "guide_role"
    assert ec["avatar_style_presets"] == ["anime_clean", "oil_painting"]
    assert ec["voice_presets"] == [{"id": "guide_v2", "label": "Guide v2"}]
    assert any(m["id"] == "chat" for m in ec["modes"])
    assert ec["limits"]["RULE_TEXT_MAX_BYTES"] == LIMITS["RULE_TEXT_MAX_BYTES"]
    assert ec["limits"]["PROPOSAL_TEXT_MAX"] == LIMITS["PROPOSAL_TEXT_MAX"]


async def test_llm_defaults_set_persistence_dispatch_lexical_and_validation(env) -> None:
    """`llm.defaults.set` persists App-channel model defaults, updates dispatch & lexical model, and broadcasts."""
    from kesoku.gateway.chatbot.app.lexical import lexical_thinking_config_for_model

    bot, gw, link = env["bot"], env["gw"], env["link"]
    bot.app_config.allowed_models = [
        "gemini-4-hydrogen",
        "gemini-helium",
        "gemini-4-neon",
        "gemini-3.5-flash-lite",
        "claude-sonnet-5-5",
        "model-a",
        "model-b",
    ]
    bot.kconfig.gemini.model_name = "gemini-4-hydrogen"
    bot.kconfig.gemini.thinking_level = "low"
    bot.kconfig.gemini.search_model_name = "gemini-3.5-flash-lite"

    # Factory baseline exposed via mode.defaults.get
    init = (await rpc(env, "mode.defaults.get", {}))["payload"]
    assert init["default_llm"]["model_name"] == "gemini-4-hydrogen"
    assert init["lexical_model"] == "gemini-3.5-flash-lite"
    assert init["config_default_llm"]["model_name"] == "gemini-4-hydrogen"
    assert init["config_lexical_model"] == "gemini-3.5-flash-lite"
    assert init["config_mode_default_llms"]["quiz"]["model_name"] == "model-b"

    # Update global default, lexical fast model, and per-mode overrides (including nulling quiz back to global default).
    res = await rpc(
        env,
        "llm.defaults.set",
        {
            "default_llm": {"llm": "gemini", "model_name": "gemini-4-neon", "thinking_level": "medium", "stream": True},
            "lexical_model": "gemini-helium",
            "mode_default_llms": {
                "quiz": None,
                "chat": {"llm": "gemini", "model_name": "gemini-helium", "thinking_level": "minimal", "stream": True},
            },
        },
    )
    assert res["type"] == "llm.defaults.set.result"
    payload = res["payload"]
    assert payload["default_llm"] == {
        "llm": "gemini",
        "model_name": "gemini-4-neon",
        "thinking_level": "medium",
        "stream": True,
    }
    assert payload["lexical_model"] == "gemini-helium"
    assert "quiz" not in payload["mode_default_llms"]
    assert payload["mode_default_llms"]["chat"]["model_name"] == "gemini-helium"
    assert payload["config_default_llm"]["model_name"] == "gemini-4-hydrogen"
    assert payload["config_mode_default_llms"]["quiz"]["model_name"] == "model-b"

    # Broadcast emitted to all connected clients.
    broadcasts = link.of_type("llm.defaults.updated")
    assert broadcasts
    assert broadcasts[-1]["payload"]["lexical_model"] == "gemini-helium"

    # Survives cache clear (persisted in SQLite app_meta).
    bot.requests._llm_defaults_cache = None
    reloaded = (await rpc(env, "mode.defaults.get", {}))["payload"]
    assert reloaded["default_llm"]["model_name"] == "gemini-4-neon"
    assert reloaded["lexical_model"] == "gemini-helium"
    assert "quiz" not in reloaded["mode_default_llms"]
    assert reloaded["mode_default_llms"]["chat"]["model_name"] == "gemini-helium"

    # Lexical thinking helper uses minimal for gemini-helium.
    assert lexical_thinking_config_for_model("gemini-helium") == {
        "thinking_level": "minimal",
        "thinking_budget": None,
    }

    # Dynamic dispatch precedence: session explicit override > mode default > App global default.
    posted: list[Message] = []
    orig_post = gw.post

    async def capture(msg: Message) -> Message:
        posted.append(msg)
        return await orig_post(msg)

    gw.post = capture

    sid = await create_session(env)
    # Chat mode has mode_default_llms["chat"] = gemini-helium -> dynamically applied.
    await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "m1", "text": "hi"})
    assert posted[-1].metadata["llm_override"]["model_name"] == "gemini-helium"

    # Clear chat mode override -> same session immediately follows App global default (gemini-4-neon).
    await rpc(env, "llm.defaults.set", {"mode_default_llms": {"chat": None}})
    await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "m2", "text": "hi2"})
    assert posted[-1].metadata["llm_override"]["model_name"] == "gemini-4-neon"

    # Explicit per-session override via model.set wins over both mode and global defaults.
    await rpc(
        env,
        "model.set",
        {
            "session_id": sid,
            "llm_override": {"llm": "claude", "model_name": "claude-sonnet-5-5", "thinking_level": "high"},
        },
    )
    await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "m3", "text": "hi3"})
    assert posted[-1].metadata["llm_override"]["model_name"] == "claude-sonnet-5-5"

    # Validation rejects disallowed model, unsupported thinking_level, non-Gemini lexical_model, unknown mode.
    bad_model = await rpc(env, "llm.defaults.set", {"default_llm": {"model_name": "not-allowed"}})
    assert bad_model["payload"]["code"] == "BAD_REQUEST"
    bad_think = await rpc(
        env,
        "llm.defaults.set",
        {"default_llm": {"llm": "gemini", "model_name": "gemini-4-neon", "thinking_level": "minimal"}},
    )
    assert bad_think["payload"]["code"] == "BAD_REQUEST"
    bad_lex = await rpc(env, "llm.defaults.set", {"lexical_model": "claude-sonnet-5-5"})
    assert bad_lex["payload"]["code"] == "BAD_REQUEST"
    bad_mode = await rpc(env, "llm.defaults.set", {"mode_default_llms": {"nope_mode": None}})
    assert bad_mode["payload"]["code"] == "BAD_REQUEST"

    # Reset restores factory config.toml defaults.
    reset_res = await rpc(env, "llm.defaults.set", {"reset": True})
    assert reset_res["type"] == "llm.defaults.set.result"
    rp = reset_res["payload"]
    assert rp["default_llm"]["model_name"] == "gemini-4-hydrogen"
    assert rp["lexical_model"] == "gemini-3.5-flash-lite"
    assert rp["mode_default_llms"]["quiz"]["model_name"] == "model-b"
    assert "chat" not in rp["mode_default_llms"]


async def test_media_info_sidecar_legacy_and_jail(env) -> None:
    from PIL import Image

    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    staging.mkdir(parents=True, exist_ok=True)
    chars_dir = env["tmp"] / "characters" / "group"
    (chars_dir / "images").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (10, 20, 30)).save(chars_dir / "images" / "hero.png")
    (chars_dir / "characters.json").write_text(
        json.dumps([{"name": "Heroine Alpha", "aliases": ["阿尔法"], "image": "characters/group/images/hero.png"}]),
        encoding="utf-8",
    )

    # 1. Primary `.meta.json` sidecar with valid + out-of-jail ref_path filtering
    img_path = staging / "scene_01.png"
    Image.new("RGB", (128, 72), (100, 150, 200)).save(img_path)
    (staging / "scene_01.png.meta.json").write_text(
        json.dumps(
            {
                "v": 1,
                "producer": "ai-image",
                "turn": 7,
                "model": "gemini-nano-banana-2.1",
                "aspect_ratio": "16:9",
                "image_size": "1K",
                "shot": "duo",
                "elapsed_ms": 4321.5,
                "safety_retries": 1,
                "rewrite_model": "gemini-3.8-flash",
                "enhanced": True,
                "prompt_format": "json",
                "compiler_model": "gemini-helium",
                "compiler_ms": 610.2,
                "style_summary": "watercolor · warm",
                "brief": "Heroine Alpha smiling at dusk",
                "base_prompt": "Art style: watercolor. Heroine Alpha smiling at dusk",
                "final_prompt": '{"art_style":"watercolor","subjects":[{"name":"Heroine Alpha [Image 1]"}]}',
                "refs": [
                    {
                        "index": 1,
                        "name": "Heroine Alpha",
                        "ref_kind": "base",
                        "file": "hero.png",
                        "rel_path": "characters/group/images/hero.png",
                        "auto": True,
                    },
                    {
                        "index": 2,
                        "name": "Escape Attempt",
                        "ref_kind": "extra",
                        "file": "passwd",
                        "rel_path": "../../etc/passwd",
                        "auto": False,
                    },
                ],
                "cast": [{"name": "Heroine Alpha", "has_ref": True, "mascot": False, "outfit": "blue coat"}],
                "scene": {"location": "rooftop garden", "absent_names": ["Offstage Bob"]},
            }
        ),
        encoding="utf-8",
    )
    res = await rpc(env, "media.info", {"session_id": sid, "ref": "scene_01.png"})
    assert res["type"] == "media.info.result"
    p = res["payload"]
    assert p["ok"] is True and p["available"] is True and p["reconstructed"] is False
    assert p["file"]["width"] == 128 and p["file"]["height"] == 72 and p["file"]["mime"] == "image/png"
    assert p["model"] == "gemini-nano-banana-2.1"
    assert p["compiler_model"] == "gemini-helium" and p["compiler_ms"] == 610.2
    assert p["elapsed_ms"] == 4321.5 and p["safety_retries"] == 1
    assert p["refs"][0]["ref"] == "characters/group/images/hero.png"
    assert "ref" not in p["refs"][1]  # traversal ref_path stripped
    assert p["cast"][0]["outfit"] == "blue coat"
    assert p["scene"]["location"] == "rooftop garden"

    # 2. Legacy fallback from `.playtest_media.jsonl` when no `.meta.json` exists
    legacy_img = staging / "old_scene.png"
    Image.new("RGB", (64, 96), (50, 80, 110)).save(legacy_img)
    compiled = json.dumps(
        {
            "art_style": "cel-shaded anime",
            "camera": {"shot_type": "solo", "aspect_ratio": "9:16"},
            "setting_and_lighting": "moonlit shrine",
            "subjects": [{"name": "Heroine Alpha [Image 1]", "outfit": "kimono"}],
        }
    )
    (staging / ".playtest_media.jsonl").write_text(
        json.dumps(
            {
                "kind": "image_compiler",
                "turn": 3,
                "output": str(legacy_img),
                "brief": "Heroine Alpha at a moonlit shrine",
                "cast": ["Heroine Alpha"],
                "compiler_model": "gemini-helium",
                "compiler_ms": 900.0,
                "compiler_error": None,
                "compiled_json": compiled,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    leg = (await rpc(env, "media.info", {"session_id": sid, "ref": "[file: old_scene.png]"}))["payload"]
    assert leg["available"] is True and leg["reconstructed"] is True
    assert leg["enhanced"] is True and leg["prompt_format"] == "json"
    assert leg["aspect_ratio"] == "9:16" and leg["shot"] == "solo"
    assert leg["refs"][0]["ref"] == "characters/group/images/hero.png"
    assert leg["cast"][0]["outfit"] == "kimono"
    assert leg["scene"]["location"] == "moonlit shrine"

    # 3. Plain image without metadata returns `available: False` + file stats
    plain_img = staging / "upload.png"
    Image.new("RGB", (32, 32), (0, 0, 0)).save(plain_img)
    plain = (await rpc(env, "media.info", {"session_id": sid, "ref": "upload.png"}))["payload"]
    assert plain["ok"] is True and plain["available"] is False
    assert plain["file"]["name"] == "upload.png" and plain["file"]["width"] == 32

    # 4. Workspace ref without session_id works (both characters/ and sessions/<sid>/ via FileBrowser),
    # and shared workspace media.hydrate (RefThumb) works without session_id while staging refs still require it.
    ws_res = (await rpc(env, "media.info", {"ref": "characters/group/images/hero.png"}))["payload"]
    assert ws_res["ok"] is True and ws_res["available"] is False and ws_res["file"]["width"] == 64

    fb_res = (await rpc(env, "media.info", {"ref": f"sessions/{sid}/scene_01.png"}))["payload"]
    assert fb_res["ok"] is True and fb_res["available"] is True and fb_res["model"] == "gemini-nano-banana-2.1"
    assert fb_res["refs"][0]["ref"] == "characters/group/images/hero.png"

    fb_hyd = await rpc(env, "media.hydrate", {"ref": "characters/group/images/hero.png"})
    assert fb_hyd["type"] == "media.ready" and fb_hyd["payload"]["url"]

    # 5. Malformed boolean numeric fields are ignored and `.meta.json` is excluded from deferred sidecars
    from kesoku.gateway.chatbot.deferred_media import is_deferred_sidecar_name

    assert is_deferred_sidecar_name("scene_01.png.meta.json") is True
    bool_img = staging / "bool_meta.png"
    Image.new("RGB", (16, 16), (1, 2, 3)).save(bool_img)
    (staging / "bool_meta.png.meta.json").write_text(
        json.dumps({"turn": True, "elapsed_ms": True, "safety_retries": True, "refs": [{"index": True, "name": "A"}]}),
        encoding="utf-8",
    )
    bool_p = (await rpc(env, "media.info", {"session_id": sid, "ref": "bool_meta.png"}))["payload"]
    assert "turn" not in bool_p and "elapsed_ms" not in bool_p and bool_p["safety_retries"] == 0
    assert bool_p["refs"][0]["index"] == 1

    (env["tmp"] / "secret.png").write_bytes(b"secret")
    for bad_ref in ("../../secret.png", str(env["tmp"] / "secret.png")):
        bad = await rpc(env, "media.info", {"session_id": sid, "ref": bad_ref})
        assert bad["type"] == "error" and bad["payload"]["code"] == "NOT_FOUND"
    os.symlink(env["tmp"] / "secret.png", staging / "sym.png")
    sym = await rpc(env, "media.info", {"session_id": sid, "ref": "sym.png"})
    assert sym["type"] == "error" and sym["payload"]["code"] == "NOT_FOUND"


async def test_link_rotation_resets_pairing_only_on_status_probe(env) -> None:
    """Split-brain status-probe rotation must re-sync pairing/revocation state to the fresh relay instance."""
    from kesoku.gateway.chatbot.app.pairing import create_pairing_offer

    adapter = env["bot"]
    link = env["link"]
    db = env["ctx"].sync_db

    create_pairing_offer(db, "iPhone 17")
    db.upsert_app_device("dev_revoked", "Old Phone", "pair", "ios", time.time())
    db.revoke_app_device("dev_revoked", time.time())

    await adapter.pairing.poll_once()
    assert len(link.of_type("pair.offer")) == 1
    assert len(link.of_type("device.revoked")) == 1

    # Same-instance `relay.rotate` preserves pairing state (avoids resetting relay attempt counters).
    await adapter._on_link_rotated("relay")
    await adapter.pairing.poll_once()
    assert len(link.of_type("pair.offer")) == 1
    assert len(link.of_type("device.revoked")) == 1

    # Split-brain `status_probe` rotation lands on a fresh container -> must re-forward offer & revocations.
    await adapter._on_link_rotated("status_probe")
    await adapter.pairing.poll_once()
    assert len(link.of_type("pair.offer")) == 2
    assert len(link.of_type("device.revoked")) == 2




