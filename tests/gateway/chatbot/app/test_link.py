"""Tests for the engine→relay WebSocket link (`EngineLink`) against an in-process fake relay."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from aiohttp import WSMsgType, web

from kesoku.gateway.chatbot.app.link import EngineLink, _status_url_for
from kesoku.gateway.chatbot.app.protocol import (
    ProtocolError,
    decode_binary_frame,
    encode_binary_frame,
    make_envelope,
    make_error,
)

TOKEN = "s3cret-engine-token"


@dataclass
class Conn:
    ws: web.WebSocketResponse
    auth: str | None
    opened_at: float
    frames: list[dict] = field(default_factory=list)
    binaries: list[bytes] = field(default_factory=list)
    inbox: asyncio.Queue = field(default_factory=asyncio.Queue)
    closed: asyncio.Event = field(default_factory=asyncio.Event)

    async def next_frame(self, etype: str | None = None, timeout: float = 2.0) -> dict:
        async with asyncio.timeout(timeout):
            while True:
                env = await self.inbox.get()
                if etype is None or env.get("type") == etype:
                    return env


Responder = Callable[["Conn", dict], Awaitable[None]]


class FakeRelay:
    """Minimal relay engine endpoint bound to 127.0.0.1 on an ephemeral port."""

    def __init__(self) -> None:
        self.conns: list[Conn] = []
        self.new_conns: asyncio.Queue[Conn] = asyncio.Queue()
        self.rejected = 0
        self.reply_pong = True
        self.on_hello: Responder | None = None
        self.on_text: Responder | None = None
        self.on_binary: Callable[[Conn, bytes], Awaitable[None]] | None = None
        self.on_connect: Callable[[web.Request], None] | None = None
        self.status_handler: Callable[[web.Request], Awaitable[web.StreamResponse]] | None = None
        self.status_requests: list[web.Request] = []
        self._runner: web.AppRunner | None = None
        self.url = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/engine", self._handler)
        app.router.add_get("/engine/status", self._status_endpoint)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        host, port = self._runner.addresses[0][:2]
        self.url = f"ws://{host}:{port}/engine"

    async def close(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def next_conn(self, timeout: float = 2.0) -> Conn:
        async with asyncio.timeout(timeout):
            return await self.new_conns.get()

    async def _status_endpoint(self, request: web.Request) -> web.StreamResponse:
        self.status_requests.append(request)
        if self.status_handler is not None:
            return await self.status_handler(request)
        return web.json_response({"online": True, "since": time.time()})

    async def _handler(self, request: web.Request) -> web.StreamResponse:
        if self.on_connect is not None:
            self.on_connect(request)
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            self.rejected += 1
            raise web.HTTPUnauthorized()
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        conn = Conn(ws=ws, auth=request.headers.get("Authorization"), opened_at=time.monotonic())
        self.conns.append(conn)
        self.new_conns.put_nowait(conn)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    env = json.loads(msg.data)
                    conn.frames.append(env)
                    conn.inbox.put_nowait(env)
                    if env["type"] == "engine.hello" and self.on_hello is not None:
                        await self.on_hello(conn, env)
                    elif env["type"] == "ping" and self.reply_pong:
                        await ws.send_json(make_envelope("pong", reply_to=env["id"]))
                    elif self.on_text is not None:
                        await self.on_text(conn, env)
                elif msg.type == WSMsgType.BINARY:
                    conn.binaries.append(msg.data)
                    if self.on_binary is not None:
                        await self.on_binary(conn, msg.data)
        finally:
            conn.closed.set()
        return ws


@pytest.fixture
async def relay():
    r = FakeRelay()
    await r.start()
    yield r
    await r.close()


class Harness:
    def __init__(self, relay: FakeRelay, token: str = TOKEN, **kw: Any) -> None:
        self.frames: asyncio.Queue[dict] = asyncio.Queue()
        self.connected = 0
        self.disconnected = 0
        self.rotated: list[str] = []
        kw.setdefault("ping_interval", 5.0)
        kw.setdefault("backoff_initial", 0.02)
        kw.setdefault("backoff_max", 0.5)
        kw.setdefault("request_timeout", 2.0)
        self.on_frame_hook: Callable[[dict], Awaitable[None]] | None = None

        async def on_frame(env: dict) -> None:
            if self.on_frame_hook is not None:
                await self.on_frame_hook(env)
            self.frames.put_nowait(env)

        async def on_connected() -> None:
            self.connected += 1

        async def on_disconnected() -> None:
            self.disconnected += 1

        async def on_rotated(reason: str) -> None:
            self.rotated.append(reason)

        self.link = EngineLink(
            relay.url,
            token,
            on_frame=on_frame,
            on_connected=on_connected,
            on_disconnected=on_disconnected,
            on_rotated=on_rotated,
            **kw,
        )
        self.task: asyncio.Task | None = None

    def start(self) -> Harness:
        self.task = asyncio.create_task(self.link.run())
        return self

    async def stop(self) -> None:
        await self.link.stop()
        if self.task is not None:
            await asyncio.wait_for(self.task, 2.0)

    async def next_frame(self, etype: str | None = None, timeout: float = 2.0) -> dict:
        async with asyncio.timeout(timeout):
            while True:
                env = await self.frames.get()
                if etype is None or env.get("type") == etype:
                    return env


@pytest.fixture
async def harness_factory(relay):
    made: list[Harness] = []

    def make(**kw: Any) -> Harness:
        h = Harness(relay, **kw).start()
        made.append(h)
        return h

    yield make
    for h in made:
        await h.stop()


async def wait_until(pred: Callable[[], bool], timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not pred():
            await asyncio.sleep(0.005)


def link_tasks() -> list[asyncio.Task]:
    return [t for t in asyncio.all_tasks() if t.get_name().startswith("engine-link") and not t.done()]


async def test_auth_header_and_hello_fields(relay, harness_factory, caplog):
    caplog.set_level(logging.DEBUG)
    h = harness_factory(engine_version="9.9.9", hello_extra=lambda: {"revoked_device_ids": ["d1"], "boot_id": "x"})
    conn = await relay.next_conn()
    hello = await conn.next_frame()
    assert conn.auth == f"Bearer {TOKEN}"
    assert hello["type"] == "engine.hello" and hello["v"] == 1
    p = hello["payload"]
    assert p["boot_id"] == h.link.boot_id and isinstance(p["boot_id"], int)  # core fields win over extras
    assert p["conn_seq"] == 1 == h.link.conn_seq
    assert p["engine_version"] == "9.9.9"
    assert p["revoked_device_ids"] == ["d1"]
    await wait_until(lambda: h.connected == 1)
    assert h.link.connected
    await conn.ws.send_json(make_envelope("engine.welcome", {"primary": True}))
    assert (await h.next_frame())["type"] == "engine.welcome"
    assert TOKEN not in caplog.text


async def test_ping_pong_keeps_leg_alive(relay, harness_factory):
    h = harness_factory(ping_interval=0.05)
    conn = await relay.next_conn()
    await asyncio.sleep(0.4)
    assert len(relay.conns) == 1
    assert sum(1 for f in conn.frames if f["type"] == "ping") >= 3
    assert h.frames.empty()  # pongs are consumed internally


async def test_liveness_timeout_reconnects(relay, harness_factory):
    relay.reply_pong = False
    h = harness_factory(ping_interval=0.05)
    first = await relay.next_conn()
    second = await relay.next_conn(timeout=2.0)
    assert (await second.next_frame("engine.hello"))["payload"]["conn_seq"] == 2
    await wait_until(lambda: first.closed.is_set())
    assert h.disconnected == 1
    await wait_until(lambda: h.connected == 2)


async def test_request_response_error_and_timeout(relay, harness_factory):
    async def on_text(conn: Conn, env: dict) -> None:
        if env["type"] == "media.sign":
            await conn.ws.send_json(make_envelope("media.signed", {"url": "https://x/y"}, reply_to=env["id"]))
        elif env["type"] == "media.upload.ticket":
            await conn.ws.send_json(make_error("NOT_FOUND", "no such object", reply_to=env["id"]))
        elif env["type"] == "slow":
            await asyncio.sleep(0.3)
            await conn.ws.send_json(make_envelope("slow.result", reply_to=env["id"]))

    relay.on_text = on_text
    h = harness_factory()
    await relay.next_conn()
    await wait_until(lambda: h.link.connected)

    reply = await h.link.request(make_envelope("media.sign", {"object": "media/a/b.png"}))
    assert reply["type"] == "media.signed" and reply["payload"]["url"] == "https://x/y"

    with pytest.raises(ProtocolError) as ei:
        await h.link.request(make_envelope("media.upload.ticket", {}))
    assert ei.value.code == "NOT_FOUND"

    with pytest.raises(TimeoutError):
        await h.link.request(make_envelope("slow", {}), timeout=0.05)
    await asyncio.sleep(0.4)  # the late reply must not leak into on_frame
    assert h.frames.empty()


async def test_binary_frame_round_trip(relay, harness_factory):
    async def on_binary(conn: Conn, data: bytes) -> None:
        header, body = decode_binary_frame(data)
        await conn.ws.send_json(
            make_envelope("media.put.ok", {"object": "media/asset/x.bin", "bytes": len(body)}, reply_to=header["id"])
        )

    relay.on_binary = on_binary
    h = harness_factory()
    conn = await relay.next_conn()
    await wait_until(lambda: h.link.connected)
    body = bytes(range(256)) * 40
    frame = encode_binary_frame({"v": 1, "type": "media.put", "id": "req_bin1", "purpose": "asset"}, body)
    reply = await h.link.request_binary(frame, "req_bin1")
    assert reply["payload"]["bytes"] == len(body)
    assert conn.binaries == [frame]
    with pytest.raises(ProtocolError):
        await h.link.send_binary(b"\x00" * (1_048_576 + 1))


async def test_send_without_leg_returns_false(relay):
    h = Harness(relay)
    assert await h.link.send(make_envelope("x")) is False
    assert await h.link.send_binary(b"abc") is False
    with pytest.raises(ConnectionError):
        await h.link.request(make_envelope("x"))
    assert not h.link.connected


async def test_seamless_rotation(relay, harness_factory, caplog):
    rotated = asyncio.Event()

    async def on_hello(conn: Conn, env: dict) -> None:
        if env["payload"]["conn_seq"] == 1:
            await conn.ws.send_json(make_envelope("relay.rotate", {"grace_ms": 300}))
        else:
            rotated.set()

    relay.on_hello = on_hello
    h = harness_factory()
    old = await relay.next_conn()
    new = await relay.next_conn()
    assert (await new.next_frame("engine.hello"))["payload"]["conn_seq"] == 2
    await asyncio.wait_for(rotated.wait(), 2)
    await wait_until(lambda: h.link.conn_seq == 2)

    # Frames still arriving on the old leg during the grace period are delivered.
    await old.ws.send_json(make_envelope("client.frame", {"n": 1}))
    assert (await h.next_frame("client.frame"))["payload"]["n"] == 1
    # Outbound traffic goes to the new leg only.
    assert await h.link.send(make_envelope("engine.out", {"k": 1}))
    assert (await new.next_frame("engine.out"))["payload"]["k"] == 1
    assert not any(f["type"] == "engine.out" for f in old.frames)
    # The old leg is closed after the grace period; the link stays up throughout.
    await asyncio.wait_for(old.closed.wait(), 2)
    await new.ws.send_json(make_envelope("client.frame", {"n": 2}))
    assert (await h.next_frame("client.frame"))["payload"]["n"] == 2
    assert h.link.connected and h.connected == 1 and h.disconnected == 0
    assert h.rotated == ["relay"]
    assert len(relay.conns) == 2
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


async def test_superseded_old_leg_close_is_silent(relay, harness_factory, caplog):
    async def on_hello(conn: Conn, env: dict) -> None:
        if env["payload"]["conn_seq"] == 1:
            await conn.ws.send_json(make_envelope("relay.rotate", {"grace_ms": 5000}))
        else:
            await relay.conns[0].ws.close(code=4409, message=b"superseded")

    relay.on_hello = on_hello
    h = harness_factory()
    old = await relay.next_conn()
    await relay.next_conn()
    await asyncio.wait_for(old.closed.wait(), 2)
    await asyncio.sleep(0.1)
    assert h.link.connected and h.link.conn_seq == 2 and len(relay.conns) == 2
    assert h.disconnected == 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


async def test_reconnect_with_exponential_backoff(relay, harness_factory):
    async def on_hello(conn: Conn, env: dict) -> None:
        if env["payload"]["conn_seq"] <= 3:
            await conn.ws.close()

    relay.on_hello = on_hello
    h = harness_factory(backoff_initial=0.05, backoff_max=1.0)
    conns = [await relay.next_conn() for _ in range(4)]
    gaps = [b.opened_at - a.opened_at for a, b in zip(conns, conns[1:], strict=False)]
    assert gaps[0] >= 0.05 and gaps[1] >= 0.1 and gaps[2] >= 0.2
    assert gaps[0] < gaps[1] < gaps[2]
    await wait_until(lambda: h.connected == 4)
    assert h.disconnected == 3 and h.link.connected


async def test_4401_close_backs_off_at_max(relay, harness_factory, caplog):
    async def on_hello(conn: Conn, env: dict) -> None:
        if env["payload"]["conn_seq"] == 1:
            await conn.ws.close(code=4401, message=b"unauthorized")

    relay.on_hello = on_hello
    h = harness_factory(backoff_initial=0.01, backoff_max=0.3)
    first = await relay.next_conn()
    second = await relay.next_conn()
    assert second.opened_at - first.opened_at >= 0.3
    assert any(r.levelno == logging.ERROR and "rejected" in r.getMessage() for r in caplog.records)
    assert TOKEN not in caplog.text


async def test_http_401_handshake_backs_off_at_max(relay, harness_factory, caplog):
    h = harness_factory(token="wrong-token", backoff_initial=0.01, backoff_max=0.3)
    await wait_until(lambda: relay.rejected >= 1)
    await asyncio.sleep(0.15)
    assert relay.rejected == 1 and not relay.conns
    assert any(r.levelno == logging.ERROR for r in caplog.records)
    assert "wrong-token" not in caplog.text


async def test_relay_restarting_reconnects_after_retry(relay, harness_factory):
    async def on_hello(conn: Conn, env: dict) -> None:
        if env["payload"]["conn_seq"] == 1:
            await conn.ws.send_json(make_envelope("relay.restarting", {"retry_ms": 200}))

    relay.on_hello = on_hello
    h = harness_factory(backoff_initial=0.01)
    first = await relay.next_conn()
    second = await relay.next_conn()
    assert second.opened_at - first.opened_at >= 0.2
    assert (await second.next_frame("engine.hello"))["payload"]["conn_seq"] == 2
    assert h.frames.empty()


async def test_malformed_frames_and_handler_errors_do_not_kill_reader(relay, harness_factory):
    async def hook(env: dict) -> None:
        if env["type"] == "boom":
            raise RuntimeError("handler failure")

    h = harness_factory()
    h.on_frame_hook = hook
    conn = await relay.next_conn()
    await conn.ws.send_str("not json")
    await conn.ws.send_str(json.dumps({"v": 2, "type": "x", "id": "a"}))
    await conn.ws.send_bytes(b"\x00\x01")
    await conn.ws.send_json(make_envelope("boom"))
    await conn.ws.send_json(make_envelope("after", {"ok": True}))
    assert (await h.next_frame("after"))["payload"]["ok"] is True
    assert h.link.connected and len(relay.conns) == 1


async def test_on_frame_may_await_a_request(relay, harness_factory):
    async def on_text(conn: Conn, env: dict) -> None:
        if env["type"] == "media.sign":
            await conn.ws.send_json(make_envelope("media.signed", {"url": "u"}, reply_to=env["id"]))

    relay.on_text = on_text
    results: list[dict] = []
    h = harness_factory()

    async def hook(env: dict) -> None:
        if env["type"] == "message.send":
            results.append(await h.link.request(make_envelope("media.sign", {"object": "o"})))

    h.on_frame_hook = hook
    conn = await relay.next_conn()
    await conn.ws.send_json(make_envelope("message.send", {}))
    await h.next_frame("message.send")
    assert results and results[0]["payload"]["url"] == "u"


async def test_stop_is_clean_and_fails_pending_requests(relay):
    h = Harness(relay).start()
    conn = await relay.next_conn()
    await wait_until(lambda: h.link.connected)
    pending = asyncio.create_task(h.link.request(make_envelope("never.answered"), timeout=5))
    await conn.next_frame("never.answered")
    t0 = time.monotonic()
    await h.stop()
    assert time.monotonic() - t0 < 1.0
    with pytest.raises(ConnectionError):
        await pending
    assert h.task.done() and h.task.exception() is None
    assert not h.link.connected and h.disconnected == 1
    await asyncio.wait_for(conn.closed.wait(), 1)
    assert link_tasks() == []


async def test_stop_during_backoff_returns_quickly(relay):
    relay_url_down = relay.url
    await relay.close()
    h = Harness(relay, backoff_initial=5.0, backoff_max=5.0)
    h.link._relay_url = relay_url_down
    h.start()
    await asyncio.sleep(0.1)
    t0 = time.monotonic()
    await h.stop()
    assert time.monotonic() - t0 < 1.0
    assert h.connected == 0 and h.disconnected == 0
    assert link_tasks() == []


async def test_request_teardown_during_send_retrieves_future_exception():
    """A teardown that fails the pending future while `sender()` runs must not leak an unretrieved exception."""
    import gc

    loop = asyncio.get_running_loop()
    contexts: list[dict] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))
    link = EngineLink("ws://127.0.0.1:9/engine", TOKEN, on_frame=lambda env: asyncio.sleep(0))

    async def sender() -> bool:
        await link._teardown()  # fails every pending future with ConnectionError("engine link lost")
        return False

    try:
        for _ in range(3):
            try:
                await link._request("req_teardown", sender, 1.0)
            except ConnectionError as e:
                assert "not connected" in str(e)
            else:
                raise AssertionError("expected ConnectionError")
        assert link._pending == {}
        gc.collect()
        await asyncio.sleep(0)
        gc.collect()
    finally:
        loop.set_exception_handler(previous)
    leaked = [c for c in contexts if "never retrieved" in str(c.get("message", ""))]
    assert not leaked, leaked


@pytest.mark.parametrize(
    ("relay_url", "expected"),
    [
        ("wss://kesoku.codescv.com/engine", "https://kesoku.codescv.com/engine/status"),
        ("ws://127.0.0.1:8080/engine/", "http://127.0.0.1:8080/engine/status"),
        ("wss://example.com/prefix/engine?foo=1", "https://example.com/prefix/engine/status"),
        ("wss://example.com", "https://example.com/engine/status"),
        ("ws://[::1]:8080/engine", "http://[::1]:8080/engine/status"),
        ("https://example.com/engine", "https://example.com/engine/status"),
        ("wss://user:secret@example.com:8443/engine", "https://example.com:8443/engine/status"),
        ("ws://[::1", None),
        ("ws://:8080/engine", None),
        ("ws://@/engine", None),
        ("ftp://example.com/engine", None),
        ("", None),
    ],
)
def test_status_url_derivation(relay_url: str, expected: str | None):
    assert _status_url_for(relay_url) == expected


async def test_status_probe_rotates_on_confirmed_split_brain(relay, harness_factory, caplog):
    """When `/engine/status` confirms `online: false` while a leg is open, rotate seamlessly to the active instance."""
    caplog.set_level(logging.INFO)
    active_online = True

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        return web.json_response({"online": active_online, "since": time.time()})

    async def on_hello(_conn: Conn, env: dict) -> None:
        nonlocal active_online
        if env["payload"]["conn_seq"] == 2:
            active_online = True

    relay.status_handler = status_handler
    relay.on_hello = on_hello

    h = harness_factory(ping_interval=0.05, status_probe_interval=0.25, status_probe_confirm_delay=0.04)
    old = await relay.next_conn()
    await wait_until(lambda: h.link.connected)
    await wait_until(lambda: len(relay.status_requests) >= 1)
    assert len(relay.conns) == 1  # online=True keeps leg 1

    # Simulate Cloud Run spinning up a fresh instance that serves /engine/status=offline while old leg still pongs.
    active_online = False
    new = await relay.next_conn(timeout=2.0)
    assert (await new.next_frame("engine.hello"))["payload"]["conn_seq"] == 2
    await wait_until(lambda: h.link._primary is not None and h.link._primary.conn_seq == 2)

    # Late inbound frames on old leg during grace period (~0.125s) still arrive; outbound goes to new leg only.
    await old.ws.send_json(make_envelope("client.frame", {"n": 1}))
    assert (await h.next_frame("client.frame"))["payload"]["n"] == 1
    assert await h.link.send(make_envelope("engine.out", {"k": 1}))
    assert (await new.next_frame("engine.out"))["payload"]["k"] == 1
    assert not any(f["type"] == "engine.out" for f in old.frames)

    await asyncio.wait_for(old.closed.wait(), 2.0)
    assert h.link.connected and h.connected == 1 and h.disconnected == 0
    assert h.rotated == ["status_probe"]
    assert len(relay.conns) == 2
    # Out-of-band status probes must never leak the engine Bearer token.
    assert relay.status_requests
    assert all("Authorization" not in r.headers for r in relay.status_requests)
    assert TOKEN not in caplog.text


async def test_status_probe_handles_chunked_response(relay, harness_factory):
    """Chunked / multi-packet `/engine/status` JSON responses must be read in full before parsing."""
    online = False

    async def status_handler(req: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "application/json"})
        await resp.prepare(req)
        await resp.write(b'{"online":')
        await asyncio.sleep(0.01)
        await resp.write(b' false,"since":1}' if not online else b' true,"since":2}')
        await resp.write_eof()
        return resp

    async def on_hello(_conn: Conn, env: dict) -> None:
        nonlocal online
        if env["payload"]["conn_seq"] == 2:
            online = True

    relay.status_handler = status_handler
    relay.on_hello = on_hello
    h = harness_factory(status_probe_interval=0.06, status_probe_confirm_delay=0.02)
    await relay.next_conn()
    new = await relay.next_conn(timeout=2.0)
    assert (await new.next_frame("engine.hello"))["payload"]["conn_seq"] == 2
    await wait_until(lambda: h.rotated == ["status_probe"])


async def test_status_probe_ignores_single_transient_offline(relay, harness_factory):
    """A single `online: false` probe followed by `online: true` on confirm must not trigger rotation."""
    responses = iter([False, True, True, True, True])

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        online = next(responses, True)
        return web.json_response({"online": online, "since": time.time()})

    relay.status_handler = status_handler
    h = harness_factory(status_probe_interval=0.04, status_probe_confirm_delay=0.02)
    await relay.next_conn()
    await wait_until(lambda: len(relay.status_requests) >= 3)
    await asyncio.sleep(0.08)
    assert len(relay.conns) == 1
    assert h.link.conn_seq == 1


async def test_status_probe_confirm_error_skips_rotation(relay, harness_factory):
    """If the confirmation probe fails (HTTP 503), no rotation should occur."""
    calls = 0

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return web.json_response({"online": False, "since": time.time()})
        return web.Response(status=503, text="unavailable")

    relay.status_handler = status_handler
    h = harness_factory(status_probe_interval=0.05, status_probe_confirm_delay=0.02)
    await relay.next_conn()
    await wait_until(lambda: len(relay.status_requests) >= 3)
    assert len(relay.conns) == 1
    assert h.rotated == []


async def test_status_probe_ignores_non_200_and_malformed_payloads(relay, harness_factory, caplog):
    """Non-200 HTTP codes, invalid/deeply nested JSON, oversize bodies, or non-bool `online` must not rotate or fail."""
    caplog.set_level(logging.WARNING)
    replies: list[Callable[[], web.StreamResponse]] = [
        lambda: web.Response(status=404, text="not found"),
        lambda: web.Response(status=503, text="unavailable"),
        lambda: web.Response(status=200, text="not-json", content_type="application/json"),
        lambda: web.Response(status=200, text="[" * 1800 + "]" * 1800, content_type="application/json"),
        lambda: web.json_response({"online": "false"}),
        lambda: web.Response(status=200, text="{" + " " * 5000 + ',"online":false}', content_type="application/json"),
        lambda: web.Response(status=302, headers={"Location": "/other"}),
    ]
    idx = 0

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        nonlocal idx
        fn = replies[min(idx, len(replies) - 1)]
        idx += 1
        return fn()

    relay.status_handler = status_handler
    h = harness_factory(status_probe_interval=0.02, status_probe_confirm_delay=0.01)
    await relay.next_conn()
    await wait_until(lambda: len(relay.status_requests) >= len(replies) + 1)
    await asyncio.sleep(0.04)
    assert len(relay.conns) == 1
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


async def test_status_probe_skips_if_leg_rotated_during_confirm(relay, harness_factory):
    """If a normal `relay.rotate` switches legs during confirm delay, the stale probe must skip confirm & rotation."""
    first_probe_seen = asyncio.Event()

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        first_probe_seen.set()
        return web.json_response({"online": False, "since": time.time()})

    relay.status_handler = status_handler
    h = harness_factory(status_probe_interval=0.5, status_probe_confirm_delay=0.15)
    leg1 = await relay.next_conn()
    await asyncio.wait_for(first_probe_seen.wait(), 2.0)

    # Rotate leg 1 -> leg 2 during confirm delay while `/engine/status` STILL returns online=False.
    await leg1.ws.send_json(make_envelope("relay.rotate", {"grace_ms": 50}))
    await relay.next_conn(timeout=2.0)
    await asyncio.sleep(0.25)  # past confirm_delay (0.15s) but before next status_probe_interval (0.5s)
    assert len(relay.status_requests) == 1
    assert len(relay.conns) == 2
    assert h.link.conn_seq == 2
    assert h.rotated == ["relay"]


async def test_status_probe_rotation_connect_failure_keeps_leg(relay, harness_factory):
    """A transient connect failure on status-triggered rotation keeps the live leg and retries on the next cycle."""
    online = False
    fail_once = True

    def on_connect(_req: web.Request) -> None:
        nonlocal fail_once
        if len(relay.conns) >= 1 and fail_once:
            fail_once = False
            raise web.HTTPServiceUnavailable()

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        return web.json_response({"online": online, "since": time.time()})

    async def on_hello(_conn: Conn, env: dict) -> None:
        nonlocal online
        if env["payload"]["conn_seq"] == 2:
            online = True

    relay.on_connect = on_connect
    relay.status_handler = status_handler
    relay.on_hello = on_hello

    h = harness_factory(status_probe_interval=0.06, status_probe_confirm_delay=0.02)
    await relay.next_conn()
    new = await relay.next_conn(timeout=2.0)
    assert (await new.next_frame("engine.hello"))["payload"]["conn_seq"] == 2
    assert h.connected == 1 and h.disconnected == 0
    await wait_until(lambda: h.rotated == ["status_probe"])


async def test_status_probe_backs_off_when_offline_persists(relay, harness_factory):
    """Repeated offline status rotations back off exponentially and reset once `online: true` returns."""
    online = False

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        return web.json_response({"online": online, "since": time.time()})

    relay.status_handler = status_handler
    h = harness_factory(status_probe_interval=0.08, status_probe_confirm_delay=0.01)
    conns = [await relay.next_conn(timeout=3.0) for _ in range(5)]
    # 1->2 (~0.09s), 2->3 (~0.09s, sets interval=0.16s), 3->4 (~0.17s, sets 0.32s), 4->5 (~0.33s).
    gap_2 = conns[2].opened_at - conns[1].opened_at
    gap_3 = conns[3].opened_at - conns[2].opened_at
    gap_4 = conns[4].opened_at - conns[3].opened_at
    assert gap_3 > gap_2 * 1.4
    assert gap_4 > gap_3 * 1.4

    # Once active instance reports online, rotations stop and the probe backoff resets to base interval.
    online = True
    probes_before = len(relay.status_requests)
    await wait_until(lambda: len(relay.status_requests) >= probes_before + 2, timeout=2.0)
    assert len(relay.conns) == 5

    # Flipping back offline rotates promptly at base interval again (well under the backed-off 0.64s).
    t_flip = time.monotonic()
    online = False
    sixth = await relay.next_conn(timeout=2.0)
    assert sixth.opened_at - t_flip < 0.35


async def test_status_probe_disabled_when_interval_none_or_zero(relay, harness_factory):
    async def status_handler(_req: web.Request) -> web.StreamResponse:
        return web.json_response({"online": False, "since": time.time()})

    relay.status_handler = status_handler
    h1 = harness_factory(status_probe_interval=None)
    await relay.next_conn()
    h2 = harness_factory(status_probe_interval=0)
    await relay.next_conn()
    await asyncio.sleep(0.1)
    assert relay.status_requests == []
    assert h1.link.conn_seq == 1 and h2.link.conn_seq == 1


async def test_stop_cancels_status_probe_cleanly(relay):
    probe_started = asyncio.Event()

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        probe_started.set()
        return web.json_response({"online": False, "since": time.time()})

    relay.status_handler = status_handler
    h = Harness(relay, status_probe_interval=0.02, status_probe_confirm_delay=5.0).start()
    await relay.next_conn()
    await asyncio.wait_for(probe_started.wait(), 2.0)
    t0 = time.monotonic()
    await h.stop()
    assert time.monotonic() - t0 < 1.0
    assert link_tasks() == []


async def test_stop_cancels_hung_status_probe_cleanly(relay):
    probe_started = asyncio.Event()
    release = asyncio.Event()

    async def status_handler(_req: web.Request) -> web.StreamResponse:
        probe_started.set()
        await release.wait()
        return web.json_response({"online": True, "since": time.time()})

    relay.status_handler = status_handler
    h = Harness(relay, status_probe_interval=0.02, status_probe_timeout=10.0).start()
    await relay.next_conn()
    await asyncio.wait_for(probe_started.wait(), 2.0)
    t0 = time.monotonic()
    try:
        await h.stop()
    finally:
        release.set()
    assert time.monotonic() - t0 < 1.0
    assert link_tasks() == []
