"""Unit tests for `PairingService` sweep throttling and resilience."""

from __future__ import annotations

import sqlite3
from typing import Any
from unittest.mock import MagicMock

import pytest

from kesoku.gateway.chatbot.app.pairing import PairingService


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.value = float(start)

    def __call__(self) -> float:
        return self.value

    def advance(self, delta: float) -> None:
        self.value += delta


def _make_service(
    db: Any,
    sent: list[dict[str, Any]],
    clock: _FakeClock,
    mono: _FakeClock,
    expiry_sweep_seconds: float = 30.0,
) -> PairingService:
    async def _send(frame: dict[str, Any]) -> bool:
        sent.append(frame)
        return True

    def _make_frame(msg_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {"type": msg_type, "payload": payload}

    return PairingService(
        db=db,
        send=_send,
        make_frame=_make_frame,
        clock=clock,
        expiry_sweep_seconds=expiry_sweep_seconds,
        monotonic=mono,
    )


@pytest.mark.asyncio
async def test_poll_once_throttles_expired_pairing_sweep() -> None:
    db = MagicMock()
    db.get_active_app_pairing.return_value = None
    db.list_revoked_app_device_ids.return_value = []
    sent: list[dict[str, Any]] = []
    clock = _FakeClock(1000.0)
    mono = _FakeClock(0.0)
    svc = _make_service(db, sent, clock, mono, expiry_sweep_seconds=30.0)

    # First poll sweeps immediately at t=0.
    await svc.poll_once()
    assert db.delete_expired_app_pairings.call_count == 1

    # Remaining 59 polls at t=1..59 -> sweeps only again at t=30 (total 1 + 59 // 30 == 2).
    for _ in range(59):
        clock.advance(1.0)
        mono.advance(1.0)
        await svc.poll_once()
    assert db.delete_expired_app_pairings.call_count == 1 + 59 // 30

    # Advancing to t=60 triggers the 3rd sweep.
    clock.advance(1.0)
    mono.advance(1.0)
    await svc.poll_once()
    assert db.delete_expired_app_pairings.call_count == 3


@pytest.mark.asyncio
async def test_poll_once_sweep_failure_does_not_block_offer_or_revoked() -> None:
    db = MagicMock()
    db.delete_expired_app_pairings.side_effect = sqlite3.OperationalError("database is locked")
    db.get_active_app_pairing.return_value = {
        "code_hash": "hash-1",
        "salt": "salt-1",
        "expires_at": 1120.0,
        "name": "Pixel",
    }
    db.list_revoked_app_device_ids.return_value = ["dev-old"]
    sent: list[dict[str, Any]] = []
    clock = _FakeClock(1000.0)
    mono = _FakeClock(10.0)
    svc = _make_service(db, sent, clock, mono, expiry_sweep_seconds=30.0)

    await svc.poll_once()

    assert [f["type"] for f in sent] == ["pair.offer", "device.revoked"]
    assert svc._offered_hash == "hash-1"
    assert db.delete_expired_app_pairings.call_count == 1

    # Even after a failed sweep, _last_sweep_at updated so the next poll within 30s does not retry the lock.
    clock.advance(1.0)
    mono.advance(1.0)
    await svc.poll_once()
    assert db.delete_expired_app_pairings.call_count == 1


@pytest.mark.asyncio
async def test_poll_once_forwards_offer_and_revoked_within_throttle_window() -> None:
    db = MagicMock()
    offer_state: dict[str, Any] = {
        "offer": {"code_hash": "hash-a", "salt": "s-a", "expires_at": 1120.0, "name": "Phone A"},
        "revoked": [],
    }
    db.get_active_app_pairing.side_effect = lambda _now: offer_state["offer"]
    db.list_revoked_app_device_ids.side_effect = lambda: list(offer_state["revoked"])
    sent: list[dict[str, Any]] = []
    clock = _FakeClock(1000.0)
    mono = _FakeClock(0.0)
    svc = _make_service(db, sent, clock, mono, expiry_sweep_seconds=30.0)

    await svc.poll_once()
    assert len([f for f in sent if f["type"] == "pair.offer"]) == 1
    assert db.delete_expired_app_pairings.call_count == 1

    # New offer appears 1s later inside the throttle window -> still forwarded immediately.
    clock.advance(1.0)
    mono.advance(1.0)
    offer_state["offer"] = {"code_hash": "hash-b", "salt": "s-b", "expires_at": 1121.0, "name": "Phone B"}
    await svc.poll_once()
    offers = [f for f in sent if f["type"] == "pair.offer"]
    assert [f["payload"]["code_hash"] for f in offers] == ["hash-a", "hash-b"]
    assert db.delete_expired_app_pairings.call_count == 1

    # Newly revoked device appears 1s later inside the throttle window -> still forwarded immediately.
    clock.advance(1.0)
    mono.advance(1.0)
    offer_state["revoked"] = ["dev-99"]
    await svc.poll_once()
    revoked_frames = [f for f in sent if f["type"] == "device.revoked"]
    assert len(revoked_frames) == 1
    assert revoked_frames[0]["payload"]["device_ids"] == ["dev-99"]
    assert db.delete_expired_app_pairings.call_count == 1
