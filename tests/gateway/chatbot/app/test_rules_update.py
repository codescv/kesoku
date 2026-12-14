"""Tests for `rules.update` RPC, `StateWatcher` `game/rules.json` prioritization, and error `details`."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from kesoku.agent.history import prepare_history_for_llm
from kesoku.gateway.chatbot.app.protocol import ERROR_CODES, ProtocolError, make_error
from kesoku.gateway.chatbot.app.state_watcher import MAX_STATE_FILES
from tests.gateway.chatbot.app.test_app_adapter import create_session, env, rpc  # noqa: F401


def test_error_codes_and_make_error_details() -> None:
    """`VALIDATION_ERROR` and `RULE_TOMBSTONE_CONFLICT` are registered and `details` survives `make_error`."""
    assert "VALIDATION_ERROR" in ERROR_CODES
    assert "RULE_TOMBSTONE_CONFLICT" in ERROR_CODES

    err_with_details = make_error(
        "RULE_TOMBSTONE_CONFLICT",
        "conflict",
        reply_to="req_1",
        device_id="dev-1",
        details={"tombstone_id": "R1", "tombstone_text": "old rule"},
    )
    assert err_with_details["payload"] == {
        "code": "RULE_TOMBSTONE_CONFLICT",
        "message": "conflict",
        "reply_to": "req_1",
        "details": {"tombstone_id": "R1", "tombstone_text": "old rule"},
    }

    err_plain = make_error("BAD_REQUEST", "bad", reply_to="req_2")
    assert "details" not in err_plain["payload"]

    pe = ProtocolError("RULE_TOMBSTONE_CONFLICT", "hit", details={"tombstone_id": "R2", "tombstone_text": "t"})
    assert pe.code == "RULE_TOMBSTONE_CONFLICT"
    assert pe.details == {"tombstone_id": "R2", "tombstone_text": "t"}


async def test_state_watcher_rules_json_never_starved_by_max_state_files(env) -> None:  # noqa: F811
    """`game/rules.json` is prioritized first so `MAX_STATE_FILES` never drops it (and legacy `notes.md` is ignored)."""
    bot = env["bot"]
    sid = await create_session(env)
    staging = env["tmp"] / "sessions" / sid
    game_dir = staging / "game"
    ctx_dir = staging / "context"
    game_dir.mkdir(parents=True, exist_ok=True)
    ctx_dir.mkdir(parents=True, exist_ok=True)

    (staging / "notes.md").write_text("legacy ignored note", encoding="utf-8")
    rules_payload = {
        "counter": 1,
        "rules": [{"id": "R1", "version": 1, "scope": "global", "status": "active", "text": "x"}],
    }
    (game_dir / "rules.json").write_text(json.dumps(rules_payload), encoding="utf-8")
    # Fill game/ with > MAX_STATE_FILES files sorted lexicographically BEFORE AND AFTER `rules.json`.
    for idx in range(MAX_STATE_FILES + 10):
        (game_dir / f"a{idx:03d}.json").write_text(json.dumps({"i": idx}), encoding="utf-8")
    (ctx_dir / "50-rules.md").write_text("# Rules\n", encoding="utf-8")

    payload = await bot.state_watcher.scan(sid)
    assert payload is not None
    assert "notes.md" not in payload["files"]
    assert payload["files"]["game/rules.json"] == rules_payload
    assert len(payload["files"]) == MAX_STATE_FILES


async def test_rules_update_validation_bytes_and_permissions(env) -> None:  # noqa: F811
    """Validate payload fields, 600 UTF-8 byte boundary (`VALIDATION_ERROR`), and non-app session guard."""
    sid = await create_session(env)
    gw = env["gw"]

    # Non-app / foreign session (not bound to app) is rejected as read-only.
    foreign = await gw.create_session(title="Discord", chatbot_id="discord", channel_id="chan-r1", role="helper")
    err_foreign = await rpc(env, "rules.update", {"session_id": foreign.id, "action": "add", "text": "hello"})
    assert err_foreign["type"] == "error" and err_foreign["payload"]["code"] == "BAD_REQUEST"
    assert "read-only" in err_foreign["payload"]["message"]

    # Missing session -> NOT_FOUND.
    err_missing_sess = await rpc(env, "rules.update", {"session_id": "deadbeef", "action": "add", "text": "hello"})
    assert err_missing_sess["type"] == "error" and err_missing_sess["payload"]["code"] == "NOT_FOUND"

    # Bad payloads -> BAD_REQUEST.
    for bad in (
        {"session_id": sid, "action": "nope", "text": "x"},
        {"session_id": sid, "action": "add", "rule_id": "R1", "text": "x"},
        {"session_id": sid, "action": "add", "text": "   "},
        {"session_id": sid, "action": "add", "text": "x\x00y"},
        {"session_id": sid, "action": "add", "text": "x", "scope": "bad scope"},
        {"session_id": sid, "action": "add", "text": "x", "scope": "trpg#1"},
        {"session_id": sid, "action": "add", "text": "x", "reason": "nope"},
        {"session_id": sid, "action": "add", "text": "x", "pinned": True},
        {"session_id": sid, "action": "update", "text": "x"},
        {"session_id": sid, "action": "update", "rule_id": "bad_id", "text": "x"},
        {"session_id": sid, "action": "update", "rule_id": "R1"},
        {"session_id": sid, "action": "retire", "rule_id": "R1", "text": "nope"},
        {"session_id": sid, "action": "retire", "rule_id": "R1", "reason": "r" * 201},
        {"session_id": sid, "action": "retire", "rule_id": "R1", "force_revive": True},
        {"session_id": sid, "action": "pin", "rule_id": "R1", "pinned": "yes"},
        {"session_id": sid, "action": "pin", "rule_id": "R1", "text": "nope"},
        {"session_id": sid, "action": "revive", "rule_id": "R1", "force_revive": True},
    ):
        err = await rpc(env, "rules.update", bad)
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", bad

    # > 600 UTF-8 bytes (both ASCII and multibyte CJK) -> VALIDATION_ERROR.
    too_big_ascii = "a" * 601
    too_big_cjk = "规" * 201  # 201 * 3 = 603 bytes
    for oversize in (too_big_ascii, too_big_cjk):
        err_val = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": oversize})
        assert err_val["type"] == "error" and err_val["payload"]["code"] == "VALIDATION_ERROR"

    # Exactly 600 UTF-8 bytes succeeds (`200 * 3 = 600`).
    exact_600 = "规" * 200
    assert len(exact_600.encode("utf-8")) == 600
    ok_600 = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": exact_600})
    assert ok_600["type"] == "rules.update.result"
    assert ok_600["payload"]["rule"]["text"] == exact_600

    # Non-existent rule ID -> NOT_FOUND.
    err_nf = await rpc(env, "rules.update", {"session_id": sid, "action": "pin", "rule_id": "R99"})
    assert err_nf["type"] == "error" and err_nf["payload"]["code"] == "NOT_FOUND"


async def test_rules_update_fallback_full_lifecycle_sync_and_delivery_report(env) -> None:  # noqa: F811
    """Standalone fallback handles add/update/pin/retire/revive, tombstones, state.sync, lock, and delivery_report."""
    tmp, link, db = env["tmp"], env["link"], env["bot"].sync_db
    sid = await create_session(env)
    staging = tmp / "sessions" / sid

    # 1. Add on a brand-new session (no game/ directory yet) creates rules.json & 50-rules.md + state.sync.
    r1 = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "  rule one  "})
    assert r1["type"] == "rules.update.result", r1
    pl1 = r1["payload"]
    assert pl1["ok"] is True and pl1["action"] == "add" and pl1["counter"] == 1
    assert pl1["rule"]["id"] == "R1" and pl1["rule"]["text"] == "rule one" and pl1["rule"]["scope"] == "global"
    assert len(pl1["rules"]) == 1
    assert (staging / "game" / "rules.json").is_file()
    assert (staging / "context" / "50-rules.md").is_file()

    syncs = [e for e in link.of_type("state.sync") if e["session_id"] == sid]
    assert syncs and syncs[-1]["payload"]["files"]["game/rules.json"]["counter"] == 1
    assert "rule one" in syncs[-1]["payload"]["files"]["context/50-rules.md"]

    # 2. Duplicate normalized active rule -> ok: True, duplicate: True, no counter bump, no new pending_event.
    events_before_dup = len(db.get_app_session_prefs(sid)["pending_events"])
    dup = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "规则：rule one！"})
    assert dup["type"] == "rules.update.result"
    assert dup["payload"]["duplicate"] is True and dup["payload"]["counter"] == 1
    assert len(db.get_app_session_prefs(sid)["pending_events"]) == events_before_dup

    # 3. Add scoped rule, update with and without scope, reject duplicate active update.
    r2 = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "rule two", "scope": "trpg"})
    assert r2["payload"]["rule"]["id"] == "R2" and r2["payload"]["rule"]["scope"] == "trpg"

    upd_keep_scope = await rpc(
        env, "rules.update", {"session_id": sid, "action": "update", "rule_id": "r2", "text": "rule two v2"}
    )
    assert upd_keep_scope["payload"]["rule"]["scope"] == "trpg"
    assert upd_keep_scope["payload"]["rule"]["version"] == 2

    upd_change_scope = await rpc(
        env,
        "rules.update",
        {"session_id": sid, "action": "update", "rule_id": "R2", "text": "rule two v3", "scope": "global"},
    )
    assert upd_change_scope["payload"]["rule"]["scope"] == "global"
    assert upd_change_scope["payload"]["rule"]["version"] == 3

    upd_dup = await rpc(
        env, "rules.update", {"session_id": sid, "action": "update", "rule_id": "R2", "text": "rule one"}
    )
    assert upd_dup["type"] == "error" and upd_dup["payload"]["code"] == "BAD_REQUEST"

    # 4. Pin toggle + explicit on/off + no-op skips pending_event + pinned sorts first in 50-rules.md.
    pin_on = await rpc(env, "rules.update", {"session_id": sid, "action": "pin", "rule_id": "R2"})
    assert pin_on["payload"]["rule"]["pinned"] is True
    md_pinned = (staging / "context" / "50-rules.md").read_text(encoding="utf-8")
    pinned_rows = [ln for ln in md_pinned.splitlines() if ln.startswith("| ") and ("| R" in ln or "| 📌 R" in ln)]
    assert pinned_rows[0].startswith("| 📌 R2 |") and pinned_rows[1].startswith("| R1 |")

    count_before_noop_pin = len(db.get_app_session_prefs(sid)["pending_events"])
    pin_noop = await rpc(env, "rules.update", {"session_id": sid, "action": "pin", "rule_id": "R2", "pinned": True})
    assert pin_noop["payload"]["rule"]["pinned"] is True
    assert len(db.get_app_session_prefs(sid)["pending_events"]) == count_before_noop_pin

    # 5. Retire R2 with reason containing `<script>` and `;`, verify sanitized summary and tombstone conflict.
    ret = await rpc(
        env,
        "rules.update",
        {"session_id": sid, "action": "retire", "rule_id": "R2", "reason": "bad<tag>;split\nline"},
    )
    assert ret["payload"]["rule"]["status"] == "retired"
    assert not ret["payload"]["rule"].get("pinned", False)

    # Pinning a retired rule is rejected.
    pin_ret = await rpc(env, "rules.update", {"session_id": sid, "action": "pin", "rule_id": "R2", "pinned": True})
    assert pin_ret["type"] == "error" and pin_ret["payload"]["code"] == "BAD_REQUEST"

    # Add colliding with retired tombstone -> RULE_TOMBSTONE_CONFLICT with details.
    tomb_add = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "rule two v3"})
    assert tomb_add["type"] == "error"
    assert tomb_add["payload"]["code"] == "RULE_TOMBSTONE_CONFLICT"
    assert tomb_add["payload"]["details"] == {"tombstone_id": "R2", "tombstone_text": "rule two v3"}

    # Update colliding with retired tombstone (both direct update on R2 and editing R1 to match R2).
    tomb_upd_self = await rpc(
        env, "rules.update", {"session_id": sid, "action": "update", "rule_id": "R2", "text": "new text"}
    )
    assert tomb_upd_self["type"] == "error" and tomb_upd_self["payload"]["code"] == "RULE_TOMBSTONE_CONFLICT"
    assert tomb_upd_self["payload"]["details"] == {"tombstone_id": "R2", "tombstone_text": "rule two v3"}

    tomb_upd_other = await rpc(
        env, "rules.update", {"session_id": sid, "action": "update", "rule_id": "R1", "text": "rule two v3"}
    )
    assert tomb_upd_other["type"] == "error" and tomb_upd_other["payload"]["code"] == "RULE_TOMBSTONE_CONFLICT"
    assert tomb_upd_other["payload"]["details"] == {"tombstone_id": "R2", "tombstone_text": "rule two v3"}

    # Similar tombstone warning on add.
    sim_add = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "rule two v3 extra"})
    assert sim_add["type"] == "rules.update.result"
    assert sim_add["payload"]["similar_tombstone"] == {"id": "R2", "text": "rule two v3"}

    # 6. force_revive=True on add restores R2, and revive on already-active rule is idempotent without event.
    rev_add = await rpc(
        env,
        "rules.update",
        {"session_id": sid, "action": "add", "text": "rule two v3", "scope": "global", "force_revive": True},
    )
    assert rev_add["payload"]["revived"] is True
    assert rev_add["payload"]["rule"]["id"] == "R2"
    assert rev_add["payload"]["rule"]["status"] == "active"
    assert rev_add["payload"]["rule"]["version"] == 4
    assert "retire_reason" not in rev_add["payload"]["rule"]
    assert "retired_at" not in rev_add["payload"]["rule"]

    cnt_before_already = len(db.get_app_session_prefs(sid)["pending_events"])
    rev_already = await rpc(env, "rules.update", {"session_id": sid, "action": "revive", "rule_id": "R2"})
    assert rev_already["payload"]["already_active"] is True
    assert len(db.get_app_session_prefs(sid)["pending_events"]) == cnt_before_already

    # Retire R2 again then revive via `action: "revive"` with new text & scope.
    await rpc(env, "rules.update", {"session_id": sid, "action": "retire", "rule_id": "R2", "reason": "pause"})
    rev_act = await rpc(
        env,
        "rules.update",
        {"session_id": sid, "action": "revive", "rule_id": "R2", "text": "rule two v5", "scope": "story"},
    )
    assert rev_act["payload"]["revived"] is True
    assert rev_act["payload"]["rule"]["text"] == "rule two v5"
    assert rev_act["payload"]["rule"]["scope"] == "story"
    assert rev_act["payload"]["rule"]["version"] == 5
    assert "retire_reason" not in rev_act["payload"]["rule"]
    assert "retired_at" not in rev_act["payload"]["rule"]

    # 7. Next user message drains pending_events into `<delivery_report>` cleanly.
    ack = await rpc(env, "message.send", {"session_id": sid, "client_msg_id": "ru-msg-1", "text": "继续"})
    msg = await env["gw"].db.get_message(ack["payload"]["message_id"])
    assert msg is not None
    assert msg.content == "继续"
    assert db.get_app_session_prefs(sid)["pending_events"] is None
    prepared = prepare_history_for_llm([msg])
    assert "<delivery_report>client state updates before this message:" in prepared[0].content
    assert "rules.update: added R1 [global]: rule one" in prepared[0].content
    assert "rules.update: retired R2 (bad＜tag＞,split line)" in prepared[0].content
    assert "rules.update: revived R2 v5 [story]: rule two v5" in prepared[0].content

    # 8. Exclusive .gm.lock blocks fallback write until released.
    lock_path = staging / "game" / ".gm.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    released = threading.Event()
    try:
        task = asyncio.create_task(
            rpc(env, "rules.update", {"session_id": sid, "action": "pin", "rule_id": "R1", "pinned": True})
        )
        await asyncio.sleep(0.05)
        assert not task.done(), "rules.update must wait while .gm.lock is exclusively locked"
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        released.set()
        locked_res = await asyncio.wait_for(task, timeout=2.0)
        assert locked_res["type"] == "rules.update.result"
        assert locked_res["payload"]["rule"]["pinned"] is True
    finally:
        if not released.is_set():
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    # 9. Symlinked rules.json escaping staging is refused without touching outside file.
    outside_rules = tmp / "outside_rules.json"
    outside_rules.write_text(json.dumps({"counter": 1, "rules": []}), encoding="utf-8")
    rules_file = staging / "game" / "rules.json"
    rules_file.unlink()
    os.symlink(outside_rules, rules_file)
    sym_err = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "nope"})
    assert sym_err["type"] == "error" and sym_err["payload"]["code"] == "BAD_REQUEST"
    assert json.loads(outside_rules.read_text(encoding="utf-8")) == {"counter": 1, "rules": []}


async def test_rules_update_fallback_polish_edge_cases(env) -> None:  # noqa: F811
    """Fallback clears retired fields on force-revive, dedups active matches, and escapes cells identically."""
    tmp = env["tmp"]
    sid = await create_session(env)
    staging = tmp / "sessions" / sid

    added = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "pipe | line1\r\nline2"})
    assert added["type"] == "rules.update.result"
    md = (staging / "context" / "50-rules.md").read_text(encoding="utf-8")
    assert "pipe ｜ line1 line2" in md
    assert "\r" not in md

    await rpc(env, "rules.update", {"session_id": sid, "action": "retire", "rule_id": "R1", "reason": "pause"})
    rev_upd = await rpc(
        env,
        "rules.update",
        {"session_id": sid, "action": "update", "rule_id": "R1", "text": "clean active", "force_revive": True},
    )
    assert rev_upd["payload"]["revived"] is True
    assert "retire_reason" not in rev_upd["payload"]["rule"]
    assert "retired_at" not in rev_upd["payload"]["rule"]

    # If a retired tombstone and active rule share normalized text, add with force_revive=True returns duplicate.
    rules_path = staging / "game" / "rules.json"
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    data["rules"].append(
        {"id": "R9", "version": 1, "scope": "global", "status": "retired", "text": "clean active"}
    )
    rules_path.write_text(json.dumps(data), encoding="utf-8")
    dup = await rpc(
        env, "rules.update", {"session_id": sid, "action": "add", "text": "clean active", "force_revive": True}
    )
    assert dup["payload"]["duplicate"] is True and dup["payload"]["rule"]["id"] == "R1"
    after = json.loads(rules_path.read_text(encoding="utf-8"))["rules"]
    assert sum(1 for r in after if r["status"] == "active" and r["text"] == "clean active") == 1


async def test_rules_update_direct_rules_store_symlink_jail_and_busy_timeout(
    env,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`rules.update` delegates directly to `rules_store` (never runs `gm.py`), enforces symlink jail, and maps BUSY."""
    import kesoku.agent.rules_store as rules_store_mod

    tmp = env["tmp"]
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)

    # Even if a broken `skills/gm/gm.py` exists inside AWD, `rules.update` never executes it.
    gm_dir = tmp / "skills" / "gm"
    gm_dir.mkdir(parents=True, exist_ok=True)
    (gm_dir / "gm.py").write_text("raise RuntimeError('gm.py must not be invoked by rules.update')\n", encoding="utf-8")

    res = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "-leading dash rule"})
    assert res["type"] == "rules.update.result"
    assert res["payload"]["rule"]["id"] == "R1"
    assert res["payload"]["rule"]["text"] == "-leading dash rule"

    # Retire & hit tombstone conflict directly via rules_store.
    await rpc(env, "rules.update", {"session_id": sid, "action": "retire", "rule_id": "R1", "reason": "done"})
    tomb_err = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "-leading dash rule"})
    assert tomb_err["type"] == "error"
    assert tomb_err["payload"]["code"] == "RULE_TOMBSTONE_CONFLICT"
    assert tomb_err["payload"]["details"] == {"tombstone_id": "R1", "tombstone_text": "-leading dash rule"}

    # Bounded lock timeout maps RuleStoreError("BUSY") -> ProtocolError("BUSY").
    lock_path = staging / "game" / ".gm.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        monkeypatch.setattr(rules_store_mod, "RULES_LOCK_TIMEOUT_SECONDS", 0.08)
        busy_err = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "busy check"})
        assert busy_err["type"] == "error"
        assert busy_err["payload"]["code"] == "BUSY"
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    # Symlinked context/50-rules.md escaping staging is refused without modifying outside target.
    outside_md = tmp / "outside_50_rules.md"
    outside_md.write_text("DO NOT TOUCH", encoding="utf-8")
    md_path = staging / "context" / "50-rules.md"
    md_path.unlink()
    os.symlink(outside_md, md_path)
    sym_err = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "escape attempt"})
    assert sym_err["type"] == "error" and sym_err["payload"]["code"] == "BAD_REQUEST"
    assert outside_md.read_text(encoding="utf-8") == "DO NOT TOUCH"


async def test_rules_update_real_band_gm_interop(env) -> None:  # noqa: F811
    """Cross-tool interop: `rules.update` (engine `rules_store`) + `band` `gm game stop` scope cleanup."""
    band_gm_dir = Path("/tmp/wt-unify-rules-band/skills/gm")
    if not (band_gm_dir / "gm.py").is_file():
        pytest.skip("band worktree gm.py not present")

    tmp = env["tmp"]
    shutil.copytree(
        band_gm_dir,
        tmp / "skills" / "gm",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", "tests"),
    )
    sid = await create_session(env)
    staging = tmp / "sessions" / sid
    (staging / "game").mkdir(parents=True, exist_ok=True)
    # Seed an active `trpg#1` game instance in games.json.
    (staging / "game" / "games.json").write_text(
        json.dumps([{"id": "trpg#1", "game": "trpg", "short": "trpg", "active": True}]),
        encoding="utf-8",
    )

    a_global = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "Keep prose crisp"})
    assert a_global["type"] == "rules.update.result", a_global
    a_scoped = await rpc(
        env, "rules.update", {"session_id": sid, "action": "add", "text": "Roll d20 openly", "scope": "trpg"}
    )
    assert a_scoped["type"] == "rules.update.result", a_scoped

    p1 = await rpc(env, "rules.update", {"session_id": sid, "action": "pin", "rule_id": "R1", "pinned": True})
    assert p1["payload"]["rule"]["pinned"] is True
    md_before = (staging / "context" / "50-rules.md").read_text(encoding="utf-8")
    assert "| 📌 R1 |" in md_before and "Roll d20 openly" in md_before
    assert not md_before.startswith("---")

    # Invoke band's `gm.py game stop trpg#1` and verify `drop_scopes` drops `trpg` rule R2 while preserving global R1.
    proc = subprocess.run(
        [
            sys.executable,
            str(tmp / "skills" / "gm" / "gm.py"),
            "--staging-dir",
            str(staging),
            "--games-dir",
            str(tmp / "games"),
            "game",
            "stop",
            "trpg#1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    after_data = json.loads((staging / "game" / "rules.json").read_text(encoding="utf-8"))
    remaining_ids = [r["id"] for r in after_data["rules"]]
    assert remaining_ids == ["R1"]
    md_after = (staging / "context" / "50-rules.md").read_text(encoding="utf-8")
    assert "| 📌 R1 |" in md_after
    assert "Roll d20 openly" not in md_after
    assert not md_after.startswith("---")
