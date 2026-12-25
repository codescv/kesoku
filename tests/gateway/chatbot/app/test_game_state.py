"""Focused regression tests for `GameStateService` extraction and unified cross-channel read-only guards."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from kesoku.db.models import Session
from kesoku.gateway.chatbot.app.game_state import GameStateService
from tests.gateway.chatbot.app.test_app_adapter import env, rpc  # noqa: F401


def _seed_game_files(staging: Path) -> tuple[Path, Path, Path, Path, Path]:
    """Populate synthetic roster, party, and rules files under `staging`."""
    game_dir = staging / "game"
    ctx_dir = staging / "context"
    game_dir.mkdir(parents=True, exist_ok=True)
    ctx_dir.mkdir(parents=True, exist_ok=True)

    roster_path = game_dir / "roster.json"
    roster_md_path = ctx_dir / "60-roster.md"
    party_path = game_dir / "party.json"
    rules_path = game_dir / "rules.json"
    rules_md_path = ctx_dir / "50-rules.md"

    roster_path.write_text(
        json.dumps(
            {
                "members": {
                    "Hero": {
                        "name": "Hero",
                        "ref": "HeroRef",
                        "prompt": "travel cloak",
                        "base_appearance": {"prompt": "travel cloak", "ref": "HeroRef"},
                    },
                    "Sidekick": {
                        "name": "Sidekick",
                        "ref": "SideRef",
                        "prompt": "scout vest",
                        "base_appearance": {"prompt": "scout vest", "ref": "SideRef"},
                    },
                }
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    roster_md_path.write_text(
        "# Original Roster\n| Hero | HeroRef | 基础形态 | travel cloak | （同左） |\n",
        encoding="utf-8",
    )
    party_path.write_text(
        json.dumps(
            {
                "gold": 100,
                "members": {
                    "Hero": {"name": "Hero", "role": "player", "hp": 20, "max_hp": 20},
                    "Ally1": {"name": "Ally1", "role": "active", "hp": 18, "max_hp": 18},
                    "Scout1": {
                        "name": "Scout1",
                        "role": "reserve",
                        "hp": 15,
                        "max_hp": 15,
                        "level": 1,
                        "equip": {"weapon": {"name": "Short Bow", "cost": 40}},
                    },
                    "Bard1": {"name": "Bard1", "role": "support", "hp": 14, "max_hp": 14},
                },
                "enemies": {},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    rules_path.write_text(
        json.dumps(
            {
                "counter": 1,
                "rules": [
                    {"id": "R1", "version": 1, "scope": "global", "status": "active", "text": "Stay in character"}
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    rules_md_path.write_text("# Original Rules\n| R1 | global | Stay in character |\n", encoding="utf-8")
    return roster_path, roster_md_path, party_path, rules_path, rules_md_path


def _install_canary_gm_script(tmp: Path) -> Path:
    """Install a canary `skills/gm/gm.py` that creates a marker file if executed."""
    gm_dir = tmp / "skills" / "gm"
    gm_dir.mkdir(parents=True, exist_ok=True)
    marker = tmp / "gm_invoked.marker"
    (gm_dir / "gm.py").write_text(
        f"from pathlib import Path\nPath({json.dumps(str(marker))}).write_text('called', encoding='utf-8')\n",
        encoding="utf-8",
    )
    return marker


def test_adapter_wires_game_state_service(env) -> None:  # noqa: F811
    """`AppChatbot` instantiates `GameStateService` and routes all 5 game-state RPCs to it."""
    bot = env["bot"]
    assert isinstance(bot.game_state, GameStateService)
    expected = {
        "character.list": bot.game_state.handle_character_list,
        "roster.update": bot.game_state.handle_roster_update,
        "roster.delete": bot.game_state.handle_roster_delete,
        "party.update": bot.game_state.handle_party_update,
        "rules.update": bot.game_state.handle_rules_update,
    }
    for rpc_name, handler in expected.items():
        assert bot._handlers[rpc_name] == handler


@pytest.mark.parametrize(("chatbot_id", "channel_id"), [("wechat", "wx-room-roster"), ("discord", "dc-chan-roster")])
async def test_unbound_foreign_session_rejects_roster_update(
    env,  # noqa: F811
    chatbot_id: str,
    channel_id: str,
) -> None:
    """Unbound foreign sessions reject `roster.update` with `BAD_REQUEST` and leave roster files untouched."""
    tmp = env["tmp"]
    foreign = await env["gw"].create_session(
        title="Foreign Story",
        chatbot_id=chatbot_id,
        channel_id=channel_id,
        role="helper",
    )
    staging = tmp / "sessions" / foreign.workspace_name
    roster_path, roster_md_path, _, _, _ = _seed_game_files(staging)
    canary = _install_canary_gm_script(tmp)

    roster_before = roster_path.read_text(encoding="utf-8")
    md_before = roster_md_path.read_text(encoding="utf-8")

    err = await rpc(
        env,
        "roster.update",
        {"session_id": foreign.id, "key": "Hero", "prompt": "mutated look", "ref": "OtherRef", "fusion": True},
    )
    assert err["type"] == "error"
    assert err["payload"]["code"] == "BAD_REQUEST"
    assert "read-only" in err["payload"]["message"]
    assert roster_path.read_text(encoding="utf-8") == roster_before
    assert roster_md_path.read_text(encoding="utf-8") == md_before
    assert not canary.exists()
    assert not [e for e in env["link"].of_type("state.sync") if e.get("session_id") == foreign.id]


@pytest.mark.parametrize(("chatbot_id", "channel_id"), [("wechat", "wx-room-party"), ("discord", "dc-chan-party")])
async def test_unbound_foreign_session_rejects_party_update_all_actions(
    env,  # noqa: F811
    chatbot_id: str,
    channel_id: str,
) -> None:
    """Unbound foreign sessions reject `party.update` (deploy/bench/swap/dismiss) and leave `party.json` untouched."""
    tmp = env["tmp"]
    foreign = await env["gw"].create_session(
        title="Foreign Party",
        chatbot_id=chatbot_id,
        channel_id=channel_id,
        role="helper",
    )
    staging = tmp / "sessions" / foreign.workspace_name
    _, _, party_path, _, _ = _seed_game_files(staging)
    canary = _install_canary_gm_script(tmp)
    party_before = party_path.read_text(encoding="utf-8")

    payloads: list[dict[str, Any]] = [
        {"session_id": foreign.id, "action": "deploy", "member": "Scout1"},
        {"session_id": foreign.id, "action": "bench", "member": "Ally1", "to_role": "reserve"},
        {"session_id": foreign.id, "action": "swap", "member": "Scout1", "replace_member": "Ally1"},
        {"session_id": foreign.id, "action": "dismiss", "member": "Scout1"},
    ]
    for payload in payloads:
        err = await rpc(env, "party.update", payload)
        assert err["type"] == "error", payload
        assert err["payload"]["code"] == "BAD_REQUEST", payload
        assert "read-only" in err["payload"]["message"], payload

    assert party_path.read_text(encoding="utf-8") == party_before
    assert not canary.exists()
    assert env["bot"].sync_db.get_app_session_prefs(foreign.id) is None
    assert not [e for e in env["link"].of_type("state.sync") if e.get("session_id") == foreign.id]


@pytest.mark.parametrize(("chatbot_id", "channel_id"), [("wechat", "wx-room-del"), ("discord", "dc-chan-del")])
async def test_unbound_foreign_session_rejects_roster_delete_and_rules_update(
    env,  # noqa: F811
    chatbot_id: str,
    channel_id: str,
) -> None:
    """Unbound foreign sessions keep rejecting `roster.delete` and `rules.update` with `BAD_REQUEST`."""
    tmp = env["tmp"]
    foreign = await env["gw"].create_session(
        title="Foreign ReadOnly",
        chatbot_id=chatbot_id,
        channel_id=channel_id,
        role="helper",
    )
    staging = tmp / "sessions" / foreign.workspace_name
    roster_path, roster_md_path, _, rules_path, rules_md_path = _seed_game_files(staging)
    roster_before = roster_path.read_text(encoding="utf-8")
    roster_md_before = roster_md_path.read_text(encoding="utf-8")
    rules_before = rules_path.read_text(encoding="utf-8")
    rules_md_before = rules_md_path.read_text(encoding="utf-8")

    err_del = await rpc(env, "roster.delete", {"session_id": foreign.id, "key": "Hero"})
    assert err_del["type"] == "error" and err_del["payload"]["code"] == "BAD_REQUEST"
    assert "read-only" in err_del["payload"]["message"]

    for rule_payload in (
        {"session_id": foreign.id, "action": "add", "text": "Blocked rule"},
        {"session_id": foreign.id, "action": "update", "rule_id": "R1", "text": "Blocked edit"},
        {"session_id": foreign.id, "action": "pin", "rule_id": "R1", "pinned": True},
        {"session_id": foreign.id, "action": "retire", "rule_id": "R1", "reason": "blocked"},
    ):
        err_rule = await rpc(env, "rules.update", rule_payload)
        assert err_rule["type"] == "error" and err_rule["payload"]["code"] == "BAD_REQUEST"
        assert "read-only" in err_rule["payload"]["message"]

    assert roster_path.read_text(encoding="utf-8") == roster_before
    assert roster_md_path.read_text(encoding="utf-8") == roster_md_before
    assert rules_path.read_text(encoding="utf-8") == rules_before
    assert rules_md_path.read_text(encoding="utf-8") == rules_md_before
    assert env["bot"].sync_db.get_app_session_prefs(foreign.id) is None


@pytest.mark.parametrize(("chatbot_id", "channel_id"), [("wechat", "wx-takeover"), ("discord", "dc-takeover")])
async def test_taken_over_foreign_session_allows_all_four_game_state_mutators(
    env,  # noqa: F811
    chatbot_id: str,
    channel_id: str,
) -> None:
    """Taken-over (`foreign` + `app`) sessions allow all 4 mutators while `session.delete` stays blocked."""
    tmp = env["tmp"]
    foreign = await env["gw"].create_session(
        title="Taken Over Story",
        chatbot_id=chatbot_id,
        channel_id=channel_id,
        role="helper",
    )
    staging = tmp / "sessions" / foreign.workspace_name
    roster_path, roster_md_path, party_path, rules_path, rules_md_path = _seed_game_files(staging)

    await asyncio.to_thread(
        env["bot"].sync_db.set_active_session_for_channel,
        "app",
        f"app:takeover-{chatbot_id}",
        foreign.id,
    )

    # 1. roster.update succeeds.
    r_upd = await rpc(env, "roster.update", {"session_id": foreign.id, "key": "Hero", "prompt": "silver armor"})
    assert r_upd["type"] == "roster.update.result", r_upd
    assert r_upd["payload"]["member"]["prompt"] == "silver armor"
    assert "silver armor" in roster_md_path.read_text(encoding="utf-8")

    # 2. roster.delete succeeds.
    r_del = await rpc(env, "roster.delete", {"session_id": foreign.id, "key": "Sidekick"})
    assert r_del["type"] == "roster.delete.result", r_del
    assert r_del["payload"]["deleted"] is True
    assert "Sidekick" not in json.loads(roster_path.read_text(encoding="utf-8"))["members"]

    # 3. party.update (deploy + dismiss) succeeds.
    p_dep = await rpc(env, "party.update", {"session_id": foreign.id, "action": "deploy", "member": "Bard1"})
    assert p_dep["type"] == "party.update.result", p_dep
    assert "Bard1" in p_dep["payload"]["active_party"]

    p_dis = await rpc(env, "party.update", {"session_id": foreign.id, "action": "dismiss", "member": "Scout1"})
    assert p_dis["type"] == "party.update.result", p_dis
    assert p_dis["payload"]["gold_gained"] == 20
    assert p_dis["payload"]["gold_total"] == 120
    assert "Scout1" not in json.loads(party_path.read_text(encoding="utf-8"))["members"]

    # 4. rules.update succeeds.
    ru_add = await rpc(env, "rules.update", {"session_id": foreign.id, "action": "add", "text": "Keep pacing crisp"})
    assert ru_add["type"] == "rules.update.result", ru_add
    assert ru_add["payload"]["rule"]["id"] == "R2"
    assert any(r["id"] == "R2" for r in json.loads(rules_path.read_text(encoding="utf-8"))["rules"])
    assert "Keep pacing crisp" in rules_md_path.read_text(encoding="utf-8")

    # 5. session.delete keeps its stricter invariant (shared foreign-channel session cannot be deleted from app).
    s_del = await rpc(env, "session.delete", {"session_id": foreign.id})
    assert s_del["type"] == "error" and s_del["payload"]["code"] == "BAD_REQUEST"
    assert "read-only" in s_del["payload"]["message"]


async def test_unbound_session_without_channel_bindings_allows_game_state_mutators(env) -> None:  # noqa: F811
    """Sessions with zero channel bindings (unit-test fixture contract) remain writable across all 4 mutators."""
    tmp = env["tmp"]
    now = time.time()
    sid = "1122aabb"
    session = Session(
        id=sid,
        title="Unbound Test Session",
        workspace_name=sid,
        role_name="helper",
        created_at=now,
        updated_at=now,
    )
    await asyncio.to_thread(env["bot"].sync_db.create_session, session)
    assert await asyncio.to_thread(env["bot"].sync_db.list_channel_bindings, sid) == []

    staging = tmp / "sessions" / sid
    _seed_game_files(staging)

    r_upd = await rpc(env, "roster.update", {"session_id": sid, "key": "Hero", "prompt": "forest cape"})
    assert r_upd["type"] == "roster.update.result", r_upd

    r_del = await rpc(env, "roster.delete", {"session_id": sid, "key": "Sidekick"})
    assert r_del["type"] == "roster.delete.result", r_del

    p_dis = await rpc(env, "party.update", {"session_id": sid, "action": "dismiss", "member": "Scout1"})
    assert p_dis["type"] == "party.update.result", p_dis

    ru_add = await rpc(env, "rules.update", {"session_id": sid, "action": "add", "text": "Unbound rule ok"})
    assert ru_add["type"] == "rules.update.result", ru_add
