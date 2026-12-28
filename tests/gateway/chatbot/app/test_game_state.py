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
        "shop.action": bot.game_state.handle_shop_action,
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
        {
            "session_id": foreign.id,
            "action": "equip_edit",
            "member": "Scout1",
            "slot": "weapon",
            "equip": {"name": "X"},
        },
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


async def test_roster_update_preserves_transform_duration_metadata(env) -> None:  # noqa: F811
    """Editing `transform_prompt` preserves duration metadata while clearing stale `form_key`."""
    tmp = env["tmp"]
    sess = await env["gw"].create_session(title="TF Duration", chatbot_id="app", channel_id="app:tf", role="helper")
    staging = tmp / "sessions" / sess.workspace_name
    roster_path, _, _, _, _ = _seed_game_files(staging)
    rdata = json.loads(roster_path.read_text(encoding="utf-8"))
    rdata["members"]["Hero"]["form_state"] = "transformed"
    rdata["members"]["Hero"]["transformed_appearance"] = {
        "prompt": "old form",
        "ref": "HeroRef",
        "form_key": "FoxForm",
        "duration_turns": 3,
        "remaining_turns": 2,
        "expire_turn": 15,
    }
    roster_path.write_text(json.dumps(rdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    res = await rpc(
        env,
        "roster.update",
        {"session_id": sess.id, "key": "Hero", "transform_prompt": "updated fox look"},
    )
    assert res["type"] == "roster.update.result", res
    tf = res["payload"]["member"]["transformed_appearance"]
    assert tf["prompt"] == "updated fox look"
    assert "form_key" not in tf
    assert tf["duration_turns"] == 3
    assert tf["remaining_turns"] == 2
    assert tf["expire_turn"] == 15
    assert tf["rendered"] is True


async def test_shop_action_validation_readonly_guard_and_checkout_event(env) -> None:  # noqa: F811
    """`shop.action` validates args, guards foreign read-only sessions, and enqueues delivery report."""
    tmp = env["tmp"]
    foreign = await env["gw"].create_session(
        title="Foreign Shop", chatbot_id="wechat", channel_id="wx-shop", role="helper"
    )
    app_sess = await env["gw"].create_session(title="App Shop", chatbot_id="app", channel_id="app:shop", role="helper")
    _seed_game_files(tmp / "sessions" / foreign.workspace_name)
    _seed_game_files(tmp / "sessions" / app_sess.workspace_name)

    gm_dir = tmp / "skills" / "gm"
    gm_dir.mkdir(parents=True, exist_ok=True)
    stub_gm = "\n".join(
        [
            "import json, sys",
            "argv = sys.argv[1:]",
            "if 'checkout' in argv:",
            "    data = json.loads(sys.stdin.read())",
            "    out = {",
            "        'ok': True,",
            "        'bought': data['items'],",
            "        'total_cost': 120,",
            "        'gold_after': 380,",
            "        'summary': f\"共结算 {len(data['items'])} 件：{data.get('note', '')}\",",
            "    }",
            "    print(json.dumps(out, ensure_ascii=False))",
            "else:",
            "    out = {'ok': True, 'shop': {'shelf': [], 'focus_actor': 'Hero'}, 'source': 'local', 'argv': argv}",
            "    print(json.dumps(out, ensure_ascii=False))",
        ]
    )
    (gm_dir / "gm.py").write_text(stub_gm + "\n", encoding="utf-8")

    # Read-only foreign channel blocked for mutating shop actions, but allowed read-only `show` without invoking gm.py
    ro_err = await rpc(env, "shop.action", {"session_id": foreign.id, "action": "restock", "actor": "Hero"})
    assert ro_err["type"] == "error" and ro_err["payload"]["code"] == "BAD_REQUEST"
    assert "read-only" in ro_err["payload"]["message"]
    ro_show = await rpc(env, "shop.action", {"session_id": foreign.id, "action": "show"})
    assert ro_show["type"] == "shop.action.result" and ro_show["payload"]["action"] == "show"
    assert "argv" not in ro_show["payload"]

    # Invalid action rejected
    bad_act = await rpc(env, "shop.action", {"session_id": app_sess.id, "action": "explode"})
    assert bad_act["type"] == "error" and bad_act["payload"]["code"] == "BAD_REQUEST"

    # Restock delegates actor + vibe + hyphen-prefixed wish via `--flag=value` cleanly
    rs = await rpc(
        env,
        "shop.action",
        {
            "session_id": app_sess.id,
            "action": "restock",
            "actor": "Hero",
            "vibe": "roast",
            "wish": "-赛博斗篷",
            "mode": "local",
        },
    )
    assert rs["type"] == "shop.action.result", rs
    assert rs["payload"]["action"] == "restock"
    assert "--actor=Hero" in rs["payload"]["argv"]
    assert "--wish=-赛博斗篷" in rs["payload"]["argv"]

    # Checkout passes cart JSON via stdin and queues a pending_session_event
    co = await rpc(
        env,
        "shop.action",
        {
            "session_id": app_sess.id,
            "action": "checkout",
            "note": "试穿拍张照",
            "items": [
                {
                    "kind": "custom",
                    "actor": "Hero",
                    "slot": "armor",
                    "name": "黑金风衣",
                    "ac": 2,
                    "custom_req": "带猫耳",
                }
            ],
        },
    )
    assert co["type"] == "shop.action.result", co
    assert co["payload"]["total_cost"] == 120 and co["payload"]["gold_after"] == 380
    pending = await asyncio.to_thread(env["bot"].sync_db.pop_pending_session_events, app_sess.id)
    assert any(
        ev.get("kind") == "shop.checkout" and "already equipped & paid" in str(ev.get("summary") or "")
        for ev in pending
    )


async def test_party_update_equip_edit_validation_and_delegation(env) -> None:  # noqa: F811
    """`party.update{action: 'equip_edit'}` validates envelope/gm presence, delegates via stdin, and emits event."""
    tmp = env["tmp"]
    sess = await env["gw"].create_session(title="Equip Edit", chatbot_id="app", channel_id="app:eq", role="helper")
    staging = tmp / "sessions" / sess.workspace_name
    _, _, party_path, _, _ = _seed_game_files(staging)
    pdata = json.loads(party_path.read_text(encoding="utf-8"))
    pdata["members"]["Narr"] = {"name": "Narr", "role": "narrator"}
    party_path.write_text(json.dumps(pdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Missing gm.py rejected cleanly.
    no_gm = await rpc(
        env,
        "party.update",
        {
            "session_id": sess.id,
            "action": "equip_edit",
            "member": "Scout1",
            "slot": "weapon",
            "equip": {"name": "Bow+"},
        },
    )
    assert no_gm["type"] == "error" and no_gm["payload"]["code"] == "BAD_REQUEST"
    assert "gm skill" in no_gm["payload"]["message"]

    # Install stub gm.py that updates party.json and echoes stdin.
    gm_dir = tmp / "skills" / "gm"
    gm_dir.mkdir(parents=True, exist_ok=True)
    stub = "\n".join(
        [
            "import json, sys",
            "from pathlib import Path",
            "argv = sys.argv[1:]",
            "st = Path(argv[argv.index('--staging-dir') + 1])",
            "assert 'equip-edit' in argv and '--stdin' in argv",
            "req = json.loads(sys.stdin.read())",
            "pp = st / 'game' / 'party.json'",
            "d = json.loads(pp.read_text(encoding='utf-8'))",
            "eq = dict(d['members'][req['member']].get('equip', {}).get(req['slot']) or {})",
            "eq.update(req['equip'])",
            "d['members'][req['member']].setdefault('equip', {})[req['slot']] = eq",
            "pp.write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')",
            "out = {'ok': True, 'member': req['member'], 'slot': req['slot'], 'equipped': eq, 'notice': 'clamped +2'}",
            "print(json.dumps(out, ensure_ascii=False))",
        ]
    )
    (gm_dir / "gm.py").write_text(stub + "\n", encoding="utf-8")

    # Invalid slot / equip / narrator / forbidden cross-action fields.
    deep: dict[str, Any] = {}
    cur = deep
    for _ in range(50):
        nxt: dict[str, Any] = {}
        cur["a"] = nxt
        cur = nxt
    base_eq: dict[str, Any] = {"session_id": sess.id, "action": "equip_edit", "member": "Scout1"}
    for bad in (
        {**base_eq, "slot": "boots", "equip": {"name": "X"}},
        {**base_eq, "slot": "weapon", "equip": "nope"},
        {**base_eq, "slot": "weapon", "equip": {"fx": "a\x00b"}},
        {**base_eq, "slot": "weapon", "equip": {"fx": "\ud800"}},
        {**base_eq, "slot": "weapon", "equip": deep},
        {**base_eq, "slot": "weapon", "equip": {"fx": "x" * 20000}},
        {**base_eq, "member": "Narr", "slot": "weapon", "equip": {"name": "X"}},
        {**base_eq, "slot": "weapon", "equip": {}, "to_role": "reserve"},
        {"session_id": sess.id, "action": "deploy", "member": "Scout1", "slot": "weapon"},
    ):
        err = await rpc(env, "party.update", bad)
        assert err["type"] == "error" and err["payload"]["code"] == "BAD_REQUEST", (bad, err)

    # Valid edit returns updated members + equipped and appends pending session event even though roles didn't change.
    res = await rpc(
        env,
        "party.update",
        {
            "session_id": sess.id,
            "action": "equip_edit",
            "member": "Scout1",
            "slot": "weapon",
            "equip": {"name": "Long;Bow", "fx": "Wind whistle", "hit": 2},
        },
    )
    assert res["type"] == "party.update.result", res
    assert res["payload"]["slot"] == "weapon"
    assert res["payload"]["equipped"]["name"] == "Long;Bow"
    assert res["payload"]["notice"] == "clamped +2"
    assert res["payload"]["members"]["Scout1"]["equip"]["weapon"]["fx"] == "Wind whistle"
    pending_eq = await asyncio.to_thread(env["bot"].sync_db.pop_pending_session_events, sess.id)
    assert any(
        ev.get("kind") == "party.update"
        and "edited Scout1 weapon「Long,Bow」" in str(ev.get("summary") or "")
        and ";" not in str(ev.get("summary") or "")
        and "reflect updated fx/effects in narration" in str(ev.get("summary") or "")
        for ev in pending_eq
    )
