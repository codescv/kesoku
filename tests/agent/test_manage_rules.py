"""Comprehensive unit, parity, budget, security, and concurrency tests for `rules_store` & `manage_rules`."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import shutil
from pathlib import Path

import pytest
from google.genai import types as genai_types

import kesoku.config
from kesoku.agent.context_dir import (
    DEFAULT_CONTEXT_TOTAL_MAX_CHARS,
    apply_total_budget,
    collect_context_entries,
)
from kesoku.agent.llm import function_to_anthropic_tool
from kesoku.agent.rules_store import (
    RULE_TEXT_MAX_BYTES,
    RULES_CONTEXT_MAX_CHARS,
    RULES_CONTEXT_MAX_LINES,
    RULES_FOOTER,
    RuleStoreError,
    list_rules,
    mutate_rules,
    render_rules_markdown,
    visible_rule_scopes,
)
from kesoku.agent.tools.registry import ToolContext, default_registry
from kesoku.agent.tools.rules import manage_rules
from kesoku.config import KesokuConfig

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "rules_parity"


@pytest.fixture
def configured_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Configure a workspace with a RELATIVE `sessions_dir = 'sessions'` (regression guard for B5)."""
    awd = tmp_path / "awd"
    awd.mkdir()
    cfg = KesokuConfig()
    cfg.agent_working_dir = str(awd)
    cfg.workspace.sessions_dir = "sessions"
    monkeypatch.setattr(kesoku.config, "_global_config", cfg)
    return awd, awd / "sessions"


def _make_ctx(session_id: str = "sess1234", *, is_subagent: bool = False, user_turn: int | None = 3) -> ToolContext:
    return ToolContext(
        session_id=session_id,
        session_workspace=session_id,
        is_subagent=is_subagent,
        user_turn=user_turn,
    )


async def test_manage_rules_full_lifecycle_and_byte_boundaries(configured_sessions: tuple[Path, Path]) -> None:
    """Verify list/add/update/pin/retire/revive, 600 UTF-8 B cap, 200 char reason cap, and exact record schema."""
    _, sessions_root = configured_sessions
    ctx = _make_ctx("life0001", user_turn=7)
    staging = sessions_root / "life0001"

    # 1. Lock-free list on non-existent session creates neither staging_dir nor game/.
    empty = json.loads(await manage_rules(action="list", context=ctx))
    assert empty == {
        "ok": True,
        "counter": 0,
        "visible_scopes": ["global"],
        "active": [],
        "retired": [],
        "total_active": 0,
        "total_retired": 0,
    }
    assert not staging.exists()

    # 2. Exact 600 UTF-8 B boundary: 200 CJK chars (= 600 B) passes; 200 CJK + '!' (= 601 B) -> VALIDATION_ERROR.
    cjk_600 = "规" * 200
    assert len(cjk_600.encode("utf-8")) == RULE_TEXT_MAX_BYTES == 600
    res_add = json.loads(await manage_rules(action="add", text=cjk_600, context=ctx))
    assert res_add["ok"] is True
    assert res_add["rule"]["id"] == "R1"
    assert res_add["rule"]["turn"] == 7
    assert res_add["rule"]["scope"] == "global"
    assert set(res_add["rule"].keys()) == {"id", "version", "scope", "status", "text", "turn", "created_at"}
    assert res_add["active_count"] == 1 and res_add["retired_count"] == 0

    for oversize in (cjk_600 + "!", "a" * 601):
        err = json.loads(await manage_rules(action="add", text=oversize, context=ctx))
        assert err["ok"] is False and err["code"] == "VALIDATION_ERROR"

    # 3. 50-rules.md has zero YAML frontmatter and contains RULES_FOOTER.
    md = (staging / "context" / "50-rules.md").read_text(encoding="utf-8")
    assert not md.startswith("---")
    assert "memory_policy:" not in md
    assert md.splitlines()[-1] == RULES_FOOTER

    # 4. Update bumps version and records updated_at (no extra *_turn fields).
    upd = json.loads(await manage_rules(action="update", rule_id="r1", text="Keep replies concise", context=ctx))
    assert upd["ok"] is True
    assert upd["rule"]["version"] == 2
    assert upd["rule"]["text"] == "Keep replies concise"
    assert "updated_at" in upd["rule"]
    assert not any(k.endswith("_turn") for k in upd["rule"])

    # 5. Duplicate add (normalized match with prefix/punctuation) returns duplicate=True without bumping counter.
    dup = json.loads(await manage_rules(action="add", text="规则：Keep replies concise！", context=ctx))
    assert dup["ok"] is True and dup["duplicate"] is True and dup["rule"]["id"] == "R1"

    # 6. Pin toggle + explicit on/off.
    pin_on = json.loads(await manage_rules(action="pin", rule_id="R1", context=ctx))
    assert pin_on["ok"] is True and pin_on["rule"]["pinned"] is True and pin_on["pin_changed"] is True

    pin_noop = json.loads(await manage_rules(action="pin", rule_id="R1", pinned=True, context=ctx))
    assert pin_noop["ok"] is True and pin_noop["pin_changed"] is False

    # 7. Retire: reason > 200 chars rejected; 200 chars passes; idempotent & pops `pinned`.
    err_reason = json.loads(await manage_rules(action="retire", rule_id="R1", reason="r" * 201, context=ctx))
    assert err_reason["ok"] is False and err_reason["code"] == "BAD_REQUEST"

    ret1 = json.loads(await manage_rules(action="retire", rule_id="R1", reason="r" * 200, context=ctx))
    assert ret1["ok"] is True and ret1["rule"]["status"] == "retired"
    assert "pinned" not in ret1["rule"]

    ret2 = json.loads(await manage_rules(action="retire", rule_id="R1", reason="still retired", context=ctx))
    assert ret2["ok"] is True and ret2["rule"]["status"] == "retired"
    assert ret2["rule"]["retire_reason"] == "still retired"
    assert "pinned" not in ret2["rule"]

    # 8. Exact tombstone conflict blocks add without force_revive; similar tombstone warns without blocking.
    tomb_block = json.loads(await manage_rules(action="add", text="Keep replies concise", context=ctx))
    assert tomb_block["ok"] is False and tomb_block["code"] == "RULE_TOMBSTONE_CONFLICT"
    assert tomb_block["details"] == {"tombstone_id": "R1", "tombstone_text": "Keep replies concise"}

    sim = json.loads(await manage_rules(action="add", text="Keep replies concise and structured", context=ctx))
    assert sim["ok"] is True
    assert sim["similar_tombstone"] == {"id": "R1", "text": "Keep replies concise"}
    assert sim["warning"] and "R1" in sim["warning"]

    # 9. Revive restores R1, clears retired fields, and calling revive again returns already_active=True.
    rev = json.loads(await manage_rules(action="revive", rule_id="R1", context=ctx))
    assert rev["ok"] is True and rev["revived"] is True and rev["rule"]["status"] == "active"
    assert "retire_reason" not in rev["rule"] and "retired_at" not in rev["rule"]

    rev_again = json.loads(await manage_rules(action="revive", rule_id="R1", context=ctx))
    assert rev_again["ok"] is True and rev_again["already_active"] is True and rev_again["revived"] is False

    # 10. Retire again and restore via add(..., force_revive=True).
    await manage_rules(action="retire", rule_id="R1", reason="temp", context=ctx)
    forced = json.loads(await manage_rules(action="add", text="Keep replies concise", force_revive=True, context=ctx))
    assert forced["ok"] is True and forced["revived"] is True and forced["rule"]["id"] == "R1"


async def test_plain_chat_scope_guard_and_active_games_json(configured_sessions: tuple[Path, Path]) -> None:
    """`manage_rules` rejects non-global scopes when inactive/archived and accepts active `games.json` scopes."""
    _, sessions_root = configured_sessions
    ctx = _make_ctx("scope001")
    staging = sessions_root / "scope001"

    # Plain chat (no games.json): non-global scope rejected with visible_scopes=["global"].
    err = json.loads(await manage_rules(action="add", text="mode rule", scope="trpg", context=ctx))
    assert err["ok"] is False and err["code"] == "BAD_REQUEST"
    assert err["details"] == {"visible_scopes": ["global"]}
    assert not (staging / "game" / "rules.json").exists()

    # Add games.json with 1 active, 1 inactive, 1 archived instance.
    (staging / "game").mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIXTURES_DIR / "games.json", staging / "game" / "games.json")
    assert visible_rule_scopes(str(staging)) == {"global", "trpg", "trpg#1"}

    # Inactive (`galgame`) and archived (`story_theater` / `theater#1`) scopes are rejected.
    for dead_scope in ("galgame", "gal", "gal#1", "story_theater", "theater", "theater#1"):
        bad = json.loads(await manage_rules(action="add", text="dead", scope=dead_scope, context=ctx))
        assert bad["ok"] is False and bad["code"] == "BAD_REQUEST", dead_scope
        assert bad["details"]["visible_scopes"] == ["global", "trpg", "trpg#1"]

    # Active `trpg#1` instance scope (containing `#`) succeeds via tool!
    ok = json.loads(await manage_rules(action="add", text="dice rule", scope="trpg#1", context=ctx))
    assert ok["ok"] is True and ok["rule"]["scope"] == "trpg#1"


def test_golden_parity_fixtures_byte_identical(tmp_path: Path) -> None:
    """`render_rules_markdown` matches both shared golden parity fixtures byte-for-byte."""
    staging = tmp_path / "parity"
    (staging / "game").mkdir(parents=True)
    shutil.copy2(FIXTURES_DIR / "games.json", staging / "game" / "games.json")

    for data_name, expected_name in (
        ("rules.json", "expected_50_rules.md"),
        ("rules_worst_case.json", "expected_50_rules_worst_case.md"),
    ):
        data = json.loads((FIXTURES_DIR / data_name).read_text(encoding="utf-8"))
        got = render_rules_markdown(str(staging), data)
        expected = (FIXTURES_DIR / expected_name).read_text(encoding="utf-8")
        assert got == expected, f"Mismatch on {expected_name}"
        assert len(got) <= RULES_CONTEXT_MAX_CHARS
        assert len(got.splitlines()) <= RULES_CONTEXT_MAX_LINES
        assert not got.startswith("---")
        assert got.splitlines()[-1] == RULES_FOOTER


def test_extreme_stage4_and_stage5_degradation(tmp_path: Path) -> None:
    """Even 20 pinned 600-byte ASCII rules + 10 huge tombstones degrade deterministically within <=5500 chars."""
    staging = tmp_path / "extreme"
    (staging / "game").mkdir(parents=True)
    rules = []
    for i in range(1, 21):
        rules.append(
            {
                "id": f"R{i}",
                "version": 1,
                "scope": "global",
                "status": "active",
                "pinned": True,
                "text": f"PIN{i:02d} " + ("Z" * 594),
            }
        )
    for j in range(1, 11):
        rules.append(
            {
                "id": f"R{100 + j}",
                "version": 1,
                "scope": "global",
                "status": "retired",
                "text": f"RET{j:02d} " + ("Y" * 594),
                "retire_reason": f"Why{j:02d} " + ("w" * 194),
            }
        )
    out = render_rules_markdown(str(staging), {"counter": 110, "rules": rules})
    assert len(out) <= RULES_CONTEXT_MAX_CHARS
    assert len(out.splitlines()) <= RULES_CONTEXT_MAX_LINES
    assert out.splitlines()[-1] == RULES_FOOTER
    for i in range(1, 21):
        assert f"| 📌 R{i} |" in out
    assert "| R108 |" in out and "| R109 |" in out and "| R110 |" in out
    assert 'manage_rules(action="list")' in out


async def test_budget_survival_with_full_game_and_scene_blocks(tmp_path: Path) -> None:
    """Worst-case `50-rules.md` + full 5500-char `10-game` + 5500-char `20-scene` all survive 20000-char budget."""
    staging = tmp_path / "budget"
    (staging / "game").mkdir(parents=True)
    (staging / "context").mkdir(parents=True)
    shutil.copy2(FIXTURES_DIR / "games.json", staging / "game" / "games.json")

    worst_data = json.loads((FIXTURES_DIR / "rules_worst_case.json").read_text(encoding="utf-8"))
    rules_md = render_rules_markdown(str(staging), worst_data)
    (staging / "context" / "10-game-trpg#1.md").write_text("G" * 5500, encoding="utf-8")
    (staging / "context" / "20-scene.md").write_text("S" * 5500, encoding="utf-8")
    (staging / "context" / "50-rules.md").write_text(rules_md, encoding="utf-8")

    entries = await collect_context_entries(str(staging))
    kept = apply_total_budget(entries, DEFAULT_CONTEXT_TOTAL_MAX_CHARS)
    by_name = {e.name: e for e in kept}
    assert "rules" in by_name
    assert by_name["rules"].memory_policy is None
    assert by_name["rules"].content.endswith(RULES_FOOTER)
    assert "[truncated]" not in by_name["rules"].content


def test_lock_free_list_and_bounded_lock_timeout(tmp_path: Path) -> None:
    """`list_rules` is lock-free and never creates dirs; `mutate_rules` raises `BUSY` when lock is held."""
    empty_staging = tmp_path / "never_created"
    listed = list_rules(str(empty_staging))
    assert listed["ok"] is True and listed["active"] == []
    assert not empty_staging.exists()

    staging = tmp_path / "busy"
    (staging / "game").mkdir(parents=True)
    lock_path = staging / "game" / ".gm.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        # Read-only list still succeeds while lock is held.
        assert list_rules(str(staging))["ok"] is True
        # Mutation times out cleanly with BUSY.
        with pytest.raises(RuleStoreError) as exc_info:
            mutate_rules(str(staging), action="add", text="blocked", timeout=0.1)
        assert exc_info.value.code == "BUSY"
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


async def test_security_symlinks_nul_subagent_and_workspace_escape(configured_sessions: tuple[Path, Path]) -> None:
    """Reject symlinks, NUL bytes, workspace escapes, and sub-agent mutations."""
    awd, sessions_root = configured_sessions
    outside = awd / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    # 1. Symlink rejection on game/, context/, game/rules.json, game/.gm.lock, context/50-rules.md.
    for idx, target_rel in enumerate(
        ("game", "context", "game/rules.json", "game/.gm.lock", "context/50-rules.md")
    ):
        st = sessions_root / f"sym_{idx}"
        st.mkdir(parents=True)
        full = st / target_rel
        full.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(outside, full)
        with pytest.raises(RuleStoreError) as exc_info:
            mutate_rules(str(st), action="add", text="should fail")
        assert exc_info.value.code == "BAD_REQUEST", target_rel
        assert outside.read_text(encoding="utf-8") == "secret"

    # 2. NUL byte rejection.
    ctx = _make_ctx("sec_nul")
    err_nul = json.loads(await manage_rules(action="add", text="bad\x00text", context=ctx))
    assert err_nul["ok"] is False and err_nul["code"] == "BAD_REQUEST"

    # 3. Path traversal in session_workspace rejected without creating outside directories.
    escape_ctx = ToolContext(session_id="esc1", session_workspace="../escaped_dir")
    err_esc = json.loads(await manage_rules(action="add", text="nope", context=escape_ctx))
    assert err_esc["ok"] is False and err_esc["code"] == "BAD_REQUEST"
    assert not (awd / "escaped_dir").exists()

    # 4. Sub-agent can `list`, but cannot mutate.
    sub_ctx = _make_ctx("sec_sub", is_subagent=True)
    sub_list = json.loads(await manage_rules(action="list", context=sub_ctx))
    assert sub_list["ok"] is True
    for act in ("add", "update", "pin", "retire", "revive"):
        sub_mut = json.loads(await manage_rules(action=act, rule_id="R1", text="x", context=sub_ctx))  # type: ignore[arg-type]
        assert sub_mut["ok"] is False and sub_mut["code"] == "FORBIDDEN"


def test_manage_rules_registered_and_valid_llm_schemas() -> None:
    """`manage_rules` is registered in `default_registry` and produces valid Anthropic & Gemini tool schemas."""
    tools = {fn.__name__: fn for fn in default_registry.get_tools_list()}
    assert "manage_rules" in tools
    tool_fn = tools["manage_rules"]

    anth = function_to_anthropic_tool(tool_fn)
    assert anth["name"] == "manage_rules"
    assert anth["input_schema"]["required"] == ["action"]
    props = anth["input_schema"]["properties"]
    assert set(props.keys()) == {"action", "rule_id", "text", "scope", "reason", "pinned", "force_revive"}
    assert props["pinned"]["type"] == "boolean"
    assert props["force_revive"]["type"] == "boolean"
    assert "context" not in props

    gem = genai_types.FunctionDeclaration.from_callable_with_api_option(callable=tool_fn)
    assert gem.name == "manage_rules"
    assert gem.parameters is not None and gem.parameters.required == ["action"]


async def test_concurrent_manage_rules_mutations_no_lost_updates(configured_sessions: tuple[Path, Path]) -> None:
    """Parallel `asyncio.gather` mutations serialize safely under `.gm.lock` with zero lost updates."""
    _, sessions_root = configured_sessions
    ctx = _make_ctx("conc0001")
    n = 12
    results = await asyncio.gather(
        *(manage_rules(action="add", text=f"Concurrent rule #{i}", context=ctx) for i in range(1, n + 1))
    )
    parsed = [json.loads(r) for r in results]
    assert all(r["ok"] is True for r in parsed)
    ids = {r["rule"]["id"] for r in parsed}
    assert len(ids) == n

    data = json.loads((sessions_root / "conc0001" / "game" / "rules.json").read_text(encoding="utf-8"))
    assert data["counter"] == n
    assert len(data["rules"]) == n
    md = (sessions_root / "conc0001" / "context" / "50-rules.md").read_text(encoding="utf-8")
    assert len(md) <= RULES_CONTEXT_MAX_CHARS
    assert md.splitlines()[-1] == RULES_FOOTER
