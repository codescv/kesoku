"""Tests for `rules_store.sweep_tombstones` (3-turn tombstone TTL and physical purge)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from kesoku.agent.rules_store import (
    TOMBSTONE_TTL_TURNS,
    mutate_rules,
    render_rules_markdown,
    sweep_tombstones,
)


def _rules_json(staging: Path) -> dict:
    return json.loads((staging / "game" / "rules.json").read_text(encoding="utf-8"))


def _rules_md(staging: Path) -> str:
    return (staging / "context" / "50-rules.md").read_text(encoding="utf-8")


def test_sweep_noop_without_files_or_retired_rules(tmp_path: Path) -> None:
    """Missing rules.json or active-only rules do nothing and create no directories or files."""
    empty = tmp_path / "empty"
    assert sweep_tombstones(str(empty), 10) == {"stamped": [], "purged": []}
    assert not empty.exists()

    active_only = tmp_path / "active"
    mutate_rules(str(active_only), action="add", text="保持简洁", user_turn=1)
    before = (active_only / "game" / "rules.json").read_text(encoding="utf-8")
    assert sweep_tombstones(str(active_only), 5) == {"stamped": [], "purged": []}
    assert (active_only / "game" / "rules.json").read_text(encoding="utf-8") == before


def test_sweep_invalid_turns_are_noop(tmp_path: Path) -> None:
    """Non-int, bool, <=0, None, and Mock turns never stamp, purge, or raise."""
    staging = tmp_path / "bad_turn"
    mutate_rules(str(staging), action="add", text="规则一", user_turn=1)
    mutate_rules(str(staging), action="retire", rule_id="R1", reason="测试")
    for bad in (0, -3, None, True, False, MagicMock(), "10"):
        assert sweep_tombstones(str(staging), bad) == {"stamped": [], "purged": []}
    data = _rules_json(staging)
    assert len(data["rules"]) == 1
    assert "tomb_since" not in data["rules"][0]


def test_sweep_stamps_keeps_three_turns_then_purges(tmp_path: Path) -> None:
    """A retired rule survives turns T+1, T+2, T+3 and is purged at T+4; counter stays untouched."""
    assert TOMBSTONE_TTL_TURNS == 3
    staging = tmp_path / "ttl"
    mutate_rules(str(staging), action="add", text="保留规则", user_turn=1)
    mutate_rules(str(staging), action="add", text="待删规则", user_turn=2)
    mutate_rules(str(staging), action="retire", rule_id="R2", reason="不再需要")

    assert sweep_tombstones(str(staging), 11) == {"stamped": ["R2"], "purged": []}
    assert sweep_tombstones(str(staging), 12) == {"stamped": [], "purged": []}
    assert sweep_tombstones(str(staging), 13) == {"stamped": [], "purged": []}
    assert "R2" in _rules_md(staging)
    assert "待删规则" in _rules_md(staging)

    assert sweep_tombstones(str(staging), 14) == {"stamped": [], "purged": ["R2"]}
    data = _rules_json(staging)
    assert data["counter"] == 2
    assert [r["id"] for r in data["rules"]] == ["R1"]
    assert "（无已废弃规则）" in _rules_md(staging)

    # Purged text can be added again cleanly without RULE_TOMBSTONE_CONFLICT.
    re_added = mutate_rules(str(staging), action="add", text="待删规则", user_turn=15)
    assert re_added["ok"] is True
    assert re_added["rule"]["id"] == "R3"


def test_sweep_revive_and_retire_again_gets_fresh_stamp(tmp_path: Path) -> None:
    """Revive -> retire updates `retired_at`, so the next sweep re-stamps rather than purging."""
    staging = tmp_path / "revive"
    mutate_rules(str(staging), action="add", text="反复规则", user_turn=1)
    mutate_rules(str(staging), action="retire", rule_id="R1", reason="第一次废除")
    assert sweep_tombstones(str(staging), 5) == {"stamped": ["R1"], "purged": []}

    mutate_rules(str(staging), action="revive", rule_id="R1")
    mutate_rules(str(staging), action="retire", rule_id="R1", reason="第二次废除")
    # Ensure distinct retired_at even if clock resolution were coarse.
    data = _rules_json(staging)
    data["rules"][0]["retired_at"] = "2099-01-01T00:00:00+00:00"
    (staging / "game" / "rules.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    assert sweep_tombstones(str(staging), 9) == {"stamped": ["R1"], "purged": []}
    assert sweep_tombstones(str(staging), 11) == {"stamped": [], "purged": []}
    assert sweep_tombstones(str(staging), 12) == {"stamped": [], "purged": ["R1"]}


def test_sweep_restamps_future_stamp_turn(tmp_path: Path) -> None:
    """A stamp with turn > current_turn is treated as invalid and re-stamped to current_turn."""
    staging = tmp_path / "future"
    mutate_rules(str(staging), action="add", text="规则A", user_turn=1)
    mutate_rules(str(staging), action="retire", rule_id="R1", reason="测试")
    data = _rules_json(staging)
    data["rules"][0]["tomb_since"] = {"turn": 999, "retired_at": data["rules"][0]["retired_at"]}
    (staging / "game" / "rules.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    assert sweep_tombstones(str(staging), 10) == {"stamped": ["R1"], "purged": []}
    assert _rules_json(staging)["rules"][0]["tomb_since"]["turn"] == 10
    assert sweep_tombstones(str(staging), 12) == {"stamped": [], "purged": []}
    assert sweep_tombstones(str(staging), 13) == {"stamped": [], "purged": ["R1"]}


def test_sweep_legacy_tombstone_without_stamp_or_retired_at(tmp_path: Path) -> None:
    """Legacy tombstones missing `tomb_since` (and even `retired_at`) get 3 full turns then purge."""
    staging = tmp_path / "legacy"
    (staging / "game").mkdir(parents=True)
    (staging / "context").mkdir(parents=True)
    data = {
        "counter": 1,
        "rules": [{"id": "R1", "version": 1, "scope": "global", "status": "retired", "text": "旧墓碑"}],
    }
    (staging / "game" / "rules.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (staging / "context" / "50-rules.md").write_text(render_rules_markdown(str(staging), data), encoding="utf-8")

    assert sweep_tombstones(str(staging), 20) == {"stamped": ["R1"], "purged": []}
    assert sweep_tombstones(str(staging), 21) == {"stamped": [], "purged": []}
    assert sweep_tombstones(str(staging), 22) == {"stamped": [], "purged": []}
    assert "旧墓碑" in _rules_md(staging)
    assert sweep_tombstones(str(staging), 23) == {"stamped": [], "purged": ["R1"]}
    assert _rules_json(staging)["rules"] == []


def test_sweep_removes_stale_stamp_from_active_rule(tmp_path: Path) -> None:
    """A non-retired rule carrying a leftover `tomb_since` has it removed cleanly."""
    staging = tmp_path / "stale"
    mutate_rules(str(staging), action="add", text="生效规则", user_turn=1)
    data = _rules_json(staging)
    data["rules"][0]["tomb_since"] = {"turn": 1, "retired_at": "2026-01-01T00:00:00+00:00"}
    (staging / "game" / "rules.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    assert sweep_tombstones(str(staging), 5) == {"stamped": [], "purged": []}
    cleaned = _rules_json(staging)["rules"][0]
    assert cleaned["status"] == "active"
    assert "tomb_since" not in cleaned
