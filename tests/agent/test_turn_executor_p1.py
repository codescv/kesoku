"""P1-2 regression tests: same-turn frozen `<instructions>` / `<context>` prefix of the wrapped user message.

R1 of a user turn renders preferences.md, context/*.md (incl. 50-rules.md), state snapshot and mode_prefs; R2..RN reuse
that rendering byte-for-byte (implicit prefix cache) while still re-reading context files for memory policy
resolution, so a mid-turn `isolated` / `confirm_only` context file is enforced immediately.
"""

import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from kesoku.agent.turn_executor import TurnExecutor
from kesoku.config import KesokuConfig, WorkspaceConfig
from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.context import KesokuContext
from kesoku.db import DatabaseManager, Message
from kesoku.gateway.gateway import Gateway

SID = "sessp1"


def _msg(role: MessageRole, content: str, ts: float, msg_id: str, mtype: MessageType = MessageType.TEXT,
         metadata: dict[str, Any] | None = None) -> Message:
    return Message(
        id=msg_id,
        session_id=SID,
        chatbot_id="cli",
        channel_id="ch1",
        sender="u1" if role == MessageRole.USER else "Kesoku",
        role=role,
        type=mtype,
        content=content,
        status=MessageStatus.RESPONDED,
        timestamp=ts,
        metadata=metadata or {},
    )


async def _executor(tmp_path: Path) -> TurnExecutor:
    """Real DB/gateway executor bound to role_a (with preferences.md) and a staging dir with rules + context."""
    db_path = str(tmp_path / "k.db")
    DatabaseManager(db_path).init_tables()
    roles_dir = tmp_path / "roles"
    (roles_dir / "role_a").mkdir(parents=True)
    (roles_dir / "role_a" / "preferences.md").write_text("PREFS_V1", encoding="utf-8")
    cfg = KesokuConfig(
        workspace=WorkspaceConfig(db_path=db_path, roles_dir=str(roles_dir), sessions_dir=str(tmp_path / "sessions"))
    )
    cfg.agent_working_dir = str(tmp_path)
    cfg.agent.auto_context_search = False
    gw = Gateway(context=KesokuContext(config=cfg))
    await gw.db.set_channel_role("cli", "ch1", "role_a")
    await gw.create_session(SID, title="p1", role=None)
    await gw.db.set_active_session_for_channel("cli", "ch1", SID)
    staging = _staging(tmp_path)
    (staging / "context").mkdir(parents=True)
    (staging / "context" / "50-rules.md").write_text("RULES_V1", encoding="utf-8")
    (staging / "context" / "scene.md").write_text("SCENE_V1", encoding="utf-8")
    return TurnExecutor(SID, gw, MagicMock(), MagicMock(), context=KesokuContext(config=cfg))


def _staging(tmp_path: Path) -> Path:
    return tmp_path / "staging"


class _Turn:
    """Message timeline of one user turn; `round(n)` returns the raw history seen by round n (fresh list)."""

    def __init__(self, user_id: str = "u_cur", base: float | None = None, metadata: dict[str, Any] | None = None):
        now = base if base is not None else time.time()
        self.prev = [
            _msg(MessageRole.USER, "earlier question", now - 3600, "u_prev"),
            _msg(MessageRole.ASSISTANT, "earlier answer", now - 3590, "a_prev"),
        ]
        self.user = _msg(MessageRole.USER, "current question", now, user_id, metadata=metadata)
        self.now = now

    def round(self, n: int) -> list[Message]:
        extra: list[Message] = []
        for r in range(1, n):
            extra.append(
                _msg(MessageRole.TOOL, "Calling tool", self.now + r * 2, f"{self.user.id}_call{r}",
                     MessageType.TOOL_CALL, {"tool_name": "run_shell_command", "tool_arguments": {"command": "ls"}})
            )
            extra.append(
                _msg(MessageRole.TOOL, "ok", self.now + r * 2 + 1, f"{self.user.id}_res{r}", MessageType.TOOL_RESULT,
                     {"tool_name": "run_shell_command", "tool_result": "ok"})
            )
        return [*self.prev, self.user.model_copy(), *extra]


async def _inject(ex: TurnExecutor, tmp_path: Path, history: list[Message]) -> str:
    user = next(m for m in history if m.role == MessageRole.USER and m.id.startswith("u_cur"))
    out = await ex._inject_context_and_trigger_consolidation(
        history, user, MagicMock(), session_staging_dir=str(_staging(tmp_path))
    )
    assert out is not None
    return out.content


async def test_frozen_context_prefix_byte_identical_across_rounds(tmp_path: Path) -> None:
    """context/*.md (incl. 50-rules.md) / preferences.md edits mid-turn do not change R2/R3; next turn picks them up."""
    ex = await _executor(tmp_path)
    turn = _Turn(metadata={"mode_prefs": {"tone": "dark"}})
    staging = _staging(tmp_path)

    r1 = await _inject(ex, tmp_path, turn.round(1))
    for marker in ("PREFS_V1", "RULES_V1", "SCENE_V1", '"tone":"dark"'):
        assert marker in r1

    (staging / "context" / "50-rules.md").write_text("RULES_V2", encoding="utf-8")
    (staging / "context" / "scene.md").write_text("SCENE_V2", encoding="utf-8")
    (staging / "context" / "new_block.md").write_text("NEW_BLOCK", encoding="utf-8")
    (tmp_path / "roles" / "role_a" / "preferences.md").write_text("PREFS_V2", encoding="utf-8")
    r2 = await _inject(ex, tmp_path, turn.round(2))
    (staging / "context" / "50-rules.md").unlink()
    r3 = await _inject(ex, tmp_path, turn.round(3))
    assert r1 == r2 == r3

    # Next user turn (turn start resets `_TurnState`) renders the fresh files.
    ex._reset_turn_state()
    nxt = await _inject(ex, tmp_path, _Turn(user_id="u_cur_next").round(1))
    assert "PREFS_V2" in nxt and "SCENE_V2" in nxt and "NEW_BLOCK" in nxt
    assert "RULES_V" not in nxt and "PREFS_V1" not in nxt


async def test_frozen_context_prefix_freezes_bootstrap_guidelines(tmp_path: Path) -> None:
    """An idle-bootstrap R1 keeps its sync guidelines on R2+ even though newer tool messages end the idle gap."""
    ex = await _executor(tmp_path)
    turn = _Turn()
    for m in (*turn.prev, turn.user):
        await ex.context.db.save_message(m)
    assert await ex.context.db.get_session_turns_count(SID) > 1

    r1 = await _inject(ex, tmp_path, turn.round(1))
    assert 'type="sync_guidelines"' in r1
    r2 = await _inject(ex, tmp_path, turn.round(2))
    assert r2 == r1


async def test_frozen_context_prefix_reset_on_pivot_and_key_change(tmp_path: Path) -> None:
    """`_reset_turn_state()` (turn start / pivot) clears the frozen prefix; a different user message re-renders."""
    ex = await _executor(tmp_path)
    staging = _staging(tmp_path)
    turn = _Turn()
    await _inject(ex, tmp_path, turn.round(1))
    assert ex._frozen_context_prefix is not None

    ex._reset_turn_state()
    assert ex._frozen_context_prefix is None

    (staging / "context" / "scene.md").write_text("SCENE_PIVOT", encoding="utf-8")
    pivot = _Turn(user_id="u_cur_pivot")
    assert "SCENE_PIVOT" in await _inject(ex, tmp_path, pivot.round(1))

    # Defensive key check: even without a reset, a different user message never reuses a stale prefix.
    (staging / "context" / "scene.md").write_text("SCENE_OTHER", encoding="utf-8")
    other = _Turn(user_id="u_cur_other")
    assert "SCENE_OTHER" in await _inject(ex, tmp_path, other.round(1))


async def test_mid_turn_memory_policy_still_enforced_with_frozen_prefix(tmp_path: Path) -> None:
    """A context file created mid-turn with `memory_policy: isolated` tightens the turn policy on R2 (persisted),
    without changing the frozen rendered prefix, and the policy never relaxes within the turn."""
    ex = await _executor(tmp_path)
    staging = _staging(tmp_path)
    turn = _Turn()

    r1 = await _inject(ex, tmp_path, turn.round(1))
    assert ex._turn_context_policy == "full"

    secret = "---\nmemory_policy: confirm_only\n---\nSECRET_BODY"
    (staging / "context" / "secret.md").write_text(secret, encoding="utf-8")
    h2 = turn.round(2)
    r2 = await _inject(ex, tmp_path, h2)
    assert r2 == r1 and "SECRET_BODY" not in r2
    assert ex._turn_context_policy == "confirm_only"

    # Policy-only file (empty body after frontmatter) is still honoured.
    (staging / "context" / "zz_lock.md").write_text("---\nmemory_policy: isolated\n---\n", encoding="utf-8")
    h3 = turn.round(3)
    r3 = await _inject(ex, tmp_path, h3)
    assert r3 == r1
    assert ex._turn_context_policy == "isolated"
    user3 = next(m for m in h3 if m.id == "u_cur")
    assert user3.metadata.get("context_policy") == "isolated"

    # Removing the files mid-turn never relaxes the turn policy (most restrictive wins).
    (staging / "context" / "secret.md").unlink()
    (staging / "context" / "zz_lock.md").unlink()
    r4 = await _inject(ex, tmp_path, turn.round(4))
    assert r4 == r1
    assert ex._turn_context_policy == "isolated"


async def test_frozen_user_clock_attrs_survive_mid_turn_clock_file_rewrite(tmp_path: Path) -> None:
    """A tool rewriting user_clock_file mid-turn does not change R2's `<current_message>` clock attributes."""
    import json

    ex = await _executor(tmp_path)
    ex.context.config.agent.user_clock_file = "user/clock.json"
    clock = tmp_path / "user" / "clock.json"
    clock.parent.mkdir(parents=True)
    clock.write_text(json.dumps({"tz": "Asia/Kolkata", "place": "新德里"}), encoding="utf-8")
    turn = _Turn()

    r1 = await _inject(ex, tmp_path, turn.round(1))
    assert 'user_timezone="Asia/Kolkata"' in r1 and 'user_place="新德里"' in r1
    clock.write_text(json.dumps({"tz": "Asia/Tokyo", "place": "东京"}), encoding="utf-8")
    assert await _inject(ex, tmp_path, turn.round(2)) == r1
    clock.unlink()
    assert await _inject(ex, tmp_path, turn.round(3)) == r1

    # Next turn renders the new clock.
    clock.write_text(json.dumps({"tz": "Asia/Tokyo", "place": "东京"}), encoding="utf-8")
    ex._reset_turn_state()
    nxt = await _inject(ex, tmp_path, _Turn(user_id="u_cur_next").round(1))
    assert 'user_timezone="Asia/Tokyo"' in nxt


async def test_frozen_user_clock_absent_stays_absent(tmp_path: Path) -> None:
    """No clock on R1 freezes the empty attrs: a clock file created mid-turn does not appear on R2."""
    import json

    ex = await _executor(tmp_path)
    ex.context.config.agent.user_clock_file = "user/clock.json"
    turn = _Turn()
    r1 = await _inject(ex, tmp_path, turn.round(1))
    assert "user_timezone=" not in r1
    clock = tmp_path / "user" / "clock.json"
    clock.parent.mkdir(parents=True)
    clock.write_text(json.dumps({"tz": "Asia/Tokyo"}), encoding="utf-8")
    assert await _inject(ex, tmp_path, turn.round(2)) == r1


async def test_mid_turn_policy_persisted_to_sqlite_and_ignore_globs_refreshed_on_pivot(tmp_path: Path) -> None:
    """Mid-turn `isolated` policy persists into SQLite on R2 while prefix stays frozen; pivot refreshes globs/prefs."""
    ex = await _executor(tmp_path)
    staging = _staging(tmp_path)
    turn = _Turn(metadata={"ignore_context_globs": ["scene*"], "mode_prefs": {"style": "v1"}})
    await ex.context.db.save_message(turn.user)

    r1 = await _inject(ex, tmp_path, turn.round(1))
    assert "SCENE_V1" not in r1 and '"style":"v1"' in r1
    assert ex._turn_context_policy == "full"

    # Mid-turn creation of an isolated policy-only file persists to SQLite without changing R2's wrapped prefix.
    (staging / "context" / "lock.md").write_text("---\nmemory_policy: isolated\n---\n", encoding="utf-8")
    r2 = await _inject(ex, tmp_path, turn.round(2))
    assert r2 == r1
    assert ex._turn_context_policy == "isolated"
    persisted = await ex.context.db.get_session_history(SID, limit=0)
    persisted_user = next(m for m in persisted if m.id == turn.user.id)
    assert persisted_user.metadata.get("context_policy") == "isolated"

    # On pivot, _reset_turn_state() clears the frozen prefix so new ignore_context_globs & mode_prefs take effect.
    ex._reset_turn_state()
    pivot = _Turn(user_id="u_cur_pivot2", metadata={"ignore_context_globs": [], "mode_prefs": {"style": "v2"}})
    r_pivot = await _inject(ex, tmp_path, pivot.round(1))
    assert "SCENE_V1" in r_pivot and '"style":"v2"' in r_pivot and '"style":"v1"' not in r_pivot
