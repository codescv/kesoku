"""Fictional clock isolation (`clock_policy`): a mode can declare `clock_policy: fictional` in a `context/*.md`
frontmatter so real-world clock prompts and timestamps are withheld from the model at the source.

Covers frontmatter parsing, `<!-- clock_prompt -->` marker filtering, `build_sys_prompt`, per-turn system prompt
re-rendering on policy transitions, `<current_message>` / `<history_message>` rendering, the compressor prompts and
the post-turn explicit cache warm-up parity with the next turn.
"""

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import kesoku.config
from kesoku.agent.compressor import HistoryCompressor, discard_session_compaction_state
from kesoku.agent.context_dir import (
    ContextEntry,
    collect_context_entries,
    collect_context_entries_sync,
    filter_clock_prompt_blocks,
    resolve_clock_policy,
)
from kesoku.agent.history import build_history, prepare_history_for_llm
from kesoku.agent.llm import BaseLLM
from kesoku.agent.prompt import apply_clock_policy_to_system_prompt, build_sys_prompt
from kesoku.agent.turn_executor import ExplicitCacheEntry, TurnExecutor
from kesoku.config import KesokuConfig, WorkspaceConfig
from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.context import KesokuContext
from kesoku.db import DatabaseManager, Message, Session, SummaryNode
from kesoku.gateway.gateway import Gateway

SID = "sessclk"
FICTIONAL_FM = "---\nclock_policy: fictional\n---\n"
REALTIME_FM = "---\nclock_policy: realtime\n---\n"

WORKSPACE_MD = (
    "# Workspace\n"
    "General rules.\n"
    "\n"
    "<!-- clock_prompt -->\n"
    "# Time & Location\n"
    "- Use `user_local_time` from `<current_message>` for the user's local time.\n"
    "<!-- /clock_prompt -->\n"
    "\n"
    "# Other\n"
    "More rules.\n"
)
WORKSPACE_REALTIME = (
    "# Workspace\nGeneral rules.\n\n# Time & Location\n"
    "- Use `user_local_time` from `<current_message>` for the user's local time.\n\n# Other\nMore rules."
)
WORKSPACE_FICTIONAL = "# Workspace\nGeneral rules.\n\n# Other\nMore rules."
PREFS_MD = (
    "- 称呼用户为主人。\n"
    "<!-- clock_prompt -->\n"
    "- **物理时间与时差**: 以 `user_local_time` 为准。\n"
    "<!-- /clock_prompt -->\n"
    "- 回复简短。\n"
)


# --------------------------------------------------------------------------------------------------------------------
# context_dir: frontmatter parsing, resolution, marker filtering
# --------------------------------------------------------------------------------------------------------------------


def _write_context(staging: Path, files: dict[str, str]) -> None:
    ctx = staging / "context"
    ctx.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (ctx / name).write_text(body, encoding="utf-8")


async def test_collect_context_entries_parses_clock_policy(tmp_path: Path) -> None:
    _write_context(
        tmp_path,
        {
            "10-game-quest.md": FICTIONAL_FM + "GAME BODY",
            "20-scene.md": "---\nclock_policy: FICTIONAL\nmemory_policy: full\n---\nSCENE",
            "30-bogus.md": "---\nclock_policy: lunar\n---\nBOGUS",
            "40-plain.md": "PLAIN",
        },
    )
    for entries in (
        await collect_context_entries(str(tmp_path)),
        collect_context_entries_sync(str(tmp_path)),
    ):
        by_name = {e.name: e for e in entries}
        assert by_name["game-quest"].clock_policy == "fictional"
        assert by_name["game-quest"].content == "GAME BODY"
        assert by_name["scene"].clock_policy == "fictional"
        assert by_name["scene"].memory_policy == "full"
        assert by_name["bogus"].clock_policy is None  # unknown values are ignored
        assert by_name["plain"].clock_policy is None
        assert resolve_clock_policy(entries) == "fictional"


async def test_policy_only_clock_entry_kept_only_with_include_policy_only(tmp_path: Path) -> None:
    _write_context(tmp_path, {"20-scene.md": FICTIONAL_FM})
    assert await collect_context_entries(str(tmp_path)) == []
    assert collect_context_entries_sync(str(tmp_path)) == []
    for entries in (
        await collect_context_entries(str(tmp_path), include_policy_only=True),
        collect_context_entries_sync(str(tmp_path), include_policy_only=True),
    ):
        assert entries == [ContextEntry("scene", "", clock_policy="fictional")]
        assert resolve_clock_policy(entries) == "fictional"


def test_resolve_clock_policy_last_declared_wins_default_realtime() -> None:
    assert resolve_clock_policy([]) == "realtime"
    assert resolve_clock_policy([ContextEntry("a", "x")]) == "realtime"
    entries = [
        ContextEntry("game-quest", "x", clock_policy="fictional"),
        ContextEntry("game-dating", "x", clock_policy="realtime"),
        ContextEntry("notes-like", "x"),
    ]
    assert resolve_clock_policy(entries) == "realtime"
    entries.append(ContextEntry("scene", "", clock_policy="fictional"))
    assert resolve_clock_policy(entries) == "fictional"


def test_filter_clock_prompt_blocks_fictional_removes_block_and_collapses_blank_lines() -> None:
    out = filter_clock_prompt_blocks(WORKSPACE_MD, "fictional")
    assert out == WORKSPACE_FICTIONAL + "\n"
    assert "clock_prompt" not in out and "Time & Location" not in out
    assert "\n\n\n" not in out


def test_filter_clock_prompt_blocks_realtime_strips_only_markers() -> None:
    out = filter_clock_prompt_blocks(WORKSPACE_MD, "realtime")
    assert out == WORKSPACE_REALTIME + "\n"
    assert "<!--" not in out and "-->" not in out
    assert filter_clock_prompt_blocks(WORKSPACE_MD, None) == out


def test_filter_clock_prompt_blocks_no_markers_is_identity() -> None:
    text = "line\n\n\n\nmore  \n"
    assert filter_clock_prompt_blocks(text, "fictional") is text
    assert filter_clock_prompt_blocks(text, "realtime") is text
    assert filter_clock_prompt_blocks("", "fictional") == ""


def test_filter_clock_prompt_blocks_case_and_whitespace_tolerant() -> None:
    text = "- a\n  <!--  CLOCK_PROMPT -->\n- clock bullet\n  <!-- / Clock_Prompt  -->\n- c"
    assert filter_clock_prompt_blocks(text, "fictional") == "- a\n- c"
    assert filter_clock_prompt_blocks(text, "realtime") == "- a\n- clock bullet\n- c"


def test_filter_clock_prompt_blocks_inline_bullet_block() -> None:
    text = "- a\n- <!-- clock_prompt -->**物理时间**: x<!-- /clock_prompt -->\n- c"
    assert filter_clock_prompt_blocks(text, "fictional") == "- a\n- c"
    assert filter_clock_prompt_blocks(text, "realtime") == "- a\n- **物理时间**: x\n- c"


def test_filter_clock_prompt_blocks_multiple_blocks_never_swallow_text_between() -> None:
    text = (
        "<!-- clock_prompt -->A<!-- /clock_prompt --> keep\nmid\n"
        "<!-- clock_prompt -->\nB\n<!-- /clock_prompt -->\nend"
    )
    fictional = filter_clock_prompt_blocks(text, "fictional")
    assert "keep" in fictional and "mid" in fictional and "end" in fictional
    assert "A" not in fictional and "B" not in fictional
    assert filter_clock_prompt_blocks(text, "realtime") == "A keep\nmid\nB\nend"


def test_filter_clock_prompt_blocks_whole_text_block_and_stray_marker() -> None:
    text = "<!-- clock_prompt -->\nonly clock\n<!-- /clock_prompt -->"
    assert filter_clock_prompt_blocks(text, "fictional") == ""
    assert filter_clock_prompt_blocks(text, "realtime") == "only clock"
    # An unclosed marker never leaks an HTML comment to the model.
    stray = "x\n<!-- clock_prompt -->\ny"
    assert filter_clock_prompt_blocks(stray, "fictional") == "x\ny"
    assert filter_clock_prompt_blocks(stray, "realtime") == "x\ny"


# --------------------------------------------------------------------------------------------------------------------
# prompt.py: build_sys_prompt + per-turn re-rendering
# --------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def awd_cfg(tmp_path: Path) -> Iterator[KesokuConfig]:
    """Global config with an AWD holding a marked `user_prompts` file and a role intro with a marked region."""
    awd = tmp_path / "awd"
    (awd / "instructions").mkdir(parents=True)
    (awd / "instructions" / "Workspace.md").write_text(WORKSPACE_MD, encoding="utf-8")
    (awd / "roles" / "role_a").mkdir(parents=True)
    (awd / "roles" / "role_a" / "intro.md").write_text(
        "I am A.\n<!-- clock_prompt -->\nI track the user's real clock.\n<!-- /clock_prompt -->\nBye.",
        encoding="utf-8",
    )
    (awd / "roles" / "role_a" / "preferences.md").write_text(PREFS_MD, encoding="utf-8")
    db_path = str(tmp_path / "k.db")
    DatabaseManager(db_path).init_tables()
    cfg = KesokuConfig(
        workspace=WorkspaceConfig(
            db_path=db_path, roles_dir=str(awd / "roles"), sessions_dir=str(tmp_path / "sessions")
        )
    )
    cfg.agent_working_dir = str(awd)
    cfg.agent.user_prompts = ["instructions/Workspace.md"]
    cfg.agent.auto_context_search = False
    original = kesoku.config._global_config
    kesoku.config._global_config = cfg
    try:
        yield cfg
    finally:
        kesoku.config._global_config = original


def _session_staging(cfg: KesokuConfig, session: Session) -> Path:
    return Path(cfg.workspace.sessions_dir) / session.workspace_name


def test_build_sys_prompt_explicit_clock_policy(awd_cfg: KesokuConfig) -> None:
    realtime = build_sys_prompt(role="role_a", clock_policy="realtime")
    fictional = build_sys_prompt(role="role_a", clock_policy="fictional")
    for prompt in (realtime, fictional):
        assert "<!--" not in prompt and "clock_prompt" not in prompt
        assert "I am A.\n" in prompt and "Bye." in prompt
    assert f"=== BEGIN Workspace.md ===\n{WORKSPACE_REALTIME}\n\n=== END Workspace.md ===" in realtime
    assert "I track the user's real clock." in realtime
    assert f"=== BEGIN Workspace.md ===\n{WORKSPACE_FICTIONAL}\n\n=== END Workspace.md ===" in fictional
    assert "Time & Location" not in fictional and "real clock" not in fictional
    # No session: defaults to realtime.
    assert build_sys_prompt(role="role_a") == realtime


def test_build_sys_prompt_resolves_clock_policy_from_session_staging(awd_cfg: KesokuConfig) -> None:
    session = Session(id=SID, title="t", role_name="role_a")
    realtime = build_sys_prompt(session=session, role="role_a")
    assert "Time & Location" in realtime
    _write_context(_session_staging(awd_cfg, session), {"20-scene.md": FICTIONAL_FM})
    fictional = build_sys_prompt(session=session, role="role_a")
    assert "Time & Location" not in fictional and "clock_prompt" not in fictional
    # Explicit argument overrides the staging directory.
    assert build_sys_prompt(session=session, role="role_a", clock_policy="realtime") == realtime


def test_apply_clock_policy_to_system_prompt_round_trips(awd_cfg: KesokuConfig) -> None:
    realtime = build_sys_prompt(role="role_a", clock_policy="realtime")
    fictional = build_sys_prompt(role="role_a", clock_policy="fictional")
    assert apply_clock_policy_to_system_prompt(realtime, "fictional", "role_a", awd_cfg) == fictional
    assert apply_clock_policy_to_system_prompt(fictional, "realtime", "role_a", awd_cfg) == realtime
    # Steady state is byte-identical.
    assert apply_clock_policy_to_system_prompt(realtime, "realtime", "role_a", awd_cfg) == realtime
    assert apply_clock_policy_to_system_prompt(fictional, "fictional", "role_a", awd_cfg) == fictional
    # A prompt stored with raw markers (built before marker support) is normalised too.
    raw = realtime.replace(WORKSPACE_REALTIME, WORKSPACE_MD.strip())
    assert "<!-- clock_prompt -->" in raw
    assert apply_clock_policy_to_system_prompt(raw, "fictional", "role_a", awd_cfg).count("Time & Location") == 0
    assert "clock_prompt" not in apply_clock_policy_to_system_prompt(raw, "realtime", "role_a", awd_cfg)
    # Unrelated / custom prompts are returned unchanged.
    assert apply_clock_policy_to_system_prompt("custom prompt", "fictional", "role_a", awd_cfg) == "custom prompt"
    assert apply_clock_policy_to_system_prompt(None, "fictional", "role_a", awd_cfg) is None


LEGACY_WORKSPACE_MD = (
    "# Workspace\n"
    "Old general rules.\n"
    "\n"
    "# Time & Location\n"
    "- Old wording: narrate by the user's local wall-clock.\n"
)


def _legacy_stored_prompt(awd_cfg: KesokuConfig, tmp_path: Path) -> str:
    """A system prompt stored before `Workspace.md` gained markers (older text, no markers at all)."""
    ws = tmp_path / "awd" / "instructions" / "Workspace.md"
    ws.write_text(LEGACY_WORKSPACE_MD, encoding="utf-8")
    try:
        return build_sys_prompt(role="role_a", clock_policy="realtime")
    finally:
        ws.write_text(WORKSPACE_MD, encoding="utf-8")


def test_apply_clock_policy_replaces_stale_pre_marker_stored_section(awd_cfg: KesokuConfig, tmp_path: Path) -> None:
    stored = _legacy_stored_prompt(awd_cfg, tmp_path)
    assert "Old wording" in stored and "clock_prompt" not in stored
    fictional = apply_clock_policy_to_system_prompt(stored, "fictional", "role_a", awd_cfg)
    assert "Old wording" not in fictional and "Time & Location" not in fictional
    assert f"=== BEGIN Workspace.md ===\n{WORKSPACE_FICTIONAL}\n\n=== END Workspace.md ===" in fictional
    assert fictional == build_sys_prompt(role="role_a", clock_policy="fictional")
    realtime = apply_clock_policy_to_system_prompt(stored, "realtime", "role_a", awd_cfg)
    assert "Old wording" not in realtime and "clock_prompt" not in realtime
    assert realtime == build_sys_prompt(role="role_a", clock_policy="realtime")
    # Idempotent / byte-identical across steady-state turns.
    assert apply_clock_policy_to_system_prompt(fictional, "fictional", "role_a", awd_cfg) == fictional
    assert apply_clock_policy_to_system_prompt(realtime, "realtime", "role_a", awd_cfg) == realtime


def test_apply_clock_policy_section_replacement_is_literal(awd_cfg: KesokuConfig, tmp_path: Path) -> None:
    """Backslashes / group references in the prompt file are inserted verbatim (no regex template expansion)."""
    content = "# W\\1 \\g<0> path C:\\tmp\n<!-- clock_prompt -->\nclock\n<!-- /clock_prompt -->\n"
    (tmp_path / "awd" / "instructions" / "Workspace.md").write_text(content, encoding="utf-8")
    stored = "head\n\n=== BEGIN Workspace.md ===\nold\n\n=== END Workspace.md ===\n\ntail"
    out = apply_clock_policy_to_system_prompt(stored, "fictional", None, awd_cfg)
    assert out == "head\n\n=== BEGIN Workspace.md ===\n# W\\1 \\g<0> path C:\\tmp\n\n=== END Workspace.md ===\n\ntail"


def test_apply_clock_policy_without_markers_is_identity(awd_cfg: KesokuConfig, tmp_path: Path) -> None:
    (tmp_path / "awd" / "instructions" / "Workspace.md").write_text("# Plain\nNo clock markers.", encoding="utf-8")
    (tmp_path / "awd" / "roles" / "role_a" / "intro.md").write_text("I am A.", encoding="utf-8")
    prompt = build_sys_prompt(role="role_a", clock_policy="fictional")
    assert prompt == build_sys_prompt(role="role_a", clock_policy="realtime")
    assert apply_clock_policy_to_system_prompt(prompt, "fictional", "role_a", awd_cfg) == prompt


# --------------------------------------------------------------------------------------------------------------------
# history.py
# --------------------------------------------------------------------------------------------------------------------


def _msg(
    role: MessageRole,
    content: str,
    ts: float,
    msg_id: str,
    mtype: MessageType = MessageType.TEXT,
    metadata: dict[str, Any] | None = None,
    status: MessageStatus = MessageStatus.RESPONDED,
) -> Message:
    return Message(
        id=msg_id,
        session_id=SID,
        chatbot_id="cli",
        channel_id="ch1",
        sender="u1" if role == MessageRole.USER else "Kesoku",
        role=role,
        type=mtype,
        content=content,
        status=status,
        timestamp=ts,
        metadata=metadata or {},
    )


def test_prepare_history_strip_timestamps() -> None:
    now = time.time()
    history = [
        _msg(MessageRole.USER, "q1", now - 100, "u1"),
        _msg(MessageRole.ASSISTANT, "a1", now - 90, "a1"),
        _msg(MessageRole.USER, "<current_message>\nq2\n</current_message>", now, "u2"),
    ]
    default = prepare_history_for_llm(history)
    assert default == prepare_history_for_llm(history, strip_timestamps=False)
    assert default[0].content.startswith('<history_message from="u1" time="')
    assert 'timezone="' in default[0].content
    stripped = prepare_history_for_llm(history, strip_timestamps=True)
    assert stripped[0].content == '<history_message from="u1">\nq1\n</history_message>'
    assert [m.content for m in stripped[1:]] == [m.content for m in default[1:]]


# --------------------------------------------------------------------------------------------------------------------
# compressor.py
# --------------------------------------------------------------------------------------------------------------------


def test_format_turn_and_recent_user_block_fictional() -> None:
    compressor = HistoryCompressor(MagicMock())
    ts = 1_700_000_000.0
    turn = [_msg(MessageRole.USER, "hello", ts, "u1"), _msg(MessageRole.ASSISTANT, "hi", ts + 5, "a1")]
    default = compressor.format_turn_for_summary(turn)
    assert default.startswith(f"[{HistoryCompressor.format_ts(ts)}] USER: hello")
    assert compressor.format_turn_for_summary(turn, fictional_clock=True) == "USER: hello\nASSISTANT: hi"

    for m in turn:
        m.summary_node_id = "n1"
    default_block = HistoryCompressor.build_recent_user_messages_block([turn], 5)
    assert default_block == HistoryCompressor.build_recent_user_messages_block([turn], 5, fictional_clock=False)
    assert "] hello" in default_block
    fictional_block = HistoryCompressor.build_recent_user_messages_block([turn], 5, fictional_clock=True)
    assert "\nhello\n</recent_user_messages>" in fictional_block
    assert "[20" not in fictional_block


class _CapturingLLM:
    """Records summarization prompts and returns a fixed JSON summary."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, prompt: str | None = None, **_: Any) -> Any:
        self.prompts.append(prompt or "")
        return MagicMock(content=json.dumps({"timeline": ["Phase 1: x"], "dead_ends": None}))

    def estimate_tokens_fallback(self, prompt: str = "") -> int:
        return len(prompt) // 4


@pytest.fixture(autouse=True)
def _isolate_compaction_links() -> Iterator[None]:
    """Module-level compaction link registry must not leak between tests sharing a worker."""
    discard_session_compaction_state(SID)
    yield
    discard_session_compaction_state(SID)


def _db_mock(roots: list[SummaryNode] | None = None) -> MagicMock:
    db = MagicMock()
    db.get_all_summary_nodes = AsyncMock(return_value=[])
    db.insert_summary_node = AsyncMock()
    db.update_messages_summary_node = AsyncMock()
    db.update_summary_node_parent = AsyncMock()
    db.get_root_summary_nodes = AsyncMock(return_value=roots or [])
    return db


async def test_summarize_chunk_prompt_fictional_vs_realtime() -> None:
    ts = 1_700_000_000.0
    chunk = [[_msg(MessageRole.USER, "attack the goblin", ts, "u1"), _msg(MessageRole.ASSISTANT, "ok", ts + 60, "a1")]]
    llm = _CapturingLLM()
    node = await HistoryCompressor(_db_mock())._summarize_chunk(SID, chunk, 100, llm, 2000)  # type: ignore[arg-type]
    real_prompt = llm.prompts[-1]
    assert "Use these exact calendar dates" in real_prompt
    assert HistoryCompressor.format_ts(ts) in real_prompt
    assert node.start_timestamp == ts

    chunk2 = [[_msg(MessageRole.USER, "attack the goblin", ts, "u2"), _msg(MessageRole.ASSISTANT, "ok", ts + 60, "a2")]]
    node2 = await HistoryCompressor(_db_mock())._summarize_chunk(  # type: ignore[arg-type]
        SID, chunk2, 100, llm, 2000, fictional_clock=True
    )
    fic_prompt = llm.prompts[-1]
    assert "fictional story" in fic_prompt
    assert "Phase 1:" in fic_prompt and "Phase 2:" in fic_prompt
    assert "calendar dates for all" not in fic_prompt
    assert HistoryCompressor.format_ts(ts) not in fic_prompt
    assert "[20" not in fic_prompt
    # Numeric DB timestamps are still recorded.
    assert node2.start_timestamp == ts and node2.end_timestamp == ts + 60


async def test_consolidate_prompt_fictional() -> None:
    ts = 1_700_000_000.0
    roots = [
        SummaryNode(
            id=f"n{i}",
            session_id=SID,
            level=0,
            summary=f"Timeline:\nPhase {i}",
            start_timestamp=ts + i * 100,
            end_timestamp=ts + i * 100 + 50,
            token_count=10,
            source_token_count=100,
            parent_id=None,
            created_at=ts,
        )
        for i in range(4)
    ]
    db = _db_mock()
    db.get_root_summary_nodes = AsyncMock(side_effect=[roots, []])
    llm = _CapturingLLM()
    await HistoryCompressor(db).consolidate_forest(SID, llm, 2, keep_recent=0, fictional_clock=True)  # type: ignore[arg-type]
    prompt = llm.prompts[0]
    assert "--- Summary 1 ---" in prompt and "(from " not in prompt
    assert "fictional story" in prompt and "Phase 1:" in prompt
    assert HistoryCompressor.format_ts(ts) not in prompt

    db2 = _db_mock()
    db2.get_root_summary_nodes = AsyncMock(side_effect=[roots, []])
    llm2 = _CapturingLLM()
    await HistoryCompressor(db2).consolidate_forest(SID, llm2, 2, keep_recent=0)  # type: ignore[arg-type]
    assert "(from " in llm2.prompts[0] and "Use these exact calendar dates" in llm2.prompts[0]


async def test_force_compact_session_passes_fictional_clock() -> None:
    ts = 1_700_000_000.0
    history: list[Message] = []
    for i in range(6):
        history.append(_msg(MessageRole.USER, f"q{i}", ts + i * 10, f"u{i}"))
        history.append(_msg(MessageRole.ASSISTANT, f"a{i}", ts + i * 10 + 1, f"a{i}"))
    cfg = KesokuConfig()
    cfg.agent.protect_front_turns = 0
    cfg.agent.protect_tail_turns = 1
    llm = _CapturingLLM()
    created = await HistoryCompressor(_db_mock()).force_compact_session(
        SID, history, llm, cfg, fictional_clock=True  # type: ignore[arg-type]
    )
    assert created >= 1
    assert all("fictional story" in p and HistoryCompressor.format_ts(ts) not in p for p in llm.prompts)


# --------------------------------------------------------------------------------------------------------------------
# turn_executor.py
# --------------------------------------------------------------------------------------------------------------------


async def _executor(awd_cfg: KesokuConfig) -> tuple[TurnExecutor, Gateway, Path]:
    gw = Gateway(context=KesokuContext(config=awd_cfg))
    await gw.db.set_channel_role("cli", "ch1", "role_a")
    sess = await gw.create_session(SID, title="clk", role="role_a")
    await gw.db.set_active_session_for_channel("cli", "ch1", SID)
    staging = _session_staging(awd_cfg, sess)
    (staging / "context").mkdir(parents=True, exist_ok=True)
    ex = TurnExecutor(SID, gw, MagicMock(), MagicMock(), context=gw.context)
    return ex, gw, staging


def _turn(now: float, user_id: str = "u_cur") -> list[Message]:
    return [
        _msg(MessageRole.USER, "earlier question", now - 3600, "u_prev"),
        _msg(MessageRole.ASSISTANT, "earlier answer", now - 3590, "a_prev"),
        _msg(MessageRole.USER, "current question", now, user_id),
    ]


async def _inject(ex: TurnExecutor, staging: Path, history: list[Message]) -> str:
    user = history[-1]
    out = await ex._inject_context_and_trigger_consolidation(
        history, user, MagicMock(), session_staging_dir=str(staging)
    )
    assert out is not None
    return out.content


async def test_current_message_realtime_keeps_clock_attrs(awd_cfg: KesokuConfig, tmp_path: Path) -> None:
    ex, _, staging = await _executor(awd_cfg)
    awd_cfg.agent.user_clock_file = "user/clock.json"
    clock = tmp_path / "awd" / "user" / "clock.json"
    clock.parent.mkdir(parents=True)
    clock.write_text(json.dumps({"tz": "Asia/Tokyo", "place": "东京"}), encoding="utf-8")
    _write_context(staging, {"20-scene.md": REALTIME_FM + "SCENE"})
    content = await _inject(ex, staging, _turn(time.time()))
    assert '<current_message from="u1" time="' in content
    assert 'user_timezone="Asia/Tokyo"' in content and 'user_place="东京"' in content
    assert "since_prev_user_msg=" in content
    assert "物理时间与时差" in content and "clock_prompt" not in content
    assert ex._frozen_context_prefix is not None and ex._frozen_context_prefix.clock_policy == "realtime"


async def test_current_message_fictional_omits_all_clock_attrs(awd_cfg: KesokuConfig, tmp_path: Path) -> None:
    ex, _, staging = await _executor(awd_cfg)
    awd_cfg.agent.user_clock_file = "user/clock.json"
    clock = tmp_path / "awd" / "user" / "clock.json"
    clock.parent.mkdir(parents=True)
    clock.write_text(json.dumps({"tz": "Asia/Tokyo", "place": "东京"}), encoding="utf-8")
    _write_context(staging, {"10-game-x.md": FICTIONAL_FM + "GAME", "20-scene.md": FICTIONAL_FM + "SCENE"})
    content = await _inject(ex, staging, _turn(time.time()))
    assert '<current_message from="u1">\ncurrent question\n</current_message>' in content
    for attr in ("time=", "timezone=", "user_local_time=", "user_timezone=", "user_place=", "since_prev_user_msg="):
        assert attr not in content
    # preferences.md clock block is dropped; the rest of <instructions> stays.
    assert "<instructions>\n- 称呼用户为主人。\n- 回复简短。\n</instructions>" in content
    assert "物理时间与时差" not in content and "clock_prompt" not in content
    assert ex._frozen_context_prefix is not None and ex._frozen_context_prefix.clock_policy == "fictional"


async def test_instructions_omitted_when_prefs_only_clock_block(awd_cfg: KesokuConfig, tmp_path: Path) -> None:
    ex, _, staging = await _executor(awd_cfg)
    (tmp_path / "awd" / "roles" / "role_a" / "preferences.md").write_text(
        "<!-- clock_prompt -->\n- clock only\n<!-- /clock_prompt -->\n", encoding="utf-8"
    )
    _write_context(staging, {"20-scene.md": FICTIONAL_FM})
    content = await _inject(ex, staging, _turn(time.time()))
    assert "<instructions>" not in content


async def test_clock_policy_frozen_within_turn_and_refreshed_next_turn(awd_cfg: KesokuConfig) -> None:
    """A mode switch mid-turn (e.g. a game starts in R1) never changes R2..RN; the next turn switches."""
    ex, _, staging = await _executor(awd_cfg)
    now = time.time()
    r1 = await _inject(ex, staging, _turn(now))
    assert 'time="' in r1
    _write_context(staging, {"20-scene.md": FICTIONAL_FM + "SCENE"})
    assert await _inject(ex, staging, _turn(now)) == r1
    assert ex._turn_clock_policy == "realtime"

    ex._reset_turn_state()
    nxt = await _inject(ex, staging, _turn(now + 10, "u_cur_next"))
    assert '<current_message from="u1">' in nxt
    assert ex._turn_clock_policy == "fictional"

    # Game stops: back to realtime on the following turn.
    (staging / "context" / "20-scene.md").write_text(REALTIME_FM + "SCENE", encoding="utf-8")
    ex._reset_turn_state()
    back = await _inject(ex, staging, _turn(now + 20, "u_cur_back"))
    assert 'time="' in back and ex._turn_clock_policy == "realtime"


async def test_turn_system_prompt_follows_clock_policy_transitions(awd_cfg: KesokuConfig) -> None:
    ex, gw, staging = await _executor(awd_cfg)
    stored = (await gw.db.get_session(SID)).system_prompt
    assert "Time & Location" in stored  # created while realtime
    user = _turn(time.time())[-1]

    # Realtime turn: stored prompt reused verbatim.
    assert await ex._system_prompt_for_clock_policy(stored, "realtime", user) == stored

    # Fictional turn: clock sections removed; memoized for R2..RN even if files change mid-turn.
    ex._reset_turn_state()
    fic = await ex._system_prompt_for_clock_policy(stored, "fictional", user)
    assert "Time & Location" not in fic and "real clock" not in fic
    assert fic == build_sys_prompt(session=await gw.db.get_session(SID), role="role_a", clock_policy="fictional")
    (Path(awd_cfg.agent_working_dir) / "instructions" / "Workspace.md").write_text("changed", encoding="utf-8")
    assert await ex._system_prompt_for_clock_policy(stored, "fictional", user) == fic
    (Path(awd_cfg.agent_working_dir) / "instructions" / "Workspace.md").write_text(WORKSPACE_MD, encoding="utf-8")

    # A session created while fictional regains its clock section once back to realtime.
    ex._reset_turn_state()
    assert await ex._system_prompt_for_clock_policy(fic, "realtime", user) == stored


async def test_resolve_turn_clock_policy_reads_once_per_turn(awd_cfg: KesokuConfig) -> None:
    ex, _, staging = await _executor(awd_cfg)
    assert await ex._resolve_turn_clock_policy(str(staging)) == "realtime"
    _write_context(staging, {"20-scene.md": FICTIONAL_FM})
    assert await ex._resolve_turn_clock_policy(str(staging)) == "realtime"
    assert await ex._read_clock_policy(str(staging)) == "fictional"
    ex._reset_turn_state()
    assert await ex._resolve_turn_clock_policy(str(staging)) == "fictional"


class _CacheLLM(BaseLLM):
    """Minimal explicit-cache capable LLM recording `create_cache` calls."""

    def __init__(self) -> None:
        self.model_name = "cache-model"
        self.created: list[dict[str, Any]] = []
        self.deleted: list[str] = []

    def supports_explicit_cache(self) -> bool:
        return True

    async def create_cache(self, contents: list[Message], system_prompt: str | None, tools: Any, **_: Any) -> str:
        self.created.append({"contents": list(contents), "system_prompt": system_prompt})
        return f"cache-{len(self.created)}"

    async def delete_cache(self, name: str) -> None:
        self.deleted.append(name)

    async def generate(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - unused
        raise NotImplementedError

    def estimate_tokens_fallback(self, prompt: str = "", **_: Any) -> int:  # pragma: no cover - unused
        return len(prompt) // 4


async def test_post_turn_cache_warmup_matches_next_fictional_turn(awd_cfg: KesokuConfig) -> None:
    """Turn 1 starts a fictional game during R1: the post-turn warm-up must already render the next turn's
    fictional system prompt and timestamp-free history, replacing a cache built for realtime."""
    ex, gw, staging = await _executor(awd_cfg)
    awd_cfg.gemini.context_caching = True
    awd_cfg.gemini.context_caching_mode = "explicit"
    awd_cfg.gemini.context_caching_threshold = 1
    now = time.time()
    t1_user = _msg(MessageRole.USER, "start the game", now - 50, "u_t1")
    for m in [*_turn(now - 100)[:2], t1_user, _msg(MessageRole.ASSISTANT, "game on", now - 40, "a_t1")]:
        await gw.db.save_message(m)

    llm = _CacheLLM()
    worker = MagicMock()
    stale = ExplicitCacheEntry(
        cache_name="old-realtime",
        model_name="cache-model",
        llm=llm,
        cached_messages_len=1,
        cached_est_tokens=1,
        created_at=now,
        expires_at=now + 3600,
        clock_policy="realtime",
    )
    worker.explicit_caches = {ex._turn_cache_key(llm): stale}
    worker.active_cache_name = "old-realtime"

    stored = (await gw.db.get_session(SID)).system_prompt
    turn1_prompt = await ex._system_prompt_for_clock_policy(stored, "realtime", t1_user)
    # The game started during turn 1.
    _write_context(staging, {"20-scene.md": FICTIONAL_FM + "SCENE"})

    await ex._manage_post_turn_explicit_cache(
        worker=worker,
        llm=llm,
        cfg=awd_cfg,
        current_msg=t1_user,
        system_prompt=turn1_prompt,
        tools_list=[],
        session_staging_dir=str(staging),
        compacted_post=False,
        used_explicit_cache_last_round=False,
        last_context_tokens=0,
        last_cached_tokens=0,
        last_generate_est_tokens=0,
    )
    assert llm.deleted == ["old-realtime"]
    assert len(llm.created) == 1
    created = llm.created[0]
    entry = worker.explicit_caches[ex._turn_cache_key(llm)]
    assert entry.clock_policy == "fictional" and entry.cache_name == "cache-1"
    assert "Time & Location" not in created["system_prompt"]
    for m in created["contents"]:
        assert 'time="' not in m.content and "timezone=" not in m.content

    # Next turn (turn 2), rendered the same way the turn loop does: the cached prefix must match byte-for-byte.
    t2_user = _msg(MessageRole.USER, "I attack", now, "u_t2", status=MessageStatus.PENDING_AGENT)
    await gw.db.save_message(t2_user)
    ex._reset_turn_state()
    clock_policy = await ex._resolve_turn_clock_policy(str(staging))
    assert clock_policy == "fictional"
    t2_prompt = await ex._system_prompt_for_clock_policy(stored, clock_policy, t2_user)
    assert t2_prompt == created["system_prompt"]
    raw = await build_history(gateway=gw, session_id=SID, heal_orphans=False, active_only=True)
    history = await ex._assemble_scaffold_history(raw, awd_cfg, t2_user, fictional_clock=True)
    await ex._inject_context_and_trigger_consolidation(history, t2_user, llm, session_staging_dir=str(staging))
    llm_history = prepare_history_for_llm(history, staging_dir=str(staging), strip_timestamps=True)
    n = entry.cached_messages_len
    assert len(llm_history) > n
    assert [(m.role, m.content) for m in llm_history[:n]] == [(m.role, m.content) for m in created["contents"]]


async def test_legacy_stored_prompt_post_turn_warmup_matches_next_turn(awd_cfg: KesokuConfig, tmp_path: Path) -> None:
    """A session whose stored prompt predates the marked `Workspace.md` still gets the fictional prompt on the next
    turn, and the post-turn warm-up caches exactly that prompt."""
    ex, gw, staging = await _executor(awd_cfg)
    legacy = _legacy_stored_prompt(awd_cfg, tmp_path)
    await gw.db.update_session_system_prompt(SID, legacy)
    awd_cfg.gemini.context_caching = True
    awd_cfg.gemini.context_caching_mode = "explicit"
    awd_cfg.gemini.context_caching_threshold = 1
    _write_context(staging, {"20-scene.md": FICTIONAL_FM + "SCENE"})
    now = time.time()
    t1_user = _msg(MessageRole.USER, "go", now - 50, "u_t1")
    for m in [*_turn(now - 100)[:2], t1_user, _msg(MessageRole.ASSISTANT, "ok", now - 40, "a_t1")]:
        await gw.db.save_message(m)

    stored = (await gw.db.get_session(SID)).system_prompt
    assert stored == legacy
    t1_prompt = await ex._system_prompt_for_clock_policy(stored, "fictional", t1_user)
    assert "Old wording" not in t1_prompt and "Time & Location" not in t1_prompt

    llm = _CacheLLM()
    worker = MagicMock()
    worker.explicit_caches = {}
    worker.active_cache_name = None
    await ex._manage_post_turn_explicit_cache(
        worker=worker,
        llm=llm,
        cfg=awd_cfg,
        current_msg=t1_user,
        system_prompt=t1_prompt,
        tools_list=[],
        session_staging_dir=str(staging),
        compacted_post=False,
        used_explicit_cache_last_round=False,
        last_context_tokens=0,
        last_cached_tokens=0,
        last_generate_est_tokens=0,
    )
    assert len(llm.created) == 1
    ex._reset_turn_state()
    t2_user = _msg(MessageRole.USER, "next", now, "u_t2")
    t2_policy = await ex._resolve_turn_clock_policy(str(staging))
    t2_prompt = await ex._system_prompt_for_clock_policy(stored, t2_policy, t2_user)
    assert t2_prompt == t1_prompt == llm.created[0]["system_prompt"]


async def test_post_turn_cache_keeps_matching_policy_entry(awd_cfg: KesokuConfig) -> None:
    """Steady state: an entry built for the current policy is not torn down by the clock-policy check."""
    ex, gw, staging = await _executor(awd_cfg)
    awd_cfg.gemini.context_caching = True
    awd_cfg.gemini.context_caching_mode = "explicit"
    awd_cfg.gemini.context_caching_threshold = 1
    _write_context(staging, {"20-scene.md": FICTIONAL_FM})
    now = time.time()
    t1_user = _msg(MessageRole.USER, "go", now - 50, "u_t1")
    for m in [*_turn(now - 100)[:2], t1_user, _msg(MessageRole.ASSISTANT, "ok", now - 40, "a_t1")]:
        await gw.db.save_message(m)
    llm = _CacheLLM()
    worker = MagicMock()
    keep = ExplicitCacheEntry(
        cache_name="keep",
        model_name="cache-model",
        llm=llm,
        cached_messages_len=1,
        cached_est_tokens=10**9,
        created_at=now,
        expires_at=now + 3600,
        clock_policy="fictional",
    )
    worker.explicit_caches = {ex._turn_cache_key(llm): keep}
    worker.active_cache_name = "keep"
    await ex._manage_post_turn_explicit_cache(
        worker=worker,
        llm=llm,
        cfg=awd_cfg,
        current_msg=t1_user,
        system_prompt="sys",
        tools_list=[],
        session_staging_dir=str(staging),
        compacted_post=False,
        used_explicit_cache_last_round=False,
        last_context_tokens=0,
        last_cached_tokens=0,
        last_generate_est_tokens=0,
    )
    assert llm.deleted == [] and llm.created == []
    assert worker.explicit_caches[ex._turn_cache_key(llm)] is keep


async def test_scaffold_recent_user_messages_fictional(awd_cfg: KesokuConfig) -> None:
    ex, gw, _ = await _executor(awd_cfg)
    now = time.time()
    node = SummaryNode(
        id="n1",
        session_id=SID,
        level=0,
        summary="Timeline:\nPhase 1: x",
        start_timestamp=now - 200,
        end_timestamp=now - 150,
        token_count=5,
        source_token_count=50,
        parent_id=None,
        created_at=now,
    )
    await gw.db.insert_summary_node(node)
    old_u = _msg(MessageRole.USER, "old ask", now - 200, "u_old")
    old_u.summary_node_id = "n1"
    old_a = _msg(MessageRole.ASSISTANT, "old reply", now - 190, "a_old")
    old_a.summary_node_id = "n1"
    cur = _msg(MessageRole.USER, "now", now, "u_now")
    awd_cfg.agent.protect_front_turns = 0
    fic = await ex._assemble_scaffold_history([old_u, old_a, cur], awd_cfg, cur, fictional_clock=True)
    real = await ex._assemble_scaffold_history([old_u, old_a, cur], awd_cfg, cur)
    fic_scaffold = next(m.content for m in fic if m.metadata.get("is_scaffold"))
    real_scaffold = next(m.content for m in real if m.metadata.get("is_scaffold"))
    assert "\nold ask\n</recent_user_messages>" in fic_scaffold
    assert "] old ask" in real_scaffold
