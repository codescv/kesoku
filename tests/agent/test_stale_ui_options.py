"""Unit and TurnExecutor tests for server-side repeated unpicked ```ui option constraints (D34)."""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

import kesoku.config
from kesoku.agent.compressor import SCAFFOLD_HEADER
from kesoku.agent.history import prepare_history_for_llm
from kesoku.agent.turn_executor import TurnExecutor, is_human_user_message, is_scaffold_message
from kesoku.config import AgentConfig, KesokuConfig, WorkspaceConfig
from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.context import KesokuContext
from kesoku.db import DatabaseManager, Message
from kesoku.gateway.gateway import Gateway
from kesoku.utils.ui_markup import (
    detect_repeated_unpicked_ui_options,
    extract_ui_option_entries,
    format_multi_selection,
    format_stale_ui_options_constraint,
    parse_ui_block_body,
)

SID = "sess_stale_ui"


def _ui_block(
    options: list[str] | list[dict[str, Any]],
    *,
    prompt: str = "Next step?",
    ui_type: str = "select",
) -> str:
    lines = ["```ui", f"type: {ui_type}", f"prompt: {prompt}", "options:"]
    for opt in options:
        if isinstance(opt, str):
            lines.append(f"  - {opt}")
        else:
            first = True
            for k, v in opt.items():
                prefix = "  - " if first else "    "
                lines.append(f"{prefix}{k}: {v}")
                first = False
    lines.append("```")
    return "\n".join(lines)


def _msg(
    role: MessageRole,
    content: str,
    msg_id: str,
    *,
    sender: str | None = None,
    msg_type: MessageType = MessageType.TEXT,
    metadata: dict[str, Any] | None = None,
    ts: float = 1700000000.0,
) -> Message:
    default_sender = "user_1" if role == MessageRole.USER else "assistant"
    return Message(
        id=msg_id,
        session_id=SID,
        chatbot_id="app",
        channel_id=f"app:{SID}",
        sender=sender if sender is not None else default_sender,
        role=role,
        type=msg_type,
        content=content,
        timestamp=ts,
        status=MessageStatus.PROCESSED if role == MessageRole.USER else MessageStatus.DELIVERED,
        metadata=metadata or {},
    )


def test_agent_config_stale_ui_option_streak_bounds() -> None:
    """AgentConfig exposes stale_ui_option_streak with default 3 and [0, 20] bounds."""
    assert AgentConfig().stale_ui_option_streak == 3
    assert AgentConfig(stale_ui_option_streak=0).stale_ui_option_streak == 0
    assert AgentConfig(stale_ui_option_streak=20).stale_ui_option_streak == 20
    with pytest.raises(ValidationError):
        AgentConfig(stale_ui_option_streak=-1)
    with pytest.raises(ValidationError):
        AgentConfig(stale_ui_option_streak=21)


def test_sticky_option_field_parsing_in_ui_markup() -> None:
    """`sticky` is parsed across block YAML, flow YAML, and lenient fallback without polluting non-sticky options."""
    block_q = parse_ui_block_body(
        "type: select\nprompt: Menu\noptions:\n"
        "  - name: View status\n    sticky: true\n"
        "  - name: Check logs\n    sticky: false\n"
        "  - name: Invalid flag\n    sticky: maybe\n"
        "  - name: Plain item\n"
    )
    assert block_q is not None
    assert len(block_q.option_items) == 4
    assert block_q.option_items[0].get("sticky") == "true"
    assert block_q.option_items[1].get("sticky") == "false"
    assert "sticky" not in block_q.option_items[2]
    assert "sticky" not in block_q.option_items[3]

    flow_q = parse_ui_block_body(
        "type: select\nprompt: Menu\noptions:\n"
        "  - {name: View status, sticky: true}\n"
        "  - {name: Run check, subtitle: quick}\n"
    )
    assert flow_q is not None
    assert flow_q.option_items[0].get("sticky") == "true"
    assert "sticky" not in flow_q.option_items[1]

    # Lenient fallback (prompt contains unquoted `: ` and bracketed subtitle) still retains sticky.
    lenient_q = parse_ui_block_body(
        "type: select\nprompt: Step: pick one\noptions:\n"
        "  - name: Back to menu\n    subtitle: [always]\n    sticky: true\n"
    )
    assert lenient_q is not None
    assert lenient_q.option_items[0].get("sticky") == "true"

    entries = extract_ui_option_entries(
        "```ui\ntype: select\nprompt: Menu\noptions:\n"
        "  - name: View status\n    sticky: true\n"
        "  - name: Review report\n"
        "```"
    )
    assert [(e.label, e.sticky) for e in entries] == [("View status", True), ("Review report", False)]


def test_detect_stale_option_hits_threshold_across_3_turns() -> None:
    """Option unpicked across 2 turns is not reported; on turn 3 it hits min_streak=3; min_streak=0 disables."""
    history = [
        _msg(MessageRole.USER, "Start", "u0", ts=1.0),
        _msg(MessageRole.ASSISTANT, _ui_block(["Archive notes", "Draft email"]), "a1", ts=2.0),
        _msg(MessageRole.USER, "Draft email", "u1", ts=3.0),
        _msg(MessageRole.ASSISTANT, _ui_block(["Archive notes", "Review calendar"]), "a2", ts=4.0),
        _msg(MessageRole.USER, "Review calendar", "u2", ts=5.0),
    ]
    # Only 2 turns unpicked -> below threshold 3.
    assert detect_repeated_unpicked_ui_options(history, latest_user_idx=len(history) - 1, min_streak=3) == []
    assert detect_repeated_unpicked_ui_options(history, latest_user_idx=len(history) - 1, min_streak=2) == [
        ("Archive notes", 2)
    ]

    # 3rd turn unpicked -> hits threshold 3.
    history.extend(
        [
            _msg(MessageRole.ASSISTANT, _ui_block(["Archive notes", "Summarize inbox"]), "a3", ts=6.0),
            _msg(MessageRole.USER, "Summarize inbox", "u3", ts=7.0),
        ]
    )
    stale = detect_repeated_unpicked_ui_options(history, latest_user_idx=len(history) - 1, min_streak=3)
    assert stale == [("Archive notes", 3)]

    # Disabled when min_streak == 0.
    assert detect_repeated_unpicked_ui_options(history, latest_user_idx=len(history) - 1, min_streak=0) == []

    # Formatted constraint wraps XML tag and mentions option label + streak.
    block = format_stale_ui_options_constraint(stale)
    assert block.startswith("<ui_options_constraint>") and block.endswith("</ui_options_constraint>")
    assert "Archive notes" in block and "3" in block
    assert format_stale_ui_options_constraint([]) == ""


def test_consecutive_user_messages_do_not_double_count_streak() -> None:
    """B3: Consecutive human USER messages after one assistant reply form 1 turn group (no double count)."""
    history = [
        _msg(MessageRole.USER, "Begin", "u0", ts=1.0),
        _msg(MessageRole.ASSISTANT, _ui_block(["Clean temp files", "Check status"]), "a1", ts=2.0),
        # User sends 2 consecutive messages before the assistant replies again -> still 1 opportunity, NOT 2!
        _msg(MessageRole.USER, "Hold on a second", "u1a", ts=3.0),
        _msg(MessageRole.USER, "Check status", "u1b", ts=4.0),
        _msg(MessageRole.ASSISTANT, _ui_block(["Clean temp files", "Open report"]), "a2", ts=5.0),
        _msg(MessageRole.USER, "Open report", "u2", ts=6.0),
    ]
    # Only 2 assistant turns showed "Clean temp files", so streak is strictly 2 (never 3).
    assert detect_repeated_unpicked_ui_options(history, latest_user_idx=len(history) - 1, min_streak=3) == []
    assert detect_repeated_unpicked_ui_options(history, latest_user_idx=len(history) - 1, min_streak=2) == [
        ("Clean temp files", 2)
    ]

    # Union of picks within a consecutive-user group: if any message in the group picked X, streak resets.
    history_union = [
        _msg(MessageRole.USER, "Begin", "u0", ts=1.0),
        _msg(MessageRole.ASSISTANT, _ui_block(["Clean temp files", "Check status"]), "a1", ts=2.0),
        _msg(MessageRole.USER, "Wait a moment", "u1a", ts=3.0),
        _msg(MessageRole.USER, "Clean temp files", "u1b", ts=4.0),  # picked on second message of group 1!
        _msg(MessageRole.ASSISTANT, _ui_block(["Clean temp files", "Open report"]), "a2", ts=5.0),
        _msg(MessageRole.USER, "Open report", "u2", ts=6.0),
        _msg(MessageRole.ASSISTANT, _ui_block(["Clean temp files", "Export CSV"]), "a3", ts=7.0),
        _msg(MessageRole.USER, "Export CSV", "u3", ts=8.0),
    ]
    assert (
        detect_repeated_unpicked_ui_options(history_union, latest_user_idx=len(history_union) - 1, min_streak=3) == []
    )
    assert detect_repeated_unpicked_ui_options(history_union, latest_user_idx=len(history_union) - 1, min_streak=2) == [
        ("Clean temp files", 2)
    ]


def test_cronjob_and_system_messages_ignored_and_scaffold_stops_scan() -> None:
    """B3: Cronjob/system messages never increment streak or trigger injection; scaffold boundaries stop scanning."""
    cron_msg = _msg(MessageRole.USER, "Scheduled check", "u_cron", sender="cronjob")
    cron_meta_msg = _msg(
        MessageRole.USER, "Scheduled check", "u_cron2", sender="u1", metadata={"sender_name": "Cronjob"}
    )
    sys_user_msg = _msg(MessageRole.USER, "System notice", "u_sys", sender="system")
    scaffold_flag = _msg(MessageRole.USER, "Summary", "u_scaf1", metadata={"is_scaffold": True})
    scaffold_hdr = _msg(MessageRole.USER, f"{SCAFFOLD_HEADER}\nSummary", "u_scaf2")
    human_msg = _msg(MessageRole.USER, "Hello", "u_hum")

    assert is_human_user_message(human_msg) is True
    assert is_human_user_message(cron_msg) is False
    assert is_human_user_message(cron_meta_msg) is False
    assert is_human_user_message(sys_user_msg) is False
    assert is_human_user_message(scaffold_flag) is False
    assert is_human_user_message(scaffold_hdr) is False
    assert is_scaffold_message(scaffold_flag) is True
    assert is_scaffold_message(scaffold_hdr) is True

    # 1. Current message is cronjob (even after 3 full unpicked human turns!) -> always returns [].
    history_cron_latest = [
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do A"]), "a1"),
        _msg(MessageRole.USER, "Do A", "u1"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do B"]), "a2"),
        _msg(MessageRole.USER, "Do B", "u2"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do C"]), "a3"),
        _msg(MessageRole.USER, "Do C", "u3"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do D"]), "a4"),
        _msg(MessageRole.USER, "Hourly reminder", "u_cron_cur", sender="cronjob"),
    ]
    assert detect_repeated_unpicked_ui_options(history_cron_latest, latest_user_idx=len(history_cron_latest) - 1) == []
    # Replacing the final cronjob message with a human reply on the same history DOES detect streak 4.
    history_human_latest = [*history_cron_latest[:-1], _msg(MessageRole.USER, "Do D", "u4")]
    assert detect_repeated_unpicked_ui_options(history_human_latest, latest_user_idx=len(history_human_latest) - 1) == [
        ("Old task", 4)
    ]

    # 1b. Assistant message followed ONLY by cronjob (no human USER reply) must NOT form a turn group (D34-17).
    history_no_human_middle = [
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do A"]), "a1"),
        _msg(MessageRole.USER, "Do A", "u1"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do B"]), "a2"),
        _msg(MessageRole.USER, "Scheduled check", "u_cron_mid", sender="cronjob"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do C"]), "a3"),
        _msg(MessageRole.USER, "Do C", "u3"),
    ]
    assert (
        detect_repeated_unpicked_ui_options(
            history_no_human_middle, latest_user_idx=len(history_no_human_middle) - 1, min_streak=3
        )
        == []
    )
    assert detect_repeated_unpicked_ui_options(
        history_no_human_middle, latest_user_idx=len(history_no_human_middle) - 1, min_streak=2
    ) == [("Old task", 2)]

    # 2. Cronjob/system/tool/thought messages interspersed between 2 real turns do NOT inflate streak to 3.
    history_interspersed = [
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do A"]), "a1"),
        _msg(MessageRole.USER, "Do A", "u1"),
        _msg(MessageRole.USER, "Cron ping", "u_c1", sender="cronjob"),
        _msg(MessageRole.TOOL, "tool output", "t1", msg_type=MessageType.TOOL_RESULT),
        _msg(MessageRole.ASSISTANT, "internal thought", "th1", msg_type=MessageType.THOUGHT),
        _msg(MessageRole.ASSISTANT, "notify", "n1", sender="Notification"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do B"]), "a2"),
        _msg(MessageRole.USER, "System ping", "u_s1", sender="system"),
        _msg(MessageRole.USER, "Do B", "u2"),
    ]
    assert (
        detect_repeated_unpicked_ui_options(history_interspersed, latest_user_idx=len(history_interspersed) - 1) == []
    )
    assert detect_repeated_unpicked_ui_options(
        history_interspersed, latest_user_idx=len(history_interspersed) - 1, min_streak=2
    ) == [("Old task", 2)]

    # 3. Scaffold boundary stops scanning backwards (2 turns after scaffold + 2 before scaffold => streak 2, not 4).
    history_scaffold = [
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do A"]), "a1"),
        _msg(MessageRole.USER, "Do A", "u1"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do B"]), "a2"),
        _msg(MessageRole.USER, "Do B", "u2"),
        _msg(MessageRole.USER, f"{SCAFFOLD_HEADER}\nCompacted history", "u_scaffold", metadata={"is_scaffold": True}),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do C"]), "a3"),
        _msg(MessageRole.USER, "Do C", "u3"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Old task", "Do D"]), "a4"),
        _msg(MessageRole.USER, "Do D", "u4"),
    ]
    assert detect_repeated_unpicked_ui_options(history_scaffold, latest_user_idx=len(history_scaffold) - 1) == []
    assert detect_repeated_unpicked_ui_options(
        history_scaffold, latest_user_idx=len(history_scaffold) - 1, min_streak=2
    ) == [("Old task", 2)]


def test_uses_first_ui_block_matching_is_clicked_option() -> None:
    """B4: Strictly uses find_first_ui_block; second ```ui block is ignored, and legacy [question:] is fallback only."""
    two_blocks_1 = _ui_block(["First A", "First B"]) + "\n\n" + _ui_block(["Second X", "Second Y"])
    two_blocks_2 = _ui_block(["First A", "First C"]) + "\n\n" + _ui_block(["Second X", "Second Z"])
    two_blocks_3 = _ui_block(["First A", "First D"]) + "\n\n" + _ui_block(["Second X", "Second W"])

    history = [
        _msg(MessageRole.ASSISTANT, two_blocks_1, "a1"),
        _msg(MessageRole.USER, "First B", "u1"),
        _msg(MessageRole.ASSISTANT, two_blocks_2, "a2"),
        _msg(MessageRole.USER, "First C", "u2"),
        _msg(MessageRole.ASSISTANT, two_blocks_3, "a3"),
        _msg(MessageRole.USER, "First D", "u3"),
    ]
    # Only "First A" from the FIRST block is tracked; "Second X" from the second block is ignored.
    assert detect_repeated_unpicked_ui_options(history, latest_user_idx=len(history) - 1, min_streak=3) == [
        ("First A", 3)
    ]

    # Invalid first ```ui block + valid second ```ui block returns [] (matching find_first_ui_block).
    invalid_first = "```ui\nbroken: true\n```\n\n" + _ui_block(["Second X", "Second Y"])
    assert extract_ui_option_entries(invalid_first) == []

    # Legacy [question: stem || opt1 | opt2] fallback works when NO ```ui block is present.
    legacy_history = [
        _msg(MessageRole.ASSISTANT, "[question: Pick || Legacy stale | One]", "a1"),
        _msg(MessageRole.USER, "One", "u1"),
        _msg(MessageRole.ASSISTANT, "[question: Pick || Legacy stale | Two]", "a2"),
        _msg(MessageRole.USER, "Two", "u2"),
        _msg(MessageRole.ASSISTANT, "[question: Pick || Legacy stale | Three]", "a3"),
        _msg(MessageRole.USER, "Three", "u3"),
    ]
    assert detect_repeated_unpicked_ui_options(legacy_history, latest_user_idx=len(legacy_history) - 1) == [
        ("Legacy stale", 3)
    ]


def test_sticky_and_reroll_options_skipped() -> None:
    """Options marked sticky: true and multilingual reroll/more-options items are never flagged even after 5 turns."""
    history: list[Message] = []
    for turn in range(1, 6):
        block = _ui_block(
            [
                {"name": "View summary", "sticky": "true"},
                {"name": "换一批"},
                {"name": "More options"},
                {"name": "他の選択肢"},
                {"name": "Repeated normal"},
                {"name": f"Fresh choice {turn}"},
            ]
        )
        history.append(_msg(MessageRole.ASSISTANT, block, f"a{turn}"))
        history.append(_msg(MessageRole.USER, f"Fresh choice {turn}", f"u{turn}"))

    stale = detect_repeated_unpicked_ui_options(history, latest_user_idx=len(history) - 1, min_streak=3)
    assert stale == [("Repeated normal", 5)]

    # Even with min_streak=1 (no prior group scan), sticky: true options are filtered out of candidates (D34-5).
    single_turn = [
        _msg(
            MessageRole.ASSISTANT,
            _ui_block([{"name": "View summary", "sticky": "true"}, {"name": "Normal option"}, {"name": "Pick me"}]),
            "a_s1",
        ),
        _msg(MessageRole.USER, "Pick me", "u_s1"),
    ]
    assert detect_repeated_unpicked_ui_options(single_turn, latest_user_idx=1, min_streak=1) == [("Normal option", 1)]


def test_picks_via_metadata_number_text_or_current_mention_reset_streak() -> None:
    """Picks via metadata.ui_pick, numeric replies, multiselect, free-text mention, and subtitle normalization work."""
    # 1. Subtitle tweaks across 3 turns normalize to the same canonical option.
    history_subtitles = [
        _msg(MessageRole.ASSISTANT, _ui_block(["查看日志（耗时5分钟）", "继续下一步"]), "a1"),
        _msg(MessageRole.USER, "继续下一步", "u1"),
        _msg(MessageRole.ASSISTANT, _ui_block(["查看日志（仅需2分钟）", "导出数据"]), "a2"),
        _msg(MessageRole.USER, "导出数据", "u2"),
        _msg(MessageRole.ASSISTANT, _ui_block(["[推荐] 查看日志 — 快速核对", "保存报告"]), "a3"),
        _msg(MessageRole.USER, "保存报告", "u3"),
    ]
    stale_sub = detect_repeated_unpicked_ui_options(history_subtitles, latest_user_idx=len(history_subtitles) - 1)
    assert len(stale_sub) == 1 and stale_sub[0][1] == 3

    # 2. Picked on turn 2 via metadata.ui_pick.choices (matching structured value) resets streak.
    history_meta = [
        _msg(
            MessageRole.ASSISTANT,
            _ui_block([{"name": "Sync repo", "subtitle": "1m", "value": "sync_v1"}, {"name": "Run lint"}]),
            "a1",
        ),
        _msg(MessageRole.USER, "Run lint", "u1"),
        _msg(
            MessageRole.ASSISTANT,
            _ui_block([{"name": "Sync repo", "subtitle": "2m", "value": "sync_v2"}, {"name": "Run tests"}]),
            "a2",
        ),
        _msg(
            MessageRole.USER,
            "Proceed",
            "u2",
            metadata={"ui_pick": {"question_message_id": "a2", "choices": ["sync_v2"]}},
        ),
        _msg(
            MessageRole.ASSISTANT,
            _ui_block([{"name": "Sync repo", "subtitle": "3m", "value": "sync_v3"}, {"name": "Build docs"}]),
            "a3",
        ),
        _msg(MessageRole.USER, "Build docs", "u3"),
    ]
    assert detect_repeated_unpicked_ui_options(history_meta, latest_user_idx=len(history_meta) - 1) == []

    # 3. Picked via numeric reply ("选1") resets streak.
    history_num = [
        _msg(MessageRole.ASSISTANT, _ui_block(["Check metrics", "Deploy"]), "a1"),
        _msg(MessageRole.USER, "Deploy", "u1"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Check metrics", "Rollback"]), "a2"),
        _msg(MessageRole.USER, "选1", "u2"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Check metrics", "Inspect"]), "a3"),
        _msg(MessageRole.USER, "Inspect", "u3"),
    ]
    assert detect_repeated_unpicked_ui_options(history_num, latest_user_idx=len(history_num) - 1) == []

    # 4. Picked via multiselect formatted answer resets streak.
    history_multi = [
        _msg(MessageRole.ASSISTANT, _ui_block(["Check metrics", "Deploy"], ui_type="multiselect"), "a1"),
        _msg(MessageRole.USER, "Deploy", "u1"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Check metrics", "Rollback"], ui_type="multiselect"), "a2"),
        _msg(MessageRole.USER, format_multi_selection(["Check metrics", "Rollback"]), "u2"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Check metrics", "Inspect"], ui_type="multiselect"), "a3"),
        _msg(MessageRole.USER, "Inspect", "u3"),
    ]
    assert detect_repeated_unpicked_ui_options(history_multi, latest_user_idx=len(history_multi) - 1) == []

    # 5. Explicit free-text mention on the CURRENT turn removes the option from stale results,
    # while word boundaries prevent short ASCII false positives ("run" inside "running").
    history_mention = [
        _msg(MessageRole.ASSISTANT, _ui_block(["Check server logs (5m)", "Run", "Other 1"]), "a1"),
        _msg(MessageRole.USER, "Other 1", "u1"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Check server logs (2m)", "Run", "Other 2"]), "a2"),
        _msg(MessageRole.USER, "Other 2", "u2"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Check server logs (1m)", "Run", "Other 3"]), "a3"),
        _msg(MessageRole.USER, "Let's check server logs first while running diagnostics", "u3"),
    ]
    stale_mention = detect_repeated_unpicked_ui_options(history_mention, latest_user_idx=len(history_mention) - 1)
    # "Check server logs" was explicitly mentioned so it is cleared; "Run" did not match "running" so it stays stale.
    assert stale_mention == [("Run", 3)]

    # 6. Casual free-text mention on a PRIOR turn does NOT count as a pick (only explicit picks count for prior turns).
    history_prior_mention = [
        _msg(MessageRole.ASSISTANT, _ui_block(["Check server logs", "Other 1"]), "a1"),
        _msg(MessageRole.USER, "Not ready to check server logs yet, do Other 1", "u1"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Check server logs", "Other 2"]), "a2"),
        _msg(MessageRole.USER, "Other 2", "u2"),
        _msg(MessageRole.ASSISTANT, _ui_block(["Check server logs", "Other 3"]), "a3"),
        _msg(MessageRole.USER, "Other 3", "u3"),
    ]
    assert detect_repeated_unpicked_ui_options(
        history_prior_mention, latest_user_idx=len(history_prior_mention) - 1
    ) == [("Check server logs", 3)]


@pytest.fixture
def turn_exec_cfg(tmp_path: Path) -> Iterator[KesokuConfig]:
    """Isolated KesokuConfig backed by a temporary SQLite DB for TurnExecutor tests."""
    awd = tmp_path / "awd"
    (awd / "roles" / "default").mkdir(parents=True)
    (awd / "roles" / "default" / "intro.md").write_text("Helpful assistant.", encoding="utf-8")
    db_path = str(tmp_path / "kesoku.db")
    DatabaseManager(db_path).init_tables()
    cfg = KesokuConfig(
        workspace=WorkspaceConfig(
            db_path=db_path,
            roles_dir=str(awd / "roles"),
            sessions_dir=str(tmp_path / "sessions"),
        )
    )
    cfg.agent_working_dir = str(awd)
    cfg.agent.auto_context_search = False
    cfg.agent.recent_sessions_enabled = False
    cfg.agent.stale_ui_option_streak = 3
    original = kesoku.config._global_config
    kesoku.config._global_config = cfg
    try:
        yield cfg
    finally:
        kesoku.config._global_config = original


async def _make_turn_executor(cfg: KesokuConfig) -> tuple[TurnExecutor, Gateway, Path]:
    ctx = KesokuContext(config=cfg)
    gw = Gateway(ctx)
    session = await gw.create_session(session_id=SID, title="Test Session", chatbot_id="app", channel_id=f"app:{SID}")
    staging = Path(cfg.workspace.sessions_dir) / session.workspace_name
    (staging / "context").mkdir(parents=True, exist_ok=True)
    ex = TurnExecutor(SID, gw, MagicMock(), MagicMock(), context=ctx)
    return ex, gw, staging


def _build_5_turn_history(latest_user_text: str = "Pick option 5", latest_user_id: str = "u5") -> list[Message]:
    base_ts = time.time() - 600.0
    history: list[Message] = [_msg(MessageRole.USER, "Start", "u0", ts=base_ts)]
    for turn in range(1, 5):
        history.append(
            _msg(
                MessageRole.ASSISTANT,
                f"Turn {turn} response.\n\n" + _ui_block(["Ignored option", f"Pick option {turn}"]),
                f"a{turn}",
                ts=base_ts + turn * 20.0,
            )
        )
        history.append(
            _msg(
                MessageRole.USER,
                f"Pick option {turn}",
                f"u{turn}",
                ts=base_ts + turn * 20.0 + 5.0,
            )
        )
    history.append(
        _msg(
            MessageRole.ASSISTANT,
            "Turn 5 response.\n\n" + _ui_block(["Ignored option", "Pick option 5"]),
            "a5",
            ts=base_ts + 120.0,
        )
    )
    history.append(_msg(MessageRole.USER, latest_user_text, latest_user_id, ts=base_ts + 125.0))
    return history


@pytest.mark.asyncio
async def test_detect_survives_history_ui_collapse_and_keeps_explicit_and_frozen_cache_stable(
    turn_exec_cfg: KesokuConfig,
) -> None:
    """5-turn history survives prepare_history_for_llm collapse; R1==R2==R3 byte-identical; cache prefix clean."""
    ex, gw, staging = await _make_turn_executor(turn_exec_cfg)
    session_before = await gw.db.get_session(SID)
    sys_prompt_before = session_before.system_prompt if session_before else None

    raw_history = _build_5_turn_history()
    original_contents = [m.content for m in raw_history]

    # R1: inject on uncollapsed history, then run prepare_history_for_llm (which collapses older turns' ```ui blocks).
    hist_r1 = [m.model_copy() for m in raw_history]
    r1_msg = await ex._inject_context_and_trigger_consolidation(
        hist_r1, hist_r1[-1], MagicMock(), session_staging_dir=str(staging)
    )
    assert r1_msg is not None
    assert "</current_message>\n<ui_options_constraint>" in r1_msg.content
    assert "Ignored option" in r1_msg.content
    assert "(5 turns unpicked)" in r1_msg.content

    llm_history_r1 = prepare_history_for_llm(hist_r1, staging_dir=str(staging), strip_old_questions=True)
    # Verify older assistant turns WERE collapsed in llm_history (proving detection happened pre-collapse).
    old_assistant_texts = [m.content for m in llm_history_r1[:-2] if m.role == MessageRole.ASSISTANT]
    assert old_assistant_texts and all("```ui" not in t for t in old_assistant_texts[:-1])
    # Verify prepared_all[:-1] (explicit cache prefix) NEVER contains <ui_options_constraint>.
    assert all("<ui_options_constraint>" not in (m.content or "") for m in llm_history_r1[:-1])
    assert "<ui_options_constraint>" in llm_history_r1[-1].content

    # R2 and R3 (tool-call rounds within the same turn) must stay byte-identical on the wrapped user message,
    # even if config changes mid-turn, proving stale_ui_options_suffix is genuinely frozen on R1.
    turn_exec_cfg.agent.stale_ui_option_streak = 0
    hist_r2 = [m.model_copy() for m in raw_history]
    r2_msg = await ex._inject_context_and_trigger_consolidation(
        hist_r2, hist_r2[-1], MagicMock(), session_staging_dir=str(staging)
    )
    hist_r3 = [m.model_copy() for m in raw_history]
    r3_msg = await ex._inject_context_and_trigger_consolidation(
        hist_r3, hist_r3[-1], MagicMock(), session_staging_dir=str(staging)
    )
    assert r2_msg is not None and r3_msg is not None
    assert r1_msg.content == r2_msg.content == r3_msg.content
    turn_exec_cfg.agent.stale_ui_option_streak = 3

    # System prompt and original unmutated history messages remain untouched.
    session_after = await gw.db.get_session(SID)
    assert (session_after.system_prompt if session_after else None) == sys_prompt_before
    assert [m.content for m in raw_history] == original_contents

    # When stale_ui_option_streak == 0, wrapped user message ends cleanly at </current_message> (0 bytes added).
    turn_exec_cfg.agent.stale_ui_option_streak = 0
    ex._reset_turn_state()
    hist_disabled = [m.model_copy() for m in raw_history]
    disabled_msg = await ex._inject_context_and_trigger_consolidation(
        hist_disabled, hist_disabled[-1], MagicMock(), session_staging_dir=str(staging)
    )
    assert disabled_msg is not None
    assert disabled_msg.content.endswith("</current_message>")
    assert "<ui_options_constraint>" not in disabled_msg.content


@pytest.mark.asyncio
async def test_frozen_key_change_recomputes_stale_ui_suffix(turn_exec_cfg: KesokuConfig) -> None:
    """Interruption merge pivoting to a new latest_user_msg.id that picks/mentions the stale option clears suffix."""
    ex, _, staging = await _make_turn_executor(turn_exec_cfg)

    # First pass freezes constraint for "Ignored option" on message id u5.
    hist_initial = _build_5_turn_history(latest_user_text="Pick option 5", latest_user_id="u5")
    first_msg = await ex._inject_context_and_trigger_consolidation(
        hist_initial, hist_initial[-1], MagicMock(), session_staging_dir=str(staging)
    )
    assert first_msg is not None
    assert "<ui_options_constraint>" in first_msg.content
    assert "Ignored option" in first_msg.content

    # Interruption merge arrives on the same TurnExecutor with a new user message id u6 mentioning "Ignored option".
    hist_merged = _build_5_turn_history(latest_user_text="Pick option 5", latest_user_id="u5")
    hist_merged.append(
        _msg(
            MessageRole.USER,
            "Actually let's do Ignored option right now",
            "u6",
            ts=hist_merged[-1].timestamp + 2.0,
        )
    )
    recomputed_msg = await ex._inject_context_and_trigger_consolidation(
        hist_merged, hist_merged[-1], MagicMock(), session_staging_dir=str(staging)
    )
    assert recomputed_msg is not None
    assert "<ui_options_constraint>" not in recomputed_msg.content
    assert recomputed_msg.content.endswith("</current_message>")


@pytest.mark.asyncio
async def test_turn_executor_respects_custom_stale_ui_option_streak_threshold(turn_exec_cfg: KesokuConfig) -> None:
    """TurnExecutor forwards cfg.agent.stale_ui_option_streak dynamically (not hardcoded to 3) (D34-14)."""
    base_ts = time.time() - 300.0
    two_turn_history = [
        _msg(MessageRole.USER, "Start", "u0", ts=base_ts),
        _msg(MessageRole.ASSISTANT, _ui_block(["Ignored option", "Step 1"]), "a1", ts=base_ts + 10.0),
        _msg(MessageRole.USER, "Step 1", "u1", ts=base_ts + 20.0),
        _msg(MessageRole.ASSISTANT, _ui_block(["Ignored option", "Step 2"]), "a2", ts=base_ts + 30.0),
        _msg(MessageRole.USER, "Step 2", "u2", ts=base_ts + 40.0),
    ]

    # Threshold = 2 -> 2 unpicked turns triggers injection.
    turn_exec_cfg.agent.stale_ui_option_streak = 2
    ex_two, _, staging_two = await _make_turn_executor(turn_exec_cfg)
    msg_two = await ex_two._inject_context_and_trigger_consolidation(
        [m.model_copy() for m in two_turn_history],
        two_turn_history[-1],
        MagicMock(),
        session_staging_dir=str(staging_two),
    )
    assert msg_two is not None
    assert "<ui_options_constraint>" in msg_two.content
    assert "Ignored option" in msg_two.content
    assert "(2 turns unpicked)" in msg_two.content

    # Threshold = 4 -> 3 unpicked turns must NOT trigger injection.
    three_turn_history = [
        *two_turn_history,
        _msg(MessageRole.ASSISTANT, _ui_block(["Ignored option", "Step 3"]), "a3", ts=base_ts + 50.0),
        _msg(MessageRole.USER, "Step 3", "u3", ts=base_ts + 60.0),
    ]
    turn_exec_cfg.agent.stale_ui_option_streak = 4
    ex_two._reset_turn_state()
    msg_four = await ex_two._inject_context_and_trigger_consolidation(
        [m.model_copy() for m in three_turn_history],
        three_turn_history[-1],
        MagicMock(),
        session_staging_dir=str(staging_two),
    )
    assert msg_four is not None
    assert "<ui_options_constraint>" not in msg_four.content
    assert msg_four.content.endswith("</current_message>")
