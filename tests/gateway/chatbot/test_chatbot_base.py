"""Unit tests for the Chatbot base class and its utilities."""

import datetime
from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

from kesoku.agent.prompt import build_sys_prompt as real_build_sys_prompt
from kesoku.config import AgentConfig, InlineMediaRule, KesokuConfig, WorkspaceConfig
from kesoku.constants import (
    MessageRole,
    MessageType,
)
from kesoku.context import KesokuContext
from kesoku.db import DatabaseManager, Message, Session
from kesoku.gateway.chatbot.app.protocol import ProtocolError
from kesoku.gateway.chatbot.base import Chatbot, InboundMessageDTO, _format_uptime
from kesoku.gateway.gateway import Gateway


def test_format_uptime() -> None:
    """Test formatting various timedeltas with _format_uptime."""
    assert _format_uptime(datetime.timedelta(seconds=45)) == "45s"
    assert _format_uptime(datetime.timedelta(minutes=2, seconds=15)) == "2m 15s"
    assert _format_uptime(datetime.timedelta(hours=5, minutes=0, seconds=8)) == "5h 0m 8s"
    assert _format_uptime(datetime.timedelta(days=1, hours=12, minutes=30, seconds=5)) == "1d 12h 30m 5s"


class MockChatbot(Chatbot):
    """A concrete chatbot adapter for testing base class functionality."""

    async def handle_message(self, message: Message) -> None:
        """Dummy handler for MockChatbot."""
        pass


@pytest.mark.asyncio
async def test_get_session_status_by_channel() -> None:
    """Test that get_session_status_by_channel returns correct metrics and uptime info."""
    mock_gateway = MagicMock(spec=Gateway)
    mock_db = AsyncMock()
    mock_gateway.db = mock_db
    mock_session = Session(id="session123", title="Test Session")
    mock_db.get_session_by_channel = AsyncMock(return_value=mock_session)

    # Mock history with one user message and one assistant message containing turn metrics
    history = [
        Message(
            session_id="session123",
            chatbot_id="mock_bot",
            channel_id="channel123",
            sender="User",
            role=MessageRole.USER,
            type=MessageType.TEXT,
            content="Hello",
            timestamp=1000.0,
        ),
        Message(
            session_id="session123",
            chatbot_id="mock_bot",
            channel_id="channel123",
            sender="Agent",
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="Hi",
            timestamp=1002.0,
            metadata={
                "turn_metrics": {
                    "context_tokens": 1200,
                    "cached_tokens": 1000,
                    "turn_tool_calls": 3,
                    "turn_tokens": 150,
                    "turn_time": 2.5,
                }
            },
        ),
    ]
    mock_db.get_session_history = AsyncMock(return_value=history)
    mock_db.get_session_turns_count = AsyncMock(return_value=1)

    chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)

    # Freeze time/started time to verify output matches
    fixed_now = datetime.datetime(2026, 5, 26, 12, 0, 0)
    fixed_start = datetime.datetime(2026, 5, 26, 11, 0, 0)

    with (
        patch("datetime.datetime") as mock_datetime,
        patch("kesoku.gateway.chatbot.base.SYSTEM_START_TIME", fixed_start),
    ):
        mock_datetime.now.return_value = fixed_now
        status_str = await chatbot.get_session_status_by_channel("channel123")

    assert "【Current Stats】" in status_str
    assert "⏰ Uptime: 1h 0m 0s (started: 2026-05-26 11:00:00)" in status_str
    assert "⚡ Session: 1 turns (ID: session123)" in status_str
    assert "📖 Context: 1K tokens (Cached: 1K)" in status_str
    assert "  - Tool Calls: 3" in status_str
    assert "  - Tokens: 0K" in status_str
    assert "  - Time: 2.5s" in status_str


def test_format_text_headers_shifting() -> None:
    """Test shifting and clamping of markdown headers via MockChatbot delegation."""
    mock_gateway = MagicMock(spec=Gateway)
    chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)

    # Simple smoke test to verify delegation works
    input_text = "## Header A\n### Header B\n"
    expected = "# Header A\n\n## Header B\n"
    assert chatbot.format_text(input_text) == expected


@pytest.mark.asyncio
async def test_resolve_outbound_path(tmp_path) -> None:
    """Test resolve_outbound_path under fuzzy matching for misspelled absolute paths."""
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()

    # Create test files in staging
    file_in_staging = staging_dir / "cat.png"
    file_in_staging.write_text("staging cat")

    # Create a nested file to test path scoring
    nested_dir = staging_dir / "output"
    nested_dir.mkdir()
    nested_file = nested_dir / "result.png"
    nested_file.write_text("nested result")

    flat_file = staging_dir / "result.png"
    flat_file.write_text("flat result")

    # Create AWD test files
    awd_dir = tmp_path / "awd"
    awd_sessions_dir = awd_dir / "sessions" / "xxx"
    awd_sessions_dir.mkdir(parents=True)
    awd_file = awd_sessions_dir / "yyy"
    awd_file.write_text("awd yyy")

    mock_gateway = MagicMock(spec=Gateway)
    chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)

    from kesoku.config import AgentConfig, KesokuConfig, WorkspaceConfig

    mock_cfg = KesokuConfig(
        workspace=WorkspaceConfig(sessions_dir=str(tmp_path / "sessions"), db_path=":memory:"),
        agent=AgentConfig(user_prompts=[]),
        agent_working_dir=str(tmp_path / "awd"),
    )

    with (
        patch("kesoku.gateway.chatbot.base.get_config", return_value=mock_cfg),
        patch("kesoku.utils.path.get_config", return_value=mock_cfg),
    ):
        # Mock session retrieval and staging dir resolution
        mock_session = Session(id="session123", title="Test Session", workspace_name="test_ws")
        mock_gateway.db = AsyncMock()
        mock_gateway.db.get_session = AsyncMock(return_value=mock_session)
        chatbot.get_session_staging_dir = MagicMock(return_value=str(staging_dir))

        # 1. Existing absolute path
        abs_path = str(file_in_staging.resolve())
        resolved = await chatbot.resolve_outbound_path(abs_path, "session123")
        assert resolved == abs_path

        # 2. Fuzzy match misspelled filename (catt.png -> cat.png) with absolute path typo
        staging_dir_abs = str(staging_dir.resolve())
        misspelled_abs = staging_dir_abs.replace("staging", "stating") + "/catt.png"
        resolved = await chatbot.resolve_outbound_path(misspelled_abs, "session123")
        assert resolved == str(file_in_staging.resolve())

        # 3. Fuzzy match path with nested files (comprehensive check):
        # R: "stating/output/results.png"
        # C1 (nested): "staging/output/result.png" -> score will be higher
        # C2 (flat): "staging/result.png"
        misspelled_nested = str(nested_file.resolve())
        misspelled_nested = misspelled_nested.replace("staging", "stating").replace("result.png", "results.png")
        resolved = await chatbot.resolve_outbound_path(misspelled_nested, "session123")
        assert resolved == str(nested_file.resolve())

        misspelled_flat = str(flat_file.resolve())
        misspelled_flat = misspelled_flat.replace("staging", "stating").replace("result.png", "results.png")
        resolved = await chatbot.resolve_outbound_path(misspelled_flat, "session123")
        assert resolved == str(flat_file.resolve())

        # 4. Path not found / low confidence (score < PATH_RESOLUTION_CONFIDENCE_THRESHOLD), returns original
        low_confidence_path = staging_dir_abs.replace("staging", "stating") + "/completely_different.png"
        resolved = await chatbot.resolve_outbound_path(low_confidence_path, "session123")
        assert resolved == low_confidence_path

        # 5. Exact match of a relative path under staging_dir
        resolved = await chatbot.resolve_outbound_path("cat.png", "session123")
        assert resolved == str(file_in_staging.resolve())

        # 6. Fuzzy match of a relative path under staging_dir (catt.png -> cat.png)
        resolved = await chatbot.resolve_outbound_path("catt.png", "session123")
        assert resolved == str(file_in_staging.resolve())

        # 7. Exact match of a nested relative path under staging_dir
        resolved = await chatbot.resolve_outbound_path("output/result.png", "session123")
        assert resolved == str(nested_file.resolve())

        # 8. Fuzzy match of a nested relative path under staging_dir (outtput/results.png -> output/result.png)
        resolved = await chatbot.resolve_outbound_path("outtput/results.png", "session123")
        assert resolved == str(nested_file.resolve())

        # 9. Exact match of a relative path under AWD
        resolved = await chatbot.resolve_outbound_path("sessions/xxx/yyy", "session123")
        assert resolved == str(awd_file.resolve())

        # 10. Version/index digit mismatch must NOT fuzzy-match to a stale version (v7 != v5),
        #     while a non-numeric typo within the same version still fuzzy-matches.
        v5_file = staging_dir / "minimalist_chicken_v5.png"
        v5_file.write_text("v5")
        sheet1_file = staging_dir / "sheet_1.png"
        sheet1_file.write_text("sheet1")
        unversioned_file = staging_dir / "minimalist_duck.png"
        unversioned_file.write_text("duck")

        assert (
            await chatbot.resolve_outbound_path("minimalist_chicken_v7.png", "session123")
            == "minimalist_chicken_v7.png"
        )
        assert await chatbot.resolve_outbound_path("sheet_2.png", "session123") == "sheet_2.png"
        assert await chatbot.resolve_outbound_path("minimalist_duck_v2.png", "session123") == "minimalist_duck_v2.png"
        assert await chatbot.resolve_outbound_path("minimalist_chickn_v5.png", "session123") == str(v5_file.resolve())


@pytest.mark.asyncio
async def test_resolve_or_create_session_updates_prompt(tmp_path) -> None:
    """Verify that _resolve_or_create_session updates the system prompt when custom_prompt changes."""
    from kesoku.config import AgentConfig, KesokuConfig, WorkspaceConfig
    from kesoku.db import DatabaseManager
    from kesoku.gateway.chatbot.base import InboundMessageDTO

    temp_db = str(tmp_path / "test_prompt_update.db")
    db_mgr = DatabaseManager(temp_db)
    db_mgr.init_tables()

    # Create a dummy user prompt file
    user_prompt_file = tmp_path / "User.md"
    user_prompt_file.write_text("Initial User Instructions")

    mock_cfg = KesokuConfig(
        workspace=WorkspaceConfig(sessions_dir=str(tmp_path / "sessions"), db_path=temp_db),
        agent=AgentConfig(user_prompts=[str(user_prompt_file)]),
        agent_working_dir=str(tmp_path / "awd"),
    )

    with (
        patch("kesoku.gateway.chatbot.base.get_config", return_value=mock_cfg),
        patch("kesoku.agent.prompt.get_config", return_value=mock_cfg),
    ):
        mock_gateway = Gateway(context=KesokuContext(config=mock_cfg, db=db_mgr))
        chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)

        # 1. Create session first time
        dto1 = InboundMessageDTO(
            sender_id="u1",
            channel_id="c1",
            text="Hello",
            message_id="m1",
            timestamp=1000.0,
            custom_prompt="Custom Instructions V1",
        )
        session, created = await chatbot._resolve_or_create_session(dto1)
        assert created is True
        assert "Initial User Instructions" in session.system_prompt
        assert "Custom Instructions V1" in session.system_prompt

        # 2. Modify User.md on disk
        user_prompt_file.write_text("Updated User Instructions")

        # 3. Resolve session again with same custom prompt (simulating new message in existing session)
        dto2 = InboundMessageDTO(
            sender_id="u1",
            channel_id="c1",
            text="World",
            message_id="m2",
            timestamp=1002.0,
            custom_prompt="Custom Instructions V1",
        )
        session2, created2 = await chatbot._resolve_or_create_session(dto2)
        assert created2 is False

        # Fetch session from DB to verify it was updated
        db_session = await mock_gateway.db.get_session(session.id)
        assert db_session is not None
        assert "Updated User Instructions" in db_session.system_prompt
        assert "Custom Instructions V1" in db_session.system_prompt
        assert "Initial User Instructions" not in db_session.system_prompt

        # 4. Modify User.md again
        user_prompt_file.write_text("Final User Instructions")

        # 5. Resolve session again with NO custom prompt
        dto3 = InboundMessageDTO(
            sender_id="u1",
            channel_id="c1",
            text="Again",
            message_id="m3",
            timestamp=1004.0,
            custom_prompt=None,
        )
        session3, created3 = await chatbot._resolve_or_create_session(dto3)
        assert created3 is False

        db_session3 = await mock_gateway.db.get_session(session.id)
        assert db_session3 is not None
        assert "Final User Instructions" in db_session3.system_prompt
        assert "Updated User Instructions" not in db_session3.system_prompt
        assert "Custom Instructions V1" not in db_session3.system_prompt


@pytest.mark.asyncio
async def test_role_switching_session_isolation(tmp_path) -> None:
    """Test that switching roles in a channel isolates the session contexts and memory searches."""
    from kesoku.agent.tools import memory_search
    from kesoku.agent.tools.registry import ToolContext
    from kesoku.config import AgentConfig, KesokuConfig, WorkspaceConfig
    from kesoku.constants import MessageRole, MessageStatus, MessageType
    from kesoku.context import KesokuContext
    from kesoku.db import DatabaseManager, Message
    from kesoku.gateway.chatbot.base import InboundMessageDTO

    temp_db = str(tmp_path / "test_role_switch.db")
    db_mgr = DatabaseManager(temp_db)
    db_mgr.init_tables()

    # Create dummy roles dir
    roles_dir = tmp_path / "roles"
    roles_dir.mkdir()
    (roles_dir / "default" / "memories").mkdir(parents=True)
    (roles_dir / "writer" / "memories").mkdir(parents=True)

    # Create intro.md and a role-specific memory file for each
    (roles_dir / "default" / "intro.md").write_text("Default role description")
    (roles_dir / "writer" / "intro.md").write_text("Writer role description")
    (roles_dir / "default" / "memories" / "def.md").write_text(
        "---\ndescription: Hello default memory content\n---\n- Default fact\n"
    )
    (roles_dir / "writer" / "memories" / "wri.md").write_text(
        "---\ndescription: Hello writer memory content\n---\n- Writer fact\n"
    )

    mock_cfg = KesokuConfig(
        workspace=WorkspaceConfig(sessions_dir=str(tmp_path / "sessions"), db_path=temp_db, roles_dir=str(roles_dir)),
        agent=AgentConfig(user_prompts=[]),
        agent_working_dir=str(tmp_path),
    )

    with (
        patch("kesoku.gateway.chatbot.base.get_config", return_value=mock_cfg),
        patch("kesoku.agent.prompt.get_config", return_value=mock_cfg),
        patch("kesoku.utils.path.get_config", return_value=mock_cfg),
    ):
        mock_gateway = Gateway(context=KesokuContext(config=mock_cfg, db=db_mgr))
        chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)

        # 1. Start on channel c1 with default role, resolve a session
        dto1 = InboundMessageDTO(
            sender_id="user1",
            channel_id="c1",
            text="Hello default",
            timestamp=1000.0,
        )
        session_default, created = await chatbot._resolve_or_create_session(dto1)
        assert created is True
        assert session_default.role_name == "default"

        # Save a message to default session
        msg1 = Message(
            id="m1",
            session_id=session_default.id,
            chatbot_id="mock_bot",
            channel_id="c1",
            sender="user1",
            role=MessageRole.USER,
            type=MessageType.TEXT,
            content="Hello default message content",
            timestamp=1000.0,
            status=MessageStatus.PROCESSED,
        )
        await mock_gateway.post(msg1)

        # 2. Switch role to 'writer'
        status_msg = await chatbot.update_role_by_channel("c1", "writer")
        assert "changed to **`writer`**" in status_msg

        # Resolve session under the new channel role 'writer'
        dto2 = InboundMessageDTO(
            sender_id="user1",
            channel_id="c1",
            text="Hello writer",
            timestamp=1005.0,
        )
        session_writer, created2 = await chatbot._resolve_or_create_session(dto2)
        # Because update_role_by_channel already created and bound the session, created2 should be False
        assert created2 is False
        assert session_writer.id != session_default.id
        assert session_writer.role_name == "writer"

        # Save a message to writer session
        msg2 = Message(
            id="m2",
            session_id=session_writer.id,
            chatbot_id="mock_bot",
            channel_id="c1",
            sender="user1",
            role=MessageRole.USER,
            type=MessageType.TEXT,
            content="Hello writer message content",
            timestamp=1005.0,
            status=MessageStatus.PROCESSED,
        )
        await mock_gateway.post(msg2)

        # 3. Simulate role switch directly in DB (Scenario B: e.g. third party tool updates channel role)
        # We manually change c1 role to 'default' in DB, but do NOT update channel_sessions
        # (so active session remains session_writer)
        await mock_gateway.db.set_channel_role("mock_bot", "c1", "default")

        # Resolve session under 'default' channel role.
        # Since active session is session_writer (role: 'writer'), it should detect mismatch
        # and switch to last default session (session_default)!
        dto3 = InboundMessageDTO(
            sender_id="user1",
            channel_id="c1",
            text="Back to default",
            timestamp=1010.0,
        )
        session_back, created3 = await chatbot._resolve_or_create_session(dto3)
        # Since it successfully switched back to existing session_default, created3 should be False
        assert created3 is False
        assert session_back.id == session_default.id
        assert session_back.role_name == "default"

        # 4. Perform memory_search under 'default' role
        ctx_default = ToolContext(
            session_id=session_default.id,
            session_workspace="test_ws",
            gateway=mock_gateway,
        )
        res_default = await memory_search(query="*", context=ctx_default)
        assert "Hello default memory content" in res_default
        assert "Hello writer memory content" not in res_default  # Isolate check!

        # 5. Perform memory_search under 'writer' role
        ctx_writer = ToolContext(
            session_id=session_writer.id,
            session_workspace="test_ws",
            gateway=mock_gateway,
        )
        res_writer = await memory_search(query="*", context=ctx_writer)
        assert "Hello writer memory content" in res_writer
        assert "Hello default memory content" not in res_writer  # Isolate check!


@pytest.mark.asyncio
async def test_cronjob_session_role_inheritance(tmp_path) -> None:
    """Test that trigger_cronjob_message correctly inherits the role of the parent channel

    when creating a new session.
    """
    from kesoku.config import AgentConfig, KesokuConfig, WorkspaceConfig
    from kesoku.db import DatabaseManager

    temp_db = str(tmp_path / "test_cron_role.db")
    db_mgr = DatabaseManager(temp_db)
    db_mgr.init_tables()

    # Bind 'parent_chan' to 'asuka' role
    db_mgr.set_channel_role("mock_bot", "parent_chan", "asuka")

    mock_cfg = KesokuConfig(
        workspace=WorkspaceConfig(sessions_dir=str(tmp_path / "sessions"), db_path=temp_db),
        agent=AgentConfig(user_prompts=[]),
        agent_working_dir=str(tmp_path / "awd"),
    )

    with patch("kesoku.gateway.chatbot.base.get_config", return_value=mock_cfg):
        mock_gateway = Gateway(context=KesokuContext(config=mock_cfg, db=db_mgr))
        chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)

        # Trigger cronjob message in a new thread channel with parent_channel_id in metadata
        msg = await chatbot.trigger_cronjob_message(
            channel_id="thread_chan",
            prompt_content="Hello thread",
            metadata={"parent_channel_id": "parent_chan"},
        )

        # Check that the session role is 'asuka'
        session = db_mgr.get_session(msg.session_id)
        assert session is not None
        assert session.role_name == "asuka"


@pytest.mark.asyncio
async def test_attempt_send_attachment_self_healing_injection(tmp_path) -> None:
    """Test that a first-time attachment sending failure injects a self-healing system message."""
    from kesoku.constants import MessageStatus
    from kesoku.gateway.chatbot.base import DeliveryAbortedError

    mock_gateway = MagicMock(spec=Gateway)
    mock_db = AsyncMock()
    mock_gateway.db = mock_db
    mock_gateway.post = AsyncMock()

    mock_db.get_session_history = AsyncMock(return_value=[])
    mock_db.get_session = AsyncMock(return_value=None)

    chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)

    chatbot.send_file_segment = AsyncMock(side_effect=FileNotFoundError("Missing file"))
    chatbot.send_text_chunks = AsyncMock()

    msg = Message(
        session_id="session123",
        chatbot_id="mock_bot",
        channel_id="chan123",
        sender="Agent",
        role=MessageRole.ASSISTANT,
        type=MessageType.TEXT,
        content="Here is file [file: cat.png]",
        timestamp=1000.0,
    )

    with pytest.raises(DeliveryAbortedError, match="Self-healing initiated"):
        await chatbot._attempt_send_attachment({"type": "file", "path": "cat.png"}, msg)

    assert mock_gateway.post.call_count == 1
    injected_msg = mock_gateway.post.call_args[0][0]
    assert injected_msg.role == MessageRole.SYSTEM
    assert injected_msg.status == MessageStatus.PENDING_AGENT
    assert injected_msg.metadata["is_self_healing_retry"] is True
    assert "File transmission failed for attachment tag" in injected_msg.content
    chatbot.send_text_chunks.assert_not_called()


@pytest.mark.asyncio
async def test_attempt_send_attachment_self_healing_failure_notice(tmp_path) -> None:
    """Test that failing after an attachment self-healing retry sends an error notice to user."""
    mock_gateway = MagicMock(spec=Gateway)
    mock_db = AsyncMock()
    mock_gateway.db = mock_db
    mock_gateway.post = AsyncMock()

    healing_msg = Message(
        session_id="session123",
        chatbot_id="mock_bot",
        channel_id="chan123",
        sender="System",
        role=MessageRole.SYSTEM,
        type=MessageType.TEXT,
        content="Please inspect generated filenames",
        timestamp=999.0,
        metadata={"is_self_healing_retry": True},
    )
    mock_db.get_session_history = AsyncMock(return_value=[healing_msg])
    mock_db.get_session = AsyncMock(return_value=None)

    chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)
    chatbot.send_file_segment = AsyncMock(side_effect=FileNotFoundError("Still missing file"))
    chatbot.send_text_chunks = AsyncMock()

    msg = Message(
        session_id="session123",
        chatbot_id="mock_bot",
        channel_id="chan123",
        sender="Agent",
        role=MessageRole.ASSISTANT,
        type=MessageType.TEXT,
        content="Let me retry [file: cat2.png]",
        timestamp=1000.0,
    )

    await chatbot._attempt_send_attachment({"type": "file", "path": "cat2.png"}, msg)

    mock_gateway.post.assert_not_called()
    chatbot.send_text_chunks.assert_called_once()
    sent_text = chatbot.send_text_chunks.call_args[0][1][0]
    assert "⚠️ 文件发送失败" in sent_text


@pytest.mark.asyncio
async def test_chatbot_rules_command(tmp_path) -> None:
    """Test `/rules` command for listing, adding (explicit & shorthand), updating, pinning, retiring, and reviving."""
    mock_gateway = MagicMock(spec=Gateway)
    mock_db = AsyncMock()
    mock_gateway.db = mock_db
    mock_session = Session(id="session_rules_1", title="Test Session")
    mock_db.get_session_by_channel = AsyncMock(return_value=mock_session)

    chatbot = MockChatbot("mock_bot", mock_gateway)
    staging_dir = str(tmp_path / "session_rules_1")
    chatbot.get_session_staging_dir = MagicMock(return_value=staging_dir)

    replies: list[str] = []

    async def reply_func(msg: str) -> None:
        replies.append(msg)

    # 1. Initially empty
    await chatbot.execute_command_from_text("/rules", reply_func, channel_id="ch1")
    assert "No rules" in replies[-1]

    # 2. Shorthand `/rules <text>` -> add R1
    await chatbot.execute_command_from_text(
        "/rules Always reply in Japanese",
        reply_func,
        channel_id="ch1",
    )
    assert "Added rule **R1**" in replies[-1]

    # 3. Explicit `/rules add <text>` -> add R2
    await chatbot.execute_command_from_text("/rules add Keep it short", reply_func, channel_id="ch1")
    assert "Added rule **R2**" in replies[-1]

    # 4. Update & pin R2
    await chatbot.execute_command_from_text("/rules update R2 Keep it very short", reply_func, channel_id="ch1")
    assert "Updated rule **R2**" in replies[-1]

    await chatbot.execute_command_from_text("/rules pin R2 on", reply_func, channel_id="ch1")
    assert "Pinned rule **R2**" in replies[-1]

    # 5. List shows both rules with pinned R2 first
    await chatbot.execute_command_from_text("/rules", reply_func, channel_id="ch1")
    assert "Session Rules:" in replies[-1]
    assert replies[-1].index("R2") < replies[-1].index("R1")

    # 6. Retire and revive R1
    await chatbot.execute_command_from_text("/rules retire R1 no longer needed", reply_func, channel_id="ch1")
    assert "Retired rule **R1**" in replies[-1]

    await chatbot.execute_command_from_text("/rules revive R1", reply_func, channel_id="ch1")
    assert "Revived rule **R1**" in replies[-1]



@pytest.mark.asyncio
async def test_chatbot_cron_command() -> None:
    """Test /cron triggers cronjobs bound to the current chatbot and channel."""
    mock_gateway = MagicMock(spec=Gateway)
    mock_gateway.db = AsyncMock()
    cron_mgr = MagicMock()
    cron_mgr.trigger_jobs_by_channel = AsyncMock(return_value=[{"prompt": "cronjobs/a.md", "tag": "asuka"}])
    mock_gateway.cron_manager = cron_mgr

    chatbot = MockChatbot("mock_bot", mock_gateway)
    replies: list[str] = []

    async def reply_func(msg: str) -> None:
        replies.append(msg)

    await chatbot.execute_command_from_text("/cron", reply_func, channel_id="ch1")
    cron_mgr.trigger_jobs_by_channel.assert_awaited_once_with("mock_bot", {"ch1"})
    assert "Triggered 1 cronjob" in replies[-1]
    assert "cronjobs/a.md" in replies[-1]

    # No matching jobs
    cron_mgr.trigger_jobs_by_channel = AsyncMock(return_value=[])
    await chatbot.execute_command_from_text("/cron", reply_func, channel_id="ch2")
    assert "No cronjobs" in replies[-1]

    # Missing channel id
    await chatbot.execute_command_from_text("/cron", reply_func)
    assert "Channel ID is required" in replies[-1]


@pytest.mark.asyncio
async def test_resolve_or_create_session_passes_role_to_build_sys_prompt(tmp_path: Path) -> None:
    """Verify _resolve_or_create_session passes session= and role= to build_sys_prompt without reopening DB."""
    temp_db = str(tmp_path / "test_role_kwarg.db")
    db_mgr = DatabaseManager(temp_db)
    db_mgr.init_tables()

    roles_dir = tmp_path / "roles"
    (roles_dir / "default").mkdir(parents=True)
    (roles_dir / "writer").mkdir(parents=True)
    (roles_dir / "default" / "intro.md").write_text("Default intro", encoding="utf-8")
    (roles_dir / "writer" / "intro.md").write_text("Writer intro", encoding="utf-8")

    mock_cfg = KesokuConfig(
        workspace=WorkspaceConfig(sessions_dir=str(tmp_path / "sessions"), db_path=temp_db, roles_dir=str(roles_dir)),
        agent=AgentConfig(user_prompts=[]),
        agent_working_dir=str(tmp_path),
    )

    with (
        patch("kesoku.gateway.chatbot.base.get_config", return_value=mock_cfg),
        patch("kesoku.agent.prompt.get_config", return_value=mock_cfg),
    ):
        mock_gateway = Gateway(context=KesokuContext(config=mock_cfg, db=db_mgr))
        chatbot = MockChatbot(chatbot_id="mock_bot", gateway=mock_gateway)

        # 1. Create initial default session
        dto1 = InboundMessageDTO(sender_id="u1", channel_id="c1", text="First", timestamp=1000.0)
        session_def, created = await chatbot._resolve_or_create_session(dto1)
        assert created is True

        # 2. Existing default session: build_sys_prompt receives session= and role="default",
        # and prompt.DatabaseManager is never instantiated.
        dto2 = InboundMessageDTO(
            sender_id="u1",
            channel_id="c1",
            text="Second",
            timestamp=1002.0,
            custom_prompt="Extra context",
        )
        with (
            patch("kesoku.gateway.chatbot.base.build_sys_prompt", wraps=real_build_sys_prompt) as spy_bsp,
            patch(
                "kesoku.agent.prompt.DatabaseManager",
                side_effect=AssertionError("DatabaseManager should not be opened when role is pre-resolved"),
            ),
        ):
            resolved_def, created2 = await chatbot._resolve_or_create_session(dto2)
            assert created2 is False
            spy_bsp.assert_called_once_with(custom_prompt="Extra context", session=ANY, role="default", compact=False)
            assert spy_bsp.call_args.kwargs["session"].id == session_def.id
            assert spy_bsp.call_args.kwargs["role"] == "default"
            assert resolved_def.id == session_def.id

        # 3. Switch channel role to 'writer' and verify role="writer" is forwarded
        await chatbot.update_role_by_channel("c1", "writer")
        dto3 = InboundMessageDTO(sender_id="u1", channel_id="c1", text="Third", timestamp=1004.0)
        with patch("kesoku.gateway.chatbot.base.build_sys_prompt", wraps=real_build_sys_prompt) as spy_bsp_writer:
            resolved_writer, created3 = await chatbot._resolve_or_create_session(dto3)
            assert created3 is False
            spy_bsp_writer.assert_called_once_with(custom_prompt=None, session=ANY, role="writer", compact=False)
            assert spy_bsp_writer.call_args.kwargs["session"].id == resolved_writer.id
            assert spy_bsp_writer.call_args.kwargs["role"] == "writer"

        # 4. Empty string current_role falls back to role=None rather than forcing role=""
        with (
            patch.object(
                mock_gateway.db,
                "get_channel_role_with_inheritance",
                new=AsyncMock(return_value=""),
            ),
            patch("kesoku.gateway.chatbot.base.build_sys_prompt", wraps=real_build_sys_prompt) as spy_bsp_empty,
        ):
            existing_empty = Session(id="sess_empty_role", title="Empty Role", role_name="")
            with patch.object(
                mock_gateway.db,
                "get_session_by_channel",
                new=AsyncMock(return_value=existing_empty),
            ):
                dto4 = InboundMessageDTO(sender_id="u1", channel_id="c1", text="Fourth", timestamp=1006.0)
                await chatbot._resolve_or_create_session(dto4)
                spy_bsp_empty.assert_called_once_with(
                    custom_prompt=None, session=existing_empty, role=None, compact=False
                )


@pytest.mark.asyncio
async def test_self_healing_notification_adapts_to_active_inline_media_rules() -> None:
    """V9: `_inject_self_healing_notification` points to ```media when rules are active, else keeps legacy copy."""
    mock_gw = MagicMock(spec=Gateway)
    mock_gw.db = AsyncMock()
    mock_gw.post = AsyncMock()
    mock_gw.db.get_session = AsyncMock(return_value=Session(id="s1", title="T", role="helper"))

    bot = MockChatbot(gateway=mock_gw, chatbot_id="app")
    bot._get_staging_files_list = AsyncMock(return_value=["old.png"])  # type: ignore[method-assign]
    msg = Message(
        session_id="s1",
        chatbot_id="app",
        channel_id="c1",
        sender="Agent",
        role=MessageRole.ASSISTANT,
        content="[file: missing.png]",
    )

    cfg_with_media = KesokuConfig(
        agent=AgentConfig(inline_media=[InlineMediaRule(kind="image", command=["gen", "{output}"])])
    )
    with patch("kesoku.gateway.chatbot.base.get_config", return_value=cfg_with_media):
        await bot._inject_self_healing_notification(
            {"type": "file", "path": "missing.png"},
            "missing.png",
            "/tmp/missing.png",
            msg,
            FileNotFoundError("not found"),
        )
    posted_media = mock_gw.post.await_args_list[-1].args[0]
    assert "```media" in posted_media.content
    assert "old.png" in posted_media.content

    cfg_no_media = KesokuConfig(agent=AgentConfig(inline_media=[]))
    with patch("kesoku.gateway.chatbot.base.get_config", return_value=cfg_no_media):
        await bot._inject_self_healing_notification(
            {"type": "file", "path": "missing.png"},
            "missing.png",
            "/tmp/missing.png",
            msg,
            FileNotFoundError("not found"),
        )
    posted_legacy = mock_gw.post.await_args_list[-1].args[0]
    assert "```media" not in posted_legacy.content
    assert "inspect your generated filenames" in posted_legacy.content


@pytest.mark.asyncio
async def test_watch_deferred_attachment_retries_transient_errors_and_fails_fast_on_permanent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V11: transient upload errors retry up to 3 times; non-transient errors fail immediately without retry."""
    mock_gw = MagicMock(spec=Gateway)
    mock_gw.db = AsyncMock()
    bot = MockChatbot(gateway=mock_gw, chatbot_id="app")
    bot._set_deferred_entry_state = AsyncMock()  # type: ignore[method-assign]
    bot._safe_fail_deferred = AsyncMock()  # type: ignore[method-assign]
    monkeypatch.setattr("kesoku.gateway.chatbot.base.DEFERRED_DELIVERY_RETRY_DELAYS", (0.0, 0.0, 0.0))

    target = tmp_path / "shot.png"
    target.write_bytes(b"PNGDATA")
    msg = Message(
        session_id="s1",
        chatbot_id="app",
        channel_id="c1",
        sender="Agent",
        role=MessageRole.ASSISTANT,
        content="[file: shot.png]",
    )
    marker = {"job_id": "j1", "created_at": 1.0, "timeout_sec": 60}
    seg = {"type": "file", "path": "shot.png"}

    # 1. Two transient errors (ConnectionError + ENGINE_OFFLINE) followed by success -> delivered
    attempts = 0

    async def _flaky_deliver(*_args: object) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("relay dropped")
        if attempts == 2:
            raise ProtocolError("ENGINE_OFFLINE", "relay offline")

    bot.deliver_deferred_attachment = AsyncMock(side_effect=_flaky_deliver)  # type: ignore[method-assign]
    await bot._watch_deferred_attachment(msg, 0, str(target), marker, handle="h1", segment=seg)
    assert attempts == 3
    bot._set_deferred_entry_state.assert_awaited_with(msg, 0, "delivered")
    bot._safe_fail_deferred.assert_not_awaited()

    # 2. Non-transient ValueError fails immediately on first attempt without retrying
    bot._set_deferred_entry_state.reset_mock()
    bot._safe_fail_deferred.reset_mock()
    bot.deliver_deferred_attachment = AsyncMock(side_effect=ValueError("bad payload"))  # type: ignore[method-assign]
    await bot._watch_deferred_attachment(msg, 0, str(target), marker, handle="h2", segment=seg)
    assert bot.deliver_deferred_attachment.await_count == 1
    bot._set_deferred_entry_state.assert_awaited_with(msg, 0, "failed", reason="附件上传失败")
    bot._safe_fail_deferred.assert_awaited_once()


@pytest.mark.asyncio
async def test_self_healing_notification_inherits_whitelisted_parent_metadata() -> None:
    """K2: `_inject_self_healing_notification` copies whitelisted parent metadata and degrades cleanly."""
    stored: dict[str, Message] = {}
    mock_gw = MagicMock(spec=Gateway)
    mock_gw.db = AsyncMock()
    mock_gw.db.get_session = AsyncMock(return_value=Session(id="s1", title="T", role="helper"))
    mock_gw.db.get_message = AsyncMock(side_effect=lambda mid: stored.get(mid))
    posted: list[Message] = []

    async def _capture_post(m: Message) -> None:
        stored[m.id] = m
        posted.append(m)

    mock_gw.post = AsyncMock(side_effect=_capture_post)
    bot = MockChatbot(gateway=mock_gw, chatbot_id="app")
    bot._get_staging_files_list = AsyncMock(return_value=["existing.png"])  # type: ignore[method-assign]

    # 1. Parent carries all 4 whitelisted keys + non-whitelisted keys -> only whitelisted keys are copied.
    parent_full = Message(
        id="user_1",
        session_id="s1",
        chatbot_id="app",
        channel_id="c1",
        sender="User",
        role=MessageRole.USER,
        content="hi",
        metadata={
            "llm_override": {"thinking_level": "medium", "model": "gemini-test"},
            "mode_prefs": {"show_thoughts": True},
            "reply_channel": True,
            "ignore_context_globs": ["10-game-*.md"],
            "device_id": "dev-9",
            "attachments": [{"path": "a.png"}],
            "display_text": "hi",
            "mode_hint": "fast",
            "client_message_id": "cm-1",
        },
    )
    stored[parent_full.id] = parent_full
    reply_1 = Message(
        id="asst_1",
        session_id="s1",
        chatbot_id="app",
        channel_id="c1",
        sender="Agent",
        role=MessageRole.ASSISTANT,
        content="[file: missing.png]",
        parent_id=parent_full.id,
    )
    with patch("kesoku.gateway.chatbot.base.get_config", return_value=KesokuConfig()):
        await bot._inject_self_healing_notification(
            {"type": "file", "path": "missing.png"},
            "missing.png",
            "/tmp/missing.png",
            reply_1,
            FileNotFoundError("not found"),
        )
    heal_1 = posted[-1]
    assert heal_1.metadata == {
        "is_self_healing_retry": True,
        "failed_path": "missing.png",
        "llm_override": {"thinking_level": "medium", "model": "gemini-test"},
        "mode_prefs": {"show_thoughts": True},
        "reply_channel": True,
        "ignore_context_globs": ["10-game-*.md"],
    }
    # Deep copy: mutating parent does not mutate healing metadata.
    parent_full.metadata["llm_override"]["thinking_level"] = "low"
    assert heal_1.metadata["llm_override"]["thinking_level"] == "medium"

    # 2. Chained self-healing (reply_2 has parent_id = heal_1.id) continues inheriting all 4 keys.
    reply_2 = Message(
        id="asst_2",
        session_id="s1",
        chatbot_id="app",
        channel_id="c1",
        sender="Agent",
        role=MessageRole.ASSISTANT,
        content="[file: missing2.png]",
        parent_id=heal_1.id,
    )
    with patch("kesoku.gateway.chatbot.base.get_config", return_value=KesokuConfig()):
        await bot._inject_self_healing_notification(
            {"type": "file", "path": "missing2.png"},
            "missing2.png",
            "/tmp/missing2.png",
            reply_2,
            FileNotFoundError("not found"),
        )
    heal_2 = posted[-1]
    assert heal_2.metadata["llm_override"] == {"thinking_level": "medium", "model": "gemini-test"}
    assert heal_2.metadata["mode_prefs"] == {"show_thoughts": True}
    assert heal_2.metadata["reply_channel"] is True
    assert heal_2.metadata["ignore_context_globs"] == ["10-game-*.md"]
    assert heal_2.metadata["failed_path"] == "missing2.png"

    # 3. Parent without whitelisted keys -> healing metadata has only the base 2 keys.
    parent_plain = Message(
        id="user_plain",
        session_id="s1",
        chatbot_id="app",
        channel_id="c1",
        sender="User",
        role=MessageRole.USER,
        content="plain",
        metadata={"device_id": "dev-2", "mode_hint": "normal"},
    )
    stored[parent_plain.id] = parent_plain
    reply_plain = Message(
        id="asst_plain",
        session_id="s1",
        chatbot_id="app",
        channel_id="c1",
        sender="Agent",
        role=MessageRole.ASSISTANT,
        content="[file: nope.png]",
        parent_id=parent_plain.id,
    )
    with patch("kesoku.gateway.chatbot.base.get_config", return_value=KesokuConfig()):
        await bot._inject_self_healing_notification(
            {"type": "file", "path": "nope.png"},
            "nope.png",
            "/tmp/nope.png",
            reply_plain,
            FileNotFoundError("not found"),
        )
    assert posted[-1].metadata == {"is_self_healing_retry": True, "failed_path": "nope.png"}

    # 4. Missing parent_id or nonexistent parent -> gracefully degrades to the base 2 keys.
    for bad_parent_id in (None, "nonexistent_parent_id"):
        reply_orphan = Message(
            session_id="s1",
            chatbot_id="app",
            channel_id="c1",
            sender="Agent",
            role=MessageRole.ASSISTANT,
            content="[file: orphan.png]",
            parent_id=bad_parent_id,
        )
        with patch("kesoku.gateway.chatbot.base.get_config", return_value=KesokuConfig()):
            await bot._inject_self_healing_notification(
                {"type": "file", "path": "orphan.png"},
                "orphan.png",
                "/tmp/orphan.png",
                reply_orphan,
                FileNotFoundError("not found"),
            )
        assert posted[-1].metadata == {"is_self_healing_retry": True, "failed_path": "orphan.png"}


