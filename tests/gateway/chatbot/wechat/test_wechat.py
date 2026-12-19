"""Unit tests for Kesoku WeChat chatbot adapter."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kesoku.config import KesokuConfig, WechatConfig
from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.db import Message, Session
from kesoku.gateway.chatbot.wechat.adapter import (
    WechatChatbot,
    _guess_chat_type,
    _looks_like_chatty_line_for_weixin,
    _normalize_markdown_blocks,
    _split_text_for_weixin_delivery,
    _wrap_copy_friendly_lines_for_weixin,
)
from kesoku.gateway.gateway import Gateway


def mock_http_method(
    mock_method: MagicMock,
    response_json: str = '{"ret": 0, "errcode": 0}',
    ok: bool = True,
) -> None:
    """Configure a MagicMock to act as an aiohttp async context manager returning a mock response."""
    mock_response = MagicMock()
    mock_response.ok = ok
    mock_response.status = 200 if ok else 400
    mock_response.text = AsyncMock(return_value=response_json)
    mock_response.read = AsyncMock(return_value=response_json.encode("utf-8"))

    mock_method.return_value.__aenter__ = AsyncMock(return_value=mock_response)
    mock_method.return_value.__aexit__ = AsyncMock()


@pytest.fixture
def mock_config(tmp_path) -> KesokuConfig:
    """Provide a mock Kesoku configuration with WeChat enabled."""
    cfg = KesokuConfig()
    cfg.workspace.sessions_dir = str(tmp_path / "sessions")
    cfg.workspace.db_path = str(tmp_path / "kesoku.db")
    cfg.workspace.skills_dir = str(tmp_path / "skills")
    cfg.wechat = WechatConfig(
        enabled=True,
        chatbot_id="wechat_test",
        account_id="test_bot_id",
        token="test_token_123",
        base_url="https://test.ilink.com",
    )
    return cfg


@pytest.fixture
def mock_gateway() -> MagicMock:
    """Provide a mock Gateway instance."""
    gw = MagicMock(spec=Gateway)
    db = AsyncMock()
    gw.db = db
    db.get_session_by_channel = AsyncMock(return_value=None)
    db.update_session_updated_at = AsyncMock()
    db.update_message_status = AsyncMock()
    gw.create_session = AsyncMock(return_value=Session(id="sess123", title="Test WeChat Session"))
    gw.post = AsyncMock()
    gw.agent = MagicMock()
    return gw


def test_guess_chat_type() -> None:
    """Test chat type guesser logic."""
    # DM cases
    msg1 = {"from_user_id": "user123", "msg_type": 1}
    assert _guess_chat_type(msg1, "bot123") == ("dm", "user123")

    # Group cases
    msg2 = {"room_id": "room_xyz", "from_user_id": "user123"}
    assert _guess_chat_type(msg2, "bot123") == ("group", "room_xyz")

    msg3 = {"to_user_id": "room_xyz", "msg_type": 1}
    assert _guess_chat_type(msg3, "bot123") == ("group", "room_xyz")


def test_normalize_markdown_blocks() -> None:
    """Test normalizing markdown headers for WeChat."""
    content = "# First Heading\nSome text\n## Second Heading\nMore text"
    normalized = _normalize_markdown_blocks(content)
    assert "【First Heading】" in normalized
    assert "**Second Heading**" in normalized


def test_wrap_copy_friendly_lines_for_weixin() -> None:
    """Test copy friendly line wrapping for WeChat."""
    long_line = "hello " * 30
    wrapped = _wrap_copy_friendly_lines_for_weixin(long_line)
    assert len(wrapped.splitlines()) >= 2


def test_looks_like_chatty_line_for_weixin() -> None:
    """Test checking if a line looks like chat utterance."""
    assert _looks_like_chatty_line_for_weixin("Hello how are you?") is True
    assert _looks_like_chatty_line_for_weixin("> Quoted text") is False
    assert _looks_like_chatty_line_for_weixin("- List item") is False


def test_split_text_for_weixin_delivery() -> None:
    """Test text splitting/chunking under limit."""
    short_text = "Hello world"
    chunks = _split_text_for_weixin_delivery(short_text, max_length=20)
    assert chunks == ["Hello world"]

    long_text = "a" * 50
    chunks2 = _split_text_for_weixin_delivery(long_text, max_length=20)
    assert len(chunks2) == 3
    assert chunks2[0] == "a" * 20


@pytest.mark.asyncio
async def test_init_disabled_raises_value_error() -> None:
    """Test WeChat initialization when disabled raises ValueError."""
    cfg = KesokuConfig()
    cfg.wechat = WechatConfig(enabled=False)
    gw = MagicMock(spec=Gateway)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=cfg):
        with pytest.raises(ValueError, match="WeChat chatbot is disabled"):
            WechatChatbot(chatbot_id="wechat", gateway=gw)


@pytest.mark.asyncio
async def test_init_missing_params_raises_value_error() -> None:
    """Test WeChat initialization with missing credentials raises ValueError."""
    cfg = KesokuConfig()
    cfg.wechat = WechatConfig(enabled=True, account_id="", token="")
    gw = MagicMock(spec=Gateway)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=cfg):
        with pytest.raises(ValueError, match="account_id or token is missing"):
            WechatChatbot(chatbot_id="wechat", gateway=gw)


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_chatbot_process_message(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Test processing incoming WeChat text messages."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session

    # Mock ClientSession POST / GET
    mock_session.post = MagicMock()
    mock_http_method(mock_session.post)
    mock_session.get = MagicMock()
    mock_http_method(mock_session.get)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot._poll_session = mock_session
        bot._send_session = mock_session

        # Simulate incoming MESSAGE payload
        inbound_payload = {
            "from_user_id": "user_alice",
            "to_user_id": "test_bot_id",
            "message_id": "msg_001",
            "context_token": "ctx_tok_999",
            "item_list": [{"type": 1, "text_item": {"text": "Hello from WeChat!"}}],
        }

        # Inbound processing
        await bot._process_message(inbound_payload)

        # Verify context token was saved
        assert bot._token_store.get("test_bot_id", "user_alice") == "ctx_tok_999"

        # Verify session retrieval
        mock_gateway.db.get_session_by_channel.assert_called_once_with("wechat_test", "user_alice")

        # Verify new session creation
        mock_gateway.create_session.assert_called_once()
        create_args = mock_gateway.create_session.call_args[1]
        assert create_args["title"] == "Default DM Session on wechat_test"
        assert "WeChat Platforms Instructions" in create_args["custom_prompt"]

        # Verify gateway.post
        mock_gateway.post.assert_called_once()
        posted = mock_gateway.post.call_args[0][0]
        assert posted.role == MessageRole.USER
        assert posted.content == "Hello from WeChat!"
        assert posted.sender == "user_alice"
        assert posted.status == MessageStatus.PENDING_AGENT


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_chatbot_process_message_with_sys_prompt_file(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Test custom configurable system prompt file inclusion."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session
    mock_session.post = MagicMock()
    mock_http_method(mock_session.post)
    mock_session.get = MagicMock()
    mock_http_method(mock_session.get)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as tmp_sys_prompt:
        tmp_sys_prompt.write("Custom wechat prompt instructions go here.")
        tmp_sys_prompt_path = tmp_sys_prompt.name

    try:
        mock_config.wechat.sys_prompt_file = tmp_sys_prompt_path

        with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
            bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
            bot._poll_session = mock_session
            bot._send_session = mock_session

            inbound_payload = {
                "from_user_id": "user_alice",
                "to_user_id": "test_bot_id",
                "message_id": "msg_001",
                "item_list": [{"type": 1, "text_item": {"text": "Hello from WeChat!"}}],
            }

            await bot._process_message(inbound_payload)

            # Verify new session custom prompt includes the custom system prompt file instructions
            mock_gateway.create_session.assert_called_once()
            create_args = mock_gateway.create_session.call_args[1]
            custom_prompt = create_args["custom_prompt"]
            assert "Custom wechat prompt instructions go here." in custom_prompt
    finally:
        if os.path.exists(tmp_sys_prompt_path):
            os.unlink(tmp_sys_prompt_path)


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_chatbot_send_text(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Test sending assistant final response to WeChat."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session
    mock_session.post = MagicMock()
    mock_http_method(mock_session.post, response_json='{"ret": 0, "errcode": 0}')

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot._poll_session = mock_session
        bot._send_session = mock_session

        # Outbound message from model
        outbound_msg = Message(
            id="msg_out_999",
            session_id="sess123",
            chatbot_id="wechat_test",
            channel_id="user_alice",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="Hello from assistant!",
        )

        await bot.handle_message(outbound_msg)

        # Verify EP_SEND_MESSAGE post call was made
        mock_session.post.assert_called_once()
        post_args = mock_session.post.call_args
        url = post_args[0][0]
        assert "ilink/bot/sendmessage" in url
        body = json.loads(post_args[1]["data"])
        assert body["msg"]["to_user_id"] == "user_alice"
        assert body["msg"]["item_list"][0]["text_item"]["text"] == "Hello from assistant!"

        # Verify status was updated to DELIVERED
        mock_gateway.db.update_message_status.assert_called_once_with("msg_out_999", MessageStatus.DELIVERED)


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_chatbot_slash_command_clear(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Test that /clear or /reset command deletes session and history."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session
    mock_session.post = MagicMock()
    mock_http_method(mock_session.post, response_json='{"ret": 0, "errcode": 0}')

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot._poll_session = mock_session
        bot._send_session = mock_session

        # Mock active agent
        mock_agent = MagicMock()
        mock_agent.stop_session_worker = AsyncMock()
        mock_gateway.agent = mock_agent

        # Mock existing session
        mock_gateway.db.get_session_by_channel.return_value = Session(id="sess123", title="Active Session")

        inbound_payload = {
            "from_user_id": "user_alice",
            "to_user_id": "test_bot_id",
            "message_id": "msg_001",
            "item_list": [{"type": 1, "text_item": {"text": "/clear"}}],
        }

        # Handle message containing command
        await bot._process_message(inbound_payload)

        # Verify session worker was stopped
        mock_agent.stop_session_worker.assert_called_once_with("sess123", immediate=True)

        # Verify new session creation was triggered via gateway
        mock_gateway.create_session.assert_called_once_with(
            session_id=None,
            title="Default DM Session on wechat_test",
            chatbot_id="wechat_test",
            channel_id="user_alice",
        )

        # Verify confirmation message was sent
        mock_session.post.assert_called_once()
        body = json.loads(mock_session.post.call_args[1]["data"])
        assert "New session" in body["msg"]["item_list"][0]["text_item"]["text"]
        assert "preserved" in body["msg"]["item_list"][0]["text_item"]["text"]


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_chatbot_slash_command_status(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Test that /status command returns session metrics."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session
    mock_session.post = MagicMock()
    mock_http_method(mock_session.post, response_json='{"ret": 0, "errcode": 0}')

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot._poll_session = mock_session
        bot._send_session = mock_session

        mock_gateway.db.get_session_by_channel.return_value = Session(id="sess123", title="Active Session")

        # Mock history containing metrics
        mock_history = [
            Message(
                id="msg1",
                session_id="sess123",
                chatbot_id="wechat_test",
                channel_id="user_alice",
                sender="Alice",
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content="hi",
            ),
            Message(
                id="msg2",
                session_id="sess123",
                chatbot_id="wechat_test",
                channel_id="user_alice",
                sender="Kesoku",
                role=MessageRole.ASSISTANT,
                type=MessageType.TEXT,
                content="hello",
                metadata={
                    "turn_metrics": {
                        "session_turns": 1,
                        "context_tokens": 3000,
                        "turn_tool_calls": 2,
                        "turn_tokens": 150,
                        "turn_time": 1.5,
                    }
                },
            ),
        ]
        mock_gateway.db.get_session_history.return_value = mock_history
        mock_gateway.db.get_session_turns_count = AsyncMock(return_value=1)

        inbound_payload = {
            "from_user_id": "user_alice",
            "to_user_id": "test_bot_id",
            "message_id": "msg_001",
            "item_list": [{"type": 1, "text_item": {"text": "/status"}}],
        }

        await bot._process_message(inbound_payload)

        # Verify status reply content
        mock_session.post.assert_called_once()
        body = json.loads(mock_session.post.call_args[1]["data"])
        status_text = body["msg"]["item_list"][0]["text_item"]["text"]
        assert "Current Stats" in status_text
        assert "Session: 1 turns" in status_text
        assert "Context: 3K tokens" in status_text
        assert "Tool Calls: 2" in status_text
        assert "Time: 1.5s" in status_text


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_chatbot_trigger_cronjob(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Test that trigger_cronjob successfully creates session and posts message."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session
    mock_session.post = MagicMock()
    mock_http_method(mock_session.post)
    mock_session.get = MagicMock()
    mock_http_method(mock_session.get)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot._poll_session = mock_session
        bot._send_session = mock_session

        # Run trigger_cronjob
        await bot.trigger_cronjob(
            channel_id="user_alice",
            prompt_content="Execute scheduled system check",
            mention_user_id="12345",
        )

        # Verify new session was created
        mock_gateway.create_session.assert_called_once()
        create_args = mock_gateway.create_session.call_args[1]
        assert "WeChat Scheduled Job user_alice" in create_args["title"]

        # Verify gateway.post was called
        mock_gateway.post.assert_called_once()
        posted = mock_gateway.post.call_args[0][0]
        assert posted.role == MessageRole.USER
        assert "Execute scheduled system check" in posted.content
        assert "@12345" in posted.content


def test_context_token_store_get_all_channels() -> None:
    """Test that ContextTokenStore.get_all_channels returns only channels for the given account."""
    from kesoku.gateway.chatbot.wechat.adapter import ContextTokenStore

    store = ContextTokenStore(persist_path=None)
    store.set("acc1", "userA", "tokA")
    store.set("acc1", "userB", "tokB")
    store.set("acc2", "userC", "tokC")

    assert sorted(store.get_all_channels("acc1")) == ["userA", "userB"]
    assert store.get_all_channels("acc2") == ["userC"]
    assert store.get_all_channels("acc3") == []


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_inbound_image_mime_sniffing(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Verify WeChat inbound image processing sniffs magic bytes to assign corrected mime type."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session
    mock_session.post = MagicMock()
    mock_http_method(mock_session.post)
    mock_session.get = MagicMock()
    mock_http_method(mock_session.get)

    # Explicitly disable attachment-only grace window so the image ingests immediately in this MIME-sniffing test.
    mock_config.wechat.attachment_only_grace_seconds = 0.0

    # Setup decrypted data with PNG magic bytes
    png_bytes = b"\x89PNG\r\n\x1a\nfake_png_content"

    from unittest.mock import mock_open

    with (
        patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config),
        patch(
            "kesoku.gateway.chatbot.wechat.adapter.WeChatMediaManager.download_and_decrypt",
            return_value=png_bytes,
        ) as mock_dl,
        patch("builtins.open", mock_open()) as mock_file_open,
    ):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot._poll_session = mock_session
        bot._send_session = mock_session

        inbound_payload = {
            "from_user_id": "user_alice",
            "to_user_id": "test_bot_id",
            "message_id": "msg_002",
            "item_list": [
                {
                    "type": 2,  # ITEM_IMAGE
                    "image_item": {
                        "aeskey": "1234567890abcdef1234567890abcdef",
                        "media": {
                            "encrypt_query_param": "query_val",
                        },
                    },
                }
            ],
        }

        await bot._process_message(inbound_payload)

        # Verify that gateway.post is called with a message containing attachments metadata
        mock_gateway.post.assert_called_once()
        posted_msg = mock_gateway.post.call_args[0][0]
        assert "attachments" in posted_msg.metadata
        attachments = posted_msg.metadata["attachments"]
        assert len(attachments) == 1
        # The mime type should be correctly identified as image/png and the extension should be .png
        assert attachments[0]["mime_type"] == "image/png"
        assert attachments[0]["filename"].endswith(".png")


def test_compress_large_image() -> None:
    """Verify that _compress_image successfully reduces the size of a large image."""
    import io
    import random

    from PIL import Image, ImageDraw

    from kesoku.gateway.chatbot.wechat.adapter import _compress_image

    # Generate a large 2000x2000 RGBA image with random high-entropy lines to prevent PNG compression
    img = Image.new("RGBA", (2000, 2000), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)
    random.seed(42)
    for _ in range(1000):
        x0 = random.randint(0, 2000)
        y0 = random.randint(0, 2000)
        x1 = random.randint(0, 2000)
        y1 = random.randint(0, 2000)
        draw.line(
            [(x0, y0), (x1, y1)],
            fill=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255), 255),
            width=15,
        )

    out = io.BytesIO()
    img.save(out, format="PNG")
    original_bytes = out.getvalue()

    assert len(original_bytes) > 500_000  # Ensure it's > 500KB

    # Compress the image using our helper to be under 200KB
    compressed_bytes = _compress_image(original_bytes, max_size=200_000)

    # Verify that it was successfully compressed to under 200KB
    assert len(compressed_bytes) < len(original_bytes)
    assert len(compressed_bytes) <= 200_000

    # Verify the compressed image is a valid JPEG
    compressed_img = Image.open(io.BytesIO(compressed_bytes))
    assert compressed_img.format == "JPEG"


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_chatbot_send_file_retry_success(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
    tmp_path,
) -> None:
    """Test that send_file_segment retries and succeeds if a later attempt is successful."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session

    # Create dummy outbound file
    dummy_file = tmp_path / "test.png"
    dummy_file.write_bytes(b"dummy_content")

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot._poll_session = mock_session
        bot._send_session = mock_session

        # Mock _send_file to fail on first attempt and succeed on second
        call_count = 0

        async def mock_send_file_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("Temporary CDN error")
            return "msg_ok"

        bot._send_file = AsyncMock(side_effect=mock_send_file_side_effect)

        outbound_msg = Message(
            id="msg_file_1",
            session_id="sess123",
            chatbot_id="wechat_test",
            channel_id="user_alice",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="image.png",
        )

        # We patch asyncio.sleep to speed up the test execution
        with patch("asyncio.sleep", AsyncMock()) as mock_sleep:
            await bot.send_file_segment("user_alice", str(dummy_file), outbound_msg)

            # Verify asyncio.sleep was called once (after first failure)
            mock_sleep.assert_called_once_with(2)

        # Verify _send_file was called twice
        assert call_count == 2


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_chatbot_send_voice_reverted(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Test that send_voice_segment delegates directly to send_file_segment."""
    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot._poll_session = mock_session
        bot._send_session = mock_session

        bot.send_file_segment = AsyncMock()
        outbound_msg = Message(
            id="msg_v1",
            session_id="s1",
            chatbot_id="wechat_test",
            channel_id="u1",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="voice.wav",
        )
        await bot.send_voice_segment("u1", "voice.wav", outbound_msg)
        bot.send_file_segment.assert_called_once_with("u1", "voice.wav", outbound_msg)


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_ilink_client_upload_ciphertext_success_header(
    mock_session_cls: MagicMock,
) -> None:
    """Test upload_ciphertext successfully retrieves param from x-encrypted-param header."""
    from kesoku.gateway.chatbot.wechat.client import ILinkClient

    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session

    mock_response = MagicMock()
    mock_response.ok = True
    mock_response.status = 200
    mock_response.text = AsyncMock(return_value="")
    mock_response.headers = {"x-encrypted-param": "header_param_value"}

    mock_session.post.return_value.__aenter__ = AsyncMock(return_value=mock_response)
    mock_session.post.return_value.__aexit__ = AsyncMock()

    client = ILinkClient(mock_session, base_url="https://test.ilink.com", token="token")
    result = await client.upload_ciphertext(b"ciphertext", "https://upload.url")

    assert result == "header_param_value"


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_ilink_client_upload_ciphertext_success_json(
    mock_session_cls: MagicMock,
) -> None:
    """Test upload_ciphertext falls back to JSON body if header is missing."""
    from kesoku.gateway.chatbot.wechat.client import ILinkClient

    mock_session = MagicMock()
    mock_session_cls.return_value = mock_session

    mock_response = MagicMock()
    mock_response.ok = True
    mock_response.status = 200
    mock_response.text = AsyncMock(return_value='{"encrypted_query_param": "json_param_value"}')
    mock_response.headers = {}

    mock_session.post.return_value.__aenter__ = AsyncMock(return_value=mock_response)
    mock_session.post.return_value.__aexit__ = AsyncMock()

    client = ILinkClient(mock_session, base_url="https://test.ilink.com", token="token")
    result = await client.upload_ciphertext(b"ciphertext", "https://upload.url")

    assert result == "json_param_value"


@pytest.mark.asyncio
async def test_wechat_typing_keepalive_fetches_ticket_refreshes_and_stops(
    mock_config: KesokuConfig, mock_gateway: MagicMock
) -> None:
    """Typing keep-alive fetches missing ticket on first turn, refreshes periodically, and stops on delivery."""
    import asyncio

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot("wechat_test", mock_gateway, wechat_config=mock_config.wechat)
        bot.send_client = AsyncMock()
        bot.poll_client = AsyncMock()
        bot.poll_client.get_config = AsyncMock(return_value={"typing_ticket": "ticket_abc"})
        bot.send_client.send_typing = AsyncMock(return_value={"ret": 0})
        bot._typing_refresh_interval = 0.02

        bot._start_typing("user_1", sender_id="user_1", context_token="ctx_1")
        await asyncio.sleep(0.07)

        bot.poll_client.get_config.assert_awaited_once()
        start_calls = [c for c in bot.send_client.send_typing.await_args_list if c.kwargs.get("typing_status") == 1]
        assert len(start_calls) >= 2

        final_msg = Message(
            id="m_final",
            session_id="sess_1",
            chatbot_id="wechat_test",
            channel_id="user_1",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="done",
            status=MessageStatus.PENDING,
        )
        await bot.on_message_delivered(final_msg)
        assert "user_1" not in bot._typing_tasks
        stop_calls = [c for c in bot.send_client.send_typing.await_args_list if c.kwargs.get("typing_status") == 2]
        assert len(stop_calls) == 1


@pytest.mark.asyncio
async def test_wechat_typing_stops_on_delivery_failure(mock_config: KesokuConfig, mock_gateway: MagicMock) -> None:
    """Typing keep-alive stops cleanly when message delivery fails."""
    import asyncio

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot("wechat_test", mock_gateway, wechat_config=mock_config.wechat)
        bot.send_client = AsyncMock()
        bot.send_client.send_typing = AsyncMock(return_value={"ret": 0})
        bot._typing_cache.set("user_2", "ticket_xyz")
        bot._typing_refresh_interval = 0.05

        bot._start_typing("user_2", sender_id="user_2", context_token="ctx_2")
        await asyncio.sleep(0.02)
        assert "user_2" in bot._typing_tasks

        failed_msg = Message(
            id="m_fail",
            session_id="sess_2",
            chatbot_id="wechat_test",
            channel_id="user_2",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="boom",
            status=MessageStatus.PENDING,
        )
        await bot.on_message_delivery_failed(failed_msg, RuntimeError("net error"))
        assert "user_2" not in bot._typing_tasks
        stop_calls = [c for c in bot.send_client.send_typing.await_args_list if c.kwargs.get("typing_status") == 2]
        assert len(stop_calls) == 1


@pytest.mark.asyncio
async def test_wechat_tool_progress_hints_delay_throttle_and_cancel(
    mock_config: KesokuConfig, mock_gateway: MagicMock
) -> None:
    """Tool-call progress hints respect first delay, throttle interval, new-tool gating, and final-reply cancel."""
    import asyncio

    mock_config.wechat.progress_feedback = "status"
    mock_config.wechat.progress_delay_seconds = 0.04
    mock_config.wechat.progress_interval_seconds = 0.08

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot("wechat_test", mock_gateway, wechat_config=mock_config.wechat)
        bot.send_client = AsyncMock()
        bot.send_client.send_message = AsyncMock(return_value={"ret": 0})
        bot.send_client.send_typing = AsyncMock(return_value={"ret": 0})
        bot._typing_cache.set("u_prog", "ticket_p")
        bot._token_store.set("test_bot_id", "u_prog", "ctx_p")
        assert bot.supports_intermediate_messages() is True

        # 1. THOUGHT messages never send a bubble
        bot._reset_progress_state("sess_p", "u_prog")
        thought_msg = Message(
            id="t1",
            session_id="sess_p",
            chatbot_id="wechat_test",
            channel_id="u_prog",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            type=MessageType.THOUGHT,
            content="thinking...",
            status=MessageStatus.RESPONDED,
        )
        await bot.handle_intermediate_message(thought_msg)
        await asyncio.sleep(0.06)
        bot.send_client.send_message.assert_not_awaited()

        # 2. First tool call emits after progress_delay_seconds and re-pulses typing
        bot._reset_progress_state("sess_p", "u_prog")
        tc1 = Message(
            id="tc1",
            session_id="sess_p",
            chatbot_id="wechat_test",
            channel_id="u_prog",
            sender="web_search",
            role=MessageRole.TOOL,
            type=MessageType.TOOL_CALL,
            content="searching",
            status=MessageStatus.RESPONDED,
            metadata={"tool_name": "web_search"},
        )
        await bot.handle_intermediate_message(tc1)
        bot.send_client.send_message.assert_not_awaited()
        await asyncio.sleep(0.06)
        assert bot.send_client.send_message.await_count == 1
        assert bot.send_client.send_message.await_args.kwargs["text"] == "🔍 正在联网查询…"
        assert bot.send_client.send_typing.await_count >= 1

        # 3. No new tool call -> no second hint even after interval passes
        await asyncio.sleep(0.10)
        assert bot.send_client.send_message.await_count == 1

        # 4. New tool call after interval emits immediately
        tc2 = Message(
            id="tc2",
            session_id="sess_p",
            chatbot_id="wechat_test",
            channel_id="u_prog",
            sender="run_shell_command",
            role=MessageRole.TOOL,
            type=MessageType.TOOL_CALL,
            content="running",
            status=MessageStatus.RESPONDED,
            metadata={"tool_name": "run_shell_command"},
        )
        await bot.handle_intermediate_message(tc2)
        assert bot.send_client.send_message.await_count == 2
        assert bot.send_client.send_message.await_args.kwargs["text"] == "💻 正在执行任务…"

        # 5. Fast turn: final reply cancels pending delayed hint so zero extra bubbles are sent
        bot.send_client.send_message.reset_mock()
        bot._reset_progress_state("sess_fast", "u_prog")
        tc_fast = Message(
            id="tc_fast",
            session_id="sess_fast",
            chatbot_id="wechat_test",
            channel_id="u_prog",
            sender="read_file",
            role=MessageRole.TOOL,
            type=MessageType.TOOL_CALL,
            content="reading",
            status=MessageStatus.RESPONDED,
            metadata={"tool_name": "read_file"},
        )
        await bot.handle_intermediate_message(tc_fast)
        final_fast = Message(
            id="m_fast",
            session_id="sess_fast",
            chatbot_id="wechat_test",
            channel_id="u_prog",
            sender="Kesoku",
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="quick answer",
            status=MessageStatus.PENDING,
        )
        await bot.handle_message(final_fast)
        await asyncio.sleep(0.06)
        # Only the final reply was sent, never the delayed tool hint
        assert bot.send_client.send_message.await_count == 1
        assert bot.send_client.send_message.await_args.kwargs["text"] == "quick answer"


def test_turn_executor_resolves_wechat_llm_override() -> None:
    """TurnExecutor._resolve_llm applies WechatConfig model_name and thinking_level overrides."""
    from kesoku.agent.turn_executor import TurnExecutor

    cfg = KesokuConfig()
    cfg.wechat = WechatConfig(
        enabled=True,
        chatbot_id="wechat",
        model_name="gemini-4-hydrogen",
        thinking_level="low",
    )
    mock_context = MagicMock()
    mock_context.config = cfg
    expected_llm = MagicMock()
    mock_context.get_llm = MagicMock(return_value=expected_llm)

    executor = TurnExecutor.__new__(TurnExecutor)
    executor.context = mock_context
    executor.gateway = MagicMock()

    msg = Message(
        id="m1",
        session_id="s1",
        chatbot_id="wechat",
        channel_id="u1",
        sender="u1",
        role=MessageRole.USER,
        type=MessageType.TEXT,
        content="hi",
        status=MessageStatus.PENDING,
    )
    resolved = executor._resolve_llm(msg)
    assert resolved is expected_llm
    mock_context.get_llm.assert_called_once_with(
        model_name="gemini-4-hydrogen",
        thinking_level="low",
    )


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_send_file_segment_backoff_and_recompress_on_attempt_3(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """K4: send_file_segment backs off (2, 5, 10)s and forces image recompression starting on attempt 3."""
    import logging

    mock_session_cls.return_value = MagicMock()
    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.wechat.adapter"), "propagate", True)

    img_file = tmp_path / "card.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake_png_bytes")
    txt_file = tmp_path / "note.txt"
    txt_file.write_text("hello", encoding="utf-8")

    outbound_msg = Message(
        id="msg_k4",
        session_id="sess_k4",
        chatbot_id="wechat_test",
        channel_id="user_alice",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        type=MessageType.TEXT,
        content="card.png",
    )

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)

        # 1. Image fails attempts 1 & 2 with HTTP 500 -> sleeps [2, 5], attempt 3 receives force_compress=True.
        seen_kwargs: list[dict] = []

        async def _fail_twice(**kwargs):
            seen_kwargs.append(dict(kwargs))
            if len(seen_kwargs) <= 2:
                raise RuntimeError("CDN upload failed HTTP 500")
            return "ok"

        bot._send_file = AsyncMock(side_effect=_fail_twice)
        sleeps: list[float] = []

        async def _rec_sleep(sec: float) -> None:
            sleeps.append(sec)

        with (
            caplog.at_level(logging.INFO, logger="kesoku.gateway.chatbot.wechat.adapter"),
            patch("asyncio.sleep", side_effect=_rec_sleep),
        ):
            await bot.send_file_segment("user_alice", str(img_file), outbound_msg)

        assert sleeps == [2, 5]
        assert len(seen_kwargs) == 3
        assert not seen_kwargs[0].get("force_compress")
        assert not seen_kwargs[1].get("force_compress")
        assert seen_kwargs[2].get("force_compress") is True
        assert any("recompressed" in r.getMessage() for r in caplog.records)

        # 2. All 4 attempts fail -> sleeps [2, 5, 10] and attempts 3 & 4 both get force_compress=True.
        seen_kwargs.clear()
        sleeps.clear()

        async def _always_500(**kwargs):
            seen_kwargs.append(dict(kwargs))
            raise RuntimeError("CDN upload failed HTTP 500")

        bot._send_file = AsyncMock(side_effect=_always_500)
        with patch("asyncio.sleep", side_effect=_rec_sleep):
            with pytest.raises(RuntimeError, match="HTTP 500"):
                await bot.send_file_segment("user_alice", str(img_file), outbound_msg)
        assert sleeps == [2, 5, 10]
        assert [bool(k.get("force_compress")) for k in seen_kwargs] == [False, False, True, True]

        # 3. Non-image file does not receive force_compress=True on attempt 3.
        seen_kwargs.clear()
        sleeps.clear()
        bot._send_file = AsyncMock(side_effect=_fail_twice)
        with patch("asyncio.sleep", side_effect=_rec_sleep):
            await bot.send_file_segment("user_alice", str(txt_file), outbound_msg)
        assert sleeps == [2, 5]
        assert [bool(k.get("force_compress")) for k in seen_kwargs] == [False, False, False]

        # 4. `_send_file(..., force_compress=True)` compresses even small (<1 MiB) images.
        bot_real = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot_real.media_manager = MagicMock()
        bot_real.media_manager.encrypt_and_upload = AsyncMock(return_value="enc_param")
        bot_real.send_client = MagicMock()
        bot_real.send_client.send_raw_message = AsyncMock(return_value="sent_id")
        with patch("kesoku.gateway.chatbot.wechat.adapter._compress_image", return_value=b"jpeg-bytes") as mock_comp:
            await bot_real._send_file("user_alice", str(img_file), "tok", force_compress=True)
            mock_comp.assert_called_once()
            assert "max_size" not in mock_comp.call_args.kwargs
            assert bot_real.media_manager.encrypt_and_upload.await_args.kwargs["plaintext"] == b"jpeg-bytes"


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_send_file_compress_threshold_5mb(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
    tmp_path,
) -> None:
    """D26: Images 1-5 MiB upload lossless without compression; >5 MiB auto-compress under the 5 MiB ceiling."""
    from kesoku.gateway.chatbot.wechat.adapter import WECHAT_IMAGE_COMPRESS_THRESHOLD_BYTES

    mock_session_cls.return_value = MagicMock()
    assert WECHAT_IMAGE_COMPRESS_THRESHOLD_BYTES == 5 * 1024 * 1024

    mid_img = tmp_path / "mid.png"
    mid_bytes = b"\x89PNG\r\n\x1a\n" + (b"\x01" * (2 * 1024 * 1024))
    mid_img.write_bytes(mid_bytes)

    huge_img = tmp_path / "huge.png"
    huge_bytes = b"\x89PNG\r\n\x1a\n" + (b"\x02" * (WECHAT_IMAGE_COMPRESS_THRESHOLD_BYTES + 256))
    huge_img.write_bytes(huge_bytes)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot.media_manager = MagicMock()
        bot.media_manager.encrypt_and_upload = AsyncMock(return_value="enc_param")
        bot.send_client = MagicMock()
        bot.send_client.send_raw_message = AsyncMock(return_value="sent_id")

        with patch("kesoku.gateway.chatbot.wechat.adapter._compress_image", return_value=b"compressed") as mock_comp:
            await bot._send_file("user_alice", str(mid_img), "tok", force_compress=False)
            mock_comp.assert_not_called()
            assert bot.media_manager.encrypt_and_upload.await_args.kwargs["plaintext"] == mid_bytes

            await bot._send_file("user_alice", str(huge_img), "tok", force_compress=False)
            mock_comp.assert_called_once_with(huge_bytes, max_size=WECHAT_IMAGE_COMPRESS_THRESHOLD_BYTES)
            assert bot.media_manager.encrypt_and_upload.await_args.kwargs["plaintext"] == b"compressed"


@pytest.mark.asyncio
@patch("aiohttp.ClientSession")
async def test_wechat_send_file_video_compression_and_retry(
    mock_session_cls: MagicMock,
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
    tmp_path,
) -> None:
    """Video retries force ffmpeg compression from attempt 2; >5 MiB compresses proactively with safe fallback."""
    from kesoku.gateway.chatbot.wechat.adapter import (
        WECHAT_VIDEO_COMPRESS_THRESHOLD_BYTES,
        _compress_video,
    )

    mock_session_cls.return_value = MagicMock()
    assert WECHAT_VIDEO_COMPRESS_THRESHOLD_BYTES == 5 * 1024 * 1024

    mid_vid = tmp_path / "clip.mp4"
    mid_bytes = b"\x00\x00\x00\x18ftypmp42" + (b"\x01" * (3 * 1024 * 1024))
    mid_vid.write_bytes(mid_bytes)

    huge_vid = tmp_path / "huge.mp4"
    huge_bytes = b"\x00\x00\x00\x18ftypmp42" + (b"\x02" * (WECHAT_VIDEO_COMPRESS_THRESHOLD_BYTES + 256))
    huge_vid.write_bytes(huge_bytes)

    outbound_msg = Message(
        id="m_vid",
        session_id="s_vid",
        chatbot_id="wechat_test",
        channel_id="user_alice",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        type=MessageType.TEXT,
        content="clip.mp4",
    )

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)

        # 1. `send_file_segment` forces video compression starting on attempt 2 (attempts 2..4).
        seen_kwargs: list[dict] = []

        async def _always_500(**kwargs):
            seen_kwargs.append(dict(kwargs))
            raise RuntimeError("CDN upload failed HTTP 500")

        bot._send_file = AsyncMock(side_effect=_always_500)
        with patch("asyncio.sleep", new=AsyncMock()):
            with pytest.raises(RuntimeError, match="HTTP 500"):
                await bot.send_file_segment("user_alice", str(mid_vid), outbound_msg)
        assert [bool(k.get("force_compress")) for k in seen_kwargs] == [False, True, True, True]

        # 2. `_send_file` leaves <=5 MiB video untouched on attempt 1, compresses on force_compress=True or >5 MiB.
        bot_real = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
        bot_real.media_manager = MagicMock()
        bot_real.media_manager.encrypt_and_upload = AsyncMock(return_value="enc_vid")
        bot_real.send_client = MagicMock()
        bot_real.send_client.send_raw_message = AsyncMock(return_value="sent_vid")

        shrunk = b"\x00\x00\x00\x18ftypmp42small"
        with patch("kesoku.gateway.chatbot.wechat.adapter._compress_video", return_value=shrunk) as mock_vcomp:
            await bot_real._send_file("user_alice", str(mid_vid), "tok", force_compress=False)
            mock_vcomp.assert_not_called()
            assert bot_real.media_manager.encrypt_and_upload.await_args.kwargs["plaintext"] == mid_bytes

            await bot_real._send_file("user_alice", str(mid_vid), "tok", force_compress=True)
            mock_vcomp.assert_called_once_with(str(mid_vid))
            assert bot_real.media_manager.encrypt_and_upload.await_args.kwargs["plaintext"] == shrunk
            sent_payload = bot_real.send_client.send_raw_message.await_args.args[0]["item_list"][0]["video_item"]
            assert sent_payload["video_md5"] == hashlib.md5(shrunk).hexdigest()

            mock_vcomp.reset_mock()
            await bot_real._send_file("user_alice", str(huge_vid), "tok", force_compress=False)
            mock_vcomp.assert_called_once_with(str(huge_vid))
            assert bot_real.media_manager.encrypt_and_upload.await_args.kwargs["plaintext"] == shrunk

        # 3. Safe fallback to original bytes when `_compress_video` returns None (e.g. ffmpeg unavailable/failed).
        with patch("kesoku.gateway.chatbot.wechat.adapter._compress_video", return_value=None) as mock_none:
            await bot_real._send_file("user_alice", str(mid_vid), "tok", force_compress=True)
            mock_none.assert_called_once_with(str(mid_vid))
            assert bot_real.media_manager.encrypt_and_upload.await_args.kwargs["plaintext"] == mid_bytes

    # 4. `_compress_video` helper handles missing ffmpeg, successful shrink, and non-zero rc cleanly.
    small_src = tmp_path / "src.mp4"
    small_src.write_bytes(b"X" * 200)
    with patch("kesoku.gateway.chatbot.wechat.adapter.shutil.which", return_value=None):
        assert _compress_video(str(small_src)) is None

    def _fake_ffmpeg_ok(cmd: list[str], **_kwargs: object) -> MagicMock:
        Path(cmd[-1]).write_bytes(b"Y" * 50)
        return MagicMock(returncode=0, stderr=b"")

    with (
        patch("kesoku.gateway.chatbot.wechat.adapter.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("kesoku.gateway.chatbot.wechat.adapter.subprocess.run", side_effect=_fake_ffmpeg_ok) as mock_run,
    ):
        out = _compress_video(str(small_src))
        assert out == b"Y" * 50
        cmd_used = mock_run.call_args.args[0]
        assert "-movflags" in cmd_used and "+faststart" in cmd_used
        assert not Path(cmd_used[-1]).exists()

    def _fake_ffmpeg_fail(cmd: list[str], **_kwargs: object) -> MagicMock:
        Path(cmd[-1]).write_bytes(b"partial")
        return MagicMock(returncode=1, stderr=b"invalid input")

    with (
        patch("kesoku.gateway.chatbot.wechat.adapter.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("kesoku.gateway.chatbot.wechat.adapter.subprocess.run", side_effect=_fake_ffmpeg_fail) as mock_run_fail,
    ):
        assert _compress_video(str(small_src)) is None
        assert not Path(mock_run_fail.call_args.args[0][-1]).exists()


# ---------------------------------------------------------------------------------------------------------------
# D28: WeChat attachment-only grace merge window, ordering barrier, and at-least-once crash recovery
# ---------------------------------------------------------------------------------------------------------------


def _make_image_payload(
    *,
    msg_id: str,
    sender: str = "user_alice",
    room_id: str | None = None,
    context_token: str = "ctx_img",
    query_param: str = "q_img",
) -> dict:
    payload: dict = {
        "from_user_id": sender,
        "to_user_id": "test_bot_id",
        "message_id": msg_id,
        "context_token": context_token,
        "item_list": [
            {
                "type": 2,  # ITEM_IMAGE
                "image_item": {
                    "aeskey": "1234567890abcdef1234567890abcdef",
                    "media": {"encrypt_query_param": query_param},
                },
            }
        ],
    }
    if room_id:
        payload["room_id"] = room_id
    return payload


def _make_text_payload(
    *,
    msg_id: str,
    text: str,
    sender: str = "user_alice",
    room_id: str | None = None,
    context_token: str = "ctx_txt",
) -> dict:
    payload: dict = {
        "from_user_id": sender,
        "to_user_id": "test_bot_id",
        "message_id": msg_id,
        "context_token": context_token,
        "item_list": [{"type": 1, "text_item": {"text": text}}],
    }
    if room_id:
        payload["room_id"] = room_id
    return payload


def _configure_wechat_bot_for_grace(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
    *,
    grace: float,
    awd: str | None = None,
) -> tuple[WechatChatbot, MagicMock]:
    mock_config.wechat.attachment_only_grace_seconds = grace
    mock_config.agent_working_dir = awd
    mock_session = MagicMock()
    mock_session.closed = False
    mock_session.close = AsyncMock()
    mock_session.post = MagicMock()
    mock_http_method(mock_session.post)
    mock_session.get = MagicMock()
    mock_http_method(mock_session.get)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        bot = WechatChatbot(chatbot_id="wechat_test", gateway=mock_gateway)
    bot._poll_session = mock_session
    bot._send_session = mock_session
    bot.attachment_manager.save_attachment = AsyncMock(
        side_effect=lambda filename, workspace_name, data, collision_id: {
            "path": f"/tmp/{workspace_name}/{collision_id}_{filename}"
        }
    )
    return bot, mock_session


def test_wechat_config_attachment_only_grace_bounds() -> None:
    """WechatConfig exposes attachment_only_grace_seconds with default 15.0 and [0.0, 300.0] bounds."""
    from pydantic import ValidationError

    assert WechatConfig().attachment_only_grace_seconds == 15.0
    assert WechatConfig(attachment_only_grace_seconds=0.0).attachment_only_grace_seconds == 0.0
    assert WechatConfig(attachment_only_grace_seconds=300.0).attachment_only_grace_seconds == 300.0
    with pytest.raises(ValidationError):
        WechatConfig(attachment_only_grace_seconds=-0.1)
    with pytest.raises(ValidationError):
        WechatConfig(attachment_only_grace_seconds=300.1)


@pytest.mark.asyncio
async def test_wechat_attachment_only_merges_followup_text_even_when_prompt_compile_is_slow(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """B2-1: Image arrives while prompt compile is slow (50ms); text 10ms later still merges into 1 turn."""
    import asyncio

    bot, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=1.0)
    png_bytes = b"\x89PNG\r\n\x1a\nfake_png"
    bot.media_manager.download_and_decrypt = AsyncMock(return_value=png_bytes)

    compile_calls = 0

    async def _slow_first_compile(channel_id: str, chat_type: str) -> str:
        nonlocal compile_calls
        compile_calls += 1
        if compile_calls == 1:
            await asyncio.sleep(0.05)
        return bot._build_wechat_custom_prompt(channel_id, chat_type)

    bot._compile_custom_prompt = _slow_first_compile  # type: ignore[method-assign]

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        img_task = asyncio.create_task(bot._process_message(_make_image_payload(msg_id="m_img_1")))
        await asyncio.sleep(0.01)
        await bot._process_message(_make_text_payload(msg_id="m_txt_1", text="Please inspect this screenshot"))
        await img_task

    assert compile_calls == 1
    mock_gateway.post.assert_awaited_once()
    posted = mock_gateway.post.call_args[0][0]
    assert "Please inspect this screenshot" in posted.content
    assert len(posted.metadata["attachments"]) == 1
    assert posted.metadata["attachments"][0]["mime_type"] == "image/png"
    assert posted.metadata["wechat_merged_message_ids"] == ["m_img_1", "m_txt_1"]
    assert not bot._pending_attachment_batches
    assert not bot._flushing_batches


@pytest.mark.asyncio
async def test_wechat_inflight_flush_orders_before_late_text(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """B2-2: Timer fires and starts slow media download; late text waits so order stays [image, text]."""
    import asyncio

    bot, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=0.02)
    png_bytes = b"\x89PNG\r\n\x1a\nfake_png"
    download_started = asyncio.Event()

    async def _slow_download(**kwargs):
        download_started.set()
        await asyncio.sleep(0.06)
        return png_bytes

    bot.media_manager.download_and_decrypt = AsyncMock(side_effect=_slow_download)

    posted_order: list[tuple[str, int]] = []

    async def _record_post(msg: Message) -> None:
        posted_order.append((msg.content, len(msg.metadata.get("attachments") or [])))

    mock_gateway.post = AsyncMock(side_effect=_record_post)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot._process_message(_make_image_payload(msg_id="m_img_barrier"))
        # Wait until the grace timer has fired and entered download_and_decrypt.
        await asyncio.wait_for(download_started.wait(), timeout=1.0)
        # Follow-up text arrives while the image batch is still downloading.
        await bot._process_message(_make_text_payload(msg_id="m_txt_late", text="Late follow-up text"))

    assert len(posted_order) == 2
    assert posted_order[0][1] == 1  # Image batch posted FIRST
    assert "Late follow-up text" in posted_order[1][0] and posted_order[1][1] == 0  # Late text SECOND


@pytest.mark.asyncio
async def test_wechat_pending_batches_persist_and_replay_on_restart(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
    tmp_path,
) -> None:
    """B1 (buffering crash): Persists with 0600, survives hard kill, replays on restart, drops >24h entries."""
    import stat
    import time

    from kesoku.gateway.chatbot.wechat.adapter import PENDING_BATCH_MAX_AGE_SECONDS

    awd = str(tmp_path)
    bot_a, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0, awd=awd)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot_a._process_message(_make_image_payload(msg_id="m_crash_buf", context_token="ctx_saved"))

    # context_token must be persisted synchronously during buffering (before flush).
    assert bot_a._token_store.get("test_bot_id", "user_alice") == "ctx_saved"

    persist_path = bot_a._pending_store.path
    assert persist_path is not None and os.path.exists(persist_path)
    mode = stat.S_IMODE(os.stat(persist_path).st_mode)
    assert mode == 0o600

    disk_data = json.loads(open(persist_path, encoding="utf-8").read())
    assert len(disk_data) == 1
    stored_entry = next(iter(disk_data.values()))
    assert stored_entry["state"] == "buffering"
    assert stored_entry["message_ids"] == ["m_crash_buf"]

    # Inject one expired (>24h) entry and one corrupt entry alongside the valid batch.
    expired_ts = time.time() - PENDING_BATCH_MAX_AGE_SECONDS - 600
    disk_data["expired_batch"] = {
        **stored_entry,
        "batch_id": "expired_batch",
        "message_ids": ["m_expired"],
        "first_timestamp": expired_ts,
        "last_timestamp": expired_ts,
    }
    disk_data["corrupt_batch"] = {"batch_id": "corrupt_batch", "items": "not_a_list"}
    with open(persist_path, "w", encoding="utf-8") as f:
        json.dump(disk_data, f)

    # Simulate hard kill (SIGTERM) of bot_a: cancel timers without calling stop().
    for batch in bot_a._pending_attachment_batches.values():
        if batch.timer_task and not batch.timer_task.done():
            batch.timer_task.cancel()
    mock_gateway.post.assert_not_awaited()

    # Bot B starts with the same workspace and replays persisted batches.
    bot_b, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0, awd=awd)
    bot_b.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nreplayed")

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        replayed = await bot_b._replay_persisted_batches()

    assert replayed == 1
    mock_gateway.post.assert_awaited_once()
    posted = mock_gateway.post.call_args[0][0]
    assert posted.metadata["wechat_message_id"] == "m_crash_buf"
    assert len(posted.metadata["attachments"]) == 1
    assert json.loads(open(persist_path, encoding="utf-8").read()) == {}


@pytest.mark.asyncio
async def test_wechat_mid_flush_crash_replays_flushing_batch_on_restart(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
    tmp_path,
) -> None:
    """B1 (mid-flush SIGTERM): CancelledError mid-download keeps state='flushing' on disk until replay succeeds."""
    import asyncio

    awd = str(tmp_path)
    bot_a, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=0.02, awd=awd)
    persist_path = bot_a._pending_store.path
    assert persist_path is not None

    saw_flushing_on_disk = False
    crash_fired = asyncio.Event()

    async def _crash_mid_download(**kwargs):
        nonlocal saw_flushing_on_disk
        disk = json.loads(open(persist_path, encoding="utf-8").read())
        saw_flushing_on_disk = len(disk) == 1 and next(iter(disk.values()))["state"] == "flushing"
        crash_fired.set()
        raise asyncio.CancelledError()

    bot_a.media_manager.download_and_decrypt = AsyncMock(side_effect=_crash_mid_download)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot_a._process_message(_make_image_payload(msg_id="m_mid_flush"))
        await asyncio.wait_for(crash_fired.wait(), timeout=1.0)
        await asyncio.sleep(0.02)

    assert saw_flushing_on_disk is True
    # Entry must STILL remain on disk with state == "flushing" after mid-download CancelledError.
    remaining = json.loads(open(persist_path, encoding="utf-8").read())
    assert len(remaining) == 1
    assert next(iter(remaining.values()))["state"] == "flushing"
    assert next(iter(remaining.values()))["message_ids"] == ["m_mid_flush"]
    mock_gateway.post.assert_not_awaited()

    # Bot B starts and replays; verify disk entry is still present during ingest and removed only after return.
    bot_b, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0, awd=awd)
    bot_b.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nrecovered")
    disk_during_post: list[dict] = []

    async def _inspect_disk_during_post(msg: Message) -> None:
        disk_during_post.append(json.loads(open(persist_path, encoding="utf-8").read()))

    mock_gateway.post = AsyncMock(side_effect=_inspect_disk_during_post)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        replayed = await bot_b._replay_persisted_batches()

    assert replayed == 1
    assert len(disk_during_post) == 1 and len(disk_during_post[0]) == 1
    assert next(iter(disk_during_post[0].values()))["state"] == "flushing"
    # Removed only after ingest_message returned normally.
    assert json.loads(open(persist_path, encoding="utf-8").read()) == {}


@pytest.mark.asyncio
async def test_wechat_voice_message_never_graced(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Untranscribed voice notes (ITEM_VOICE) and quoted media text messages ingest immediately without grace."""
    bot, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0)
    bot.media_manager.download_and_decrypt = AsyncMock(return_value=b"fake_silk_audio")

    voice_payload = {
        "from_user_id": "user_alice",
        "to_user_id": "test_bot_id",
        "message_id": "m_voice_1",
        "item_list": [
            {
                "type": 3,  # ITEM_VOICE without transcription text
                "voice_item": {"media": {"encrypt_query_param": "q_voice", "aes_key": "k"}},
            }
        ],
    }
    quoted_payload = {
        "from_user_id": "user_alice",
        "to_user_id": "test_bot_id",
        "message_id": "m_quote_1",
        "item_list": [
            {
                "type": 1,  # ITEM_TEXT quoting an image
                "text_item": {"text": ""},
                "ref_msg": {"title": "photo.png", "message_item": {"type": 2}},
            }
        ],
    }

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot._process_message(voice_payload)
        assert mock_gateway.post.await_count == 1
        assert not bot._pending_attachment_batches
        voice_posted = mock_gateway.post.call_args[0][0]
        assert len(voice_posted.metadata["attachments"]) == 1
        assert voice_posted.metadata["attachments"][0]["mime_type"] == "audio/silk"

        await bot._process_message(quoted_payload)
        assert mock_gateway.post.await_count == 2
        assert not bot._pending_attachment_batches
        assert "[引用媒体: photo.png]" in mock_gateway.post.call_args[0][0].content

        # Video (ITEM_VIDEO=5) and file (ITEM_FILE=4) attachments ARE eligible for grace merging.
        video_payload = {
            "from_user_id": "user_alice",
            "to_user_id": "test_bot_id",
            "message_id": "m_vid_1",
            "item_list": [{"type": 5, "video_item": {"media": {"encrypt_query_param": "q_v", "aes_key": "k"}}}],
        }
        file_payload = {
            "from_user_id": "user_alice",
            "to_user_id": "test_bot_id",
            "message_id": "m_file_1",
            "item_list": [
                {
                    "type": 4,
                    "file_item": {
                        "file_name": "report.pdf",
                        "media": {"encrypt_query_param": "q_f", "aes_key": "k"},
                    },
                }
            ],
        }
        await bot._process_message(video_payload)
        assert mock_gateway.post.await_count == 2  # buffered, not yet posted
        await bot._process_message(file_payload)
        assert mock_gateway.post.await_count == 2  # merged into same pending batch
        assert len(bot._pending_attachment_batches[("user_alice", "user_alice")].items) == 2
        await bot._process_message(_make_text_payload(msg_id="m_vf_txt", text="Here are the video and PDF"))
        assert mock_gateway.post.await_count == 3
        merged_vf = mock_gateway.post.call_args[0][0]
        assert "Here are the video and PDF" in merged_vf.content
        assert len(merged_vf.metadata["attachments"]) == 2
        assert not bot._pending_attachment_batches

        # Single message carrying BOTH text and image (mixed payload) must ingest immediately with zero grace delay.
        mixed_text_image_payload = {
            "from_user_id": "user_alice",
            "to_user_id": "test_bot_id",
            "message_id": "m_mixed_1",
            "item_list": [
                {"type": 1, "text_item": {"text": "Caption with inline photo"}},
                {
                    "type": 2,  # ITEM_IMAGE
                    "image_item": {
                        "aeskey": "1234567890abcdef1234567890abcdef",
                        "media": {"encrypt_query_param": "q_mixed"},
                    },
                },
            ],
        }
        bot.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nmixed")
        await bot._process_message(mixed_text_image_payload)
        assert mock_gateway.post.await_count == 4
        assert not bot._pending_attachment_batches
        mixed_posted = mock_gateway.post.call_args[0][0]
        assert "Caption with inline photo" in mixed_posted.content
        assert len(mixed_posted.metadata["attachments"]) == 1
        assert mixed_posted.metadata["attachments"][0]["mime_type"] == "image/png"


@pytest.mark.asyncio
async def test_wechat_multiple_attachments_extend_grace_and_respect_max_hold_cap(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Consecutive pure attachments extend the timer, cap total hold at max_hold, and flush immediately at 20 items."""
    import asyncio

    # Part 1: Consecutive pure images extend the grace window and flush together as 1 turn.
    bot, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=0.25)
    bot.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")
    part1_posted = asyncio.Event()

    async def _on_part1_post(msg: Message) -> None:
        part1_posted.set()

    mock_gateway.post = AsyncMock(side_effect=_on_part1_post)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot._process_message(_make_image_payload(msg_id="m_ext_1", query_param="q1"))
        await asyncio.sleep(0.05)
        await bot._process_message(_make_image_payload(msg_id="m_ext_2", query_param="q2"))
        await asyncio.sleep(0.05)
        # Extended timer must still hold both images well before the refreshed 0.25s window expires.
        assert mock_gateway.post.await_count == 0
        await asyncio.wait_for(part1_posted.wait(), timeout=2.0)

    assert mock_gateway.post.await_count == 1
    posted = mock_gateway.post.call_args[0][0]
    assert len(posted.metadata["attachments"]) == 2
    assert posted.metadata["wechat_merged_message_ids"] == ["m_ext_1", "m_ext_2"]

    # Part 2: Remaining max_hold shorter than grace clamps delay, and exceeding max_hold flushes immediately.
    part2_posted = asyncio.Event()

    async def _on_part2_post(msg: Message) -> None:
        part2_posted.set()

    mock_gateway.post = AsyncMock(side_effect=_on_part2_post)
    bot_cap, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0)
    bot_cap.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")
    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot_cap._process_message(_make_image_payload(msg_id="m_clamp_1", query_param="q1"))
        # Backdate first_timestamp to 44.95s ago -> remaining_cap is ~0.05s (< 15s grace), so timer clamps cleanly.
        batch = bot_cap._pending_attachment_batches[("user_alice", "user_alice")]
        batch.first_timestamp -= 44.95
        await bot_cap._process_message(_make_image_payload(msg_id="m_clamp_2", query_param="q2"))
        await asyncio.wait_for(part2_posted.wait(), timeout=2.0)
    assert mock_gateway.post.await_count == 1
    assert len(mock_gateway.post.call_args[0][0].metadata["attachments"]) == 2
    assert not bot_cap._pending_attachment_batches

    mock_gateway.post = AsyncMock()
    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot_cap._process_message(_make_image_payload(msg_id="m_cap_1", query_param="q1"))
        # Backdate first_timestamp past max(grace * 3, 45s) == 45s -> flushes immediately.
        batch = bot_cap._pending_attachment_batches[("user_alice", "user_alice")]
        batch.first_timestamp -= 46.0
        await bot_cap._process_message(_make_image_payload(msg_id="m_cap_2", query_param="q2"))
        inflight = bot_cap._inflight_flushes.get(("user_alice", "user_alice"))
        if inflight is not None:
            await inflight

    assert mock_gateway.post.await_count == 1
    assert len(mock_gateway.post.call_args[0][0].metadata["attachments"]) == 2
    assert not bot_cap._pending_attachment_batches

    # Part 3: Hitting MAX_BUFFERED_ATTACHMENTS (20) flushes immediately.
    mock_gateway.post.reset_mock()
    bot_20, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0)
    bot_20.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")
    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        for i in range(19):
            await bot_20._process_message(_make_image_payload(msg_id=f"m_20_{i}", query_param=f"q{i}"))
        assert mock_gateway.post.await_count == 0
        assert len(bot_20._pending_attachment_batches[("user_alice", "user_alice")].items) == 19
        await bot_20._process_message(_make_image_payload(msg_id="m_20_19", query_param="q19"))
        inflight = bot_20._inflight_flushes.get(("user_alice", "user_alice"))
        if inflight is not None:
            await inflight

    assert mock_gateway.post.await_count == 1
    assert len(mock_gateway.post.call_args[0][0].metadata["attachments"]) == 20
    assert not bot_20._pending_attachment_batches


@pytest.mark.asyncio
async def test_wechat_grace_slash_command_flushes_attachment_first(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Slash command while an attachment is buffered flushes the attachment first, then executes the command."""
    import asyncio

    bot, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0)
    bot.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")

    events: list[str] = []

    async def _slow_post(msg: Message) -> None:
        await asyncio.sleep(0.03)
        events.append(f"post:{len(msg.metadata.get('attachments') or [])}")

    async def _record_cmd(cmd_text: str, reply_func, channel_id: str) -> None:
        events.append(f"cmd:{cmd_text}")

    mock_gateway.post = AsyncMock(side_effect=_slow_post)
    bot.execute_command_from_text = AsyncMock(side_effect=_record_cmd)  # type: ignore[method-assign]

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot._process_message(_make_image_payload(msg_id="m_before_cmd"))
        assert events == []
        await bot._process_message(_make_text_payload(msg_id="m_cmd", text="/status"))

    assert events == ["post:1", "cmd:/status"]
    assert not bot._pending_attachment_batches


@pytest.mark.asyncio
async def test_wechat_grace_group_chat_isolates_different_senders(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
) -> None:
    """Group chat buffers key on (channel_id, sender_id) so sender B never steals or interrupts sender A's image."""
    bot, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0)
    bot.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot._process_message(_make_image_payload(msg_id="m_a_img", sender="user_A", room_id="room_1@chatroom"))
        assert ("room_1@chatroom", "user_A") in bot._pending_attachment_batches
        assert mock_gateway.post.await_count == 0

        # Sender B posts text in the same group room -> ingests immediately without touching A's buffered image.
        await bot._process_message(
            _make_text_payload(msg_id="m_b_txt", text="Hello from B", sender="user_B", room_id="room_1@chatroom")
        )
        assert mock_gateway.post.await_count == 1
        b_posted = mock_gateway.post.call_args[0][0]
        assert b_posted.sender == "user_B"
        assert "Hello from B" in b_posted.content
        assert b_posted.metadata["attachments"] == []
        assert ("room_1@chatroom", "user_A") in bot._pending_attachment_batches

        # Sender A follows up with caption -> merges strictly with A's buffered image.
        await bot._process_message(
            _make_text_payload(msg_id="m_a_txt", text="Caption from A", sender="user_A", room_id="room_1@chatroom")
        )
        assert mock_gateway.post.await_count == 2
        a_posted = mock_gateway.post.call_args[0][0]
        assert a_posted.sender == "user_A"
        assert "Caption from A" in a_posted.content
        assert len(a_posted.metadata["attachments"]) == 1
        assert not bot._pending_attachment_batches


@pytest.mark.asyncio
async def test_wechat_grace_disabled_timeout_stop_and_flush_exception_recovery(
    mock_config: KesokuConfig,
    mock_gateway: MagicMock,
    tmp_path,
) -> None:
    """Covers grace=0 immediate ingest, timeout flush without text, stop() drain, and flush failure non-blocking."""
    import asyncio

    # 1. grace == 0 disables buffering completely.
    bot_zero, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=0.0)
    bot_zero.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")
    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot_zero._process_message(_make_image_payload(msg_id="m_zero"))
    assert mock_gateway.post.await_count == 1
    assert not bot_zero._pending_attachment_batches

    # 2. Timeout flush posts pure attachment as-is when no text arrives, without typing before flush.
    timeout_done = asyncio.Event()

    async def _on_timeout_post(msg: Message) -> None:
        timeout_done.set()

    mock_gateway.post = AsyncMock(side_effect=_on_timeout_post)
    bot_to, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=0.05)
    bot_to.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")
    bot_to._start_typing = MagicMock()  # type: ignore[method-assign]
    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot_to._process_message(_make_image_payload(msg_id="m_timeout"))
        assert mock_gateway.post.await_count == 0
        bot_to._start_typing.assert_not_called()
        await asyncio.wait_for(timeout_done.wait(), timeout=2.0)
        # Allow post_ingest_hook (_start_typing) to finish right after gateway.post.
        inflight = bot_to._inflight_flushes.get(("user_alice", "user_alice"))
        if inflight is not None:
            await inflight
    assert mock_gateway.post.await_count == 1
    assert len(mock_gateway.post.call_args[0][0].metadata["attachments"]) == 1
    bot_to._start_typing.assert_called_once()

    # 3. Flush exception drops poison batch from disk and does not block subsequent messages.
    awd = str(tmp_path)
    bot_err, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=0.03, awd=awd)
    bot_err.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")

    post_attempts = 0
    first_failed = asyncio.Event()

    async def _fail_first_post(msg: Message) -> None:
        nonlocal post_attempts
        post_attempts += 1
        if post_attempts == 1:
            first_failed.set()
            raise RuntimeError("transient gateway failure")

    mock_gateway.post = AsyncMock(side_effect=_fail_first_post)

    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot_err._process_message(_make_image_payload(msg_id="m_err_img"))
        await asyncio.wait_for(first_failed.wait(), timeout=2.0)
        inflight = bot_err._inflight_flushes.get(("user_alice", "user_alice"))
        if inflight is not None:
            await inflight
        # Poison batch was cleaned from disk and memory so the next message succeeds unblocked.
        assert not bot_err._flushing_batches
        assert json.loads(open(bot_err._pending_store.path, encoding="utf-8").read()) == {}
        await bot_err._process_message(_make_text_payload(msg_id="m_after_err", text="Next message works"))

    assert post_attempts == 2

    # 4. stop() sets _stopping=True and best-effort drains buffered attachments before closing send session.
    mock_gateway.post = AsyncMock()
    bot_stop, mock_sess = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0)
    bot_stop.media_manager.download_and_decrypt = AsyncMock(return_value=b"\x89PNG\r\n\x1a\nimg")
    with patch("kesoku.gateway.chatbot.wechat.adapter.get_config", return_value=mock_config):
        await bot_stop._process_message(_make_image_payload(msg_id="m_on_stop"))
        assert mock_gateway.post.await_count == 0
        bot_stop.stop()
        assert bot_stop._stopping is True
        assert bot_stop._stop_drain_task is not None
        await bot_stop._stop_drain_task
    assert mock_gateway.post.await_count == 1
    assert mock_sess.close.await_count >= 1

    # 5. start() replays persisted batches strictly BEFORE starting self.listener.
    bot_start, _ = _configure_wechat_bot_for_grace(mock_config, mock_gateway, grace=15.0, awd=awd)
    start_order: list[str] = []

    async def _fake_replay() -> int:
        start_order.append("replay")
        return 0

    def _fake_listener_start(self) -> None:
        start_order.append("listener_start")

    async def _done_subscriber() -> None:
        return None

    bot_start._replay_persisted_batches = _fake_replay  # type: ignore[method-assign]
    bot_start.spawn_subscriber_task = lambda: asyncio.create_task(_done_subscriber())  # type: ignore[method-assign]
    with (
        patch("aiohttp.ClientSession", return_value=mock_sess),
        patch("kesoku.gateway.chatbot.wechat.adapter.WeChatListener.start", _fake_listener_start),
    ):
        await bot_start.start()
    assert start_order == ["replay", "listener_start"]


