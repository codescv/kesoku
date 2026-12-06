"""Tests for restart-persistent Discord question/details components (persistent_ui.py) and ui_prompts storage."""

import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import discord
import pytest

from kesoku.config import DiscordConfig, KesokuConfig
from kesoku.constants import MessageRole
from kesoku.db import DatabaseManager
from kesoku.gateway.chatbot.discord import DiscordChatbot
from kesoku.gateway.chatbot.discord import persistent_ui as pui
from kesoku.gateway.chatbot.discord.ui import DETAILS_COLLAPSE_LABEL, DETAILS_EXPAND_LABEL
from kesoku.gateway.gateway import Gateway


class _MemoryDB:
    """In-memory stand-in for the ui_prompts DB methods."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}

    async def save_ui_prompt(self, session_id: str, message_id: str, spec: dict[str, Any]) -> None:
        """Store a copy of the spec."""
        self.rows[(session_id, message_id)] = dict(spec)

    async def get_ui_prompt(self, session_id: str, message_id: str) -> dict[str, Any] | None:
        """Return a copy of the stored spec."""
        row = self.rows.get((session_id, message_id))
        return dict(row) if row is not None else None


def _chatbot(db: _MemoryDB) -> MagicMock:
    """Fake chatbot adapter registered for a fake client."""
    chatbot = MagicMock()
    chatbot.chatbot_id = "discord_test"
    chatbot.gateway.db = db
    chatbot.gateway.post = AsyncMock()
    chatbot._typing_tasks = {"chan": MagicMock()}  # typing already running: no new task needed
    return chatbot


def _interaction(client: Any, values: list[str] | None = None, content: str = "") -> MagicMock:
    """Fake component interaction."""
    interaction = MagicMock()
    interaction.client = client
    interaction.data = {"values": values} if values is not None else {}
    interaction.response.defer = AsyncMock()
    interaction.response.edit_message = AsyncMock()
    interaction.response.send_message = AsyncMock()
    interaction.followup.send = AsyncMock()
    interaction.edit_original_response = AsyncMock()
    interaction.channel_id = "chan"
    interaction.user.id = 42
    interaction.user.display_name = "User"
    sent = MagicMock()
    sent.id = 777
    sent.created_at.timestamp.return_value = 123.0
    interaction.channel.send = AsyncMock(return_value=sent)
    interaction.message.content = content
    interaction.message.edit = AsyncMock()
    return interaction


@pytest.fixture
def registered() -> tuple[object, _MemoryDB, MagicMock]:
    """A fake client registered with a fake chatbot and in-memory DB."""
    client = object()
    db = _MemoryDB()
    chatbot = _chatbot(db)
    pui.register_chatbot(client, chatbot)  # type: ignore[arg-type]
    return client, db, chatbot


# ---------------------------------------------------------------------------
# ui_prompts table
# ---------------------------------------------------------------------------


def test_ui_prompts_roundtrip_and_session_delete(tmp_path: Path) -> None:
    """Specs are stored, updated in place, and removed with their session."""
    db = DatabaseManager(str(tmp_path / "k.db"))
    db.init_tables()
    assert db.get_ui_prompt("s", "m") is None
    db.save_ui_prompt("s", "m", {"type": "question", "options": ["中文", "b"]})
    assert db.get_ui_prompt("s", "m") == {"type": "question", "options": ["中文", "b"]}
    db.save_ui_prompt("s", "m", {"type": "question", "answered": "b"})
    assert db.get_ui_prompt("s", "m") == {"type": "question", "answered": "b"}
    db.delete_session("s")
    assert db.get_ui_prompt("s", "m") is None


def test_ui_prompts_migration_on_existing_db(tmp_path: Path) -> None:
    """verify_db creates the table on a database initialised before the table existed."""
    path = str(tmp_path / "old.db")
    db = DatabaseManager(path)
    db.init_tables()
    with db.connection_provider.connection() as conn:
        conn.execute("DROP TABLE ui_prompts")
        conn.commit()
    DatabaseManager(path).verify_db()
    db.save_ui_prompt("s", "m", {"x": 1})
    assert db.get_ui_prompt("s", "m") == {"x": 1}


# ---------------------------------------------------------------------------
# View construction
# ---------------------------------------------------------------------------


def test_custom_ids_and_fit() -> None:
    """custom_ids follow the kui/kuis/kud templates and fit Discord's 100-char limit."""
    assert pui.question_button_id("s", "m", 3) == "kui:s:m:3"
    assert pui.question_select_id("s", "m") == "kuis:s:m"
    assert pui.details_toggle_id("s", "m-d0") == "kud:s:m-d0"
    uuid = "12345678-1234-1234-1234-123456789012"
    assert pui.ids_fit(uuid, uuid)
    assert not pui.ids_fit("x" * 60, uuid)
    assert not pui.ids_fit("a:b", "m")


def test_select_question_with_few_options_uses_buttons_row0() -> None:
    """<=10 single-select options render buttons (5 per row across rows 0..1)."""
    spec = pui.build_question_spec("Q", ["a", "b [x]"], multi=False, max_choices=1)
    view = pui.build_question_view("s", "m", spec)
    items = [c.item for c in view.children]
    assert all(isinstance(i, discord.ui.Button) for i in items)
    assert [i.label for i in items] == ["a", "b [x]"]
    assert [i.custom_id for i in items] == ["kui:s:m:0", "kui:s:m:1"]
    assert all(i._row == 0 for i in items)

    # 6..10 options also render buttons, split across row 0 (0..4) and row 1 (5..9)
    spec_ten = pui.build_question_spec("Q", [f"o{i}" for i in range(10)], multi=False, max_choices=1)
    view_ten = pui.build_question_view("s", "m", spec_ten)
    items_ten = [c.item for c in view_ten.children]
    assert len(items_ten) == 10 and all(isinstance(i, discord.ui.Button) for i in items_ten)
    assert [i._row for i in items_ten] == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]


def test_select_question_with_many_options_uses_single_dropdown() -> None:
    """>10 single-select options render a dropdown with max_values=1 on row 1."""
    spec = pui.build_question_spec("Q", [f"o{i}" for i in range(12)], multi=False, max_choices=1)
    view = pui.build_question_view("s", "m", spec)
    (select,) = [c.item for c in view.children]
    assert isinstance(select, discord.ui.Select)
    assert select.custom_id == "kuis:s:m"
    assert (select.min_values, select.max_values) == (1, 1)
    assert select._row == 1
    assert [o.value for o in select.options] == [str(i) for i in range(12)]


def test_multiselect_uses_select_with_max_values() -> None:
    """Multiselect renders a Select(min_values=1, max_values=max)."""
    spec = pui.build_question_spec("Q", ["a", "b", "c"], multi=True, max_choices=2)
    assert spec == {"type": "question", "prompt": "Q", "options": ["a", "b", "c"], "multi": True, "max": 2}
    (select,) = [c.item for c in pui.build_question_view("s", "m", spec).children]
    assert (select.min_values, select.max_values) == (1, 2)


def test_spec_caps_options_at_25() -> None:
    """Discord select menus hold at most 25 options."""
    spec = pui.build_question_spec("Q", [str(i) for i in range(30)], multi=True, max_choices=30)
    assert len(spec["options"]) == 25 and spec["max"] == 25


def test_long_options_use_letter_labels_and_embed_list() -> None:
    """Long option texts use A/B labels with the full text in the embed description."""
    spec = pui.build_question_spec("Q", ["a very long option text here", "b"], multi=False, max_choices=1)
    labels = [c.item.label for c in pui.build_question_view("s", "m", spec).children]
    assert labels == ["A", "B"]
    assert pui.build_question_embed(spec).description == "**A.** a very long option text here\n**B.** b"


def test_answered_view_is_disabled_and_highlights_choice() -> None:
    """After answering, every component is disabled and the chosen button is highlighted."""
    spec = pui.build_question_spec("Q", ["a", "b"], multi=False, max_choices=1)
    spec.update(answered="b", chosen=[1])
    items = [c.item for c in pui.build_question_view("s", "m", spec).children]
    assert all(i.disabled for i in items)
    assert items[1].style == discord.ButtonStyle.success
    embed = pui.build_question_embed(spec)
    assert embed.footer.text == "✓ b"


@pytest.mark.asyncio
async def test_from_custom_id_rebuilds_items() -> None:
    """DynamicItems rebuild from custom_id alone (as after a restart)."""
    match = re.fullmatch(pui.QuestionButton.__discord_ui_compiled_template__, "kui:s1:m1:2")
    assert match is not None
    btn = await pui.QuestionButton.from_custom_id(MagicMock(), discord.ui.Button(label="x"), match)
    assert (btn.session_id, btn.message_id, btn.idx) == ("s1", "m1", 2)
    match = re.fullmatch(pui.QuestionSelect.__discord_ui_compiled_template__, "kuis:s1:m1")
    sel = await pui.QuestionSelect.from_custom_id(MagicMock(), MagicMock(), match)
    assert (sel.session_id, sel.message_id) == ("s1", "m1")
    match = re.fullmatch(pui.DetailsToggle.__discord_ui_compiled_template__, "kud:s1:m1-d0")
    tog = await pui.DetailsToggle.from_custom_id(MagicMock(), discord.ui.Button(label=DETAILS_EXPAND_LABEL), match)
    assert (tog.session_id, tog.details_key) == ("s1", "m1-d0")


# ---------------------------------------------------------------------------
# Answer handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_button_click_posts_option_and_disables(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """A button click defers immediately, posts the option text as a user message, and disables the components."""
    client, db, chatbot = registered
    await db.save_ui_prompt("s", "m", pui.build_question_spec("Q", ["a", "b [x]"], False, 1))
    interaction = _interaction(client)
    await pui.QuestionButton("s", "m", 1, label="b [x]").callback(interaction)

    interaction.response.defer.assert_awaited_once_with()
    posted = chatbot.gateway.post.call_args.args[0]
    assert posted.content == "b [x]"
    assert posted.role == MessageRole.USER and posted.session_id == "s"
    assert posted.metadata["discord_message_id"] == "777"
    interaction.channel.send.assert_awaited_once_with("<@42> selected: **b [x]**")
    view = interaction.edit_original_response.call_args.kwargs["view"]
    # Only the clicked button is disabled (and highlighted); the other option stays clickable.
    assert [c.item.disabled for c in view.children] == [False, True]
    assert [c.item.style for c in view.children] == [discord.ButtonStyle.primary, discord.ButtonStyle.success]
    assert db.rows[("s", "m")]["answered"] == "b [x]"
    assert db.rows[("s", "m")]["chosen"] == [1] and db.rows[("s", "m")]["closed"] is False


@pytest.mark.asyncio
async def test_multiselect_submit_posts_joined_answer(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """A multiselect submit posts ONE message `选择：A；C` in option order."""
    client, db, chatbot = registered
    await db.save_ui_prompt("s", "m", pui.build_question_spec("Q", ["A", "B", "C"], True, 2))
    interaction = _interaction(client, values=["2", "0"])
    await pui.QuestionSelect("s", "m").callback(interaction)
    interaction.response.defer.assert_awaited_once_with()
    chatbot.gateway.post.assert_awaited_once()
    assert chatbot.gateway.post.call_args.args[0].content == "选择：A；C"
    select = interaction.edit_original_response.call_args.kwargs["view"].children[0].item
    assert select.disabled
    assert [o.default for o in select.options] == [True, False, True]


@pytest.mark.asyncio
async def test_single_dropdown_submit_posts_option(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """A single-select dropdown posts the plain option text."""
    client, db, chatbot = registered
    await db.save_ui_prompt("s", "m", pui.build_question_spec("Q", [f"o{i}" for i in range(12)], False, 1))
    await pui.QuestionSelect("s", "m").callback(_interaction(client, values=["5"]))
    assert chatbot.gateway.post.call_args.args[0].content == "o5"


@pytest.mark.asyncio
async def test_answered_or_missing_spec_is_rejected(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """Second answers and unknown prompts get an ephemeral notice via followup and post nothing."""
    client, db, chatbot = registered
    spec = pui.build_question_spec("Q", ["a"], False, 1)
    spec["answered"] = "a"
    await db.save_ui_prompt("s", "m", spec)
    interaction = _interaction(client)
    await pui.QuestionButton("s", "m", 0).callback(interaction)
    interaction.response.defer.assert_awaited_once_with()
    assert interaction.followup.send.call_args.kwargs == {"ephemeral": True}
    interaction = _interaction(client)
    await pui.QuestionButton("s", "unknown", 0).callback(interaction)
    interaction.response.defer.assert_awaited_once_with()
    interaction.followup.send.assert_awaited_once()
    interaction = _interaction(client)
    await db.save_ui_prompt("s", "m2", pui.build_question_spec("Q", ["a"], False, 1))
    await pui.QuestionButton("s", "m2", 9).callback(interaction)
    interaction.response.defer.assert_awaited_once_with()
    interaction.followup.send.assert_awaited_once()
    chatbot.gateway.post.assert_not_awaited()


@pytest.mark.asyncio
async def test_details_toggle_expands_and_collapses(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """The details toggle defers immediately, derives state from the message, and edits it in place."""
    client, db, _ = registered
    await db.save_ui_prompt("s", "m-d0", {"type": "details", "title": "T", "body": "B"})
    interaction = _interaction(client, content="▸ **T**")
    await pui.DetailsToggle("s", "m-d0").callback(interaction)
    interaction.response.defer.assert_awaited_once_with()
    kwargs = interaction.edit_original_response.call_args.kwargs
    assert kwargs["content"] == "▾ **T**\nB"
    assert kwargs["view"].children[0].item.label == DETAILS_COLLAPSE_LABEL
    interaction = _interaction(client, content="▾ **T**\nB")
    await pui.DetailsToggle("s", "m-d0").callback(interaction)
    assert interaction.edit_original_response.call_args.kwargs["content"] == "▸ **T**"


# ---------------------------------------------------------------------------
# Adapter wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_setup_hook_registers_dynamic_items(tmp_path: Any) -> None:
    """The adapter registers persistent items in setup_hook and maps its client to itself."""
    cfg = KesokuConfig()
    cfg.workspace.sessions_dir = str(tmp_path)
    cfg.discord = DiscordConfig(enabled=True, bot_token="t", chatbot_id="bot")
    gw = MagicMock(spec=Gateway)
    with patch("kesoku.gateway.chatbot.discord.adapter.get_config", return_value=cfg):
        with patch.object(discord.Client, "user", new_callable=PropertyMock, return_value=MagicMock(id=1)):
            bot = DiscordChatbot(chatbot_id="bot", gateway=gw)
    with patch.object(bot.bot, "add_dynamic_items") as add_items:
        await bot.bot.setup_hook()
    add_items.assert_called_once_with(pui.QuestionButton, pui.QuestionSelect, pui.DetailsToggle)
    interaction = MagicMock()
    interaction.client = bot.bot
    assert pui.chatbot_for(interaction) is bot


@pytest.mark.asyncio
async def test_button_card_allows_other_options_after_a_click(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """D then A posts both; D again is rejected; the card closes once every regular option is picked."""
    client, db, chatbot = registered
    opts = ["A 收编凪纱", "B 搜刮", "C 推进主线", "D 朗读日记", "🎲 再帮我想 4 个不同的选项"]
    await db.save_ui_prompt("s", "m", pui.build_question_spec("Q", opts, False, 1))
    await pui.QuestionButton("s", "m", 3).callback(_interaction(client))
    assert chatbot.gateway.post.call_args.args[0].content == "D 朗读日记"
    interaction = _interaction(client)
    await pui.QuestionButton("s", "m", 0).callback(interaction)
    assert chatbot.gateway.post.call_args.args[0].content == "A 收编凪纱"
    assert chatbot.gateway.post.await_count == 2
    view = interaction.edit_original_response.call_args.kwargs["view"]
    assert [c.item.disabled for c in view.children] == [True, False, False, True, False]
    embed = interaction.edit_original_response.call_args.kwargs["embed"]
    assert embed.footer.text == "✓ D 朗读日记；A 收编凪纱"
    assert embed.color == discord.Color.blurple()
    spec = db.rows[("s", "m")]
    assert spec["chosen"] == [3, 0] and spec["closed"] is False
    # Re-clicking D: ephemeral notice, nothing posted.
    interaction = _interaction(client)
    await pui.QuestionButton("s", "m", 3).callback(interaction)
    interaction.followup.send.assert_awaited_once_with("✓ Already answered: D 朗读日记", ephemeral=True)
    assert chatbot.gateway.post.await_count == 2
    # Picking the remaining regular options closes the card (reroll button disabled too, embed grey).
    await pui.QuestionButton("s", "m", 1).callback(_interaction(client))
    interaction = _interaction(client)
    await pui.QuestionButton("s", "m", 2).callback(interaction)
    view = interaction.edit_original_response.call_args.kwargs["view"]
    assert all(c.item.disabled for c in view.children)
    assert interaction.edit_original_response.call_args.kwargs["embed"].color == pui.EMBED_COLOR_ANSWERED
    assert db.rows[("s", "m")]["closed"] is True
    interaction = _interaction(client)
    await pui.QuestionButton("s", "m", 4).callback(interaction)
    interaction.followup.send.assert_awaited_once()
    assert chatbot.gateway.post.await_count == 4


@pytest.mark.asyncio
async def test_reroll_button_closes_card(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """Clicking `🎲 再帮我想…` posts it and disables every button (a fresh batch replaces this card)."""
    client, db, chatbot = registered
    opts = ["a", "b", "🎲 再帮我想 2 个不同的选项"]
    await db.save_ui_prompt("s", "m", pui.build_question_spec("Q", opts, False, 1))
    await pui.QuestionButton("s", "m", 0).callback(_interaction(client))
    interaction = _interaction(client)
    await pui.QuestionButton("s", "m", 2).callback(interaction)
    assert chatbot.gateway.post.call_args.args[0].content == opts[2]
    view = interaction.edit_original_response.call_args.kwargs["view"]
    assert all(c.item.disabled for c in view.children)
    assert [c.item.style for c in view.children][2] == discord.ButtonStyle.success
    assert db.rows[("s", "m")]["closed"] is True
    # A 🎲 in a regular option (e.g. a world name) is not a reroll marker.
    assert not pui.is_reroll_option("🎲 无限流·诸天轮回空间（主神空间中转站）")
    assert pui.is_reroll_option("换一组候选") and pui.is_reroll_option("🎲 再帮我想 4 个不同的委托")


def test_legacy_answered_spec_without_closed_stays_locked() -> None:
    """Rows stored before `closed` existed keep the old behaviour: answered once = locked."""
    spec = pui.build_question_spec("Q", ["a", "b"], multi=False, max_choices=1)
    spec.update(answered="b", chosen=[1])
    assert pui.is_closed(spec)
    assert all(c.item.disabled for c in pui.build_question_view("s", "m", spec).children)
    spec["closed"] = False
    assert [c.item.disabled for c in pui.build_question_view("s", "m", spec).children] == [False, True]


@pytest.mark.asyncio
async def test_multiselect_group_mutex_rejects_same_group_and_accepts_distinct_groups(
    registered: tuple[object, _MemoryDB, MagicMock],
) -> None:
    """Selecting two options in the same group replies ephemerally and leaves the prompt open."""
    client, db, chatbot = registered
    option_items = [
        {"value": "A1", "name": "A1", "group": "Alice"},
        {"value": "A2", "name": "A2", "group": "Alice"},
        {"value": "B1", "name": "B1", "group": "Bob"},
        {"value": "Free", "name": "Free"},
    ]
    spec = pui.build_question_spec("Upgrades", ["A1", "A2", "B1", "Free"], True, 4, option_items=option_items)
    assert spec["groups"] == {"A1": "Alice", "A2": "Alice", "B1": "Bob"}
    # Dropdown option descriptions carry group names when present.
    (select,) = [c.item for c in pui.build_question_view("s", "m", spec).children]
    assert [o.description for o in select.options] == ["Alice", "Alice", "Bob", None]

    await db.save_ui_prompt("s", "m", spec)
    # Conflict: A1 and A2 share group "Alice"
    bad = _interaction(client, values=["0", "1", "2"])
    await pui.QuestionSelect("s", "m").callback(bad)
    bad.followup.send.assert_awaited_once()
    msg_text = bad.followup.send.call_args.args[0]
    assert "Alice" in msg_text
    assert bad.followup.send.call_args.kwargs == {"ephemeral": True}
    chatbot.gateway.post.assert_not_awaited()
    assert not pui.is_closed(db.rows[("s", "m")])

    # Valid: one from Alice, one from Bob, plus ungrouped Free
    good = _interaction(client, values=["1", "2", "3"])
    await pui.QuestionSelect("s", "m").callback(good)
    chatbot.gateway.post.assert_awaited_once()
    assert chatbot.gateway.post.call_args.args[0].content == "选择：A2；B1；Free"
    assert db.rows[("s", "m")]["closed"] is True


@pytest.mark.asyncio
async def test_multiselect_group_mutex_handles_duplicate_labels_across_groups(
    registered: tuple[object, _MemoryDB, MagicMock],
) -> None:
    """Duplicate labels in different groups (e.g. 'Keep') still enforce per-group mutex by index."""
    client, db, chatbot = registered
    option_items = [
        {"value": "New A", "group": "Alice"},
        {"value": "Keep", "group": "Alice"},
        {"value": "New B", "group": "Bob"},
        {"value": "Keep", "group": "Bob"},
    ]
    spec = pui.build_question_spec("Upgrades", ["New A", "Keep", "New B", "Keep"], True, 4, option_items=option_items)
    (select,) = [c.item for c in pui.build_question_view("s", "m", spec).children]
    assert [o.description for o in select.options] == ["Alice", "Alice", "Bob", "Bob"]

    await db.save_ui_prompt("s", "m", spec)
    # Conflict: indices 0 & 1 are both in Alice
    bad = _interaction(client, values=["0", "1"])
    await pui.QuestionSelect("s", "m").callback(bad)
    assert "Alice" in bad.followup.send.call_args.args[0]
    chatbot.gateway.post.assert_not_awaited()

    # Valid: index 1 (Alice's Keep) + index 3 (Bob's Keep)
    good = _interaction(client, values=["1", "3"])
    await pui.QuestionSelect("s", "m").callback(good)
    chatbot.gateway.post.assert_awaited_once()
    assert chatbot.gateway.post.call_args.args[0].content == "选择：Keep；Keep"


@pytest.mark.asyncio
async def test_discord_adapter_persists_option_groups_from_ui_block(tmp_path: Any) -> None:
    """DiscordChatbot.handle_message extracts `group` metadata from ```ui blocks into `ui_prompts`."""
    from kesoku.constants import MessageType
    from kesoku.db import Message

    cfg = KesokuConfig()
    cfg.workspace.sessions_dir = str(tmp_path)
    cfg.discord = DiscordConfig(enabled=True, bot_token="t", chatbot_id="bot")
    gw = MagicMock(spec=Gateway)
    gw.db = AsyncMock()
    gw.db.get_session = AsyncMock(return_value=None)
    gw.agent = None
    with patch("kesoku.gateway.chatbot.discord.adapter.get_config", return_value=cfg):
        with patch.object(discord.Client, "user", new_callable=PropertyMock, return_value=MagicMock(id=1)):
            bot = DiscordChatbot(chatbot_id="bot", gateway=gw)
            channel = AsyncMock(spec=discord.Thread)
            bot.bot.get_channel = MagicMock(return_value=channel)
            msg = Message(
                id="m1",
                session_id="s1",
                chatbot_id="bot",
                channel_id="123",
                sender="Kesoku",
                role=MessageRole.ASSISTANT,
                type=MessageType.TEXT,
                content=(
                    "```ui\ntype: multiselect\nprompt: Pick\noptions:\n"
                    "  - {name: Move A, group: Member 1}\n"
                    "  - {name: Move B, group: Member 1}\n"
                    "  - {name: Move C, group: Member 2}\n```"
                ),
            )
            await bot.handle_message(msg)
            gw.db.save_ui_prompt.assert_awaited_once()
            saved_spec = gw.db.save_ui_prompt.call_args.args[2]
            assert saved_spec["groups"] == {
                "Move A": "Member 1",
                "Move B": "Member 1",
                "Move C": "Member 2",
            }


# ---------------------------------------------------------------------------
# Structured option display (name / subtitle labels; the answer stays the value)
# ---------------------------------------------------------------------------


_TRAVEL_ITEMS = [
    {"value": "taxi", "name": "Taxi", "subtitle": "cost: $40"},
    {"value": "bus", "name": "Bus", "subtitle": "slow"},
    {"value": "walk", "name": "Walk"},
]


def test_spec_stores_labels_and_subtitles_when_display_differs() -> None:
    """Aligned option items store `labels`/`subtitles`; plain or identical items add nothing."""
    spec = pui.build_question_spec("Q", ["taxi", "bus", "walk"], False, 1, option_items=_TRAVEL_ITEMS)
    assert spec["options"] == ["taxi", "bus", "walk"]
    assert spec["labels"] == ["Taxi", "Bus", "Walk"]
    assert spec["subtitles"] == ["cost: $40", "slow", ""]
    plain_items = [{"value": "a", "name": "a"}, {"value": "b"}]
    same = pui.build_question_spec("Q", ["a", "b"], False, 1, option_items=plain_items)
    assert "labels" not in same and "subtitles" not in same
    # Misaligned items (values not matching options) are ignored for display.
    misaligned = pui.build_question_spec("Q", ["x", "y"], False, 1, option_items=_TRAVEL_ITEMS)
    assert "labels" not in misaligned


def test_buttons_show_names_and_embed_lists_subtitles() -> None:
    """Short names become button labels and the embed lists `**name** — subtitle`."""
    spec = pui.build_question_spec("Q", ["taxi", "bus", "walk"], False, 1, option_items=_TRAVEL_ITEMS)
    assert not pui.uses_short_labels(spec)
    labels = [c.item.label for c in pui.build_question_view("s", "m", spec).children]
    assert labels == ["Taxi", "Bus", "Walk"]
    assert pui.build_question_embed(spec).description == "**Taxi** — cost: $40\n**Bus** — slow\n**Walk**"


def test_long_names_use_letters_with_subtitles_in_embed() -> None:
    """The short-label threshold applies to names (not values); lettered embeds keep the subtitle."""
    items = [
        {"value": "a", "name": "A very long option name", "subtitle": "detail"},
        {"value": "b", "name": "Short"},
    ]
    spec = pui.build_question_spec("Q", ["a", "b"], False, 1, option_items=items)
    assert pui.uses_short_labels(spec)
    assert [c.item.label for c in pui.build_question_view("s", "m", spec).children] == ["A", "B"]
    assert pui.build_question_embed(spec).description == "**A.** A very long option name — detail\n**B.** Short"
    # A long default value with a short name no longer forces letter buttons.
    long_value = [{"value": "Taxi（a long subtitle text）", "name": "Taxi", "subtitle": "a long subtitle text"}]
    spec2 = pui.build_question_spec("Q", ["Taxi（a long subtitle text）"], False, 1, option_items=long_value)
    assert not pui.uses_short_labels(spec2)
    assert [c.item.label for c in pui.build_question_view("s", "m", spec2).children] == ["Taxi"]


def test_select_menu_uses_names_and_group_subtitle_description() -> None:
    """Dropdown labels are names; descriptions are `group · subtitle` capped at Discord's 100 chars."""
    items = [
        {"value": "Alice: Early", "name": "Early", "subtitle": "risk: fatigue", "group": "Alice"},
        {"value": "Alice: Late", "name": "Late", "group": "Alice"},
        {"value": "Bob: Early", "name": "Early", "subtitle": "x" * 150},
    ]
    spec = pui.build_question_spec("Plan", ["Alice: Early", "Alice: Late", "Bob: Early"], True, 3, option_items=items)
    (select,) = [c.item for c in pui.build_question_view("s", "m", spec).children]
    assert [o.label for o in select.options] == ["Early", "Late", "Early"]
    descriptions = [o.description for o in select.options]
    assert descriptions[0] == "Alice · risk: fatigue"
    assert descriptions[1] == "Alice"
    assert descriptions[2] is not None and len(descriptions[2]) == pui.MAX_SELECT_LABEL_LEN
    assert [o.value for o in select.options] == ["0", "1", "2"]


def test_legacy_spec_without_display_keys_renders_as_before() -> None:
    """Rows stored before labels/subtitles existed keep rendering values (embed unchanged)."""
    spec = {"type": "question", "prompt": "Q", "options": ["a", "b"], "multi": False, "max": 1}
    assert [c.item.label for c in pui.build_question_view("s", "m", spec).children] == ["a", "b"]
    assert pui.build_question_embed(spec).description is None
    # Mismatched stored lists are ignored as well.
    spec["labels"] = ["only one"]
    spec["subtitles"] = ["x", "y", "z"]
    assert [c.item.label for c in pui.build_question_view("s", "m", spec).children] == ["a", "b"]


@pytest.mark.asyncio
async def test_click_on_named_option_posts_value(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """Clicking a button labelled with the name posts the canonical value; select submits post values too."""
    client, db, chatbot = registered
    await db.save_ui_prompt(
        "s", "m", pui.build_question_spec("Q", ["taxi", "bus", "walk"], False, 1, option_items=_TRAVEL_ITEMS)
    )
    interaction = _interaction(client)
    await pui.QuestionButton("s", "m", 0, label="Taxi").callback(interaction)
    assert chatbot.gateway.post.call_args.args[0].content == "taxi"
    view = interaction.edit_original_response.call_args.kwargs["view"]
    assert [c.item.label for c in view.children] == ["Taxi", "Bus", "Walk"]

    await db.save_ui_prompt(
        "s", "m2", pui.build_question_spec("Q", ["taxi", "bus", "walk"], True, 2, option_items=_TRAVEL_ITEMS)
    )
    await pui.QuestionSelect("s", "m2").callback(_interaction(client, values=["1", "0"]))
    assert chatbot.gateway.post.call_args.args[0].content == "选择：taxi；bus"


@pytest.mark.asyncio
async def test_reroll_marker_in_display_name_closes_card(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """`{name: 再帮我想 …, value: reroll}` closes the card even though the value has no marker."""
    client, db, chatbot = registered
    items = [{"value": "a", "name": "A"}, {"value": "reroll", "name": "🎲 再帮我想 2 个不同的选项"}]
    await db.save_ui_prompt("s", "m", pui.build_question_spec("Q", ["a", "reroll"], False, 1, option_items=items))
    await pui.QuestionButton("s", "m", 1).callback(_interaction(client))
    assert chatbot.gateway.post.call_args.args[0].content == "reroll"
    assert db.rows[("s", "m")]["closed"] is True
    # Picking the only regular option also closes it (the reroll option is not counted as regular).
    await db.save_ui_prompt("s", "m2", pui.build_question_spec("Q", ["a", "reroll"], False, 1, option_items=items))
    await pui.QuestionButton("s", "m2", 0).callback(_interaction(client))
    assert db.rows[("s", "m2")]["closed"] is True


# ---------------------------------------------------------------------------
# Badges and cross-group mutex keys
# ---------------------------------------------------------------------------


def test_spec_stores_badges_and_mutex_groups_only_when_present() -> None:
    """`badges` / `mutex_groups` are aligned lists stored only when any entry is set."""
    items = [
        {"value": "A", "name": "A", "badge": "new", "mutex_group": "m"},
        {"value": "B", "name": "B"},
        {"value": "C", "name": "C", "mutex_group": "m"},
    ]
    spec = pui.build_question_spec("Q", ["A", "B", "C"], True, 3, option_items=items)
    assert spec["badges"] == ["new", "", ""]
    assert spec["mutex_groups"] == ["m", None, "m"]
    plain = pui.build_question_spec("Q", ["A", "B"], True, 2, option_items=[{"value": "A"}, {"value": "B"}])
    assert "badges" not in plain and "mutex_groups" not in plain


def test_badges_render_in_embed_and_select_labels() -> None:
    """Badges prefix embed option lines and select labels (capped at Discord's 100 chars); buttons keep names."""
    items = [{"value": "A", "name": "Alpha", "badge": "new"}, {"value": "B", "name": "Beta"}]
    buttons_spec = pui.build_question_spec("Q", ["A", "B"], False, 1, option_items=items)
    assert [c.item.label for c in pui.build_question_view("s", "m", buttons_spec).children] == ["Alpha", "Beta"]
    assert pui.build_question_embed(buttons_spec).description == "**[new] Alpha**\n**Beta**"

    long_items = [{"value": "A", "name": "x" * 98, "badge": "hot"}, {"value": "B", "name": "Beta", "badge": "-1"}]
    select_spec = pui.build_question_spec("Q", ["A", "B"], True, 2, option_items=long_items)
    (select,) = [c.item for c in pui.build_question_view("s", "m", select_spec).children]
    labels = [o.label for o in select.options]
    assert labels[1] == "[-1] Beta"
    assert labels[0].startswith("A. [hot] ") and len(labels[0]) == pui.MAX_SELECT_LABEL_LEN
    assert [o.value for o in select.options] == ["0", "1"]


def test_legacy_rows_without_badges_or_mutex_groups_fall_back() -> None:
    """Rows stored before badges/mutex existed (or with mismatched lists) render and resolve as before."""
    spec = {"type": "question", "prompt": "Q", "options": ["a", "b"], "multi": True, "max": 2}
    assert pui._spec_badges(spec, ["a", "b"]) == ["", ""]
    assert pui._spec_mutex_groups(spec, ["a", "b"]) == [None, None]
    (select,) = [c.item for c in pui.build_question_view("s", "m", spec).children]
    assert [o.label for o in select.options] == ["a", "b"]
    assert pui.build_question_embed(spec).description is None
    spec["badges"] = ["only one"]
    spec["mutex_groups"] = ["x", "y", "z"]
    assert pui._spec_badges(spec, ["a", "b"]) == ["", ""]
    assert pui._spec_mutex_groups(spec, ["a", "b"]) == [None, None]
    # Older specs carrying raw `option_items` resolve per value.
    legacy = {"options": ["a", "b"], "option_items": [{"value": "b", "badge": "x", "mutex_group": "k"}]}
    assert pui._spec_badges(legacy, ["a", "b"]) == ["", "x"]
    assert pui._spec_mutex_groups(legacy, ["a", "b"]) == [None, "k"]


@pytest.mark.asyncio
async def test_multiselect_mutex_group_is_enforced_across_groups(
    registered: tuple[object, _MemoryDB, MagicMock],
) -> None:
    """Options in different `group`s sharing a `mutex_group` cannot be picked together; groups still apply."""
    client, db, chatbot = registered
    option_items = [
        {"value": "A1", "group": "Alice", "mutex_group": "slot"},
        {"value": "A2", "group": "Alice"},
        {"value": "B1", "group": "Bob", "mutex_group": "slot"},
        {"value": "B2", "group": "Bob"},
    ]
    spec = pui.build_question_spec("Plan", ["A1", "A2", "B1", "B2"], True, 4, option_items=option_items)
    await db.save_ui_prompt("s", "m", spec)

    cross = _interaction(client, values=["0", "2"])
    await pui.QuestionSelect("s", "m").callback(cross)
    assert "slot" in cross.followup.send.call_args.args[0]
    chatbot.gateway.post.assert_not_awaited()
    assert not pui.is_closed(db.rows[("s", "m")])

    same_group = _interaction(client, values=["1", "0"])
    await pui.QuestionSelect("s", "m").callback(same_group)
    assert "Alice" in same_group.followup.send.call_args.args[0]
    chatbot.gateway.post.assert_not_awaited()

    good = _interaction(client, values=["0", "3"])
    await pui.QuestionSelect("s", "m").callback(good)
    chatbot.gateway.post.assert_awaited_once()
    assert chatbot.gateway.post.call_args.args[0].content == "选择：A1；B2"
    assert db.rows[("s", "m")]["closed"] is True


@pytest.mark.asyncio
async def test_multiselect_mutex_group_without_any_group(registered: tuple[object, _MemoryDB, MagicMock]) -> None:
    """`mutex_group` alone (no `group` sections) is enforced on multiselect submits."""
    client, db, chatbot = registered
    option_items = [{"value": "x", "mutex_group": "k"}, {"value": "y", "mutex_group": "k"}, {"value": "z"}]
    spec = pui.build_question_spec("Q", ["x", "y", "z"], True, 3, option_items=option_items)
    assert "groups" not in spec
    await db.save_ui_prompt("s", "m", spec)
    bad = _interaction(client, values=["0", "1", "2"])
    await pui.QuestionSelect("s", "m").callback(bad)
    assert "k" in bad.followup.send.call_args.args[0]
    chatbot.gateway.post.assert_not_awaited()
    good = _interaction(client, values=["1", "2"])
    await pui.QuestionSelect("s", "m").callback(good)
    assert chatbot.gateway.post.call_args.args[0].content == "选择：y；z"


@pytest.mark.asyncio
async def test_multiselect_combined_group_and_mutex_conflicts_and_legacy_submit(
    registered: tuple[object, _MemoryDB, MagicMock],
) -> None:
    """Same-key group+mutex conflicts are deduplicated, distinct conflicts both show, and legacy rows still submit."""
    client, db, chatbot = registered
    items = [
        {"value": "A1", "group": "G", "mutex_group": "G"},
        {"value": "A2", "group": "G", "mutex_group": "G"},
        {"value": "B1", "group": "H", "mutex_group": "M"},
        {"value": "B2", "group": "I", "mutex_group": "M"},
    ]
    spec = pui.build_question_spec("Q", ["A1", "A2", "B1", "B2"], True, 4, option_items=items)
    await db.save_ui_prompt("s", "m_dup", spec)
    both = _interaction(client, values=["0", "1", "2", "3"])
    await pui.QuestionSelect("s", "m_dup").callback(both)
    notice = both.followup.send.call_args.args[0]
    assert "G、M" in notice and notice.count("G") == 1
    chatbot.gateway.post.assert_not_awaited()

    # Legacy DB row with neither `badges` nor `mutex_groups` still submits multiselect normally.
    legacy = {"type": "question", "prompt": "Old", "options": ["x", "y"], "multi": True, "max": 2}
    await db.save_ui_prompt("s", "m_old", legacy)
    ok = _interaction(client, values=["0", "1"])
    await pui.QuestionSelect("s", "m_old").callback(ok)
    assert chatbot.gateway.post.call_args.args[0].content == "选择：x；y"


def test_spec_badges_mutex_truncation_by_value_and_short_button_labels() -> None:
    """Specs cap badges/mutex_groups at 25, fall back to by-value lookup, and letter long badged button cards."""
    choices = [f"opt-{i}" for i in range(28)]
    items = [{"value": c, "badge": f"b{i}", "mutex_group": "m" if i < 2 else None} for i, c in enumerate(choices)]
    spec = pui.build_question_spec("Many", choices, True, 5, option_items=items)
    assert len(spec["options"]) == pui.MAX_SELECT_OPTIONS
    assert len(spec["badges"]) == pui.MAX_SELECT_OPTIONS
    assert len(spec["mutex_groups"]) == pui.MAX_SELECT_OPTIONS

    # Non-aligned option_items (subset) still resolves badges and mutex_groups by value.
    unaligned = pui.build_question_spec(
        "Sub", ["a", "b", "c"], True, 3, option_items=[{"value": "c", "badge": "hi", "mutex_group": "k"}]
    )
    assert unaligned["badges"] == ["", "", "hi"]
    assert unaligned["mutex_groups"] == [None, None, "k"]

    # Single-select button card with >15 char label uses A/B buttons and lettered badged embed lines.
    long_btn = pui.build_question_spec(
        "Choose",
        ["v1", "v2"],
        False,
        1,
        option_items=[
            {"value": "v1", "name": "A very long option title", "badge": "new"},
            {"value": "v2", "name": "B"},
        ],
    )
    assert [c.item.label for c in pui.build_question_view("s", "m", long_btn).children] == ["A", "B"]
    assert pui.build_question_embed(long_btn).description == "**A.** [new] A very long option title\n**B.** B"
