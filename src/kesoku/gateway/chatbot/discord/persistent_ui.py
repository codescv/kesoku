"""Restart-persistent Discord components for interactive questions and collapsible sections.

Components are `discord.ui.DynamicItem`s whose custom_id encodes the session and the rendered kesoku message:

* `kui:<session_id>:<message_id>:<idx>`   - a button for option `idx` of a single-select question
* `kuis:<session_id>:<message_id>`        - a select menu (single-select with >10 options, or multiselect)
* `kud:<session_id>:<details_key>`        - the expand/collapse toggle of a `<details>` section

The question/details spec is stored in the `ui_prompts` DB table when rendered and loaded again on click, so no
in-memory View object is needed and clicks keep working after a process restart (the item classes are registered
with `Client.add_dynamic_items` in `setup_hook`).
"""

import re
from typing import Any

import discord
from kesoku.logger import setup_logger
from kesoku.utils.ui_markup import format_multi_selection

from .ui import (
    DETAILS_COLLAPSE_LABEL,
    DETAILS_EXPAND_LABEL,
    MAX_BUTTON_LABEL_LEN,
    post_simulated_choice,
    render_details_content,
)

logger = setup_logger(__name__)

CUSTOM_ID_MAX_LEN = 100
BUTTONS_PER_ROW = 5
MAX_INLINE_BUTTONS = 10
MAX_SELECT_OPTIONS = 25
MAX_SELECT_LABEL_LEN = 100
MAX_EMBED_TITLE_LEN = 256
MAX_EMBED_DESCRIPTION_LEN = 4096
SHORT_LABEL_THRESHOLD = 15
EMBED_COLOR_ANSWERED = discord.Color.dark_grey()
# Button cards join the texts of every clicked option in the stored `answered` / embed footer.
ANSWERED_JOINER = "；"
# A "reroll" option (ask for a fresh batch); clicking it closes the whole card like a dropdown submit.
REROLL_MARKERS = ("再帮我想", "换一批", "换一组")

QUESTION_BUTTON_PREFIX = "kui"
QUESTION_SELECT_PREFIX = "kuis"
DETAILS_TOGGLE_PREFIX = "kud"

# Registry from Discord client to its kesoku chatbot adapter, used by DynamicItem callbacks after a restart.
_CHATBOTS: dict[int, Any] = {}


def register_chatbot(client: discord.Client, chatbot: Any) -> None:
    """Associate a Discord client with its chatbot adapter for persistent component callbacks."""
    _CHATBOTS[id(client)] = chatbot


def chatbot_for(interaction: discord.Interaction) -> Any | None:
    """Return the chatbot adapter owning the interaction's client (None if unregistered)."""
    return _CHATBOTS.get(id(interaction.client))


def question_button_id(session_id: str, message_id: str, idx: int) -> str:
    """custom_id of a question option button."""
    return f"{QUESTION_BUTTON_PREFIX}:{session_id}:{message_id}:{idx}"


def question_select_id(session_id: str, message_id: str) -> str:
    """custom_id of a question select menu."""
    return f"{QUESTION_SELECT_PREFIX}:{session_id}:{message_id}"


def details_toggle_id(session_id: str, details_key: str) -> str:
    """custom_id of a details toggle button."""
    return f"{DETAILS_TOGGLE_PREFIX}:{session_id}:{details_key}"


def ids_fit(session_id: str, message_id: str) -> bool:
    """Whether persistent custom_ids for this session/message fit Discord's limits and template syntax."""
    if ":" in session_id or ":" in message_id:
        return False
    return len(question_button_id(session_id, message_id, MAX_SELECT_OPTIONS)) <= CUSTOM_ID_MAX_LEN


def build_question_spec(
    question: str,
    choices: list[str],
    multi: bool,
    max_choices: int,
    option_items: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
) -> dict[str, Any]:
    """Build the JSON spec stored in `ui_prompts` for a question."""
    options = list(choices)
    if len(options) > MAX_SELECT_OPTIONS:
        logger.warning(f"Question has {len(options)} options; Discord shows at most {MAX_SELECT_OPTIONS}")
        options = options[:MAX_SELECT_OPTIONS]
    max_choices = max(1, min(max_choices, len(options))) if multi else 1
    spec: dict[str, Any] = {
        "type": "question",
        "prompt": question,
        "options": options,
        "multi": multi,
        "max": max_choices,
    }
    if option_items:
        opt_set = set(options)
        groups: dict[str, str] = {}
        aligned = len(option_items) >= len(options) and all(
            isinstance(option_items[i], dict) and str(option_items[i].get("value") or "").strip() == options[i]
            for i in range(len(options))
        )
        per_index: list[str | None] = []
        has_dup_group_conflict = False
        for idx, item in enumerate(option_items):
            if not isinstance(item, dict):
                continue
            val = str(item.get("value") or "").strip()
            grp = str(item.get("group") or "").strip()
            if aligned and idx < len(options):
                per_index.append(grp or None)
            if val and grp and val in opt_set:
                if val in groups and groups[val] != grp:
                    has_dup_group_conflict = True
                groups[val] = grp
        if groups:
            spec["groups"] = groups
            if aligned and has_dup_group_conflict:
                spec["option_groups"] = per_index
        if aligned:
            # Display metadata: the button/select label is the item's `name` and the subtitle is shown in the embed
            # (or the select description); the posted answer stays `options[idx]` (the canonical value).
            labels = [str(option_items[i].get("name") or "").strip() or options[i] for i in range(len(options))]
            subtitles = [str(option_items[i].get("subtitle") or "").strip() for i in range(len(options))]
            if labels != options or any(subtitles):
                spec["labels"] = labels
                spec["subtitles"] = subtitles
        # Optional badges / cross-group mutex keys, aligned with `options` (positionally when aligned, else by value).
        by_value = {
            str(i.get("value") or "").strip(): i for i in option_items if isinstance(i, dict) and i.get("value")
        }
        metas = [option_items[i] if aligned else by_value.get(options[i], {}) for i in range(len(options))]
        badges = [str(m.get("badge") or "").strip() for m in metas]
        mutex_groups = [str(m.get("mutex_group") or "").strip() or None for m in metas]
        if any(badges):
            spec["badges"] = badges
        if any(mutex_groups):
            spec["mutex_groups"] = mutex_groups
    return spec


def _spec_labels(spec: dict[str, Any], options: list[str]) -> list[str]:
    """Return display labels aligned with `options` (stored specs without `labels` fall back to `options`)."""
    raw = spec.get("labels")
    if isinstance(raw, list) and len(raw) == len(options):
        return [str(label).strip() or opt if label is not None else opt for label, opt in zip(raw, options)]
    return list(options)


def _spec_subtitles(spec: dict[str, Any], options: list[str]) -> list[str]:
    """Return subtitles aligned with `options` (empty strings when the stored spec has none)."""
    raw = spec.get("subtitles")
    if isinstance(raw, list) and len(raw) == len(options):
        return [str(sub).strip() if sub is not None else "" for sub in raw]
    return [""] * len(options)


def _spec_item_field(spec: dict[str, Any], options: list[str], key: str, field: str) -> list[str]:
    """Return a per-option string field aligned with `options` from `spec[key]` (or legacy `option_items`)."""
    raw = spec.get(key)
    if isinstance(raw, list) and len(raw) == len(options):
        return [str(x).strip() if x is not None else "" for x in raw]
    items = spec.get("option_items")
    if isinstance(items, list):
        by_value = {
            str(i.get("value") or "").strip(): str(i.get(field) or "").strip() for i in items if isinstance(i, dict)
        }
        return [by_value.get(opt, "") for opt in options]
    return [""] * len(options)


def _spec_badges(spec: dict[str, Any], options: list[str]) -> list[str]:
    """Return per-option badges aligned with `options` (empty strings for legacy rows without `badges`)."""
    return _spec_item_field(spec, options, "badges", "badge")


def _spec_mutex_groups(spec: dict[str, Any], options: list[str]) -> list[str | None]:
    """Return per-option mutex group keys aligned with `options` (None when absent, incl. legacy rows)."""
    return [g or None for g in _spec_item_field(spec, options, "mutex_groups", "mutex_group")]


def _with_badge(label: str, badge: str) -> str:
    """Prefix `label` with `[badge] ` when a badge is present."""
    return f"[{badge}] {label}" if badge else label


def _spec_groups(spec: dict[str, Any]) -> dict[str, str]:
    """Extract `{option_value: group_name}` from a stored question spec."""
    raw = spec.get("groups")
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items() if str(k).strip() and str(v).strip()}
    items = spec.get("option_items")
    if isinstance(items, list):
        out: dict[str, str] = {}
        for item in items:
            if isinstance(item, dict):
                val = str(item.get("value") or "").strip()
                grp = str(item.get("group") or "").strip()
                if val and grp:
                    out[val] = grp
        return out
    return {}


def _spec_option_groups(spec: dict[str, Any], options: list[str]) -> list[str | None]:
    """Return per-option group names aligned with `options` (None for ungrouped options)."""
    raw_list = spec.get("option_groups")
    if isinstance(raw_list, list) and len(raw_list) == len(options):
        return [str(g).strip() or None if g is not None else None for g in raw_list]
    groups = _spec_groups(spec)
    return [groups.get(opt) for opt in options]


def uses_select(spec: dict[str, Any]) -> bool:
    """A select menu is used for multiselect questions and single-select questions with >10 options."""
    return bool(spec.get("multi")) or len(spec.get("options", [])) > MAX_INLINE_BUTTONS


def uses_short_labels(spec: dict[str, Any]) -> bool:
    """Buttons show letters (A, B, ...) and the embed lists the full options when any option label is long."""
    options = list(spec.get("options", []))
    return not uses_select(spec) and any(len(label) > SHORT_LABEL_THRESHOLD for label in _spec_labels(spec, options))


def is_reroll_option(text: str) -> bool:
    """Whether an option asks for a fresh batch (`再帮我想` / `换一批` / `换一组`); a bare 🎲 is not enough."""
    return any(marker in text for marker in REROLL_MARKERS)


def is_closed(spec: dict[str, Any]) -> bool:
    """Whether no further click is accepted on the card.

    A card stores `closed` explicitly since v0.2.2; older rows without the key fall back to the legacy
    rule "answered once = closed".
    """
    if "closed" in spec:
        return bool(spec.get("closed"))
    return bool(spec.get("answered"))


def _truncate(text: str, limit: int) -> str:
    """Truncate text to a Discord length limit with an ellipsis."""
    return text if len(text) <= limit else text[: limit - 1] + "…"


def build_question_embed(spec: dict[str, Any]) -> discord.Embed:
    """Embed showing the question prompt (and full option texts when labels are shortened)."""
    answered = spec.get("answered")
    embed = discord.Embed(
        title=_truncate(f"❓ {spec.get('prompt', '')}", MAX_EMBED_TITLE_LEN),
        # Grey only once the card is closed; a partially answered button card stays blurple (still clickable).
        color=EMBED_COLOR_ANSWERED if is_closed(spec) else discord.Color.blurple(),
    )
    options = list(spec.get("options", []))
    badges = _spec_badges(spec, options)
    labels = [_with_badge(lb, bd) for lb, bd in zip(_spec_labels(spec, options), badges)]
    subtitles = _spec_subtitles(spec, options)
    lettered = uses_short_labels(spec) or (uses_select(spec) and any(len(lb) > MAX_SELECT_LABEL_LEN for lb in labels))
    if lettered or any(subtitles) or any(badges):
        lines: list[str] = []
        for idx, (label, sub) in enumerate(zip(labels, subtitles)):
            head = f"**{chr(ord('A') + idx)}.** {label}" if lettered else f"**{label}**"
            lines.append(f"{head} — {sub}" if sub else head)
        embed.description = _truncate("\n".join(lines), MAX_EMBED_DESCRIPTION_LEN)
    if answered:
        embed.set_footer(text=_truncate(f"✓ {answered}", 2048))
    return embed


class QuestionButton(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"kui:(?P<sid>[^:]+):(?P<mid>[^:]+):(?P<idx>\d+)",
):
    """Persistent option button of a single-select question."""

    def __init__(
        self,
        session_id: str,
        message_id: str,
        idx: int,
        label: str | None = None,
        disabled: bool = False,
        chosen: bool = False,
    ) -> None:
        """Create the button (5 buttons per row across rows 0..1)."""
        row = idx // BUTTONS_PER_ROW
        button = discord.ui.Button(
            style=discord.ButtonStyle.success if chosen else discord.ButtonStyle.primary,
            label=_truncate(label or str(idx + 1), MAX_BUTTON_LABEL_LEN),
            custom_id=question_button_id(session_id, message_id, idx),
            disabled=disabled,
            row=row,
        )
        # discord.py does not always set _row from the constructor argument; set it explicitly.
        button._row = row
        super().__init__(button)
        self.session_id = session_id
        self.message_id = message_id
        self.idx = idx

    @classmethod
    async def from_custom_id(
        cls, interaction: discord.Interaction, item: discord.ui.Button, match: re.Match[str], /
    ) -> "QuestionButton":
        """Rebuild from a clicked component (also after a restart)."""
        return cls(match["sid"], match["mid"], int(match["idx"]), label=item.label)

    async def callback(self, interaction: discord.Interaction) -> None:
        """Answer the question with this option."""
        await handle_question_answer(interaction, self.session_id, self.message_id, [self.idx])


class QuestionSelect(
    discord.ui.DynamicItem[discord.ui.Select],
    template=r"kuis:(?P<sid>[^:]+):(?P<mid>[^:]+)",
):
    """Persistent select menu (single-select with many options, or multiselect)."""

    def __init__(
        self,
        session_id: str,
        message_id: str,
        options: list[str] | None = None,
        multi: bool = False,
        max_choices: int = 1,
        disabled: bool = False,
        chosen: list[int] | None = None,
        groups: dict[str, str] | list[str | None] | None = None,
        labels: list[str] | None = None,
        subtitles: list[str] | None = None,
    ) -> None:
        """Create the select menu (row 1, after any buttons on row 0).

        `labels` (display names, default: the options) become the option labels and `group · subtitle` the
        description; the selected value is always the option index.
        """
        chosen_set = set(chosen or [])
        opts_list = list(options or [])

        def _group_at(idx: int, opt: str) -> str | None:
            if isinstance(groups, list):
                return groups[idx] if idx < len(groups) else None
            if isinstance(groups, dict):
                return groups.get(opt)
            return None

        def _label_at(idx: int, opt: str) -> str:
            if labels and idx < len(labels) and str(labels[idx] or "").strip():
                return str(labels[idx]).strip()
            return opt

        def _description_at(idx: int, opt: str) -> str | None:
            sub = str(subtitles[idx] or "").strip() if subtitles and idx < len(subtitles) else ""
            text = " · ".join(x for x in (_group_at(idx, opt) or "", sub) if x)
            return _truncate(text, MAX_SELECT_LABEL_LEN) if text else None

        select_options = [
            discord.SelectOption(
                label=_truncate(f"{chr(ord('A') + idx)}. {lb}" if len(lb := _label_at(idx, opt)) > MAX_SELECT_LABEL_LEN
                                else lb, MAX_SELECT_LABEL_LEN),
                value=str(idx),
                description=_description_at(idx, opt),
                default=idx in chosen_set,
            )
            for idx, opt in enumerate(opts_list)
        ] or [discord.SelectOption(label="-", value="0")]
        max_values = max(1, min(max_choices, len(select_options))) if multi else 1
        select = discord.ui.Select(
            custom_id=question_select_id(session_id, message_id),
            placeholder=f"最多选择 {max_values} 项" if multi else "请选择",
            options=select_options,
            min_values=1,
            max_values=max_values,
            disabled=disabled,
            row=1,
        )
        # discord.ui.Select(row=...) does not set _row; set it explicitly (buttons row 0, select row 1).
        select._row = 1
        super().__init__(select)
        self.session_id = session_id
        self.message_id = message_id

    @classmethod
    async def from_custom_id(
        cls, interaction: discord.Interaction, item: discord.ui.Select, match: re.Match[str], /
    ) -> "QuestionSelect":
        """Rebuild from a used select menu; the real options come from the DB on callback."""
        return cls(match["sid"], match["mid"])

    async def callback(self, interaction: discord.Interaction) -> None:
        """Answer the question with the selected option indices."""
        data: Any = interaction.data or {}
        indices: list[int] = []
        for value in data.get("values") or []:
            try:
                indices.append(int(value))
            except (TypeError, ValueError):
                continue
        await handle_question_answer(interaction, self.session_id, self.message_id, indices)


def build_question_view(
    session_id: str, message_id: str, spec: dict[str, Any], chosen: list[int] | None = None
) -> discord.ui.View:
    """Build the persistent view of a question.

    A closed card (`is_closed`) disables every component. An open button card disables (and highlights)
    only the already-clicked options so the remaining ones can still be picked later.

    Args:
        session_id: Session ID encoded in custom_ids.
        message_id: Rendered kesoku message ID encoded in custom_ids.
        spec: The stored question spec.
        chosen: Indices of the chosen options (highlighted once answered).

    Returns:
        A `discord.ui.View` with timeout=None.
    """
    view = discord.ui.View(timeout=None)
    disabled = is_closed(spec)
    options: list[str] = list(spec.get("options", []))
    chosen_list = list(chosen if chosen is not None else spec.get("chosen", []))
    labels = _spec_labels(spec, options)
    if uses_select(spec):
        badges = _spec_badges(spec, options)
        labels = [_with_badge(lb, bd) for lb, bd in zip(labels, badges)]
        opt_groups = _spec_option_groups(spec, options)
        subtitles = _spec_subtitles(spec, options)
        view.add_item(
            QuestionSelect(
                session_id,
                message_id,
                options,
                multi=bool(spec.get("multi")),
                max_choices=int(spec.get("max", 1)),
                disabled=disabled,
                chosen=chosen_list,
                groups=opt_groups if any(opt_groups) else None,
                labels=labels if labels != options else None,
                subtitles=subtitles if any(subtitles) else None,
            )
        )
        return view
    short = uses_short_labels(spec)
    for idx, label_text in enumerate(labels):
        label = chr(ord("A") + idx) if short else label_text
        picked = idx in chosen_list
        view.add_item(
            QuestionButton(session_id, message_id, idx, label=label, disabled=disabled or picked, chosen=picked)
        )
    return view


async def _edit_interaction_message(interaction: discord.Interaction, *, acked: bool = True, **kwargs: Any) -> None:
    """Update the component's original message after `interaction.response.defer()` (or via REST if unacked)."""
    if acked:
        try:
            await interaction.edit_original_response(**kwargs)
            return
        except Exception:
            pass
    if interaction.message is not None:
        await interaction.message.edit(**kwargs)
    elif acked:
        await interaction.edit_original_response(**kwargs)


async def _notify(interaction: discord.Interaction, acked: bool, text: str) -> None:
    """Send a feedback notice via ephemeral followup when acknowledged, else best-effort `channel.send`."""
    if acked:
        await interaction.followup.send(text, ephemeral=True)
        return
    if interaction.channel is not None and hasattr(interaction.channel, "send"):
        try:
            await interaction.channel.send(text)  # type: ignore[union-attr]
        except Exception as send_err:
            logger.warning(f"Failed best-effort channel notice after expired interaction: {send_err}")


async def handle_question_answer(
    interaction: discord.Interaction, session_id: str, message_id: str, indices: list[int]
) -> None:
    """Resolve the chosen option(s) from the stored spec, update the components and post the user message.

    * Button cards: each click posts that option's text and only that button is disabled; the other options
      stay clickable (`spec["chosen"]` accumulates). Clicking an already-picked button is rejected. The card
      closes once a reroll option (`再帮我想` / `换一批`) is clicked or every regular option has been picked.
    * Dropdowns (multiselect, or >10 options): one submit closes the card; multiselect posts one
      `选择：A；B` message.
    """
    try:
        acked = True
        try:
            await interaction.response.defer()
        except discord.NotFound as e:
            if getattr(e, "code", None) != 10062:
                raise
            acked = False
            logger.warning("interaction expired (10062); continuing without ack")
        chatbot = chatbot_for(interaction)
        db = chatbot.gateway.db if chatbot else None
        spec = await db.get_ui_prompt(session_id, message_id) if db else None
        if chatbot is None or spec is None:
            await _notify(interaction, acked, "⚠️ This question is no longer available.")
            return
        if is_closed(spec):
            await _notify(interaction, acked, f"✓ Already answered: {spec['answered']}")
            return
        options: list[str] = list(spec.get("options", []))
        valid = [i for i in dict.fromkeys(indices) if 0 <= i < len(options)]
        if not valid:
            await _notify(interaction, acked, "⚠️ Invalid selection.")
            return
        previously = [i for i in spec.get("chosen", []) if isinstance(i, int) and 0 <= i < len(options)]
        if spec.get("multi"):
            valid = sorted(valid)[: int(spec.get("max", len(options)))]
            # Mutual exclusion: at most one pick per `group` section and per cross-group `mutex_group` key.
            conflicts: list[str] = []
            for keys in (_spec_option_groups(spec, options), _spec_mutex_groups(spec, options)):
                seen: set[str] = set()
                for i in valid:
                    key = keys[i]
                    if not key:
                        continue
                    if key in seen:
                        if key not in conflicts:
                            conflicts.append(key)
                    else:
                        seen.add(key)
            if conflicts:
                conflict_list = "、".join(conflicts)
                await _notify(
                    interaction,
                    acked,
                    f"⚠️ 同一分组只能选择一项（冲突分组：{conflict_list}），请重新选择。",
                )
                return
            content = format_multi_selection([options[i] for i in valid])
            chosen, answered, closed = valid, content, True
        elif uses_select(spec):
            valid = valid[:1]
            content = options[valid[0]]
            chosen, answered, closed = valid, content, True
        else:
            idx = valid[0]
            if idx in previously:
                await _notify(interaction, acked, f"✓ Already answered: {options[idx]}")
                return
            content = options[idx]
            chosen = [*previously, idx]
            answered = ANSWERED_JOINER.join(options[i] for i in chosen)
            # A reroll option may carry the marker in its display name only (`{name: 换一批, value: reroll}`).
            labels = _spec_labels(spec, options)
            rerolls = {i for i, opt in enumerate(options) if is_reroll_option(opt) or is_reroll_option(labels[i])}
            regular = [i for i in range(len(options)) if i not in rerolls]
            closed = idx in rerolls or all(i in chosen for i in regular)

        # Persist the answer first so concurrent clicks see it, then update the components.
        spec["answered"] = answered
        spec["chosen"] = chosen
        spec["closed"] = closed
        await db.save_ui_prompt(session_id, message_id, spec)
        await _edit_interaction_message(
            interaction,
            acked=acked,
            embed=build_question_embed(spec),
            view=build_question_view(session_id, message_id, spec),
        )
        await post_simulated_choice(chatbot.gateway, chatbot, interaction, session_id, content)
    except Exception as exc:
        logger.error(
            f"Failed to handle question answer for session={session_id} message={message_id}: {exc}",
            exc_info=True,
        )


class DetailsToggle(
    discord.ui.DynamicItem[discord.ui.Button],
    template=r"kud:(?P<sid>[^:]+):(?P<key>[^:]+)",
):
    """Persistent expand/collapse button of a `<details>` section."""

    def __init__(self, session_id: str, details_key: str, expanded: bool = False) -> None:
        """Create the toggle button."""
        button = discord.ui.Button(
            style=discord.ButtonStyle.secondary,
            label=DETAILS_COLLAPSE_LABEL if expanded else DETAILS_EXPAND_LABEL,
            custom_id=details_toggle_id(session_id, details_key),
            row=0,
        )
        button._row = 0
        super().__init__(button)
        self.session_id = session_id
        self.details_key = details_key

    @classmethod
    async def from_custom_id(
        cls, interaction: discord.Interaction, item: discord.ui.Button, match: re.Match[str], /
    ) -> "DetailsToggle":
        """Rebuild from a clicked component (also after a restart)."""
        return cls(match["sid"], match["key"], expanded=item.label == DETAILS_COLLAPSE_LABEL)

    async def callback(self, interaction: discord.Interaction) -> None:
        """Toggle the section, deriving the current state from the message content."""
        try:
            await interaction.response.defer()
            chatbot = chatbot_for(interaction)
            spec = await chatbot.gateway.db.get_ui_prompt(self.session_id, self.details_key) if chatbot else None
            if spec is None:
                await interaction.followup.send("⚠️ This section is no longer available.", ephemeral=True)
                return
            content = interaction.message.content if interaction.message else ""
            expanded = not content.startswith("▾")
            await _edit_interaction_message(
                interaction,
                content=render_details_content(spec.get("title", ""), spec.get("body", ""), expanded),
                view=build_details_view(self.session_id, self.details_key, expanded),
            )
        except Exception as exc:
            logger.error(
                f"Failed to toggle details for session={self.session_id} key={self.details_key}: {exc}",
                exc_info=True,
            )


def build_details_view(session_id: str, details_key: str, expanded: bool = False) -> discord.ui.View:
    """Persistent view with the details toggle button."""
    view = discord.ui.View(timeout=None)
    view.add_item(DetailsToggle(session_id, details_key, expanded=expanded))
    return view


PERSISTENT_ITEMS: tuple[type[discord.ui.DynamicItem[Any]], ...] = (QuestionButton, QuestionSelect, DetailsToggle)
