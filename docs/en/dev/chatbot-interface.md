# Chatbot Interface & Custom Adapters

This guide outlines how chatbot adapters integrate with Kesoku's Broker gateway, how the subscriber event loops run, and how to write a custom chatbot adapter by subclassing `Chatbot`.

---

## 🏛️ The Base Class (`Chatbot`)

The base class is defined as `Chatbot(ABC)` in `src/kesoku/gateway/chatbot/base.py`. It provides shared state, built-in slash command parser registries, and text processing utilities.

### 1. Command Registry & Slash Command Mapping

Every chatbot adapter inherits a standard `CommandRegistry` (defined in `src/kesoku/gateway/chatbot/base.py`) populated with platform-agnostic commands.

#### Core Registered Commands:
*   **`clear`** (Alias: `reset`): Shuts down active session worker tasks, purges SQLite history, and clears the session's workspace staging folder.
*   **`status`**: Collects and returns runtime metrics: turns processed, token usage, context window K-tokens, and response speeds.
*   **`compact`**: Manually triggers context compaction without waiting for natural token exhaustion.
*   **`role`**: Updates the SQLite channel-role mappings, binding a new persona (e.g. `coder`) to the channel, and rebuilds the active system prompt.
*   **`context`**: Spawns trajectory HTML logging via `LcmHtmlReporter` and returns the file path.
*   **`grep`** (Alias: `memory-grep`): Searches active memories and past messages for the current bound role.
*   **`search`** (Alias: `memory-search`): Performs semantic search against active memories and past messages for the current bound role.
*   **`debug`**: Toggles verbose logging and displays raw prompt logs in the AWD staging paths.
*   **`restart`**: Triggers a non-blocking process reload.

#### Architectural Flow & Platform Registrations
Depending on the target chat platform, these commands are parsed and registered differently:

```text
               ┌──────────────────────────────────────────┐
               │    `Chatbot._register_default_commands()`│
               └────────────────────┬─────────────────────┘
                                    │
                  ┌─────────────────┴─────────────────┐
                  ▼                                   ▼
      [Discord Slash Commands]              [Text-Prefix Platforms]
    - setup_discord_commands(chatbot)     - WeChat or Console adapters
    - Reads CommandRegistry definitions   - Intercept messages starting with "/"
    - Creates discord.app_commands.Command- Extract command name & params
    - Registers callbacks to CommandTree   - Execute: `commands.execute()`
```

*   **Discord Slash Integration**:
    *   The Discord adapter uses a dynamic command builder (`src/kesoku/gateway/chatbot/discord/command.py`).
    *   It loops over the `CommandRegistry` entries and maps them to standard `discord.app_commands.Command` instances.
    *   Argument-carrying commands (like `/role {role_name}` or `/cronjob {tag}`) utilize a closure factory to construct callbacks with the appropriate parameter type annotations, allowing Discord's UI to render native argument input fields.
    *   The tree is then synced with the Discord gateway via `chatbot.tree.sync()`.
*   **Text-Prefix Integration**:
    *   Chatbot adapters without native slash-command APIs (like WeChat or the command-line console) evaluate incoming text.
    *   If the message starts with `/`, the adapter skips normal LLM agent routing, extracts the command name and trailing arguments, and dispatches them directly via `self.commands.execute(cmd_name, reply_func, **kwargs)`.

### 2. Subscriber Event Loop
When `start()` is called, the adapter runs a continuous listener loop subscribing to outbound events:

```python
async for msg in self.gateway.listen(
    exclude_statuses=[MessageStatus.DELIVERED, MessageStatus.PENDING_AGENT, MessageStatus.PROCESSING],
    exclude_roles=[MessageRole.USER],
    **filters
):
    await self.handle_message(msg)
```
This keeps adapters stateless, operating as simple, decoupled subscribers that wait for the Gateway to route finished assistant responses or intermediate thoughts.

---

## ⚙️ Outbound Delivery Template (`render_outgoing_message`)

Subclasses typically implement `handle_message` by calling `self.render_outgoing_message(message)`. This base template method handles core rendering steps:

```text
┌────────────────────────────────────────────────────────┐
│ 1. Filter Intermediate Messages (Thoughts/Tool Calls)   │
├────────────────────────────────────────────────────────┤
│ 2. Preprocess Markdown Tables (Render to PNG images)   │
├────────────────────────────────────────────────────────┤
│ 3. Parse Message Content Blocks (Text, Files, Q&A)     │
├────────────────────────────────────────────────────────┤
│ 4. Segment Routing & Delivery Chunks                   │
├────────────────────────────────────────────────────────┤
│ 5. Update Status to DELIVERED                          │
├────────────────────────────────────────────────────────┤
│ 6. Trigger on_message_delivered() Hook                 │
└────────────────────────────────────────────────────────┘
```

### 1. Markdown Table Preprocessing
If the message contains markdown tables, the template method intercepts them, renders them to high-resolution PNG images via `render_table_to_image()`, saves them to the session staging directory, and replaces the markdown table in the content with a file attachment syntax `[file: /path/to/table.png]`.

### 2. Content Block Parsing
Using `parse_message_content()`, the template splits the content into segment blocks:

*   `{"type": "text", "content": "..."}`
*   `{"type": "file", "path": "..."}`
*   `{"type": "voice", "path": "..."}`
*   `{"type": "question", "question": "...", "choices": [...], "multi": bool, "max": int}`: from the first fenced
    ```` ```ui ```` YAML block (`type: select|multiselect`, `prompt`, `options`, optional `max`) or the legacy
    `[question: stem || a | b]` tag (`multi=false`). Only the first ```` ```ui ```` block is interactive; further or
    invalid blocks stay text (a warning is logged). Parsing helpers live in `kesoku.utils.ui_markup`. Options of both
    `select` and `multiselect` may also be mappings
    `{value?, name?, label?, subtitle?, desc?, avatar?, group?, badge?, badge_tone?, mutex_group?}` (choices stay plain
    strings: the canonical `value`, default `name（subtitle）`; `badge_tone` is kept only for
    `accent|warn|danger|primary|muted`, `mutex` aliases `mutex_group`, and `mutex_group` is a cross-`group` exclusion
    key in `multiselect`); with `rich_blocks=True` the
    segment additionally carries optional `layout` (`cards`/`list`) and `option_items`. Non-rich segments of
    structured questions whose display text differs from the values carry `choice_labels` (`name — subtitle`, prefixed `[badge] ` when a badge is set):
    text-only adapters (`question_text_only = True`, e.g. WeChat) send them via
    `send_question_as_text(question, choice_labels, ...)`; interactive adapters still receive `choices` (values), and
    Google Chat (no choice buttons) uses `choice_labels` for both its multiselect text list and the single-select
    question card's choice list.
*   `{"type": "details", "title": "...", "body": "..."}`: from `<details><summary>TITLE</summary>BODY</details>`.
    The default `send_details_segment` sends `**TITLE**` + BODY as text; Discord overrides it with a toggle button.

The text segments are automatically formatted (markdown optimization) and chunked to fit the platform's maximum message lengths (retrieved via `get_max_text_length()`, which defaults to 2000 for Discord compatibility).

---

## 🚀 Creating a Custom Chatbot Adapter

To create a new chatbot adapter (e.g. `SlackChatbot`):

### Step 1: Subclass `Chatbot`
Inherit from `Chatbot` and implement the abstract delivery hooks:

```python
from kesoku.gateway.chatbot.base import Chatbot
from kesoku.db import Message

class SlackChatbot(Chatbot):
    
    async def handle_message(self, message: Message) -> None:
        # Pass messages to the template renderer
        await self.render_outgoing_message(message)

    async def send_text_chunks(self, channel_id: str, chunks: list[str], message: Message) -> None:
        for chunk in chunks:
            await self.slack_client.chat_postMessage(channel=channel_id, text=chunk)

    async def send_file_segment(self, channel_id: str, file_path: str, message: Message) -> None:
        # Upload file using Slack Web API
        await self.slack_client.files_upload_v2(channel=channel_id, file=file_path)

    async def send_question_segment(
        self, channel_id: str, question: str, choices: list[str], message: Message,
        multi: bool = False, max_choices: int = 1,
    ) -> None:
        # Send interactive Slack block buttons representing choices
        ...

    def get_max_text_length(self) -> int:
        return 3000 # Override max character limit for Slack
```

### Step 2: Override Hook Controls (Optional)
If your platform supports typing indicators or card updates, override these hooks:

*   `supports_intermediate_messages()`: Return `true` if the platform supports collapsible cards or inline updates for thoughts/tool logs.
*   `supports_deferred_media`: Class boolean (default `False`; `True` on `DiscordChatbot` and `WechatChatbot`). When enabled, `run_shell_command` exports `KESOKU_DEFERRED_MEDIA=1` and `[file:]` / `[voice:]` tags backed by `<target>.pending.json` / `<target>.error.json` sidecars deliver text immediately while a background watcher calls `send_deferred_placeholder`, `deliver_deferred_attachment`, and `fail_deferred_attachment` (with restart recovery via `serialize_deferred_handle` / `restore_deferred_handle`).
*   `pre_ingest_hook()`: Run setup actions (like starting the Slack typing spinner) when an inbound prompt is received.
*   `on_message_delivered()`: Run cleanup actions (like stopping the typing spinner) when delivery finishes.
