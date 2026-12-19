"""History cleaning and optimization utilities for Kesoku."""

import datetime
import logging
import os
import re
import tempfile
import uuid
from typing import Literal

import tzlocal

from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.db import Message
from kesoku.gateway.gateway import Gateway
from kesoku.utils.path import PathResolver
from kesoku.utils.text import truncate_middle
from kesoku.utils.ui_markup import collapse_ui_blocks

logger = logging.getLogger(__name__)

# Tools whose (potentially long) file-content arguments are truncated once their turn is completed.
# The written content already lives on disk (and in session notes), so re-sending it every turn is waste.
# `update_session_notes` is no longer a tool, but legacy calls to it in stored history must still be truncated.
TRUNCATED_ARG_TOOLS = frozenset({"update_session_notes", "update_file"})
MAX_HISTORICAL_TOOL_ARG_CHARS = 300

# Shell tools whose `command` argument is compressed once their turn is completed. Long image/LLM prompts inlined in
# shell commands (`generate_image.py --prompt "..."`) are re-sent every turn otherwise. The compression is a pure
# function of the command string (no timestamps / randomness), so the prepared history stays byte-stable and the
# implicit prefix cache keeps hitting.
SHELL_COMMAND_TOOLS = frozenset({"run_shell_command"})
SHELL_COMMAND_ARG = "command"
# Quoted (or `--flag=`) values longer than this keep a real prefix + `…[truncated, N chars]` within this budget,
# avoiding copyable synthetic placeholders like `"<omitted, N chars>"` that weaker models can imitate in new calls.
MAX_HISTORICAL_SHELL_QUOTED_CHARS = 120
# After value elision, commands longer than this are middle-truncated (head + tail + original length).
MAX_HISTORICAL_SHELL_ARG_CHARS = 360
# Flags whose values identify what was produced / who was involved; kept verbatim even when long.
SHELL_PRESERVED_VALUE_FLAGS = frozenset({"--cast", "--output", "--out", "-o", "--style"})
# A quoted string (double quotes with backslash escapes, ANSI-C `$'...'` with backslash escapes, or plain single
# quotes), optionally preceded by the flag it is the value of (`--prompt "..."`, `--prompt='...'`). An escaped quote
# (`\"`) never opens a string.
_SHELL_QUOTED_ARG_RE = re.compile(
    r"""(?P<flag>(?<![\w-])--?[A-Za-z][\w.-]*(?:=|[ \t]+))?(?<!\\)"""
    r"""(?P<quoted>"(?:[^"\\]|\\.)*"|\$'(?:[^'\\]|\\.)*'|'[^']*')""",
    re.DOTALL,
)
# Unquoted inline flag value (`--prompt=very-long-token`).
_SHELL_INLINE_FLAG_RE = re.compile(r"""(?<![\w-])(?P<flag>--?[A-Za-z][\w.-]*)=(?P<value>[^\s'"]+)""")

# run_shell_command's own truncation banner ("Output truncated (total length N bytes). Full output saved to ...
# Preview (...):\n"). Stripped before building the history preview so its head budget shows real output.
_SHELL_TRUNCATION_BANNER_RE = re.compile(
    r"\AOutput truncated \(total length \d+ bytes\)\..*?Preview \([^)\n]*\):\n", re.DOTALL
)
_COMMAND_FAILED_PREFIX = "Command failed with exit code"
HISTORY_PREVIEW_PLACEHOLDER = "\n... <middle truncated> ...\n"


def strip_shell_truncation_banner(text: str) -> str:
    """Remove run_shell_command's truncation banner, keeping a leading `Command failed with exit code N.` line.

    Args:
        text: A tool result or tool error string.

    Returns:
        The text without the banner (unchanged if there is none).
    """
    if not text:
        return text
    prefix = ""
    body = text
    if body.startswith(_COMMAND_FAILED_PREFIX):
        first, sep, rest = body.partition("\n")
        prefix, body = first + sep, rest
    stripped = _SHELL_TRUNCATION_BANNER_RE.sub("", body, count=1)
    return prefix + stripped


def history_preview(text: str, max_chars: int) -> str:
    """Head + tail preview of a historical tool output (shell banner stripped, middle truncated)."""
    return truncate_middle(strip_shell_truncation_banner(text), max_chars, HISTORY_PREVIEW_PLACEHOLDER)


# Matches `[question: <stem> || <options>]` (or the legacy `<stem> | <opt> | ...` form) blocks.
# Nested brackets are not allowed inside question blocks, so `[^\]]` is a safe body matcher.
QUESTION_BLOCK_RE = re.compile(r"\[question:\s*[^\]]*\]")
QUESTION_PLACEHOLDER = "[question: ...]"


def strip_question_options(text: str) -> str:
    """Collapse every `[question: <stem> || <options>]` block in text into `[question: ...]`.

    Old question stems/options re-entering the context verbatim are a strong self-imitation source
    (near-identical stems and simile-laden options across dozens of turns), so they are elided from
    older completed turns while the turn structure (a question was asked) is preserved.
    """
    if not text or "[question:" not in text:
        return text
    return QUESTION_BLOCK_RE.sub(QUESTION_PLACEHOLDER, text)


def _hist_filename(kind: str, tool_name: str, msg: Message) -> str:
    """Stable staging filename for a truncated historical tool output, derived from the message id."""
    safe_tool = re.sub(r"[^A-Za-z0-9_.-]", "_", str(tool_name))
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(msg.id or uuid.uuid5(uuid.NAMESPACE_OID, msg.content or "")))
    return f"hist_{kind}_{safe_tool}_{safe_id}.txt"


HIST_ARCHIVE_DIRNAME = ".kesoku_logs"


def _hist_archive_path(target_dir: str, kind: str, tool_name: str, msg: Message) -> tuple[str, bool]:
    """Return `(path, exists)` for the deterministic archive of a truncated historical tool output.

    New archives live in `$STAGING_DIR/.kesoku_logs/`; an archive already present in the staging root (written by
    older versions) keeps being referenced so the preview text of existing messages stays byte-identical.
    """
    name = _hist_filename(kind, tool_name, msg)
    legacy = os.path.join(target_dir, name)
    if os.path.exists(legacy):
        return legacy, True
    path = os.path.join(target_dir, HIST_ARCHIVE_DIRNAME, name)
    return path, os.path.exists(path)


def _shell_flag_name(flag: str | None) -> str:
    """Bare flag name of a `_SHELL_QUOTED_ARG_RE` flag group (`--prompt=` / `--prompt ` -> `--prompt`)."""
    return (flag or "").rstrip("= \t")


def _safe_quoted_prefix(inner: str, budget: int, backslash_escaped: bool) -> str:
    """Take up to `budget` chars from `inner` without ending on an odd trailing backslash."""
    if budget <= 0:
        return ""
    head = inner[:budget]
    if backslash_escaped and head.endswith("\\"):
        trailing = len(head) - len(head.rstrip("\\"))
        if trailing % 2 == 1:
            head = head[:-1]
    return head


def compress_shell_command(command: str) -> str:
    """Deterministically compress a historical shell command string.

    1. Quoted values (and unquoted `--flag=value` values) longer than `MAX_HISTORICAL_SHELL_QUOTED_CHARS` keep a
       real prefix followed by `…[truncated, N chars]` (total length <= `MAX_HISTORICAL_SHELL_QUOTED_CHARS`, so the
       compression is idempotent and never produces a bare placeholder like `"<omitted, N chars>"` that models may
       echo verbatim into new tool calls). Command names, subcommands, flags, short values, filenames and the values
       of `SHELL_PRESERVED_VALUE_FLAGS` (and `-c` scripts) are kept verbatim.
    2. If the result is still longer than `MAX_HISTORICAL_SHELL_ARG_CHARS`, it is middle-truncated (head + tail),
       recording the original length.

    Pure: the same input always yields the same output (no timestamps / randomness), so the prepared history stays
    byte-stable across rounds and turns.

    Args:
        command: The shell command as stored in the tool call arguments.

    Returns:
        The compressed command (the input itself when nothing needed compression).
    """
    if len(command) <= MAX_HISTORICAL_SHELL_QUOTED_CHARS:
        return command

    def _elide_quoted(m: re.Match[str]) -> str:
        flag = m.group("flag") or ""
        quoted = m.group("quoted")
        open_q = "$'" if quoted.startswith("$'") else quoted[0]
        close_q = quoted[-1]
        inner = quoted[len(open_q) : -len(close_q)]
        inner_len = len(inner)
        name = _shell_flag_name(flag)
        if inner_len <= MAX_HISTORICAL_SHELL_QUOTED_CHARS or name in SHELL_PRESERVED_VALUE_FLAGS or name == "-c":
            return m.group(0)
        suffix = f"…[truncated, {inner_len} chars]"
        head_budget = max(0, MAX_HISTORICAL_SHELL_QUOTED_CHARS - len(suffix))
        head = _safe_quoted_prefix(inner, head_budget, backslash_escaped=(open_q in ('"', "$'")))
        return f"{flag}{open_q}{head}{suffix}{close_q}"

    def _elide_inline(m: re.Match[str]) -> str:
        flag = m.group("flag")
        value = m.group("value")
        if len(value) <= MAX_HISTORICAL_SHELL_QUOTED_CHARS or flag in SHELL_PRESERVED_VALUE_FLAGS:
            return m.group(0)
        suffix = f"…[truncated,{len(value)}c]"
        head_budget = max(0, MAX_HISTORICAL_SHELL_QUOTED_CHARS - len(suffix))
        return f"{flag}={value[:head_budget]}{suffix}"

    compressed = _SHELL_QUOTED_ARG_RE.sub(_elide_quoted, command)
    compressed = _SHELL_INLINE_FLAG_RE.sub(_elide_inline, compressed)
    if len(compressed) > MAX_HISTORICAL_SHELL_ARG_CHARS:
        placeholder = f" …[command truncated for history, {len(command)} chars total]… "
        compressed = truncate_middle(compressed, MAX_HISTORICAL_SHELL_ARG_CHARS, placeholder)
    return compressed


def truncate_tool_call_arguments(tool_name: str | None, args: dict) -> dict:
    """Truncate long string arguments of historical (completed-turn) tool calls.

    File/notes tools (`TRUNCATED_ARG_TOOLS`) get every long string argument head-truncated; shell tools
    (`SHELL_COMMAND_TOOLS`) get their `command` compressed by `compress_shell_command`. Deterministic, so the prepared
    history (and the watermark estimate built from it) stays byte-stable across rounds.

    Returns the original dict unchanged when nothing needs truncation, otherwise a truncated copy.
    """
    if tool_name in SHELL_COMMAND_TOOLS:
        command = args.get(SHELL_COMMAND_ARG)
        if not isinstance(command, str):
            return args
        compressed = compress_shell_command(command)
        if compressed == command:
            return args
        return {**args, SHELL_COMMAND_ARG: compressed}
    if tool_name not in TRUNCATED_ARG_TOOLS:
        return args
    if not any(isinstance(v, str) and len(v) > MAX_HISTORICAL_TOOL_ARG_CHARS for v in args.values()):
        return args
    return {
        k: (
            v[:MAX_HISTORICAL_TOOL_ARG_CHARS] + f"…[truncated for history, {len(v)} chars total]"
            if isinstance(v, str) and len(v) > MAX_HISTORICAL_TOOL_ARG_CHARS
            else v
        )
        for k, v in args.items()
    }


async def build_history(
    gateway: Gateway,
    session_id: str,
    order: Literal["phased", "grouped"] = "phased",
    heal_orphans: bool = False,
    active_only: bool = False,
) -> list[Message]:
    """Retrieve the raw conversational history from storage.

    Heals orphaned tool calls (if heal_orphans is True), loads the chronological
    history, and excludes internal notification messages. Returns the raw message list
    without stripping thoughts, attachments, or adding user formatting headers.

    Args:
        gateway: Gateway instance providing database and message posting access.
        session_id: Target session identifier.
        order: Sorting strategy ("phased" or "grouped").
        heal_orphans: When True, synthesize interruption tool results for orphaned tool calls.
        active_only: When True, skip bulky compressed ASSISTANT/TOOL rows in SQLite while
            keeping USER/SYSTEM anchors for turn segmentation and scaffold assembly.
    """
    # 1. Detects and heals orphaned tool calls using optimized database query.
    if heal_orphans:
        orphaned_calls = await gateway.db.get_orphaned_tool_calls(session_id)
        for tc in orphaned_calls:
            logger.warning(
                f"Found orphaned tool call {tc.id} (tool: {tc.metadata.get('tool_name')}). "
                "Synthesizing interruption response."
            )
            tool_name = tc.metadata.get("tool_name", "unknown_tool")
            orphan_msg = (
                f"Tool `{tool_name}` did not finish (the turn was interrupted before its result was recorded); "
                "if it had side effects, re-check state before repeating it."
            )
            interrupted_msg = Message(
                session_id=session_id,
                chatbot_id=tc.chatbot_id,
                channel_id=tc.channel_id,
                sender=tool_name,
                role=MessageRole.TOOL,
                type=MessageType.TOOL_RESULT,
                content=orphan_msg,
                status=MessageStatus.RESPONDED,
                parent_id=tc.id,
                metadata={
                    "tool_name": tool_name,
                    "tool_error": orphan_msg,
                },
            )
            await gateway.post(interrupted_msg)

    # 2. Load chronological history (limit=0 retrieves all matching messages in the session)
    raw_history = await gateway.db.get_session_history(session_id, limit=0, order=order, active_only=active_only)
    # Exclude system-generated assistant notification messages and prompt-blocked rows from LLM prompt history
    filtered_history: list[Message] = []
    for m in raw_history:
        if m.role == MessageRole.ASSISTANT and m.sender == "Notification":
            continue
        if m.metadata and m.metadata.get("prompt_blocked"):
            continue
        if m.role == MessageRole.ASSISTANT and m.status == MessageStatus.ERROR:
            m = m.model_copy(
                update={"content": f"[未送达：以下这条回复因发送失败，用户没有看到]\n{m.content or ''}"}
            )
        filtered_history.append(m)

    return filtered_history


def segment_logical_turns(history: list[Message]) -> list[list[Message]]:
    """Segment messages into logical turns starting with a USER or SYSTEM message.

    Internal notification assistant messages are excluded.
    """
    turns: list[list[Message]] = []
    current_turn: list[Message] = []
    for m in history:
        if m.role == MessageRole.ASSISTANT and m.sender == "Notification":
            continue
        is_hook_nudge = m.role == MessageRole.SYSTEM and m.sender == "Hook" and bool(current_turn)
        if m.role in (MessageRole.USER, MessageRole.SYSTEM) and not is_hook_nudge:
            if current_turn:
                turns.append(current_turn)
            current_turn = [m]
        else:
            if current_turn:
                current_turn.append(m)
            else:
                current_turn = [m]
    if current_turn:
        turns.append(current_turn)
    return turns


def failed_deferred_report(turn: list[Message]) -> str:
    """Build a user-side ``<delivery_report>`` listing failed deferred attachments from a turn.

    Inspects ASSISTANT TEXT messages in ``turn`` and collects every ``metadata['deferred_media']``
    entry whose ``state == 'failed'`` in metadata order.

    Args:
        turn: Logical turn message list.

    Returns:
        A single ``<delivery_report>...</delivery_report>`` element if any attachment failed,
        otherwise an empty string.
    """
    items: list[str] = []
    for m in turn:
        if m.role != MessageRole.ASSISTANT or m.type != MessageType.TEXT:
            continue
        metadata = m.metadata if isinstance(m.metadata, dict) else None
        if not metadata:
            continue
        entries = metadata.get("deferred_media")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("state") != "failed":
                continue
            raw_path = str(entry.get("raw_path") or "").strip()
            path_val = str(entry.get("path") or "").strip()
            if raw_path:
                name = raw_path
            else:
                name = os.path.basename(path_val) or path_val or "attachment"
            error_text = str(entry.get("error") or "").strip() or "后台生成失败"
            item = f"{name} — {error_text}"
            if path_val and os.path.isfile(path_val):
                reattach_target = raw_path or path_val
                item += (
                    f" (file exists locally; re-attach with [file: {reattach_target}] instead of regenerating)"
                )
            items.append(item)
    if not items:
        return ""
    return f"<delivery_report>previous reply attachments NOT delivered: {'; '.join(items)}</delivery_report>"


def client_events_report(turn: list[Message]) -> str:
    """Build a user-side ``<delivery_report>`` listing client state updates recorded on a turn.

    Inspects USER messages in ``turn`` and collects every non-empty ``summary`` from
    ``metadata['client_events']`` in order, folding newlines and neutralizing angle brackets
    so event payloads cannot inject XML tags.

    Args:
        turn: Logical turn message list.

    Returns:
        A single ``<delivery_report>...</delivery_report>`` element if any client events were
        recorded, otherwise an empty string.
    """
    items: list[str] = []
    for m in turn:
        if m.role != MessageRole.USER:
            continue
        metadata = m.metadata if isinstance(m.metadata, dict) else None
        if not metadata:
            continue
        events = metadata.get("client_events")
        if not isinstance(events, list):
            continue
        for entry in events:
            if not isinstance(entry, dict):
                continue
            raw_summary = entry.get("summary")
            if not isinstance(raw_summary, str):
                continue
            cleaned = re.sub(r"[\r\n]+", " ", raw_summary).replace("<", "＜").replace(">", "＞").strip()
            if cleaned:
                items.append(cleaned)
    if not items:
        return ""
    return f"<delivery_report>client state updates before this message: {'; '.join(items)}</delivery_report>"


def _insert_delivery_report_into_current_message(content: str, report: str) -> str:
    """Insert ``report`` immediately after the last ``<current_message ...>`` opening tag.

    Uses ``rfind`` so earlier pinned/context blocks that might literally contain
    ``<current_message`` cannot hijack the anchor.

    Args:
        content: Active user message content already wrapped in ``<current_message ...>``.
        report: Non-empty ``<delivery_report>...</delivery_report>`` element.

    Returns:
        Updated content with ``report`` placed right after the last opening tag.
    """
    search_end = len(content)
    while True:
        idx = content.rfind("<current_message", 0, search_end)
        if idx == -1:
            return f"{report}\n{content}"
        tag_end = content.find(">", idx)
        if tag_end != -1:
            if tag_end + 1 < len(content) and content[tag_end + 1] == "\n":
                insert_pos = tag_end + 2
                return f"{content[:insert_pos]}{report}\n{content[insert_pos:]}"
            insert_pos = tag_end + 1
            return f"{content[:insert_pos]}\n{report}\n{content[insert_pos:]}"
        search_end = idx


def prepare_history_for_llm(
    history: list[Message],
    max_historical_tool_chars: int = 500,
    staging_dir: str | None = None,
    strip_old_questions: bool = True,
    strip_timestamps: bool = False,
) -> list[Message]:
    """Clean up and format the conversational history specifically for the LLM.

    Groups messages into complete logical turns, strips thoughts from all completed
    turns, truncates historical tool outputs exceeding max_historical_tool_chars to external files,
    strips attachments from historical user prompts, adds headers to user
    messages, and returns the simplified history.

    Args:
        history: Flat chronological list of database messages.
        max_historical_tool_chars: Maximum character limit for tool results in historical turns.
            Defaults to 500 characters.
        staging_dir: Optional session staging directory to write full outputs to.
        strip_old_questions: When True, collapse `[question: ...]` and ```ui blocks (keeping the prompt and the
            user's answer when determinable) in assistant messages of
            completed turns older than the last completed turn. The last completed turn keeps its
            options so short/numeric replies ("选2") and clicked-option detection still work.
        strip_timestamps: When True (fictional clock policy), render `<history_message from="...">` headers without
            the real-world `time` / `timezone` attributes. Default False keeps the output byte-identical.
    """
    # 1. Groups messages into complete logical turns (User/System prompt -> ... -> before next user/system prompt).
    turns = segment_logical_turns(history)

    # 2. Clean each turn logically based on its completion status.
    # The very last turn in the list is the active turn, which is kept in full detail.
    # All prior turns are completed turns, which are cleaned.
    cleaned_turns: list[list[Message]] = []
    turn_delivery_reports: list[str] = []
    num_turns = len(turns)
    for idx, turn in enumerate(turns):
        is_latest = idx == num_turns - 1
        # Turns strictly older than the last completed turn (idx == num_turns - 2) get their options elided
        # and their long shell arguments compressed, so the immediately preceding completed turn always stays
        # intact as an authentic example for the active turn.
        strip_questions_here = strip_old_questions and idx < num_turns - 2
        compress_shell_here = idx < num_turns - 2

        if is_latest:
            # Keep all thoughts and details in the latest/active turn
            cleaned_turns.append(turn)
            turn_delivery_reports.append("")
        else:
            turn_delivery_reports.append(failed_deferred_report(turn))
            # Completed turn: strip thoughts, signatures, truncate tool results, and clean historical user attachments
            clean_turn = []
            for m in turn:
                # Drop assistant thoughts in completed turns
                if m.role == MessageRole.ASSISTANT and m.type == MessageType.THOUGHT:
                    continue

                # Elide question stems/options of older completed turns (anti self-imitation)
                if strip_questions_here and m.role == MessageRole.ASSISTANT and m.content:
                    stripped_content = collapse_ui_blocks(strip_question_options(m.content))
                    if stripped_content != m.content:
                        m = m.model_copy()
                        m.content = stripped_content

                # Drop thought signature from historical tool call messages to optimize context size,
                # and truncate long file-content arguments of file/notes tools.
                if m.role == MessageRole.TOOL and m.type == MessageType.TOOL_CALL:
                    if m.metadata and "thought_signature" in m.metadata:
                        # Copy to avoid mutating shared state in-memory
                        m = m.model_copy()
                        m.metadata = dict(m.metadata)
                        m.metadata.pop("thought_signature", None)
                    args = m.metadata.get("tool_arguments") if m.metadata else None
                    if isinstance(args, dict):
                        tool_name = m.metadata.get("tool_name")
                        if compress_shell_here or tool_name not in SHELL_COMMAND_TOOLS:
                            truncated_args = truncate_tool_call_arguments(tool_name, args)
                            if truncated_args is not args:
                                m = m.model_copy()
                                m.metadata = dict(m.metadata)
                                m.metadata["tool_arguments"] = truncated_args

                # Truncate tool results in completed turns if they exceed max_historical_tool_chars (default 500)
                if m.role == MessageRole.TOOL and m.type == MessageType.TOOL_RESULT:
                    tool_name = (m.metadata.get("tool_name") if m.metadata else None) or m.sender or "tool"
                    tool_error = m.metadata.get("tool_error") if m.metadata else None
                    raw_res = (m.metadata.get("tool_result") if m.metadata else None) or m.content or ""

                    # Resolve target staging directory
                    target_dir = staging_dir
                    if not target_dir and m.session_id:
                        try:
                            target_dir = PathResolver.get_session_staging_dir(m.session_id)
                        except Exception:
                            target_dir = None
                    if not target_dir:
                        target_dir = os.path.join(tempfile.gettempdir(), "kesoku_staging")

                    if tool_error and len(tool_error) > max_historical_tool_chars:
                        file_match = re.search(r"saved to(?: session workspace file)?: `([^`]+)`", tool_error)
                        # Deterministic name (per message) keeps the truncated preview text byte-identical across
                        # calls, which implicit prefix caching depends on. An existing archive always wins so the
                        # referenced path never flips; tool output for a message ID is immutable, so never rewrite.
                        err_filepath, archived = _hist_archive_path(target_dir, "err", tool_name, m)
                        if not archived and file_match and os.path.exists(file_match.group(1)):
                            err_filepath = file_match.group(1)
                        elif not archived:
                            try:
                                os.makedirs(os.path.dirname(err_filepath), exist_ok=True)
                                with open(err_filepath, "w", encoding="utf-8") as f:
                                    f.write(tool_error)
                            except Exception as ex:
                                logger.warning(f"Failed to write historical tool error to {err_filepath}: {ex}")

                        err_preview = history_preview(tool_error, max_historical_tool_chars)
                        truncated_err = (
                            f"Error truncated for history (total length {len(tool_error)} chars). "
                            f"Full error log saved to: `{err_filepath}`.\n\n"
                            f"Preview (head and tail, {max_historical_tool_chars} chars):\n{err_preview}"
                        )
                        m = m.model_copy()
                        m.metadata = dict(m.metadata) if m.metadata else {}
                        m.metadata["tool_error"] = truncated_err
                        m.metadata["output_filepath"] = err_filepath
                        m.content = f"Tool `{tool_name}` error:\n```\n{truncated_err}\n```"

                    elif not tool_error and len(raw_res) > max_historical_tool_chars:
                        file_match = re.search(r"saved to(?: session workspace file)?: `([^`]+)`", raw_res)
                        filepath, archived = _hist_archive_path(target_dir, "tool", tool_name, m)
                        if not archived and file_match and os.path.exists(file_match.group(1)):
                            filepath = file_match.group(1)
                        elif not archived:
                            try:
                                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                                with open(filepath, "w", encoding="utf-8") as f:
                                    f.write(raw_res)
                            except Exception as ex:
                                logger.warning(f"Failed to write historical tool output to {filepath}: {ex}")

                        preview = history_preview(raw_res, max_historical_tool_chars)
                        truncated_res = (
                            f"Output truncated for history (total length {len(raw_res)} chars). "
                            f"Full output saved to: `{filepath}`.\n\n"
                            f"Preview (head and tail, {max_historical_tool_chars} chars):\n{preview}"
                        )
                        m = m.model_copy()
                        m.metadata = dict(m.metadata) if m.metadata else {}
                        m.metadata["tool_result"] = truncated_res
                        m.metadata["output_filepath"] = filepath
                        m.content = f"Tool `{tool_name}` returned:\n```\n{truncated_res}\n```"

                # Strip attachments from historical user messages to optimize context size
                if m.role == MessageRole.USER:
                    attachments = m.metadata.get("attachments")
                    if attachments:
                        filenames = [os.path.basename(att.get("path", "file")) for att in attachments]
                        placeholder = f"\n\n[Attachments stripped from history: {', '.join(filenames)}]"
                        if placeholder not in m.content:
                            # Copy to avoid mutating shared state in-memory
                            m = m.model_copy()
                            m.content += placeholder
                            m.metadata = dict(m.metadata)
                            m.metadata.pop("attachments", None)

                clean_turn.append(m)
            cleaned_turns.append(clean_turn)

    # 3. Flatten turns and add user headers (plus previous-turn deferred delivery reports and current-turn
    # client state update reports on the first USER message).
    final_history = []
    for turn_idx, turn in enumerate(cleaned_turns):
        prev_deferred = turn_delivery_reports[turn_idx - 1] if turn_idx > 0 else ""
        curr_events = client_events_report(turn)
        pending_report = "\n".join(part for part in (prev_deferred, curr_events) if part)
        report_injected = False
        for m in turn:
            if m.role == MessageRole.USER:
                # Don't add header to the custom scaffold message
                if "[Note: This conversation uses custom turn-based" in m.content:
                    final_history.append(m)
                elif "<current_message" in m.content:
                    if pending_report and not report_injected:
                        m_copy = m.model_copy()
                        m_copy.content = _insert_delivery_report_into_current_message(m_copy.content, pending_report)
                        final_history.append(m_copy)
                        report_injected = True
                    else:
                        final_history.append(m)
                else:
                    m_copy = m.model_copy()
                    msg_time = datetime.datetime.fromtimestamp(m_copy.timestamp).astimezone()
                    time_str = msg_time.strftime("%Y-%m-%d %H:%M:%S (%A) %Z")
                    sender_name = m_copy.metadata.get("sender_name") or m_copy.sender
                    if sender_name.lower() == "cronjob":
                        sender_name = "system"
                    try:
                        tz_name = tzlocal.get_localzone_name()
                    except Exception:
                        tz_name = msg_time.tzname() or "UTC"

                    report_prefix = ""
                    if pending_report and not report_injected:
                        report_prefix = f"{pending_report}\n"
                        report_injected = True
                    clock_attrs = "" if strip_timestamps else f' time="{time_str}" timezone="{tz_name}"'
                    m_copy.content = (
                        f'<history_message from="{sender_name}"{clock_attrs}>\n'
                        f"{report_prefix}{m_copy.content}\n"
                        "</history_message>"
                    )
                    final_history.append(m_copy)
            else:
                final_history.append(m)

    return final_history
