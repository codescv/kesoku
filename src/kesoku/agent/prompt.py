"""System prompt construction and management utilities for Kesoku AI Agent."""

import os
import re

from kesoku.agent.context_dir import (
    CLOCK_POLICY_FICTIONAL,
    CLOCK_POLICY_REALTIME,
    collect_context_entries_sync,
    filter_clock_prompt_blocks,
    resolve_clock_policy,
)
from kesoku.agent.inline_media import resolve_active_inline_media_rules
from kesoku.agent.skills import SkillManager
from kesoku.config import KesokuConfig, get_config
from kesoku.db import DatabaseManager, Session
from kesoku.logger import setup_logger

logger = setup_logger(__name__)

PREAMBLE = """You are Kesoku Agent, a helpful, highly capable autonomous AI assistant."""

OUTPUT_FORMATTING_INSTRUCTIONS = """
# Output Formatting Rules
To attach files or render interactive UI elements,
place these syntax blocks at the most contextually relevant place in your final response:
- **Attach File**: `[file: path/to/file]` (for general documents, images, video, sound effects)
- **Attach Voice Message**: `[voice: path/to/audio]` (exclusively for speech/spoken audio)
  *Rule*: The file must physically exist on disk first.
  For files in `AWD` or `STAGING_DIR`, relative paths are allowed.
- **Choice Question**: a fenced `ui` code block containing YAML:
  ```ui
  type: select        # select (pick one) | multiselect (pick several)
  prompt: <the question>
  options:
    - Option 1
    - Option 2
  max: 2              # multiselect only; defaults to the number of options
  ```
  *Rule*: Concise, button-like option labels. Use to clarify ambiguous requests or offer shortcuts.
  At most one `ui` block per reply. A clicked option comes back as a user message with the option text;
  a multiselect answer comes back as `选择：A；B`.
  Each item in `options` (`select` and `multiselect`) may also be an object
  `{name, subtitle?, value?, group?, badge?, badge_tone?, mutex_group?}`: `name` is the short
  scannable label; `subtitle` carries the secondary detail (cost, risk, trade-off); `value` is the
  text sent back as the answer (default `name（subtitle）`) - set a concise, unique `value` whenever
  that default would be long, keeping key actor/target/detail so `value` is never ambiguous on its own.
  `group` labels a section; in `multiselect`, options sharing a `group` are mutually exclusive
  (one per group), and because the answer omits `group`, make `value` (or `name`) self-identifying
  across groups (e.g. `Alice: Keep`).
  `badge` is a short tag shown before the label (e.g. `new`, `-2`); `badge_tone`
  (`accent|warn|danger|primary|muted`) hints its color. `mutex_group` is a key that makes options
  mutually exclusive across different `group`s in `multiselect` (at most one pick per key).
  In `multiselect`, always set an explicit `max` and partition multi-category choices with `group` or
  `mutex_group` rather than an unconstrained flat list; avoid repeating unchosen options across
  consecutive turns unless requested.
  Never include meaningless "manual input / I'll type it myself / other (specify in chat)" options
  (the user can always type directly in the chat box); instead, when offering candidate choices,
  include a "再帮我想 X 个不同的选项" (or "Give me X different options") option so clicking it
  generates a fresh batch.
- **Collapsible Section**: `<details><summary>Title</summary>Body</details>`
  *Rule*: Use for long explanations or optional detail the user can expand. Platforms without
  collapsing show the title in bold followed by the body.
- **Hidden Text**: `<spoiler>text to hide</spoiler>` (inline or multi-line; the user clicks to reveal)
  *Rule*: Use for answers, translations, or twists the user should opt in to see. For multi-line
  spoilers, use plain newlines and do not use `<br>` tags. Platforms without hidden-text support
  show the content as plain text.
"""

REPLY_CHANNEL_INSTRUCTIONS_TEMPLATE = """
# Reply Channel
Your final user-visible reply must start with a line containing exactly `{marker}` and nothing else,
followed by the reply itself. Anything written before that line is private and is discarded (never shown
to the user). Write the marker line once, only in the final reply, and never mention it.
"""


def build_reply_channel_rule(marker: str) -> str:
    """Return the reply-channel system-prompt rule for `marker`."""
    return REPLY_CHANNEL_INSTRUCTIONS_TEMPLATE.format(marker=marker).strip()


def apply_reply_channel_rule(system_prompt: str | None, marker: str) -> str:
    """Insert the reply-channel rule right after the output formatting rules of `system_prompt`.

    Falls back to appending the rule at the end when the formatting section is not present
    (e.g. a custom system prompt). Idempotent: a prompt that already contains the rule is returned unchanged.
    """
    rule = build_reply_channel_rule(marker)
    base = system_prompt or ""
    if rule in base:
        return base
    anchor = OUTPUT_FORMATTING_INSTRUCTIONS.strip()
    idx = base.find(anchor)
    if idx >= 0:
        end = idx + len(anchor)
        return f"{base[:end]}\n\n{rule}{base[end:]}"
    return f"{base}\n\n{rule}" if base else rule


TOOL_CALLING_INSTRUCTIONS = """
# Tool Execution Rules
Whenever possible, return MULTIPLE tool calls in a single turn to accelerate execution via PARALLEL
processing. For example:
- tool_call 1: run_shell_command <command1>
- tool_call 2: run_shell_command <command2>
NOTE: This is DIFFERENT from combining multiple commands into a single bash/shell execution,
which is still SERIAL.
- For large read-only investigations (many files, long logs, unfamiliar APIs) prefer `delegate_subagent`
  and work from its report; do your own edits.
"""




FILE_TOOL_INSTRUCTIONS = """
# File Tools
- Read source files with `read_file(file_name, start_line, end_line)` instead of `cat`/`head`/`sed -n`; page large
  files with `start_line`. `$AWD`, `$STAGING_DIR`, and `$MEMORY_DIR` expand automatically.
- Create a file with `update_file(file_name, new_content=...)` (omit `old_content`). Edit by passing a short, unique
  block (3-15 lines) copied verbatim from `read_file` output as `old_content`, without the `N: ` line-number prefixes.
- When a shell output is truncated and saved to a file, page through that file with `read_file`.
"""

MEMORY_INSTRUCTIONS = """
# Cross-Session Role Memory & Episodic History
- **Complement Principle**: Markdown files under `$MEMORY_DIR` (`$AWD/roles/<role>/memories`) store distilled,
  durable knowledge for this role; searchable session transcripts are the source of truth for fine-grained
  episodic details. Entries carry provenance tags (`#direct`, `#inferred`, `#time:YYYY-MM-DD`, `#session:<id8>`).
- **Pinned Core Profile (`<memory_pinned>`)**: Facts from `visibility: PINNED` memory files (such as
  `$MEMORY_DIR/user/profile.md`) are injected verbatim into `<memory_pinned>`. Treat them as authoritative: do NOT
  re-ask facts already stated there, and update them in place if the user corrects them.
- **Recent Sibling Sessions (`<recent_sessions>`)**: Shows summaries and recent user turns from other sessions
  of this role (entries marked `[isolated]` are sandboxed and omitted). When the user refers to another recent
  conversation or you need exact details from `#session:<id8>`, call `session_search(query)` or
  `session_view(session_id)` to inspect the transcript rather than guessing.
- **Ambient Recall (`<memory>`) & `memory_search`**: `<memory>` lists potentially relevant `$MEMORY_DIR/...`
  paths and 1-line descriptions (never full file bodies) plus `kind: episode` pointers. Always call `read_file`
  on a relevant `$MEMORY_DIR/...` path (or `session_view` on `#session:<id8>`) before relying on it, or call
  `memory_search(query)` (`query="*"` lists all files) when looking up other topics.
- **Write Rules (Explicit Requests Only)**:
  - Background consolidation automatically extracts durable facts after turns finish; do NOT pause normal
    responses to write `$MEMORY_DIR` files unless the user explicitly asks you to remember, update, or forget
    something (e.g., "记住…", "以后都…", "忘掉…").
  - Before creating a new file in `$MEMORY_DIR`, check `<memory>` or call `memory_search` to avoid duplicates.
    Keep one topic per file (`<= 12 KiB`), start every file with YAML frontmatter containing `description:`
    (`visibility: PINNED` is restricted to allow-listed profile files), and REPLACE or DELETE outdated bullets
    in place rather than appending contradictions. Ephemeral single-session state belongs in `$STAGING_DIR/notes.md`.
- **Strict Meta-Commentary Ban**: Apply remembered context naturally. NEVER announce "我记住了 / 已保存到记忆",
  and NEVER mention `<memory>`, `<memory_pinned>`, `<recent_sessions>`, `memory_search`, `session_search`, or
  search misses to the user.
"""

COMPACT_MEMORY_INSTRUCTIONS = """
# Memory Rules
- Treat any injected `<memory_pinned>` facts as known context; apply them naturally
  without mentioning memory tags or announcements.
"""


def is_compact_prompt_chatbot(cfg: KesokuConfig, chatbot_id: str | None) -> bool:
    """Return True if `chatbot_id` enables `compact_system_prompt`."""
    if not chatbot_id:
        return False
    get_xiaoai_cfg = getattr(cfg, "get_xiaoai_config", None)
    xiaoai_cfg = get_xiaoai_cfg(chatbot_id) if callable(get_xiaoai_cfg) else None
    return bool(xiaoai_cfg is not None and getattr(xiaoai_cfg, "compact_system_prompt", False))

# Skills index limits (system prompt size control).
MAX_SKILLS_IN_INDEX = 60
MAX_SKILL_DESCRIPTION_CHARS = 200
MAX_SKILLS_SECTION_CHARS = 6000
SKILLS_SECTION_HEADER = (
    "# Available Skills\n"
    "These skills are installed for this role. When a task matches one, call `use_skill(skill_name=\"<name>\")` "
    "FIRST to load its full instructions; do not call `list_skills` just to discover them (it returns this same list)."
)


def build_skills_section(role: str | None, cfg: KesokuConfig) -> str:
    """Render the deterministic `# Available Skills` index for the system prompt.

    Returns "" when `use_skill` is disabled, no skills are installed, or listing fails (never raises). Entries are
    sorted by name, descriptions are collapsed to one line and cut at 200 chars, and the section is capped at
    60 entries and 6000 chars (the rest is summarised with a pointer to `list_skills`).

    Args:
        role: Active role (role-scoped skills override global ones with the same name).
        cfg: Active configuration.

    Returns:
        The section text, or "".
    """
    if "use_skill" in set(cfg.agent.disabled_tools):
        return ""
    try:
        skills = SkillManager().list_skills(role=role)
    except Exception as e:  # noqa: BLE001 - prompt construction must never fail because of skills
        logger.warning(f"Failed to list skills for the system prompt: {e}")
        return ""
    if not skills:
        return ""
    lines = [SKILLS_SECTION_HEADER]
    size = len(SKILLS_SECTION_HEADER)
    ordered = sorted(skills, key=lambda item: str(item.get("name", "")))
    shown = 0
    for item in ordered:
        if shown >= MAX_SKILLS_IN_INDEX:
            break
        desc = " ".join(str(item.get("description") or "").split())
        if len(desc) > MAX_SKILL_DESCRIPTION_CHARS:
            desc = desc[: MAX_SKILL_DESCRIPTION_CHARS - 1].rstrip() + "…"
        line = f"- {item.get('name')}: {desc}" if desc else f"- {item.get('name')}"
        if size + len(line) + 1 > MAX_SKILLS_SECTION_CHARS:
            break
        lines.append(line)
        size += len(line) + 1
        shown += 1
    remaining = len(ordered) - shown
    if remaining > 0:
        lines.append(f"- … and {remaining} more (call list_skills() for the full list)")
    return "\n".join(lines)


def build_inline_media_section(role: str | None, cfg: KesokuConfig) -> str:
    """Render the `# Inline Media` system-prompt section for the `[[agent.inline_media]]` rules active for `role`.

    Returns "" when no rule applies, so prompts of setups without inline media stay byte-identical.
    """
    rules = resolve_active_inline_media_rules(cfg.agent.inline_media, role)
    if not rules or cfg.agent.inline_media_max_per_turn <= 0:
        return ""
    kind_lines: list[str] = []
    for rule in rules:
        details = [f"renders as `[{rule.tag}: <name>]`"]
        if rule.ext:
            details.append(f"extension `{rule.ext}`")
        if rule.required_fields:
            details.append("required: " + ", ".join(f"`{f}`" for f in rule.required_fields))
        line = f"- `{rule.kind}` ({'; '.join(details)})"
        if rule.description:
            line += f": {rule.description}"
        kind_lines.append(line)
    example = rules[0]
    example_fields = example.required_fields or ["text"]
    field_lines = "\n".join(f"{name}: <{name}>" for name in example_fields)
    return (
        "# Inline Media\n"
        "To attach newly generated media, write a fenced `media` block containing YAML in your final reply, at the\n"
        "place where the attachment belongs (never inside another code block):\n"
        "```media\n"
        f"kind: {example.kind}\n"
        f"{field_lines}\n"
        "output: <optional plain file name>\n"
        "```\n"
        "- Generation starts while you are still writing, so prefer a `media` block over a tool call for these "
        "kinds.\n"
        "- `output` is optional (a plain file name saved in `STAGING_DIR`; the extension is fixed per kind). Add\n"
        "  `attach: false` when the reply already references that file name elsewhere (e.g. as a `voice:` field),\n"
        "  so it is not attached twice.\n"
        "- Each block is replaced by `[file: <name>]` / `[voice: <name>]` in the delivered message and chat history.\n"
        "  Never write a bare `[file: ...]` / `[voice: ...]` for a new file that is neither on disk nor produced\n"
        "  by a `media` block in the same reply.\n"
        f"- At most {cfg.agent.inline_media_max_per_turn} `media` blocks per reply. Available kinds:\n"
        + "\n".join(kind_lines)
    )


BACKGROUND_EXECUTION_INSTRUCTIONS = """
# Background Tasks
If a command transitions to a background job:
1. Immediately stop executing further tools in this turn.
2. Reply informing the user that the task has been moved to the background and they will be notified.
3. End your turn. You will be automatically alerted once execution completes.
- If a background command fails or runs away, use `manage_job(action='kill', ...)` to terminate it and clean up.
  Never leave orphan jobs behind.
"""

SESSION_NOTES_INSTRUCTIONS = """
# Pinned Session Notes and Context Blocks
- Every turn, `<context name="...">` blocks are injected right before `<current_message>`: first
  `<context name="notes">` (your pinned notes), then one block per file in `$STAGING_DIR/context/`.
- Context blocks other than `notes` are maintained by tools; never edit files under `$STAGING_DIR/context/`
  with `update_file` (`notes.md` remains editable as described below).
- `<context name="running_jobs">` and `<context name="staging_artifacts">` are generated by the system; trust them
  over your memory of earlier turns.
- Discovered repository rules (e.g. from AGENTS.md) appear as `<context name="repo_rules">`.
  You MUST follow them strictly.
- Maintain pinned notes for the current session in `$STAGING_DIR/notes.md` using the `update_file` tool
  (`file_name` = the absolute `$STAGING_DIR/notes.md` path, `old_content` / `new_content`).
- The exact current contents of `$STAGING_DIR/notes.md` are automatically injected into every turn as
  `<context name="notes">`.
- To edit, copy the exact lines to change from `<context name="notes">` as `old_content`;
  do NOT run shell commands (`cat`, `rg`, etc.) to read `notes.md` first.
- Omit `old_content` (equivalently `old_content=None`) only when creating `notes.md` for the first time (when
  `<context name="notes">` is absent).
- Edit only the specific lines that change: append a new rule by replacing an adjacent line with itself plus the
  new line, replace an outdated line with its new version, or delete a line by replacing it with an empty
  string. Never rewrite the whole file, and never drop unrelated existing entries.
- Whenever the user states requirements, rules, formatting/language preferences, or ongoing scene/task states
  that must remain consistent across this session, immediately update the notes so you never forget them.
- Keep session notes concise and up-to-date: merge new rules with existing ones and remove completed one-off tasks.
- When the user changes or revokes a rule, REPLACE or DELETE the old entry in place; never keep the old and new
  versions side by side, and never re-add a rule the user has said is outdated.
- Session notes and the most recent messages are the source of truth for current requirements. Compacted
  history summaries and retrieved historical snippets may contain outdated rules; ignore them when they conflict.
"""


def resolve_session_clock_policy(staging_dir: str | None) -> str:
    """Resolve the clock policy declared by a session's `context/*.md` files (`realtime` when none / on failure)."""
    if not staging_dir:
        return CLOCK_POLICY_REALTIME
    try:
        return resolve_clock_policy(collect_context_entries_sync(staging_dir, include_policy_only=True))
    except Exception as e:  # noqa: BLE001 - prompt construction must never fail because of context files
        logger.warning(f"Failed to resolve clock_policy from '{staging_dir}': {e}")
        return CLOCK_POLICY_REALTIME


def _render_role_info(role: str, intro_content: str) -> str:
    """Render the `# Active Persona` system-prompt section ("" when the intro is empty)."""
    intro_content = intro_content.strip()
    if not intro_content:
        return ""
    role_info = f"""
# Active Persona (Role Name): ({role})
{intro_content}
"""
    return role_info.strip()


def _render_user_prompt_section(base_name: str, content: str) -> str:
    """Render one `cfg.agent.user_prompts` file as a delimited system-prompt section."""
    return f"=== BEGIN {base_name} ===\n{content.strip()}\n\n=== END {base_name} ==="


def _resolve_user_prompt_path(p_path: str, cfg: KesokuConfig) -> str:
    """Resolve a `cfg.agent.user_prompts` entry to an absolute path (relative entries are AWD-relative)."""
    resolved_path = p_path
    if not os.path.isabs(resolved_path) and cfg.agent_working_dir:
        resolved_path = os.path.join(cfg.agent_working_dir, resolved_path)
    return os.path.abspath(resolved_path)


def _read_role_intro(role: str, cfg: KesokuConfig) -> str:
    """Read the stripped `roles/<role>/intro.md` of the AWD ("" when absent or unreadable)."""
    if not cfg.agent_working_dir:
        return ""
    intro_path = os.path.join(cfg.agent_working_dir, "roles", role, "intro.md")
    if not os.path.exists(intro_path):
        return ""
    try:
        with open(intro_path, encoding="utf-8") as f:
            return f.read().strip()
    except Exception as e:
        logger.warning(f"Failed to read intro.md for role '{role}': {e}")
        return ""


def apply_clock_policy_to_system_prompt(
    system_prompt: str | None,
    clock_policy: str,
    role: str | None = None,
    cfg: KesokuConfig | None = None,
) -> str | None:
    """Re-render the clock-sensitive sections of a stored system prompt for the current turn's clock policy.

    A session's system prompt is built once (with the clock policy active at that moment) and stored. When a mode
    later switches the session between `realtime` and `fictional`, the `<!-- clock_prompt -->` regions of the
    `user_prompts` files and of the role intro must follow:

    - A `user_prompts` file whose current content has marked regions is re-rendered from disk for `clock_policy`, and
      its whole delimited `=== BEGIN <file> === ... === END <file> ===` section in `system_prompt` is replaced, even
      when the stored copy predates the current file (e.g. a session created before the markers were added).
    - The role intro (no end delimiter) is recomputed in all three forms (raw with markers, realtime, fictional);
      whichever form appears in `system_prompt` is replaced with the form for `clock_policy`.

    Sources without marked regions are left untouched, so steady-state turns stay byte-identical.

    Args:
        system_prompt: Stored session system prompt.
        clock_policy: Clock policy of the current turn.
        role: Active role (for the intro section); None skips the intro.
        cfg: Active configuration (defaults to `get_config()`).

    Returns:
        The system prompt for `clock_policy`.
    """
    if not system_prompt:
        return system_prompt
    cfg = cfg or get_config()
    target_policy = CLOCK_POLICY_FICTIONAL if clock_policy == CLOCK_POLICY_FICTIONAL else CLOCK_POLICY_REALTIME
    other_policy = CLOCK_POLICY_REALTIME if target_policy == CLOCK_POLICY_FICTIONAL else CLOCK_POLICY_FICTIONAL

    variant_groups: list[tuple[str, str, str]] = []  # (raw, other, target)
    section_targets: list[tuple[str, str]] = []  # (base_name, target section) for marked user_prompts files
    try:
        if role:
            intro_raw = _read_role_intro(role, cfg)
            if intro_raw:
                variant_groups.append(
                    (
                        _render_role_info(role, intro_raw),
                        _render_role_info(role, filter_clock_prompt_blocks(intro_raw, other_policy)),
                        _render_role_info(role, filter_clock_prompt_blocks(intro_raw, target_policy)),
                    )
                )
        for p_path in cfg.agent.user_prompts:
            resolved_path = _resolve_user_prompt_path(p_path, cfg)
            if not os.path.isfile(resolved_path):
                continue
            with open(resolved_path, encoding="utf-8") as f:
                content = f.read()
            base_name = os.path.basename(resolved_path)
            target_section = _render_user_prompt_section(base_name, filter_clock_prompt_blocks(content, target_policy))
            if target_section != _render_user_prompt_section(base_name, content):
                section_targets.append((base_name, target_section))
    except Exception as e:  # noqa: BLE001 - a turn must never fail because of prompt files
        logger.warning(f"Failed to re-render clock-sensitive system prompt sections: {e}")
        return system_prompt

    result = system_prompt
    for base_name, target_section in section_targets:
        escaped = re.escape(base_name)
        section_re = re.compile(rf"=== BEGIN {escaped} ===\n.*?\n\n=== END {escaped} ===", re.DOTALL)
        result = section_re.sub(lambda _m, t=target_section: t, result)
    for raw, other, target in variant_groups:
        if raw == target:
            continue  # No marked region in this source.
        for candidate in (raw, other):
            if candidate != target and candidate in result:
                result = result.replace(candidate, target)
                break
    return result


def build_sys_prompt(
    custom_prompt: str | None = None,
    session: Session | None = None,
    role: str | None = None,
    *,
    compact: bool = False,
    clock_policy: str | None = None,
) -> str:
    """Build the complete agent system prompt including instructions on file-sending syntax and staging workspace.

    Args:
        custom_prompt: Optional additional context or platform-specific instructions.
        session: Optional chat session object.
        role: Optional pre-resolved character persona binding. If not provided, resolves from the session.
        compact: When True, build a minimal voice-focused prompt omitting desktop/UI/file/shell/notes boilerplate.
        clock_policy: `realtime` or `fictional`; applied to `<!-- clock_prompt -->` regions of the role intro and the
            `user_prompts` files. None resolves it from the session's `context/*.md` files (`realtime` without a
            session).

    Returns:
        A complete, modularly constructed system prompt string.
    """
    cfg = get_config()

    # Resolve current role
    if role is None:
        role = "default"
        if session:
            db = DatabaseManager(cfg.workspace.db_path)
            db._config = cfg
            mapping = None
            try:
                mapping = db.get_channel_by_session(session.id)
            except Exception as e:
                logger.warning(f"Failed to retrieve session channel mapping in build_sys_prompt: {e}")
            bot_default = cfg.get_chatbot_default_role(mapping[0]) if mapping else "default"
            if session.role_name and session.role_name not in ("default", bot_default):
                # The session's own persona binding is authoritative (role switches create/swap sessions).
                # This also covers thread sessions that have no direct channel mapping.
                role = session.role_name
            elif mapping:
                try:
                    chatbot_id, channel_id = mapping
                    role = db.get_channel_role_with_inheritance(
                        chatbot_id, channel_id, session.id, default=bot_default
                    )
                except Exception as e:
                    logger.warning(f"Failed to retrieve session channel role in build_sys_prompt: {e}")
            elif session.role_name:
                role = session.role_name

    # Read role's intro.md
    intro_content = _read_role_intro(role, cfg)

    working_dir_info = f"""
# Agent Working Directory
> AWD='{cfg.agent_working_dir}'
You are working in the agent working directory (AWD).
This is where you find the files you need by default.
Unless the user explicitly instructs otherwise, do not refer to any file outside this directory.
- `$AWD/notes.md` (in the AWD root, distinct from per-session `$STAGING_DIR/notes.md`) is the user's global sticky
  notes / scratchpad (`简易便签`) shared with the Kesoku App UI (`便签` panel). Read or update `$AWD/notes.md` with
  `read_file` / `update_file` when the user asks about their sticky notes or temporary jottings.
    """

    session_dir_info = ""
    staging_path = ""
    if session:
        staging_path = os.path.realpath(os.path.join(cfg.workspace.sessions_dir, session.workspace_name))
        session_dir_info = f"""
# Session Staging Directory
> STAGING_DIR='{staging_path}'
- This is your where you are supposed to save your files, unless the user explicitly instructs otherwise.
  Create it if it doesn't exist.
- Save all output files, including generated images, photos, audios, videos, report documents, scripts,
  command output files, cloned repos, downloaded files or other output files) in this session staging directory.
- If you accidentally saved any files outside of this directory, move them to this directory in the end.
    """

    if clock_policy is None:
        clock_policy = resolve_session_clock_policy(staging_path) if session else CLOCK_POLICY_REALTIME
    intro_content = filter_clock_prompt_blocks(intro_content, clock_policy)

    user_prompts_sections = []
    # Process and load user_prompts files
    for p_path in cfg.agent.user_prompts:
        resolved_path = _resolve_user_prompt_path(p_path, cfg)
        with open(resolved_path, encoding="utf-8") as f:
            content = f.read()
        base_name = os.path.basename(resolved_path)
        user_prompts_sections.append(
            _render_user_prompt_section(base_name, filter_clock_prompt_blocks(content, clock_policy))
        )

    sections = []
    role_info = _render_role_info(role, intro_content)
    if role_info:
        sections.append(role_info)

    if compact:
        if cfg.agent_working_dir:
            sections.append(f"# Workspace\n> AWD='{cfg.agent_working_dir}'")
        sections.append(COMPACT_MEMORY_INSTRUCTIONS.strip())
    else:
        sections.append(working_dir_info.strip())
        if session_dir_info:
            sections.append(session_dir_info.strip())
        skills_section = build_skills_section(role, cfg)
        if skills_section:
            sections.append(skills_section)

        sections.append(OUTPUT_FORMATTING_INSTRUCTIONS.strip())
        inline_media_section = build_inline_media_section(role, cfg)
        if inline_media_section:
            sections.append(inline_media_section)
        sections.extend(
            [
                TOOL_CALLING_INSTRUCTIONS.strip(),
                FILE_TOOL_INSTRUCTIONS.strip(),
                BACKGROUND_EXECUTION_INSTRUCTIONS.strip(),
                SESSION_NOTES_INSTRUCTIONS.strip(),
                MEMORY_INSTRUCTIONS.strip(),
            ]
        )

    sections.extend(user_prompts_sections)

    if custom_prompt:
        sections.append(custom_prompt.strip())

    return "\n\n".join(sections)
