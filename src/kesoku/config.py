"""Configuration management for Kesoku AI Agent framework.

Defines structured Pydantic settings and TOML persistence.
"""

import importlib.resources
import os
import re
import shutil
import string
import sys
import tempfile
import time
import tomllib
from typing import Any, Literal

import tomli_w
from pydantic import BaseModel, Field, model_validator

from kesoku.logger import setup_logger
from kesoku.utils.permissions import secure_file_permissions

logger = setup_logger(__name__)


def _default_db_path() -> str:
    if "pytest" in sys.modules:
        return os.path.join(tempfile.gettempdir(), "kesoku_tests.db")
    return "kesoku.db"


def _default_skills_dir() -> str:
    if "pytest" in sys.modules:
        return os.path.join(tempfile.gettempdir(), "kesoku_tests_skills")
    return "skills"


def _default_roles_dir() -> str:
    if "pytest" in sys.modules:
        return os.path.join(tempfile.gettempdir(), "kesoku_tests_roles")
    return "roles"


def _default_sessions_dir() -> str:
    if "pytest" in sys.modules:
        return os.path.join(tempfile.gettempdir(), "kesoku_tests_sessions")
    return "sessions"


class WorkspaceConfig(BaseModel):
    """Workspace-level configuration settings."""

    db_path: str = Field(
        default_factory=_default_db_path,
        description="Path to SQLite database file",
    )
    skills_dir: str = Field(
        default_factory=_default_skills_dir,
        description="Path to skills directory",
    )
    roles_dir: str = Field(
        default_factory=_default_roles_dir,
        description="Path to roles directory",
    )
    sessions_dir: str = Field(
        default_factory=_default_sessions_dir,
        description="Path to session staging directory",
    )


class BackfillContextMarker(BaseModel):
    """Rule carrying forward a context memory policy across historical turns during backfill."""

    pattern: str = Field(..., description="Regex matched against historical tool call arguments or content")
    policy: Literal["full", "real_facts_only", "confirm_only", "isolated"] = Field(
        ..., description="Context policy activated when pattern matches"
    )
    until: str = Field(default="", description="Optional regex ending the carried-forward policy")

    @model_validator(mode="after")
    def _validate_marker(self) -> "BackfillContextMarker":
        """Ensure pattern and optional until regex are valid."""
        if not self.pattern or not self.pattern.strip():
            raise ValueError("memory_backfill_context_markers.pattern cannot be empty")
        try:
            re.compile(self.pattern)
        except re.error as e:
            raise ValueError(f"Invalid backfill marker pattern regex '{self.pattern}': {e}") from e
        if self.until:
            try:
                re.compile(self.until)
            except re.error as e:
                raise ValueError(f"Invalid backfill marker until regex '{self.until}': {e}") from e
        return self


INLINE_MEDIA_BUILTIN_PLACEHOLDERS: frozenset[str] = frozenset(
    {"spec_file", "output_path", "output_name", "staging_dir", "awd", "role", "kind"}
)
_INLINE_MEDIA_KIND_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_INLINE_MEDIA_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INLINE_MEDIA_EXT_RE = re.compile(r"^(?:\.[A-Za-z0-9]{1,10}){1,2}$")


def inline_media_placeholders(template: str) -> list[str]:
    """Return the `{name}` placeholders of an argv template element.

    Raises:
        ValueError: On malformed braces, positional (`{}` / `{0}`) or attribute/index (`{a.b}` / `{a[0]}`) fields,
            and on conversions / format specs, which inline media templates never allow.
    """
    names: list[str] = []
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as e:
        raise ValueError(f"Malformed placeholder in inline media command element {template!r}: {e}") from e
    for _, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if not _INLINE_MEDIA_FIELD_RE.match(field_name) or format_spec or conversion:
            raise ValueError(
                f"Invalid placeholder {{{field_name}}} in inline media command element {template!r}: "
                "only plain {name} placeholders are allowed"
            )
        names.append(field_name)
    return names


class InlineMediaRule(BaseModel):
    """One config-driven handler for fenced ```media blocks in final replies (`[[agent.inline_media]]`).

    A block such as ``kind: image`` / ``prompt: ...`` is matched to the rule with the same `kind` that is active for
    the session's role, its `command` argv template is rendered and executed (never through a shell), and the
    block is rewritten into a `[file: ...]` / `[voice: ...]` tag pointing at the produced file.
    """

    kind: str = Field(..., description="Lowercase identifier written as `kind:` in the media block (e.g. 'image')")
    tag: Literal["file", "voice"] = Field(default="file", description="Attachment tag rendered for this kind")
    ext: str = Field(default="", description="Default output file extension (e.g. '.png'); enforced on `output`")
    command: list[str] = Field(
        ...,
        description=(
            "Argv template executed without a shell. Placeholders: {spec_file}, {output_path}, {output_name}, "
            "{staging_dir}, {awd}, {role}, {kind}, plus any scalar field of the media block (e.g. {prompt})"
        ),
    )
    roles: list[str] = Field(
        default_factory=list,
        description="Roles this rule applies to (case-insensitive); empty applies to every role",
    )
    required_fields: list[str] = Field(
        default_factory=list, description="Keys the media block must define (e.g. ['prompt'])"
    )
    description: str = Field(default="", description="Optional one-line usage hint shown in the system prompt")
    timeout_seconds: float = Field(
        default=30.0, description="Handler timeout when the chatbot supports deferred media (two-phase handlers)"
    )
    sync_timeout_seconds: float = Field(
        default=180.0, description="Handler timeout when the chatbot needs the file before delivery"
    )

    @model_validator(mode="after")
    def _validate_rule(self) -> "InlineMediaRule":
        """Normalize kind/ext/roles and validate the argv template placeholders."""
        self.kind = (self.kind or "").strip().lower()
        if not _INLINE_MEDIA_KIND_RE.match(self.kind):
            raise ValueError(
                f"inline_media.kind {self.kind!r} must be a lowercase identifier ([a-z][a-z0-9_-]*, max 32 chars)"
            )
        ext = (self.ext or "").strip()
        if ext and not ext.startswith("."):
            ext = f".{ext}"
        if ext and not _INLINE_MEDIA_EXT_RE.match(ext):
            raise ValueError(f"inline_media.ext {self.ext!r} for kind {self.kind!r} is not a valid file extension")
        self.ext = ext.lower()
        if not self.command or not isinstance(self.command[0], str) or not self.command[0].strip():
            raise ValueError(f"inline_media.command for kind {self.kind!r} must be a non-empty argv list")
        for element in self.command:
            inline_media_placeholders(element)
        roles: list[str] = []
        for role in self.roles:
            if not isinstance(role, str) or not role.strip():
                raise ValueError(f"inline_media.roles for kind {self.kind!r} must contain non-empty strings")
            norm = role.strip().lower()
            if norm not in roles:
                roles.append(norm)
        self.roles = roles
        fields: list[str] = []
        for name in self.required_fields:
            if not isinstance(name, str) or not _INLINE_MEDIA_FIELD_RE.match(name.strip()):
                raise ValueError(f"inline_media.required_fields entry {name!r} for kind {self.kind!r} is invalid")
            norm_field = name.strip().lower()
            if norm_field not in fields:
                fields.append(norm_field)
        self.required_fields = fields
        self.description = " ".join((self.description or "").split())
        if self.timeout_seconds <= 0 or self.sync_timeout_seconds <= 0:
            raise ValueError(f"inline_media timeouts for kind {self.kind!r} must be > 0")
        return self

    def applies_to(self, role: str | None) -> bool:
        """Return True when this rule is active for `role` (global rules apply to every role)."""
        if not self.roles:
            return True
        return (role or "").strip().lower() in self.roles


class AgentConfig(BaseModel):
    """Agent-level configuration settings."""

    llm: str = Field(default="gemini", description="LLM provider identifier (e.g., gemini, mock)")
    user_prompts: list[str] = Field(
        default_factory=list,
        description="List of custom user prompt file paths relative to agent working directory",
    )
    raw_llm_logs: bool = Field(
        default=True,
        description="Whether to write raw LLM inputs and outputs to turn log files in the session directory",
    )
    context_llm: str | None = Field(
        default=None,
        description="LLM provider identifier for context compression and background memory (if None, defaults to llm)",
    )
    search_threshold: float = Field(
        default=0.35,
        description="Minimum similarity score threshold for semantic search results (between 0.0 and 1.0)",
    )
    protect_front_turns: int = Field(
        default=1,
        description="Number of turns from start protected from compression",
    )
    protect_tail_turns: int = Field(
        default=3,
        description="Number of most recent turns (including the current one) protected from compression",
    )
    context_high_watermark: int = Field(
        default=64000,
        description="Compact when the estimated prompt (system+tools+scaffold+history) exceeds this",
    )
    context_low_watermark: int = Field(
        default=24000,
        description="Once triggered, compress the oldest turns until the estimated prompt is below this",
    )
    context_hard_watermark: int = Field(
        default=0,
        description=(
            "Hard ceiling for deferred pre-turn compaction; 0 defaults to int(context_high_watermark * 1.25)"
        ),
    )
    pre_turn_compaction_timeout_seconds: float = Field(
        default=45.0,
        gt=0,
        description="Maximum seconds allowed for fallback pre-turn compaction before proceeding uncompacted",
    )
    protect_tail_min_tokens: int = Field(
        default=12000,
        description="Minimum estimated tokens of the most recent uncompressed turns kept verbatim",
    )
    watermark_chunk_tokens: int = Field(
        default=24000,
        description="Target estimated source tokens per Level-0 summary chunk",
    )
    watermark_chunk_min_turns: int = Field(
        default=2,
        description="Minimum number of turns grouped into a Level-0 summary chunk",
    )
    context_consolidation_k: int = Field(
        default=4,
        description="Branching factor K to merge K Level-n nodes into Level-n+1",
    )
    context_consolidation_keep_recent: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Newest root summary nodes per level left unmerged by consolidation. None keeps the legacy trigger "
            "(merge the oldest K once 2*K roots accumulate); n merges the oldest K whenever K + n roots exist"
        ),
    )
    recent_user_messages_limit: int = Field(
        default=100,
        description="Max number of verbatim user messages from compressed turns kept in the scaffold (0 disables)",
    )
    recent_user_messages_total_chars: int = Field(
        default=12000,
        description=(
            "Total character pool for the verbatim <recent_user_messages> block, shared by water-filling: short "
            "messages are kept whole and long ones split the remainder (shortened in the middle)"
        ),
    )
    recent_user_message_ceiling_chars: int = Field(
        default=6000,
        description="Per-message character ceiling in <recent_user_messages>, even when the pool has spare room",
    )
    disabled_tools: list[str] = Field(
        default_factory=list,
        description=(
            "Names of registered tools to hide from the LLM and refuse to execute "
            "(e.g. ['memory_search', 'web_search'])."
        ),
    )
    auto_context_search: bool = Field(
        default=True,
        description=(
            "Whether to automatically search role Markdown memories ($MEMORY_DIR) and inject a progressive-disclosure "
            "<memory> block (paths and descriptions only) before <current_message>"
        ),
    )
    auto_context_search_semantic_min: float = Field(
        default=0.50,
        description="Minimum relevance score (MAX chunk cosine + lexical boost) for ambient <memory> disclosure",
    )
    auto_context_search_limit: int = Field(
        default=5,
        description="Maximum number of memory file descriptions to inject in the ambient <memory> block",
    )
    context_dir_max_chars: int = Field(
        default=20000,
        description=(
            "Maximum total characters of per-turn <context> blocks ($STAGING_DIR/context/*.md + snapshots); "
            "files at the end of the sorted list are dropped when exceeded"
        ),
    )
    repo_rules_files: list[str] = Field(
        default_factory=lambda: ["AGENTS.md", "GEMINI.md"],
        description="List of filenames to discover and treat as repository rules",
    )
    repo_rules_max_files: int = Field(
        default=3, description="Maximum number of discovered rules files to inject"
    )
    repo_rules_max_chars: int = Field(
        default=4000, description="Maximum characters to inject per rules file"
    )
    repo_rules_stop_reminder: bool = Field(
        default=True, description="Whether to remind the model of rules before completing a turn with writes"
    )
    subagent_allowed_tools: list[str] = Field(
        default_factory=lambda: ["read_file", "run_shell_command", "list_skills", "use_skill"],
        description="Tools a sub-agent is allowed to use",
    )
    subagent_allow_write: bool = Field(
        default=False, description="If true, update_file can be requested and used by a sub-agent"
    )
    subagent_max_steps: int = Field(
        default=12, description="Maximum number of LLM steps a sub-agent can take"
    )
    subagent_max_concurrent: int = Field(
        default=1, description="Maximum number of concurrent sub-agents per turn"
    )
    subagent_max_per_turn: int = Field(
        default=3, description="Maximum number of sub-agents permitted over one turn"
    )
    subagent_shell_timeout_seconds: int = Field(
        default=120, description="Timeout for sub-agent foreground shell commands"
    )
    subagent_model_name: str = Field(
        default="", description="Optional override for sub-agent LLM model"
    )
    user_clock_file: str = Field(
        default="",
        description=(
            "Optional path (relative to agent working directory or absolute) to a JSON file tracking the user's "
            "physical IANA timezone and location; empty disables user-local clock attributes on <current_message>"
        ),
    )
    memory_pinned_max_chars: int = Field(
        default=2500,
        description="Maximum character budget for the injected <memory_pinned> block",
    )
    memory_pinned_files: list[str] = Field(
        default_factory=lambda: ["user/profile.md"],
        description="Allow-listed relative paths under $MEMORY_DIR permitted to declare visibility: PINNED",
    )
    recent_sessions_enabled: bool = Field(
        default=True,
        description="Whether to inject <recent_sessions> rolling digests on bootstrap or interleaved turns",
    )
    recent_sessions_limit: int = Field(
        default=5,
        description="Maximum number of recent sibling sessions included in <recent_sessions>",
    )
    recent_sessions_window_days: int = Field(
        default=7,
        description="Lookback window in days for sibling sessions in <recent_sessions>",
    )
    recent_sessions_max_chars: int = Field(
        default=1200,
        description="Maximum character budget for the <recent_sessions> block",
    )
    memory_isolated_contexts: list[str] = Field(
        default_factory=list,
        description="Glob patterns matched against <context> block names classified as 'isolated'",
    )
    memory_filtered_contexts: list[str] = Field(
        default_factory=list,
        description="Glob patterns matched against <context> block names classified as 'real_facts_only'",
    )
    memory_confirm_contexts: list[str] = Field(
        default_factory=list,
        description=(
            "Glob patterns matched against <context> block names classified as 'confirm_only' "
            "(facts are staged as proposals that require explicit user confirmation)"
        ),
    )
    memory_backfill_context_markers: list[BackfillContextMarker] = Field(
        default_factory=list,
        description="Historical tool-call regex markers carrying context policy forward during memory backfill",
    )
    memory_extraction_enabled: bool = Field(
        default=True,
        description="Whether background cross-session episode memory extraction is enabled",
    )
    memory_extraction_model: str = Field(
        default="",
        description="Optional model identifier override for background memory extraction (empty uses context model)",
    )
    memory_extraction_thinking_level: Literal["minimal", "low", "medium", "high"] = Field(
        default="minimal",
        description="Reasoning level for background memory extraction ('minimal' on Gemini maps to 'low' on Claude)",
    )
    memory_extraction_prompts: list[str] = Field(
        default_factory=list,
        description="Optional workspace prompt files appended to the base memory extractor rubric",
    )
    memory_extraction_signal_regex: str = Field(
        default="",
        description="Deprecated legacy regex for T1 memory extraction (kept for config.toml backward compatibility)",
    )
    memory_extraction_min_turns: int = Field(
        default=8,
        description="Pending human turns threshold triggering batched T1 memory extraction",
    )
    memory_extraction_min_chars: int = Field(
        default=4000,
        description="Pending character count threshold triggering batched T1 memory extraction",
    )
    memory_extraction_debounce_seconds: int = Field(
        default=60,
        description="Per-session debounce interval in seconds for signal-triggered T1 extraction",
    )
    memory_extraction_idle_seconds: int = Field(
        default=1800,
        description="Session inactivity threshold in seconds before T4 idle sweep extracts pending turns",
    )
    memory_extraction_daily_token_budget: int = Field(
        default=400000,
        description="Daily token budget per role for background memory extraction (T2 close bypasses when exhausted)",
    )
    memory_extraction_candidate_files: int = Field(
        default=4,
        description="Maximum number of candidate existing memory file bodies shown to the extractor",
    )
    memory_file_max_bytes: int = Field(
        default=12288,
        description="Byte threshold per memory file above which ConsolidateFile splitting/archiving is enqueued",
    )
    memory_consolidation_cron: str = Field(
        default="0 4 * * *",
        description="5-field cron schedule for nightly T5 role memory consolidation (empty disables)",
    )
    memory_rejected_tags: list[str] = Field(
        default_factory=list,
        description="Tags causing an extracted memory op to be dropped by MemoryWriter",
    )
    session_search_enabled: bool = Field(
        default=True,
        description="Whether session_search and session_view tools are enabled",
    )
    session_search_max_results: int = Field(
        default=5,
        description="Default maximum number of session groups returned by session_search",
    )
    inline_media: list[InlineMediaRule] = Field(
        default_factory=list,
        description="Config-driven handlers for fenced ```media blocks dispatched while the final reply streams",
    )
    inline_media_max_per_turn: int = Field(
        default=6,
        ge=0,
        description="Maximum number of ```media blocks executed per final reply (extra blocks are dropped)",
    )
    stale_ui_option_streak: int = Field(
        default=3,
        ge=0,
        le=20,
        description=(
            "Consecutive turns an interactive ```ui option can go unpicked before injecting a "
            "per-turn constraint reminding the model to drop or replace it (0 disables)."
        ),
    )

    @model_validator(mode="after")
    def _validate_inline_media(self) -> "AgentConfig":
        """Reject ambiguous inline media rules: one global rule per kind, and each role in one rule per kind."""
        global_kinds: set[str] = set()
        role_kinds: set[tuple[str, str]] = set()
        for rule in self.inline_media:
            if not rule.roles:
                if rule.kind in global_kinds:
                    raise ValueError(f"Duplicate global inline_media rule for kind {rule.kind!r}")
                global_kinds.add(rule.kind)
                continue
            for role in rule.roles:
                key = (rule.kind, role)
                if key in role_kinds:
                    raise ValueError(f"Duplicate inline_media rule for kind {rule.kind!r} and role {role!r}")
                role_kinds.add(key)
        return self

    @model_validator(mode="after")
    def _validate_memory_settings(self) -> "AgentConfig":
        """Validate cross-session memory caps, glob lists, cron expression, and signal regex."""
        non_negative_fields = (
            "memory_pinned_max_chars",
            "recent_sessions_limit",
            "recent_sessions_window_days",
            "recent_sessions_max_chars",
            "memory_extraction_min_turns",
            "memory_extraction_min_chars",
            "memory_extraction_debounce_seconds",
            "memory_extraction_idle_seconds",
            "memory_extraction_daily_token_budget",
            "memory_extraction_candidate_files",
            "memory_file_max_bytes",
            "session_search_max_results",
        )
        for field_name in non_negative_fields:
            val = getattr(self, field_name)
            if val < 0:
                raise ValueError(f"{field_name} ({val}) must be >= 0")

        string_list_fields = (
            "memory_pinned_files",
            "memory_isolated_contexts",
            "memory_filtered_contexts",
            "memory_confirm_contexts",
            "memory_extraction_prompts",
            "memory_rejected_tags",
        )
        for list_name in string_list_fields:
            for item in getattr(self, list_name):
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"All entries in {list_name} must be non-empty strings")

        if self.memory_extraction_signal_regex:
            try:
                re.compile(self.memory_extraction_signal_regex)
            except re.error as e:
                raise ValueError(f"Invalid memory_extraction_signal_regex: {e}") from e

        if self.memory_consolidation_cron and len(self.memory_consolidation_cron.split()) != 5:
            raise ValueError(
                f"Invalid memory_consolidation_cron '{self.memory_consolidation_cron}': expected 5 cron fields"
            )
        return self

    @model_validator(mode="after")
    def _validate_recent_user_message_budget(self) -> "AgentConfig":
        """Require a usable <recent_user_messages> pool and a ceiling that fits inside it."""
        for name in ("recent_user_messages_total_chars", "recent_user_message_ceiling_chars"):
            if getattr(self, name) < 200:
                raise ValueError(f"{name} ({getattr(self, name)}) must be >= 200")
        if self.recent_user_message_ceiling_chars > self.recent_user_messages_total_chars:
            raise ValueError(
                f"recent_user_message_ceiling_chars ({self.recent_user_message_ceiling_chars}) must be <= "
                f"recent_user_messages_total_chars ({self.recent_user_messages_total_chars})"
            )
        return self

    @property
    def effective_context_hard_watermark(self) -> int:
        """Return effective hard watermark, defaulting to int(context_high_watermark * 1.25) when unset (0)."""
        if self.context_hard_watermark > 0:
            return self.context_hard_watermark
        return int(self.context_high_watermark * 1.25)

    @model_validator(mode="after")
    def _validate_watermarks(self) -> "AgentConfig":
        """Reject watermark settings that would make compaction thrash every turn."""
        if self.context_low_watermark >= self.context_high_watermark:
            raise ValueError(
                f"context_low_watermark ({self.context_low_watermark}) must be < "
                f"context_high_watermark ({self.context_high_watermark})"
            )
        if self.protect_tail_min_tokens >= self.context_low_watermark:
            raise ValueError(
                f"protect_tail_min_tokens ({self.protect_tail_min_tokens}) must be < "
                f"context_low_watermark ({self.context_low_watermark}); otherwise the protected tail alone "
                "keeps the prompt above the low watermark and compaction runs every turn"
            )
        if self.context_hard_watermark < 0:
            raise ValueError(
                f"context_hard_watermark ({self.context_hard_watermark}) must be >= 0 "
                "(0 defaults to int(context_high_watermark * 1.25))"
            )
        if self.context_hard_watermark > 0 and self.context_hard_watermark <= self.context_high_watermark:
            raise ValueError(
                f"context_hard_watermark ({self.context_hard_watermark}) must be > "
                f"context_high_watermark ({self.context_high_watermark})"
            )
        return self


class GeminiConfig(BaseModel):
    """Google GenAI / Gemini LLM configuration settings."""

    model_name: str = Field(default="gemini-3.1-flash", description="Gemini model identifier")
    context_model_name: str | None = Field(
        default=None,
        description="Model name override to use for context compression and background memory",
    )
    search_model_name: str | None = Field(
        default=None,
        description="Fast/lightweight Gemini model override for web_search grounding (e.g., gemini-3.5-flash-lite)",
    )
    lexical_model_name: str | None = Field(
        default="gemini-3.5-flash-lite",
        description="Fast Gemini model override for Japanese lexical analysis (e.g., gemini-3.5-flash-lite)",
    )
    auth_mode: Literal["api_key", "vertex"] = Field(default="vertex", description="Authentication mode")
    api_key: str | None = Field(default=None, description="API key (if auth_mode='api_key')")
    project_id: str | None = Field(
        default="gtech-ads-localizer-external", description="GCP Project ID (for Vertex AI mode)"
    )
    location: str | None = Field(default="global", description="GCP Region/Location (for Vertex AI mode)")
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh"] | None = Field(
        default="high",
        description=(
            "Thinking level allocated for reasoning "
            "('minimal', 'low', 'medium', 'high', 'xhigh', or None to use model default)"
        ),
    )
    safety_threshold: (
        Literal["off", "block_none", "block_low_and_above", "block_medium_and_above", "block_only_high"] | None
    ) = Field(
        default="off",
        description=(
            "Harm block threshold applied to every configurable safety category. Vertex's default thresholds "
            "intermittently blank out long-form roleplay responses (finish_reason=SAFETY with no content), so "
            "filtering is disabled by default. Set to None to fall back to the provider defaults."
        ),
    )
    context_caching: bool = Field(
        default=True,
        description="Whether to enable explicit context caching for long sessions",
    )
    context_caching_mode: Literal["explicit", "implicit"] = Field(
        default="explicit",
        description=(
            "'explicit' creates a Gemini cachedContent over the history prefix (storage billed per hour); "
            "'implicit' relies on Vertex's automatic prefix caching (no storage fee, best-effort hits)"
        ),
    )
    context_caching_threshold: int = Field(
        default=4096,
        description="Minimum token threshold of static history prefix before context caching is triggered",
    )
    context_cache_ttl_seconds: int = Field(
        default=1200,
        description="Time-to-Live (TTL) in seconds for the explicit context cache (default 1200s = 20m)",
    )
    context_caching_ttl: int = Field(
        default=1200,
        description="Legacy alias for context_cache_ttl_seconds",
    )
    stream: bool = Field(
        default=False,
        description="Stream LLM responses (live preview on chatbots that support it)",
    )
    request_timeout_seconds: float = Field(
        default=300.0,
        description="Timeout in seconds for Gemini API requests and streaming idle chunks",
    )
    stream_first_chunk_timeout_seconds: float = Field(
        default=90.0,
        description=(
            "Timeout in seconds for the first chunk of a Gemini streaming response "
            "(used when thought streaming is enabled or thinking is disabled)"
        ),
    )

    @model_validator(mode="after")
    def _sync_cache_ttl_aliases(self) -> "GeminiConfig":
        """Keep `context_cache_ttl_seconds` and legacy `context_caching_ttl` synchronized."""
        if "context_cache_ttl_seconds" in self.model_fields_set:
            self.context_caching_ttl = self.context_cache_ttl_seconds
        elif "context_caching_ttl" in self.model_fields_set:
            self.context_cache_ttl_seconds = self.context_caching_ttl
        return self


def resolve_gemini_cache_ttl(cfg: GeminiConfig | None) -> int:
    """Resolve effective explicit cache TTL in seconds, honoring runtime mutations to either alias."""
    if cfg is None:
        return 1200
    ttl_new = int(getattr(cfg, "context_cache_ttl_seconds", 1200) or 1200)
    ttl_legacy = int(getattr(cfg, "context_caching_ttl", 1200) or 1200)
    if ttl_new != 1200:
        return max(60, ttl_new)
    if ttl_legacy != 1200:
        return max(60, ttl_legacy)
    return 1200


class ClaudeConfig(BaseModel):
    """Anthropic / Claude LLM configuration settings on Vertex AI."""

    model_name: str = Field(default="claude-3-5-sonnet@20241022", description="Claude model identifier")
    context_model_name: str | None = Field(
        default=None,
        description="Model name override to use for context compression and background memory",
    )
    project_id: str | None = Field(default="gtech-ads-localizer-external", description="GCP Project ID (for Vertex AI)")
    location: str | None = Field(default="us-east5", description="GCP Region/Location (for Vertex AI)")
    thinking_level: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default="medium",
        description="Reasoning effort level for Claude ('low', 'medium', 'high', 'xhigh', 'max', or None)",
    )
    context_caching: bool = Field(
        default=True,
        description="Whether to enable prompt caching for Claude",
    )
    context_caching_threshold: int = Field(
        default=1024,
        description="Minimum token threshold of static history prefix before prompt caching is triggered",
    )
    stream: bool = Field(
        default=False,
        description="Stream LLM responses (live preview on chatbots that support it)",
    )


class DiscordChannelOverride(BaseModel):
    """Override settings for specific Discord channels."""

    channels: list[str] = Field(default_factory=list, description="Channel IDs or names to match")
    llm: str | None = Field(default=None, description="Override LLM provider (e.g., 'claude', 'gemini')")
    model_name: str | None = Field(
        default=None,
        description="Override LLM model identifier (e.g., 'claude-opus-5-5', 'gemini-3.8-pro')",
    )
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        description="Override thinking/reasoning level for this channel",
    )
    stream: bool | None = Field(
        default=None,
        description="Override streaming response mode for this channel",
    )
    auto_thread: bool | None = Field(default=None, description="Override auto_thread behavior")
    reply_channel: bool = Field(
        default=False,
        description=(
            "Server-side opt-in reply channel: the final reply must start with a marker line and any text "
            "before it is kept private (stored as a thought, never streamed or delivered)"
        ),
    )


class DiscordConfig(BaseModel):
    """Discord chatbot adapter settings."""

    enabled: bool = Field(default=False, description="Whether to launch the Discord chatbot in daemon mode")
    bot_token: str | None = Field(default=None, description="Discord bot token")
    chatbot_id: str = Field(default="discord", description="Unique chatbot identifier")
    default_role: str = Field(
        default="default",
        description="Default roleplay persona for channels without an explicit role binding",
    )
    user_allowlist: list[str] = Field(default_factory=list, description="List of allowed Discord user IDs or usernames")
    channels: list[DiscordChannelOverride] = Field(
        default_factory=list,
        description="Channel-specific configuration overrides",
    )


class ShellConfig(BaseModel):
    """Shell command execution tool configuration settings."""

    enabled: bool = Field(default=True, description="Whether the shell command execution tool is enabled")
    use_shell: bool = Field(
        default=True, description="Whether to execute commands via system shell (enabling pipes/redirection)"
    )
    mode: Literal["allowlist", "blocklist"] = Field(
        default="blocklist",
        description=(
            "Filtering mode: 'allowlist' strictly permits matching patterns, 'blocklist' prohibits matching patterns"
        ),
    )
    allowlist_patterns: list[str] = Field(
        default_factory=lambda: [r"^(echo|ls|pwd|cat|git|uv|grep|find|python|sed|awk)(\s|$)"],
        description="Regex patterns for allowed commands in allowlist mode",
    )
    blocklist_patterns: list[str] = Field(
        default_factory=lambda: [r"(\b|^)(rm|sudo|shutdown|reboot|mkfs|dd|chmod|chown)(\b|\s|$)"],
        description="Regex patterns for prohibited commands in blocklist mode",
    )
    forbidden_patterns: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of regex patterns to custom error messages for forbidden commands",
    )
    env: dict[str, str] = Field(
        default_factory=dict, description="Custom environment variables injected into subprocesses"
    )
    background_threshold_seconds: float = Field(
        default=300.0,
        description="Time limit in seconds before a shell command is transitioned to background execution",
    )
    max_output_chars: int = Field(
        default=15000,
        ge=100,
        le=30000,
        description=(
            "Default maximum output characters returned by run_shell_command before middle truncation (max 30000)"
        ),
    )


class GoogleChatConfig(BaseModel):
    """Google Chat chatbot adapter settings."""

    enabled: bool = Field(default=False, description="Whether to launch the Google Chat chatbot in daemon mode")
    chatbot_id: str = Field(default="google_chat", description="Unique chatbot identifier")
    default_role: str = Field(
        default="default",
        description="Default roleplay persona for channels without an explicit role binding",
    )
    project_id: str | None = Field(default=None, description="GCP Project ID for Pub/Sub")
    topic_id: str | None = Field(default=None, description="GCP Pub/Sub Topic ID")
    subscription_id: str | None = Field(default=None, description="GCP Pub/Sub Pull Subscription ID")
    credentials_json: str | None = Field(default=None, description="Path to service account JSON file (optional)")
    impersonate_service_account: str | None = Field(
        default=None, description="Email of target service account to impersonate (optional)"
    )
    user_allowlist: list[str] = Field(default_factory=list, description="Allowed Google Chat users (emails or IDs)")
    reaction_emoji: str | None = Field(default=None, description="Emoji to react with when receiving a user message")


class WechatConfig(BaseModel):
    """WeChat chatbot adapter settings."""

    enabled: bool = Field(default=False, description="Whether to launch the WeChat chatbot in daemon mode")
    chatbot_id: str = Field(default="wechat", description="Unique chatbot identifier")
    default_role: str = Field(
        default="default",
        description="Default roleplay persona for channels without an explicit role binding",
    )
    account_id: str | None = Field(default=None, description="WeChat/iLink bot account ID")
    token: str | None = Field(default=None, description="WeChat/iLink bot auth token")
    base_url: str = Field(default="https://ilinkai.weixin.qq.com", description="WeChat/iLink API base URL")
    sys_prompt_file: str | None = Field(
        default=None,
        description="Path to custom system prompt file for WeChat relative to agent working directory",
    )
    progress_feedback: Literal["off", "typing_only", "status"] = Field(
        default="status",
        description="Intermediate feedback mode: 'off', 'typing_only', or 'status' (throttled tool-call hints)",
    )
    progress_delay_seconds: float = Field(
        default=4.0,
        ge=0.0,
        description="Delay in seconds before sending the first tool-call status hint",
    )
    progress_interval_seconds: float = Field(
        default=10.0,
        ge=1.0,
        description="Minimum interval in seconds between tool-call status hints",
    )
    llm: Literal["gemini", "claude"] | None = Field(
        default=None,
        description="LLM provider override for WeChat (e.g. 'gemini', 'claude')",
    )
    model_name: str | None = Field(
        default=None,
        description="Model identifier override for WeChat (e.g. 'gemini-4-hydrogen')",
    )
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        description="Thinking/reasoning level override for WeChat",
    )
    attachment_only_grace_seconds: float = Field(
        default=15.0,
        ge=0.0,
        le=300.0,
        description=(
            "Grace window in seconds to hold an attachment-only WeChat inbound message "
            "(image/video/file) so a follow-up text message can merge into the same turn (0 disables)."
        ),
    )


APP_MEMORY_POLICIES: tuple[str, ...] = ("full", "confirm_only", "isolated")
"""User-selectable per-mode memory policies for the app channel (auto / confirm / ignore)."""

DEFAULT_APP_MEMORY_POLICY_FOR_NON_CHAT = "confirm_only"
DEFAULT_APP_CHAT_MODE_ID = "chat"


class AppLlmOverride(BaseModel):
    """Generic per-message LLM override (validated against `allowed_models`)."""

    llm: Literal["gemini", "claude"] | None = Field(default=None, description="LLM provider override")
    model_name: str | None = Field(default=None, description="Model identifier override")
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None, description="Thinking/reasoning level override"
    )
    stream: bool | None = Field(default=None, description="Streaming preview override")


class AppModeConfig(BaseModel):
    """One launchable experience mode exposed to app clients (opaque to the engine core)."""

    id: str = Field(..., description="Mode identifier (matches the active entry id in game/games.json)")
    title: str = Field(default="", description="Human-readable mode title")
    launch_prompt: str | None = Field(default=None, description="User message injected by mode.start")
    stop_prompt: str | None = Field(default=None, description="User message injected by mode.stop")
    llm_override: AppLlmOverride | None = Field(default=None, description="Default LLM override for the mode")
    prefs_schema: dict[str, Any] = Field(
        default_factory=dict, description="Whitelist of keys accepted by mode.prefs.set (values: enum list or type)"
    )
    reply_channel: bool = Field(
        default=False,
        description=(
            "Server-side opt-in reply channel for sessions in this mode (not part of llm_override; clients "
            "cannot toggle it): the final reply must start with a marker line and earlier text stays private"
        ),
    )

    @model_validator(mode="after")
    def _validate_mode(self) -> "AppModeConfig":
        if not re.fullmatch(r"[a-z0-9_]{1,40}", self.id):
            raise ValueError(f"Invalid app mode id '{self.id}': expected [a-z0-9_]{{1,40}}")
        return self


class AppVoicePreset(BaseModel):
    """One voice timbre preset exposed to app clients for persona voice binding."""

    id: str = Field(..., min_length=1, max_length=64, description="Voice identifier passed to TTS scripts")
    label: str = Field(..., min_length=1, max_length=80, description="Human-readable label shown in client pickers")


class AppModelMetadata(BaseModel):
    """Optional display/capability metadata override for an entry in `AppConfig.allowed_models`."""

    llm: Literal["gemini", "claude"] | None = Field(default=None, description="Provider override")
    label: str | None = Field(default=None, max_length=80, description="Full display label shown in model sheet")
    short_label: str | None = Field(default=None, max_length=40, description="Compact capsule label")
    thinking_levels: list[Literal["minimal", "low", "medium", "high"]] | None = Field(
        default=None, description="Supported thinking levels rendered as selectable cells"
    )
    supports_explicit_cache: bool | None = Field(default=None, description="Whether explicit caching is supported")


DEFAULT_APP_VOICE_PRESETS: tuple[tuple[str, str], ...] = (
    ("cherry", "甜美少女 Cherry"),
    ("serena", "温柔知性 Serena"),
    ("chelsie", "元气二次元 Chelsie"),
    ("ethan", "阳光少年 Ethan"),
    ("dylan", "沉稳青年 Dylan"),
)


class AppConfig(BaseModel):
    """App channel adapter settings (outbound connection to a relay; see `kesoku app`)."""

    enabled: bool = Field(default=False, description="Whether to launch the app channel adapter in daemon mode")
    chatbot_id: str = Field(default="app", description="Unique chatbot identifier")
    default_role: str = Field(default="default", description="Default persona for new app sessions")
    relay_url: str = Field(default="", description="Relay engine-leg WebSocket URL (wss://.../engine)")
    engine_token_env: str = Field(
        default="KESOKU_RELAY_ENGINE_TOKEN", description="Environment variable holding the relay engine token"
    )
    stream_min_interval_sec: float = Field(
        default=0.05, description="Minimum interval between streamed preview updates for this channel"
    )
    allowed_models: list[str] = Field(
        default_factory=list, description="Model names accepted in message llm_override (empty = no overrides)"
    )
    model_metadata: dict[str, AppModelMetadata] = Field(
        default_factory=dict,
        description="Optional display/capability overrides keyed by model_name for `allowed_models`",
    )
    avatar_style_presets: list[str] = Field(
        default_factory=lambda: ["anime_clean", "cyber_flat", "watercolor", "pixel"],
        description="Enabled avatar restyle presets",
    )
    voice_presets: list[AppVoicePreset] = Field(
        default_factory=lambda: [AppVoicePreset(id=vid, label=lbl) for vid, lbl in DEFAULT_APP_VOICE_PRESETS],
        description="Voice timbres offered to app clients in persona settings",
    )
    avatar_generator_command: list[str] = Field(
        default_factory=list,
        description=(
            "Optional argv template for the avatar image generator. Placeholders: {source}, {output}, {style}, "
            "{prompt}. Empty uses <skills_dir>/ai-image/scripts/generate_image.py when present."
        ),
    )
    voice_preview_command: list[str] = Field(
        default_factory=list,
        description="Optional argv template for voice previews. Placeholders: {voice}, {text}, {output}.",
    )
    mode_stop_prompt: str = Field(
        default="结束当前模式。", description="User message injected by mode.stop when the mode has no stop_prompt"
    )
    outbox_max_per_session: int = Field(default=5000, description="Per-session outbox retention (events)")
    outbox_retention_days: int = Field(default=30, description="Outbox retention in days")
    lexical_prewarm: bool = Field(
        default=True,
        description=(
            "Proactively pre-warm Japanese lexical analysis on finalized messages "
            "(active when using the dedicated fast Gemini lexical model)"
        ),
    )
    modes: list[AppModeConfig] = Field(
        default_factory=lambda: [AppModeConfig(id=DEFAULT_APP_CHAT_MODE_ID, title="Chat")],
        description="Launchable modes exposed to app clients",
    )
    memory_policy_defaults: dict[str, str] = Field(
        default_factory=dict,
        description="Factory per-mode memory policy defaults (full / confirm_only / isolated)",
    )

    @model_validator(mode="after")
    def _validate_app(self) -> "AppConfig":
        if self.stream_min_interval_sec < 0:
            raise ValueError("stream_min_interval_sec must be >= 0")
        ids = [m.id for m in self.modes]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate app mode ids in [[chatbots.app.modes]]")
        if DEFAULT_APP_CHAT_MODE_ID not in ids:
            self.modes.insert(0, AppModeConfig(id=DEFAULT_APP_CHAT_MODE_ID, title="Chat"))
        for mode_id, policy in self.memory_policy_defaults.items():
            if policy not in APP_MEMORY_POLICIES:
                raise ValueError(f"Invalid memory_policy_defaults['{mode_id}'] = '{policy}'")
        if self.outbox_max_per_session < 1:
            raise ValueError("outbox_max_per_session must be >= 1")
        return self

    @property
    def mode_ids(self) -> list[str]:
        """Return configured mode identifiers in launch order."""
        return [m.id for m in self.modes]

    def get_mode(self, mode_id: str) -> AppModeConfig | None:
        """Return the mode configuration matching `mode_id`, if configured."""
        for m in self.modes:
            if m.id == mode_id:
                return m
        return None

    def effective_memory_policy_defaults(self) -> dict[str, str]:
        """Return factory policy defaults for every configured mode (chat=full, others=confirm_only)."""
        out: dict[str, str] = {}
        for mode_id in self.mode_ids:
            default = "full" if mode_id == DEFAULT_APP_CHAT_MODE_ID else DEFAULT_APP_MEMORY_POLICY_FOR_NON_CHAT
            out[mode_id] = self.memory_policy_defaults.get(mode_id, default)
        for mode_id, policy in self.memory_policy_defaults.items():
            out.setdefault(mode_id, policy)
        return out


class XiaoAiPersonaConfig(BaseModel):
    """Per-wake-word persona profile for the XiaoAi smart speaker."""

    role: str = Field(..., description="Kesoku role name (e.g. 'leijun', 'xiaozhang')")
    wake_words: list[str] = Field(..., description="Wake words that activate this persona")
    qwen_tts_ref_audio: str | None = Field(
        default=None,
        description="Reference audio path for MLX Qwen3-TTS voice cloning (relative to AWD if not absolute)",
    )
    qwen_tts_ref_text: str | None = Field(
        default=None,
        description="Optional transcript for reference audio (defaults to filename stem)",
    )
    tts_voice: str | None = Field(
        default=None,
        description="Optional Edge-TTS voice override for this persona",
    )
    cues_dir: str | None = Field(
        default=None,
        description="Optional directory of pre-generated WAV audio cues relative to AWD",
    )


class XiaoAiConfig(BaseModel):
    """Open-XiaoAI smart speaker adapter settings."""

    enabled: bool = Field(default=False, description="Whether to launch the XiaoAi speaker adapter in daemon mode")
    chatbot_id: str = Field(default="xiaoai", description="Unique chatbot identifier")
    default_role: str = Field(
        default="default",
        description="Default roleplay persona for the smart speaker",
    )
    host: str = Field(default="0.0.0.0", description="WebSocket bind host for Open-XiaoAI speaker clients")
    port: int = Field(default=4399, ge=1, le=65535, description="WebSocket bind port for Open-XiaoAI speaker clients")
    wake_words: list[str] = Field(
        default_factory=lambda: ["小张小张"],
        description="Custom wake words detected locally via sherpa-onnx KWS",
    )
    local_kws: bool = Field(
        default=False,
        description=(
            "Use on-speaker local wake-word detection: keep microphone recording stopped while IDLE "
            "and start recording on HTTP /local-wakeup trigger until returning to IDLE"
        ),
    )
    kws_score: float = Field(default=1.5, description="Keyword spotting boosting score")
    kws_threshold: float = Field(default=0.25, ge=0.0, le=1.0, description="Keyword spotting trigger threshold")
    vad_silence_sec: float = Field(
        default=0.7,
        ge=0.2,
        le=3.0,
        description="Minimum silence duration in seconds to end a user utterance",
    )
    continuous_listen_sec: float = Field(
        default=8.0,
        ge=0.0,
        le=60.0,
        description="Seconds to stay listening after a reply without requiring another wake word",
    )
    session_idle_reset_sec: float = Field(
        default=1800.0,
        ge=0.0,
        description="Seconds of inactivity before automatically starting a fresh speaker session (0 disables)",
    )
    models_dir: str = Field(
        default="models/xiaoai",
        description="Directory for local sherpa-onnx KWS/VAD/ASR models (relative to AWD if not absolute)",
    )
    tts_provider: Literal["edge", "qwen_tts"] = Field(
        default="edge",
        description="TTS backend: 'edge' (Edge-TTS) or 'qwen_tts'",
    )
    tts_voice: str = Field(
        default="zh-CN-XiaoxiaoNeural",
        description="Voice identifier for Edge-TTS (e.g. 'zh-CN-XiaoxiaoNeural', 'zh-CN-YunxiNeural')",
    )
    tts_rate: str = Field(default="+0%", description="Speech rate adjustment for Edge-TTS (e.g. '+10%')")
    qwen_tts_model: str = Field(
        default="mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
        description="HuggingFace MLX model ID for Qwen3-TTS voice cloning on Apple Silicon",
    )
    qwen_tts_ref_audio: str | None = Field(
        default=None,
        description="Reference audio path for Qwen3-TTS voice cloning (relative to AWD if not absolute)",
    )
    qwen_tts_ref_text: str | None = Field(
        default=None,
        description="Optional transcript for reference audio (defaults to filename stem)",
    )
    cues_dir: str | None = Field(
        default=None,
        description="Directory of pre-generated WAV audio cues (wakeup/, tool_search/, tool_work/) relative to AWD",
    )
    personas: list[XiaoAiPersonaConfig] = Field(
        default_factory=list,
        description="Optional multi-persona wake-word profiles sharing one smart speaker",
    )
    sys_prompt_file: str | None = Field(
        default=None,
        description="Path to custom system prompt file for the speaker relative to agent working directory",
    )
    stream_min_interval_sec: float = Field(
        default=0.05,
        ge=0.0,
        description="Minimum seconds between streamed LLM preview updates delivered to TTS chunker",
    )
    progress_feedback: Literal["off", "status"] = Field(
        default="status",
        description="Intermediate spoken feedback mode during long tool calls",
    )
    progress_delay_seconds: float = Field(
        default=1.5,
        ge=0.0,
        description="Delay in seconds before speaking a tool-call status hint",
    )
    compact_system_prompt: bool = Field(
        default=False,
        description=(
            "Use a compact voice-focused system prompt (persona + custom speaker prompt + brief memory note) "
            "omitting desktop/UI/file/shell/notes boilerplate"
        ),
    )
    led_feedback: bool = Field(
        default=True,
        description="Sync LX06 hardware LED ring effects with speaker state (listening/thinking/speaking)",
    )
    native_media_control: bool = Field(
        default=True,
        description=(
            "Pause native XiaoAi media playback (music/stories) on wake-up and resume it when the speaker "
            "returns to IDLE; stop commands keep it paused"
        ),
    )
    allowed_tools: list[str] | None = Field(
        default=None,
        description=(
            "Optional allow-list of tool names exposed to the LLM for this speaker "
            "(e.g. ['web_search']). None exposes all globally enabled tools."
        ),
    )
    llm: Literal["gemini", "claude"] | None = Field(
        default=None,
        description="LLM provider override for XiaoAi speaker",
    )
    model_name: str | None = Field(
        default=None,
        description="Model identifier override for XiaoAi speaker (e.g. 'gemini-4-hydrogen')",
    )
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        description="Thinking/reasoning level override for XiaoAi speaker",
    )


class ChatbotsConfig(BaseModel):
    """Container for multiple chatbot adapter lists."""

    discord: list[DiscordConfig] = Field(default_factory=list)
    google_chat: list[GoogleChatConfig] = Field(default_factory=list)
    wechat: list[WechatConfig] = Field(default_factory=list)
    app: list[AppConfig] = Field(default_factory=list)
    xiaoai: list[XiaoAiConfig] = Field(default_factory=list)


class PostToolUseHook(BaseModel):
    """Configuration for a hook executed immediately after a tool call."""

    name: str = Field(..., description="Name of the hook (shown in appended note)")
    tools: list[str] = Field(..., description="Tool names that trigger this hook")
    file_pattern: str | None = Field(default=None, description="Optional regex on the tool's file_name (resolved path)")
    command: str = Field(..., description="Command to run")
    cwd: str = Field(default="", description="Relative to AWD; empty string means directory of {file} if any, else AWD")
    timeout_seconds: int = Field(default=30, description="Timeout in seconds")
    append_on: Literal["nonzero", "always"] = Field(default="nonzero", description="When to append output")
    max_output_chars: int = Field(default=2000, description="Maximum output characters appended")

    @model_validator(mode="after")
    def _validate_hook(self) -> "PostToolUseHook":
        if not self.command:
            raise ValueError("command cannot be empty")
        if not (1 <= self.timeout_seconds <= 600):
            raise ValueError("timeout_seconds must be between 1 and 600")
        if self.file_pattern:
            try:
                re.compile(self.file_pattern)
            except re.error as e:
                raise ValueError(f"Invalid file_pattern regex: {e}")
        return self


class StopHook(BaseModel):
    """Configuration for a hook executed before agent finishes a turn."""

    name: str = Field(..., description="Name of the hook")
    when_tools_used: list[str] = Field(..., description="The turn must have used one of these tools")
    command: str = Field(..., description="Command to run")
    cwd: str = Field(default="repo", description="Relative to AWD")
    timeout_seconds: int = Field(default=120, description="Timeout in seconds")
    max_retries: int = Field(default=2, description="Maximum times per turn the gate may send the model back")

    @model_validator(mode="after")
    def _validate_hook(self) -> "StopHook":
        if not self.command:
            raise ValueError("command cannot be empty")
        if not (1 <= self.timeout_seconds <= 600):
            raise ValueError("timeout_seconds must be between 1 and 600")
        if not (0 <= self.max_retries <= 5):
            raise ValueError("max_retries must be between 0 and 5")
        return self


class HooksConfig(BaseModel):
    """Container for agent hooks configurations."""

    post_tool_use: list[PostToolUseHook] = Field(default_factory=list)
    stop: list[StopHook] = Field(default_factory=list)

class KesokuConfig(BaseModel):
    """Root Kesoku configuration structure."""

    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    claude: ClaudeConfig = Field(default_factory=ClaudeConfig)
    discord: DiscordConfig = Field(default_factory=DiscordConfig)
    google_chat: GoogleChatConfig = Field(default_factory=GoogleChatConfig)
    wechat: WechatConfig = Field(default_factory=WechatConfig)
    chatbots: ChatbotsConfig = Field(default_factory=ChatbotsConfig)
    hooks: HooksConfig = Field(default_factory=HooksConfig)
    shell: ShellConfig = Field(default_factory=ShellConfig)
    env: dict[str, str | int | float | bool] = Field(
        default_factory=dict,
        description="Custom environment variables injected into os.environ on startup",
    )
    agent_working_dir: str | None = Field(
        default=None, exclude=True, description="Absolute path of the directory containing the config file"
    )

    @property
    def active_discords(self) -> list[DiscordConfig]:
        """Get all enabled Discord configs."""
        configs = []
        if self.discord.enabled:
            configs.append(self.discord)
        for d in self.chatbots.discord:
            if d.enabled:
                configs.append(d)
        return configs

    @property
    def active_google_chats(self) -> list[GoogleChatConfig]:
        """Get all enabled Google Chat configs."""
        configs = []
        if self.google_chat.enabled:
            configs.append(self.google_chat)
        for g in self.chatbots.google_chat:
            if g.enabled:
                configs.append(g)
        return configs

    @property
    def active_wechats(self) -> list[WechatConfig]:
        """Get all enabled WeChat configs."""
        configs = []
        if self.wechat.enabled:
            configs.append(self.wechat)
        for w in self.chatbots.wechat:
            if w.enabled:
                configs.append(w)
        return configs

    def get_discord_config(self, chatbot_id: str) -> DiscordConfig | None:
        """Find DiscordConfig with matching chatbot_id."""
        for d_cfg in self.chatbots.discord:
            if d_cfg.chatbot_id == chatbot_id:
                return d_cfg
        if self.discord.chatbot_id == chatbot_id:
            return self.discord
        return None

    def get_google_chat_config(self, chatbot_id: str) -> GoogleChatConfig | None:
        """Find GoogleChatConfig with matching chatbot_id."""
        for g_cfg in self.chatbots.google_chat:
            if g_cfg.chatbot_id == chatbot_id:
                return g_cfg
        if self.google_chat.chatbot_id == chatbot_id:
            return self.google_chat
        return None

    def get_wechat_config(self, chatbot_id: str) -> WechatConfig | None:
        """Find WechatConfig with matching chatbot_id."""
        for w_cfg in self.chatbots.wechat:
            if w_cfg.chatbot_id == chatbot_id:
                return w_cfg
        if self.wechat.chatbot_id == chatbot_id:
            return self.wechat
        return None

    @property
    def active_apps(self) -> list[AppConfig]:
        """Get all enabled app channel configs."""
        return [a for a in self.chatbots.app if a.enabled]

    def get_app_config(self, chatbot_id: str | None = None) -> AppConfig | None:
        """Find AppConfig with matching chatbot_id (first app config when chatbot_id is None)."""
        for a_cfg in self.chatbots.app:
            if chatbot_id is None or a_cfg.chatbot_id == chatbot_id:
                return a_cfg
        return None

    @property
    def active_xiaoais(self) -> list[XiaoAiConfig]:
        """Get all enabled XiaoAi smart speaker configs."""
        return [x for x in self.chatbots.xiaoai if x.enabled]

    def get_xiaoai_config(self, chatbot_id: str) -> XiaoAiConfig | None:
        """Find XiaoAiConfig with matching chatbot_id."""
        for x_cfg in self.chatbots.xiaoai:
            if x_cfg.chatbot_id == chatbot_id:
                return x_cfg
        return None

    def get_chatbot_default_role(self, chatbot_id: str) -> str:
        """Return the configured default_role for the matching chatbot adapter, or 'default'."""
        if not chatbot_id:
            return "default"
        for getter in (
            self.get_discord_config,
            self.get_google_chat_config,
            self.get_wechat_config,
            self.get_app_config,
            self.get_xiaoai_config,
        ):
            bot_cfg = getter(chatbot_id)
            if bot_cfg is not None:
                return bot_cfg.default_role or "default"
        return "default"

    def resolve_paths(self, config_file_path: str) -> None:
        """Resolve workspace relative paths against the directory containing the config file.

        Args:
            config_file_path: Path to the loaded or target config.toml.
        """
        base_dir = os.path.dirname(os.path.abspath(config_file_path))
        self.agent_working_dir = base_dir
        if not os.path.isabs(self.workspace.db_path):
            self.workspace.db_path = os.path.join(base_dir, self.workspace.db_path)
        if not os.path.isabs(self.workspace.skills_dir):
            self.workspace.skills_dir = os.path.join(base_dir, self.workspace.skills_dir)
        if not os.path.isabs(self.workspace.roles_dir):
            self.workspace.roles_dir = os.path.join(base_dir, self.workspace.roles_dir)
        if not os.path.isabs(self.workspace.sessions_dir):
            self.workspace.sessions_dir = os.path.join(base_dir, self.workspace.sessions_dir)


_global_config: KesokuConfig | None = None


def get_config() -> KesokuConfig:
    """Get the global KesokuConfig instance.

    If configuration has not been explicitly loaded yet, lazily initializes and returns
    a default KesokuConfig instance to ensure calls never fail.
    """
    global _global_config
    if _global_config is None:
        logger.debug("Global configuration not loaded yet. Initializing defaults.")
        _global_config = KesokuConfig()
    return _global_config


def resolve_gateway_default_role(gateway: Any, chatbot_id: str) -> str:
    """Resolve per-chatbot `default_role` from `gateway.context.config` when present, else `get_config()`."""
    gw_ctx = getattr(gateway, "context", None)
    cfg = getattr(gw_ctx, "config", None) if gw_ctx is not None else None
    if isinstance(cfg, KesokuConfig):
        return cfg.get_chatbot_default_role(chatbot_id)
    return get_config().get_chatbot_default_role(chatbot_id)


def load_config(config_path: str) -> KesokuConfig:
    """Load Kesoku configuration from a TOML file.

    Args:
        config_path: Path to config.toml.

    Returns:
        KesokuConfig instance populated from file.

    Raises:
        FileNotFoundError: If the configuration file is not found.
    """
    global _global_config
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    try:
        with open(config_path, "rb") as f:
            data = tomllib.load(f)
        cfg = KesokuConfig.model_validate(data)
        cfg.resolve_paths(config_path)

        # Inject custom environment variables
        for k, v in cfg.env.items():
            if isinstance(v, bool):
                os.environ[k] = str(v).lower()
            else:
                os.environ[k] = str(v)
            logger.debug(f"Injected env var: {k}={os.environ[k]}")

        if cfg.gemini.project_id:
            os.environ["VERTEXAI_PROJECT"] = cfg.gemini.project_id
            if cfg.gemini.location:
                os.environ["VERTEXAI_LOCATION"] = cfg.gemini.location

        logger.info(f"Loaded configuration from {config_path}")
        _global_config = cfg
        return cfg
    except Exception as e:
        logger.error(f"Error parsing configuration file {config_path}: {e}")
        raise


def save_config(cfg: KesokuConfig, config_path: str) -> None:
    """Save Kesoku configuration to a TOML file.

    Args:
        cfg: KesokuConfig instance.
        config_path: Target path for config.toml.
    """
    base_dir = os.path.dirname(os.path.abspath(config_path))
    if base_dir and not os.path.exists(base_dir):
        os.makedirs(base_dir, exist_ok=True)

    # Store relative paths in the TOML file for portability
    data = cfg.model_dump(mode="json", exclude_none=True)
    if os.path.isabs(data["workspace"]["db_path"]):
        data["workspace"]["db_path"] = os.path.basename(data["workspace"]["db_path"])
    if os.path.isabs(data["workspace"]["skills_dir"]):
        data["workspace"]["skills_dir"] = os.path.basename(data["workspace"]["skills_dir"])
    if os.path.isabs(data["workspace"]["roles_dir"]):
        data["workspace"]["roles_dir"] = os.path.basename(data["workspace"]["roles_dir"])
    if os.path.isabs(data["workspace"]["sessions_dir"]):
        data["workspace"]["sessions_dir"] = os.path.basename(data["workspace"]["sessions_dir"])

    try:
        with open(config_path, "wb") as f:
            tomli_w.dump(data, f)
        # config.toml carries bot tokens / API keys: keep it owner-only (best effort).
        secure_file_permissions(config_path)
        logger.info(f"Configuration saved successfully to {config_path}")
    except Exception as e:
        logger.error(f"Failed to save configuration to {config_path}: {e}")
        raise


def init_config(config_path: str, overwrite: bool = False) -> None:
    """Copy config.example.toml template to config_path when initializing workspace.

    Args:
        config_path: Target path for config.toml.
        overwrite: Whether to overwrite existing config (creating a backup).
    """
    if os.path.exists(config_path):
        if not overwrite:
            logger.info(
                f"Configuration file already exists at {config_path}. "
                "Skipping default config creation. Use --overwrite-config to overwrite."
            )
            return
        backup_path = f"{config_path}.bak.{int(time.time())}"
        shutil.copy(config_path, backup_path)
        secure_file_permissions(backup_path)
        logger.info(f"Created backup of existing configuration at {backup_path}")

    base_dir = os.path.dirname(os.path.abspath(config_path))
    if base_dir and not os.path.exists(base_dir):
        os.makedirs(base_dir, exist_ok=True)

    try:
        ref = importlib.resources.files("kesoku.resources") / "config.example.toml"
        template_bytes = ref.read_bytes()
        with open(config_path, "wb") as f:
            f.write(template_bytes)
        secure_file_permissions(config_path)
        logger.info(f"Configuration template copied successfully to {config_path}")
    except Exception as e:
        logger.error(f"Failed to copy configuration template to {config_path}: {e}")
        raise

    # Copy cronjob.example.toml to cronjob.toml if not exists
    cron_toml_path = os.path.join(base_dir, "cronjob.toml")
    if not os.path.exists(cron_toml_path):
        try:
            cron_ref = importlib.resources.files("kesoku.resources") / "cronjob.example.toml"
            cron_bytes = cron_ref.read_bytes()
            with open(cron_toml_path, "wb") as f:
                f.write(cron_bytes)
            logger.info(f"Cronjob template copied successfully to {cron_toml_path}")
        except Exception as e:
            logger.error(f"Failed to copy cronjob template to {cron_toml_path}: {e}")


def init_skills(skills_dir: str, overwrite: bool = False) -> None:
    """Copy default resource skills from kesoku.resources to workspace skills_dir when initializing.

    Args:
        skills_dir: Target path for workspace skills directory.
        overwrite: Whether to overwrite existing skills in target directory.
    """
    os.makedirs(skills_dir, exist_ok=True)
    try:
        ref = importlib.resources.files("kesoku.resources") / "skills"
        with importlib.resources.as_file(ref) as source_dir:
            if source_dir.exists() and source_dir.is_dir():
                for item in source_dir.iterdir():
                    if item.is_dir():
                        dest = os.path.join(skills_dir, item.name)
                        if os.path.exists(dest):
                            if not overwrite:
                                logger.debug(f"Skill {item.name} already exists at {dest}. Skipping.")
                                continue
                            shutil.rmtree(dest)
                        shutil.copytree(item, dest)
                        logger.info(f"Copied resource skill {item.name} to {dest}")
    except Exception as e:
        logger.error(f"Failed to copy resource skills to {skills_dir}: {e}")


def init_roles(roles_dir: str, overwrite: bool = False) -> None:
    """Copy default resource roles from kesoku.resources to workspace roles_dir when initializing.

    Args:
        roles_dir: Target path for workspace roles directory.
        overwrite: Whether to overwrite existing roles in target directory.
    """
    os.makedirs(roles_dir, exist_ok=True)
    try:
        ref = importlib.resources.files("kesoku.resources") / "roles"
        with importlib.resources.as_file(ref) as source_dir:
            if source_dir.exists() and source_dir.is_dir():
                for item in source_dir.iterdir():
                    if item.is_dir():
                        dest = os.path.join(roles_dir, item.name)
                        if os.path.exists(dest):
                            if not overwrite:
                                logger.debug(f"Role {item.name} already exists at {dest}. Skipping.")
                                continue
                            if os.path.isdir(dest):
                                shutil.rmtree(dest)
                            else:
                                os.remove(dest)
                        shutil.copytree(item, dest)
                        logger.info(f"Copied resource role {item.name} to {dest}")
    except Exception as e:
        logger.error(f"Failed to copy resource roles to {roles_dir}: {e}")
