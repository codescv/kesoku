# Kesoku System Design Document (`DESIGN.md`)

Kesoku is a modular autonomous AI coding and chat agent built around a stateless Pub/Sub Gateway broker, per-session asynchronous workers (`SessionWorker`), SQLite persistence, hierarchical context compaction, and a coding-first tool suite.

For detailed user and developer guides, see [`docs/en/dev/architecture.md`](en/dev/architecture.md), [`docs/en/dev/agent-cycle.md`](en/dev/agent-cycle.md), and [`docs/en/user/configuration.md`](en/user/configuration.md).

---

## 1. Core Architecture

- **Stateless Pub/Sub Gateway (`src/kesoku/gateway/gateway.py`)**: Persists all `Message` records (`user`, `assistant`, `tool`, `system`) to SQLite and broadcasts them to filtered async listeners.
- **Agent Dispatcher & `SessionWorker` (`src/kesoku/agent/agent.py`)**: Spawns one `SessionWorker` task per active `session_id`. Tool calls execute atomically, while incoming user messages queued during LLM generation trigger thought interruption and pivot the turn cleanly.
- **Turn Executor (`src/kesoku/agent/turn_executor.py`)**: Orchestrates per-turn context assembly, post-turn automatic watermark compaction, implicit/explicit Gemini & Claude prompt caching, optional real-time token streaming (`_StreamPreviewPublisher`), concurrent tool execution, post-tool/stop hooks, and turn metrics logging (`llm-turn-{idx}.log.yaml`).

---

## 2. Coding & Compaction Architecture (P0 / P1 / P2)

### 2.1 Phase 1 (P0): Output Truncation, File Tools & Static Skill Index

1. **Middle-Out Head+Tail Truncation (`src/kesoku/utils/text.py`)**:
   - `truncate_middle(text, max_chars, marker)` preserves both the head (command invocation, headers) and tail (tracebacks, test summaries, exit status) of long outputs (`head_ratio=0.4` for shell/history previews, `0.5` balanced default).
   - Used across live `run_shell_command` output, historical tool output previews (`prepare_history_for_llm`), compaction serialization, and chatbot error messages.
2. **Dedicated `read_file` & Enhanced `update_file` (`src/kesoku/agent/tools/file.py`)**:
   - `read_file(file_name, offset=1, limit=500)`: Line-numbered output (`  12: ...`), per-line and total character caps, binary sniff guard, directory listing hint, and fuzzy path suggestions on `FileNotFoundError`.
   - `update_file`: Expands `$STAGING_DIR` and `$AWD` variables, auto-strips accidental `read_file` line-number prefixes from `old_content`, reports nearest-match line numbers and diffs when `old_content` is not found, reports all match line numbers when `replace_all=False` hits multiple occurrences, and returns a compact unified diff (`<= 40` lines) on every successful edit.
3. **Static `# Available Skills` Prompt Index (`src/kesoku/agent/prompt.py`, `src/kesoku/agent/skills.py`)**:
   - `SkillManager.build_skills_index_block()` compiles a sorted one-line-per-skill index (`- **[name]**: description`) into the system prompt at session creation, allowing the model to invoke `use_skill(skill_name)` directly without spending a turn calling `list_skills()`.

### 2.2 Phase 2 (P1): Continuation-Oriented Compaction & State Snapshots

1. **Structured Continuation Summary Schema (`src/kesoku/agent/compressor.py`)**:
   - Level-0 and Level-1+ summaries use a continuation-focused JSON schema rendered into markdown sections:
     - `Summary` (current state & goal)
     - `Key Decisions & Rationale`
     - `Dead Ends (Do Not Repeat)` (approaches/commands/hypotheses that were tried and failed or were rejected)
     - `Pending State` (next step, active background jobs/PIDs/ports, modified files, git branch/commit, open blockers)
     - `External Files` (`path (description)` entries outside `$STAGING_DIR`)
2. **Water-Fill `<recent_user_messages>` Allocation**:
   - `water_fill_allocation` distributes `recent_user_messages_total_chars` (`12,000` default) across up to `recent_user_messages_limit` (`100`) user messages from compacted turns, with a per-message ceiling (`recent_user_message_ceiling_chars = 6,000`), keeping short prompts verbatim and middle-truncating oversized ones.
3. **Deterministic Per-Turn State Snapshots (`src/kesoku/agent/state_snapshot.py`)**:
   - Frozen once per turn in `TurnExecutor._snapshot_cache` to keep the prompt prefix byte-identical across all tool iterations in a turn:
     - `<context name="running_jobs">`: Active and recently finished background jobs from `ActiveJobsRegistry.snapshot(session_id)`.
     - `<context name="staging_artifacts">`: User-created artifacts in `$STAGING_DIR` (injected once the session has summary nodes; excludes internal `llm-turn-*`, `tool_*`, `err_*`, `background_job_*`, `subagent_*`, `repo_rules.json`, `context/`, and `game/`).
4. **User-Steered `/compact [instructions]` (`src/kesoku/cli/commands.py`)**:
   - Compacts all eligible turns down to `protect_tail_turns=1` (falling back to `0` when needed) and passes optional user `focus_instructions` into the Level-0 summarization prompt.

### 2.3 Phase 3 (P2): Job Lifecycle, Repo Rules & Hooks, and Sub-Agent Delegation

1. **`manage_job` Tool (`src/kesoku/agent/tools/shell.py`)**:
   - `manage_job(action="list" | "status" | "kill", job_id=..., tail_chars=2000)` provides structured inspection and process-group termination (`os.killpg(pid, SIGTERM)` -> `2.0s` grace -> `SIGKILL`) for background jobs started by `run_shell_command`.
   - Jobs intentionally killed via `manage_job(action="kill")` are recorded in `ActiveJobsRegistry._killed_by_agent` so `monitor_background_job` suppresses redundant `[System Alert]` wake-up messages.
2. **Touch-Driven `AGENTS.md` / `GEMINI.md` Discovery & Hooks (`src/kesoku/agent/repo_rules.py`, `src/kesoku/agent/hooks.py`)**:
   - `RepoRulesManager` walks from touched file/command paths up to `$AWD`, discovering `AGENTS.md` and `GEMINI.md` files (persisted per session in `$STAGING_DIR/repo_rules.json`).
   - Newly discovered rules are appended once to the triggering tool result (`[repo rules discovered: <rel_path>]`) and rendered on subsequent turns as `<context name="repo_rules">`.
   - When `repo_rules_stop_reminder = true`, if a turn modified files inside a discovered rules subtree (outside `$STAGING_DIR`), `TurnExecutor._handle_final_response` injects a one-shot reminder before the turn finishes.
   - Configurable `[[hooks.post_tool_use]]` and `[[hooks.stop]]` commands allow automated lint/test gates.
3. **Sub-Agent Delegation (`src/kesoku/agent/tools/subagent.py`, `src/kesoku/agent/subagent.py`)**:
   - `delegate_subagent(task, context_hint="", tools=None, max_turns=8)` runs an isolated `SubagentRunner` loop with its own ephemeral message list, read-only tool subset (`read_file`, `run_shell_command`, `list_skills`, `use_skill` by default), foreground-only shell execution (`subagent_shell_timeout_seconds = 120`), and a `<= 1,500`-char report cap.
   - Full sub-agent trajectories are written to `$STAGING_DIR/subagent_<id>.log.yaml`.
4. **Role-Isolated Markdown Memory & Progressive Disclosure (`src/kesoku/agent/memory_store.py`, `src/kesoku/agent/tools/memory.py`)**:
   - **Per-Role Isolation (`$MEMORY_DIR`)**: Durable facts, decisions, and references are curated as self-contained `.md` files with YAML frontmatter `description` under `$AWD/roles/<role>/memories/` (exposed to `read_file` and `update_file` via `$MEMORY_DIR`).
   - **Structural Breadcrumb Chunking & Incremental SQLite Index (`memory_files`, `memory_chunks`)**: Each `.md` file is incrementally synchronized by `mtime` + SHA-256 `content_hash` and split by Markdown headings with ancestor breadcrumbs (`# rel_path (description)` + `# H1 > ## H2 ...`).
   - **Hybrid File-Level Ranking**: `search_role_memories` ranks files by `MAX(chunk_cosine_similarity) + lexical_boost` over a multi-turn context query (`render_context_query` on the last 2 user turns).
   - **Progressive Disclosure (`<memory>`) & `memory_search`**: `TurnExecutor` injects only matched file paths and 1-line descriptions (`<memory>...</memory>`), and the `memory_search(query, limit)` tool returns file paths + descriptions so the agent calls `read_file("$MEMORY_DIR/...")` on demand.

### 2.4 TTFT Optimizations & Per-Channel LLM Streaming

1. **Active-Only SQLite History Loading (`src/kesoku/db/manager.py`, `src/kesoku/agent/history.py`, `src/kesoku/agent/turn_executor.py`)**:
   - `DatabaseManager.get_session_history(..., active_only=True)` adds `AND (summary_node_id IS NULL OR role IN ('user', 'system'))` in SQL so bulky `ASSISTANT` and `TOOL` rows of already-compacted turns are skipped at the storage layer, while `USER`/`SYSTEM` anchors (retaining their `summary_node_id`) preserve exact logical turn indices, `protect_front_turns`, and `<recent_user_messages>` water-fill content.
2. **Immutable Tool-Output Disk Archive Guard (`src/kesoku/agent/history.py`)**:
   - `prepare_history_for_llm` checks `os.path.exists(filepath)` before calling `os.makedirs` and writing `{staging_dir}/tool_results/{safe_id}.txt` (or `tool_errors/`), avoiding redundant synchronous disk writes on every subsequent turn while keeping preview strings byte-identical for implicit prefix caching.
3. **Role Pass-Through & SDK Client Pooling (`src/kesoku/gateway/chatbot/base.py`, `src/kesoku/context.py`)**:
   - `Chatbot.preprocess_message` passes `role=current_role or None` into `build_sys_prompt(...)` so default-role turns skip reopening `DatabaseManager`.
   - `KesokuContext.get_llm` caches `BaseLLM` instances by `(provider, model_name, thinking_level, use_context_compression)` (clearing automatically on config reload) so underlying `genai.Client` and `AnthropicVertex` HTTP/TLS keep-alive pools persist across turns.
4. **Post-Turn Auto-Compaction (`src/kesoku/agent/turn_executor.py`)**:
   - `TurnExecutor.process_turn` assembles existing summary scaffolds immediately (`_assemble_scaffold_history`) before invoking the LLM and defers `_run_auto_compaction` until **after** the final assistant response has been persisted and delivered (invalidating stale explicit context caches post-turn, with a `_compaction_pending` pre-turn fallback safety net if post-turn compaction is skipped due to queued pivot messages or raises an error).
5. **Streaming LLM Inference & Discord Live Previews (`src/kesoku/config.py`, `src/kesoku/agent/llm.py`, `src/kesoku/gateway/gateway.py`, `src/kesoku/gateway/chatbot/discord/adapter.py`)**:
   - **Configuration & Resolution**: `[gemini].stream` and `[claude].stream` (default `false`) plus per-channel `thinking_level` and `stream` overrides on `DiscordChannelOverride` (matched across direct channels and child threads via `parent_channel_id` / `parent_channel_name`, gated on `Gateway.has_stream_handler(chatbot_id)`).
   - **Non-Blocking Stream Pump & UTF-8 SSE Decoding**: `_drain_blocking_stream` runs `GeminiLLM` (`generate_content_stream`) and `ClaudeLLM` (`messages.stream`) iterators in a background thread feeding an `asyncio.Queue`, emitting text-only `(delta, accumulated)` callbacks while reconstructing full `LLMResponse` objects (thoughts, `thought_signature` bytes, tool calls, and token usage); in `GeminiLLM._call_llm_stream`, a zero-chunk `TimeoutError` (`not parts and not saw_candidate`) automatically retries once (`STREAM_ZERO_CHUNK_RETRIES = 1`) after resetting local stream state (never retrying once any part or candidate arrived). `_ensure_genai_utf8_streaming` patches `google.genai`'s `HttpResponse._iter_response_stream` so `requests.Response` SSE streams over Vertex AI mTLS (`AuthorizedSession`, where `Content-Type: text/event-stream` lacks a `charset` parameter) split lines on raw bytes before decoding UTF-8 instead of defaulting to `ISO-8859-1` / splitting on `0x85` (`U+0085`).
   - **Throttled Preview & In-Place Final Delivery**: `_StreamPreviewPublisher` publishes the first text chunk immediately via `Gateway.publish_stream`, throttles subsequent updates (`1.5s`, single non-blocking in-flight task), and calls `discard()` on tool calls, retries, or interruptions. `DiscordChatbot` renders `<= 1900`-char `▌` previews (auto-closing odd code fences), edits Chunk 0 in-place when the final text arrives without duplication, and skips intermediate `💭` thought send-then-delete REST round-trips on final responses (`metadata["final_response"] = True`).
6. **Generic Deferred Media Protocol (`src/kesoku/gateway/chatbot/deferred_media.py`, `src/kesoku/gateway/chatbot/base.py`, `src/kesoku/gateway/chatbot/discord/adapter.py`, `src/kesoku/gateway/chatbot/wechat/adapter.py`)**:
   - **Capability Plumbing**: Adapters opt in via `Chatbot.supports_deferred_media = True` (enabled on `DiscordChatbot` and `WechatChatbot`; disabled on `CLIChatbot`, `GoogleChatChatbot`, and `CronjobChatbot`). `TurnExecutor` resolves `Gateway.supports_deferred_media(chatbot_id)` onto `ToolContext.supports_deferred_media` (refreshing on `drain_queue_and_pivot`), and `run_shell_command` injects `KESOKU_DEFERRED_MEDIA=1` only when `not foreground_only and supports_deferred_media`.
   - **Sidecar Resolution & Non-Blocking Watchers**: Before fuzzy path matching (`resolve_outbound_path`), `_attempt_send_attachment` inspects `<target>.pending.json` and `<target>.error.json` (including `$STAGING_DIR` recursive basename lookup). Ready files (`os.path.isfile(target)` and `mtime >= created_at - 0.05` when `.pending.json` is present) send synchronously; fast `.error.json` failures surface a sanitized user notice without triggering `DeliveryAbortedError` self-healing; in-flight `[file:]` attachments emit an optional placeholder (`send_deferred_placeholder`), persist `message.metadata["deferred_media"]` via `copy.deepcopy`, and spawn a per-session `asyncio.Task` watcher (`0.5s -> 2.0s` backoff, `job_id` ownership checks, dead-PID grace period, and clamped `[10s, 600s]` timeout).
   - **Inline In-Order Voice Delivery (`_voice_inline_wait_sec = 60.0`, `_voice_inline_anchor_delay_sec = 1.0`)**: Pending `[voice:]` segments wait inline up to `min(_voice_inline_wait_sec, remaining_marker_timeout)`—silently for the first `1.0s` (Phase A, avoiding reaction flicker on near-ready clips) and then attaching a `🎤` reaction anchor on the preceding text chunk via `send_deferred_placeholder` (Phase B; `None` on WeChat)—so synthesized audio posts in exact segment order before trailing text/stickers/`ui` (`🎤` removed via `discard_deferred_placeholder`), `.error.json` and dead-PID/missing-marker failures swap `🎤 -> ⚠️` and post an in-order notice without spawning a watcher, and only hung workers still alive after the full budget fall back to `_start_deferred_tracking` reusing the existing `🎤` handle. Trade-offs: the per-chatbot subscriber loop is serial so an inline wait can head-of-line block other sessions/users sharing that `chatbot_id` for up to `60s` (`_voice_inline_wait_sec` remains an overridable class attribute for multi-user adapters such as WeChat), and `deferred_media` metadata is persisted only after budget expiry (a service restart mid-wait re-renders the message once ready and may leave a stale `🎤` on the pre-restart chunk).
   - **Lifecycle Split & Startup Recovery**: `Chatbot.stop()` cancels only in-memory watcher tasks while preserving `pending` metadata and detached worker processes so `_recover_deferred_media()` (scanning the last 24h on startup after `wait_until_ready()`) restores Discord `PartialMessage` handles and completes delivery across service restarts; explicit session clears (`clear_session_by_channel`, `Gateway.delete_session`) terminate worker PIDs/transient units and mark entries `cancelled`. `analyze_media` also awaits active `.pending.json` targets before reading.
   - **Failure & Client-Event Feedback to LLM**: When a deferred watcher marks an entry `failed`, `_set_deferred_entry_state` also persists the sanitized `error` reason on `metadata["deferred_media"][i]`. Separately, out-of-band client state mutations (such as `party.update`) atomically enqueue structured summaries into `app_session_prefs.pending_events` (`append_pending_session_event`), which `AppChatbot.ingest_app_message` atomically pops once (`pop_pending_session_events`) onto the next inbound user message's `metadata["client_events"]` without altering `display_text` or user message content. `prepare_history_for_llm` merges previous-turn failed deferred media (`failed_deferred_report`) and current-turn client events (`client_events_report`, generic and angle-bracket/newline sanitized) into user-side `<delivery_report>` lines on the turn's first user message (`<history_message>` or `<current_message>`) without mutating stored messages or prior assistant turns.
   - **Inline Media Blocks (`src/kesoku/agent/inline_media.py`, `[[agent.inline_media]]`)**: Final replies may contain fenced ```` ```media ```` YAML blocks (`kind:` plus fields, optional `output` / `attach`). `TurnExecutor` builds a per-turn `InlineMediaDispatcher` only when `resolve_active_inline_media_rules(cfg.agent.inline_media, role)` is non-empty (role-scoped rules override the global rule per kind). While streaming, the reply-gated visible text feeds `on_stream_text`, which starts the matched rule's argv (`asyncio.create_subprocess_exec`, own process group, `cwd=AWD`, `run_shell_command`-identical env incl. `[shell].env`, `AWD`, `STAGING_DIR`, `USER_TURN`, `KESOKU_DEFERRED_MEDIA=1` only for deferred-capable chatbots) as soon as a block's closing fence arrives, keyed by `(block_index, body)`; previews pass through `strip_inline_media_for_preview` (complete, unclosed and partial ```` ```media ```` fences removed, other code blocks untouched). Tool-call rounds, stop-hook / empty-response retries, cache-invalid regenerations, pivots and errors call `cancel_round()` (SIGTERM→SIGKILL of the handler group). `_handle_final_response` calls `finalize()` after stop hooks and before persisting `message.final`, so streaming and non-streaming turns behave the same: speculative runs are awaited (matched by key, then by body), missing blocks run concurrently via `asyncio.gather`, and each block becomes `[<tag>: <name>]`, or is removed when `attach: false` / the name is already referenced outside media blocks (e.g. a `bilingual` `voice:` field). `output` is jailed to one sanitized basename in `$STAGING_DIR` with the rule's `ext` (fallback `media_<kind>_<sha256[:8]><ext>`); the JSON `{spec_file}` lives in the system temp dir and is unlinked after Phase 1. Handler failures (missing fields/placeholders, timeout, non-zero exit or zero exit without output, spawn errors) write a scrubbed `<target>.error.json` (`job_id`, `error`, `created_at`) unless the handler already produced the target or a sidecar; chatbots without deferred media get the standard `⚠️` failure notice in place of the tag, so fuzzy path matching can never deliver a stale file. Blocks with unknown kinds (or kinds of another role) and blocks beyond `inline_media_max_per_turn` are removed, never leaking raw YAML. `build_inline_media_section` adds a `# Inline Media` prompt section right after the output formatting rules only when rules apply (prompts are byte-identical otherwise).
7. **Persistent Discord Button Cards with Per-Option Re-Click (`src/kesoku/gateway/chatbot/discord/persistent_ui.py`)**:
   - Single-select button cards (`not uses_select(spec)`) disable and highlight (`ButtonStyle.success`) only the clicked option `idx`, keeping unpicked buttons clickable (`spec["chosen"]` accumulates indices in click order, `spec["answered"]` joins picked labels with `；`, and the embed stays blurple until closed).
   - Re-clicking an already-picked `idx` returns an ephemeral `✓ Already answered` notice without reposting; clicking a reroll option (`再帮我想` / `换一批` / `换一组`) or picking all regular options sets `spec["closed"] = True` (dropdowns close on first submit; legacy rows without `closed` fall back to `bool(answered)`).

### 2.5 App Channel, Per-Mode Memory Policy & `confirm_only` Proposals (v0.3.0)

1. **`AppChatbot` (`src/kesoku/gateway/chatbot/app/`)**: a fourth gateway subscriber (`chatbot_id = "app"`, one channel
   `app:<session_id>` per session). `EngineLink` (`link.py`) keeps a single outbound WebSocket to a relay
   (`Authorization: Bearer <token from env>`, `engine.hello{boot_id, conn_seq}`, 25 s ping, seamless `relay.rotate`).
   Every client request is a V1 envelope (`protocol.py`) answered by exactly one reply (`<type>.result` unless
   overridden, or `error{code}`), dispatched in `adapter.py` / `commands.py` / `persona.py` / `proposals.py` /
   `memory_policy.py`.
2. **Sequenced outbox (`outbox.py`, `app_outbox`) & live state mirror (`state_watcher.py`)**: only the adapter allocates
   per-session `seq` for persisted session events (`message.user`, `message.final`, `turn.event`, `media.*`,
   `state.sync`, `session.updated`, `memory.proposal*`); `sync.replay` re-sends them with their original ids, then
   `sync.done` (or `sync.reset` when the cursor predates retention). `StateWatcher` mirrors `game/rules.json`
   (prioritized first so `MAX_STATE_FILES` never starves session rules; managed in-process by `kesoku.agent.rules_store`,
   the native `manage_rules` tool, and the `rules.update` RPC with 600 UTF-8 B rule cap, 20 active / 10 retired / 60 lines /
   5500-char 5-stage `context/50-rules.md` budget, and `.gm.lock`), `game/*.json`, and `context/*.md` into
   `session.snapshot` and incremental `state.sync` events. Streaming previews (`stream.delta` / `stream.clear`,
   code-point offsets, per-round buffers) are never sequenced. `stream_min_interval_sec` is registered per chatbot
   (`Gateway.get_stream_min_interval`).
3. **Rich fenced blocks (`utils/ui_markup.py`)**: ```` ```bilingual ```` and ```` ```card ```` (free-form `kind`) parse into
   structured segments only when `parse_message_content(..., rich_blocks=True)`; every other platform receives a clean
   text fallback (media tags inside are still delivered).
4. **Generic per-message metadata (`turn_executor.py`)**: `llm_override` (validated against the channel's
   `allowed_models`), `mode_prefs` (injected as `<context name="app-prefs">`), `ignore_context_globs` (render-time
   filter; memory policy still sees every block).
5. **Four-state memory policy (`context_policy.py`)**: `full < real_facts_only < confirm_only < isolated`
   (+ `[agent] memory_confirm_contexts`). `resolve_memory_policy` first asks the registered
   `KesokuContext.memory_policy_override_provider`; a non-empty answer is authoritative (no rank merge). The app
   adapter answers with `app_mode_memory_prefs[current mode]`, the mode being read generically from
   `$STAGING_DIR/game/games.json`.
6. **`confirm_only` proposals (`memory_proposals.py`)**: the consolidator splits a window into an automatic pass and a
   confirmation pass; confirmation-pass ops are filtered against `memory_proposal_blocklist` and staged in
   `memory_proposals` without touching `$MEMORY_DIR`. Only `ProposalStore.confirm` calls `MemoryWriter.apply_ops`;
   `dismiss` blocklists the fact fingerprints; pending proposals expire after 7 days.
7. **Out-of-band client state receipts & structured choice metadata (`db/app_tables.py`, `gateway/chatbot/app/{commands,segments,adapter}.py`, `agent/history.py`)**:
   - `app_session_prefs.pending_events` (idempotent `ALTER TABLE` migration, bounded FIFO via `append_pending_session_event` / `pop_pending_session_events`) buffers out-of-band state changes (e.g., non-noop `party.update` transitions) until the next `message.send` / `ui.pick` atomically drains them into `metadata["client_events"]` for generic `<delivery_report>` injection in `prepare_history_for_llm`.
   - `message.send` accepts validated optional `picked_choices` alongside non-empty `reply_to_question` and persists `metadata["ui_pick"]`, surfaced as `picked_choices` and `reply_to_question` on both live `message.user` events and `message_to_record` history records.
8. **`party.update` actions (`gateway/chatbot/app/commands.py`)**: `deploy` / `bench` / `swap` / `dismiss` on `$STAGING_DIR/game/party.json`, delegated to `$AWD/skills/gm/gm.py party <action> ... -- <member>` (argv only, `GM_DIRECTOR=0`, no `USER_TURN`) when that script exists inside `$AWD`, else applied in-process under `game/.gm.lock`.
    - `dismiss` removes an off-field member (`role` `reserve` / `support`); the player (`role=player` or `protagonist: true`), on-field members, other roles, and any request while `party.json` lists a living enemy (`hp > 0`) or an active `game/games.json` instance sits on `slots.phase == "combat"` are rejected with `BAD_REQUEST`. The engine runs `party dismiss --no-image --no-flip -- <member>`; its JSON receipt is normalized into `sold_items: [{slot, name, price}]`, `gold_gained`, `gold_total` (null when unknown) and optional `currency` on `party.update.result` (alongside `action` / `member`).
    - The in-process fallback sells every named `equip` item with the same deterministic rule (a recorded `cost` sells at 50%; otherwise `(20 + 10 × points) × (1 + (level − 1) // 2)` from `|hit| + |ac|`, the `dmg` modifier (+1 for dice) and 2 per `on_miss` / `on_crit` / `combo_gain` / `exclusive`), credits the proceeds once to the top-level `gold` (created only when something was sold), drops the member and any `combos` naming them, and writes atomically.
    - The queued `pending_events` line is game-agnostic (`party.update: dismissed <member> (sold <item> <price>, … for +<N> <currency>, total <T>, already credited).`, or `(no equipped gear to sell)`); an engine-provided `gm_note` is relayed verbatim as ` note: …` so game-specific narration rules stay in the game package.
9. **`rules.update` actions (`gateway/chatbot/app/commands.py`, `protocol.py`, `adapter.py`)**: `add` / `update` / `retire` / `revive` / `pin` on `$STAGING_DIR/game/rules.json` (and rendered `$STAGING_DIR/context/50-rules.md`), delegated to `$AWD/skills/gm/gm.py rules ...` (argv list only, `STAGING_DIR` env, `GM_DIRECTOR=0`, no `USER_TURN`, `--` before positional rule ID/text) when present inside `$AWD`, else applied in-process under `game/.gm.lock`.
    - Validates `text` (stripped, non-empty, `<= 400` UTF-8 bytes — oversize rejected with `VALIDATION_ERROR`), `scope` (`^[A-Za-z0-9_.-]{1,64}$`), `reason` (`<= 200` chars on `retire`), `pinned` (boolean on `pin`), `force_revive` (boolean on `add`/`update`), and rejects non-app/read-only foreign sessions cleanly.
    - When `add` or `update` collides with a retired tombstone without `force_revive=True`, `ProtocolError` / `make_error` emits `code="RULE_TOMBSTONE_CONFLICT"` with `details={"tombstone_id": ..., "tombstone_text": ...}` in the error frame payload.
    - Non-noop mutations trigger `state_watcher.scan(session_id)` (`state.sync`) and enqueue a sanitized `rules.update` summary into `app_session_prefs.pending_events` (skipped for `duplicate`, `already_active`, and unchanged `pin` state).
10. **Fictional clock isolation (`context_dir.py`, `prompt.py`, `turn_executor.py`, `history.py`, `compressor.py`)**:
    a `context/*.md` frontmatter may declare `clock_policy: realtime | fictional` (last declared wins in filename
    order, default `realtime`; policy-only files are kept with `include_policy_only=True`). Prompt files mark
    real-world clock guidance with `<!-- clock_prompt -->` ... `<!-- /clock_prompt -->`: `filter_clock_prompt_blocks`
    drops the whole region under `fictional` and only the marker comments under `realtime` (applied to the role
    intro and `user_prompts` in `build_sys_prompt`, and to `preferences.md` before `<instructions>`). The policy is
    resolved once on R1 and frozen for R2..RN (`_FrozenContextPrefix.clock_policy`). Under `fictional`,
    `<current_message from="...">` carries no time/timezone/user-clock/gap attributes, `prepare_history_for_llm(
    strip_timestamps=True)` renders `<history_message from="...">`, and summaries / `<recent_user_messages>` omit
    real dates (narrative `Phase N` timelines; numeric node timestamps are kept). The stored session system prompt is
    re-rendered per turn by `apply_clock_policy_to_system_prompt` (the marked sections are recomputed from their
    source files and swapped), so mode switches take effect on the next turn while steady-state turns stay
    byte-identical. Explicit caches record their `clock_policy`; a cache built for another policy is dropped, and
    the post-turn warm-up re-reads `context/*.md` so it already matches the next turn's policy.

### 2.6 Hybrid Session Naming & Character Picker Cards (v0.3.14)

1. **`Session.title_source` (`db/models.py`, `db/manager.py`)**: `"" | provisional | auto | context | manual`, stored in
   `sessions.title_source` (idempotent `ALTER TABLE` migration; legacy sessions that already had user turns are
   backfilled as `auto` so their existing titles are never re-generated). `update_session_title(id, title, title_source=None)`
   only touches the source when one is given, so legacy callers keep working.
2. **Two-stage `SessionNamer` (`agent/namer.py`)**, run after every turn by `SessionWorker` with the provider's
   `context_model_name` (minimal thinking) when configured:
   - `manual` (app `session.rename`, or a custom `session.create` title) and `context` titles are locked.
   - Context priority: the first non-empty `session_title` frontmatter across sorted `$STAGING_DIR/context/*.md`
     (`extract_context_session_title`, single line, ≤ 40 chars) renames the session once with source `context`; later
     chapter/scene changes never overwrite this initial theme. The key is stripped with the rest of the frontmatter,
     so it never reaches `<context>` blocks.
   - LLM fallback (turns 1–6, source `""`/`provisional`): up to 6 non-scaffold user/assistant messages (≤ 350 chars,
     spoilers removed) produce `{"title", "provisional"}` JSON (plain text is accepted as a final title).
     `provisional` titles (user still in a menu/setup step) are refined on later turns; `auto` titles are final unless
     a context title appears.
3. **Structured ```` ```ui ```` options (`utils/ui_markup.py`)**: options of both `select` and `multiselect` may be
   mappings `{value?, name?, label?, subtitle?, desc?, avatar?, group?, badge?, badge_tone?, mutex_group?}` plus an
   optional `layout: cards|list`.
   `UiQuestion.options` stays `list[str]` (canonical `value`, else `name（subtitle）`, else `name`) so every platform is
   unaffected; metadata lives in `UiQuestion.option_items` and is only emitted on rich (`rich_blocks=True`) question
   segments. Prompt rule: `name` short, `subtitle` = cost/risk/trade-off, a concise unique `value` when the default
   would be long; `group` makes `multiselect` options mutually exclusive per group. `badge` is a short label prefix
   (`[badge] name` on text platforms), `badge_tone` a color hint kept only for `accent|warn|danger|primary|muted`
   (unknown tones are dropped), and `mutex_group` (alias `mutex`) a cross-group exclusion key enforced by Discord
   multiselect answers alongside `group`. An unconditional pre-pass quotes
   unquoted option-field scalars YAML would misread (`: `, ` #`, leading indicators incl. `#`/`- `, `Yes`/`off`
   words, half-quoted text; real `|`/`>` block scalars with an indented body are kept), strict parsing falls back
   when a field still loads as a list/mapping/bool/date, and the lenient fallback recognizes block/flow option
   mappings, so such text is kept verbatim. Discord shows `name` as
   the button/select label and `subtitle` in the embed (`**name** — subtitle`) or select description
   (`group · subtitle`); the click still posts `value`. Text-only platforms receive `choice_labels` (`name — subtitle`,
   `UiQuestion.display_labels()`) on non-rich segments.
4. **Character picker cards (`gateway/chatbot/app/segments.py`)**: wire `question` segments (live `message.final` and
   history) gain `layout: "cards"` + `choice_items: [{value, name, subtitle?, avatar?, avatar_rev?}]` for explicit cards/avatars, or
   when options are auto-detected as character candidates from the generic `$AWD/characters/*/characters.json`
   registry (mtime-cached; `name` + CJK aliases; first folder alphabetically wins duplicate keys; non-draftable
   entries are excluded from auto-detection). Detection requires each option to *start* with a registered name
   followed by a delimiter/end (short pre-parenthesis prefix), ≥ 2 avatar matches (1 for a single option) covering
   ≥ 50% of non-reroll options, so free-form action sentences never become cards.
5. **`media.hydrate` upload reuse & stat fingerprints (`gateway/chatbot/app/commands.py`, `segments.py`, `adapter.py`)**:
   `AppChatbot.hydrate_upload_cache` (LRU, 512 entries, 24 h TTL < the bucket's 7-day lifecycle) maps
   `(realpath, st_mtime_ns, st_size)` to the uploaded object, so repeatedly hydrated shared files (e.g. avatars) are
   re-signed instead of re-uploaded, across sessions. Non-audio `file` segments and `media.ready` payloads attach an
   optional 12-char hex `rev?` stat fingerprint (`st_mtime_ns:st_size`), and `character.list` / `choice_items` attach
   `avatar_rev?` so clients invalidate replaced media without polling.

### 2.7 Inline Media Resilience, Quiet Protocol Errors & Stream/Naming Reliability (v0.3.35)

1. **Bracket `[media]...[/media]` tolerance & unclosed safety (`agent/inline_media.py`)**: Outside other code fences,
   standalone `[media]` / `[/media]` lines are accepted alongside ```` ```media ```` fences; a stray `[media]` line
   immediately preceding a ```` ```media ```` fence is stripped without duplicating dispatch; partial `[m...` openers
   are hidden during streaming preview; and an unclosed `[media]` opener in a final reply removes only the tag line
   without swallowing subsequent prose (streaming preview likewise stops hiding at the first blank or non-`key: value`
   line).
2. **Inline-media-aware self-healing (`gateway/chatbot/base.py`)**: `_inject_self_healing_notification` checks
   `resolve_active_inline_media_rules` for the session's role and directs the model to emit a ```` ```media ```` block
   when a missing attachment should be newly generated, while preserving legacy wording when inline media is disabled.
3. **Quiet `ProtocolError` & pending hydrate detection (`gateway/chatbot/app/protocol.py`, `commands.py`, `adapter.py`)**:
   `ProtocolError` accepts `quiet: bool = False` (logged at `INFO` in `adapter.py`). `media.hydrate` checks jailed
   `<candidate>.pending.json` sidecars on miss and returns `NOT_FOUND` with `details={"pending": True}` quietly at
   `DEBUG` level; `workspace.read` missing-file probes also set `quiet=True`.
4. **Bounded deferred delivery retries (`gateway/chatbot/base.py`)**: `_watch_deferred_attachment` retries transient
   link errors (`ConnectionError`, `TimeoutError`, `ProtocolError(code="ENGINE_OFFLINE")`) with `(2, 5, 10)` second
   backoff, re-verifying file existence before each retry.
5. **Zero-chunk 429 stream backoff (`agent/llm.py`)**: `GeminiLLM` streaming retries once after an 8–10 s jittered
   backoff on `genai.errors.ClientError(429)` when zero chunks/candidates have been received (`not parts and not saw_candidate`).
6. **Deleted-session guard in `SessionNamer` (`agent/namer.py`)**: `_llm_rename` re-checks `db.get_session(session_id)`
   after the LLM call returns and skips writing titles or posting `session_rename` messages if the session was deleted
   in the meantime.

### 2.8 Interruptible Post-Turn Compaction, Hydrate Budgeting & Streaming Resilience (v0.3.37)

1. **Interruptible post-turn compaction & atomic commits (`agent/agent.py`, `agent/turn_executor.py`, `agent/compressor.py`, `config.py`)**:
   `SessionWorker` exposes `wait_for_enqueue()` (backed by `_enqueued`, clearing before emptiness check). Post-turn
   compaction races `_run_auto_compaction` against `wait_for_enqueue()` via `FIRST_COMPLETED`: an arriving message
   cancels and awaits the compaction task, skips `_manage_post_turn_explicit_cache`, and records `_compaction_pending = "deferred"`.
   Summary and parent-node DB commits (`_commit_summary_node`, `_commit_parent_node`) are shielded with `ensure_future` +
   `shield` + `except CancelledError: await task; raise` so cancellation never leaves in-flight writes after `_locked`
   releases. Pre-turn fallback compaction runs only on `"failed"`, or on `"deferred"` when `estimate_prompt_total(...)`
   reaches `context_hard_watermark` (default `int(context_high_watermark * 1.25)`), bounded by
   `pre_turn_compaction_timeout_seconds` (default 45 s).
2. **Bounded `media.hydrate` retries & throttled failure logs (`gateway/chatbot/app/media.py`, `commands.py`, `adapter.py`)**:
   `MediaManager.upload_file` and `sign` forward `request_timeout` to relay RPCs. `_hydrate_upload_bounded` enforces a
   shared 50 s total budget with 25 s per-attempt timeout and at most one retry on `TimeoutError` when ≥ 5 s remain
   and the file still exists. `AppChatbot` rate-limits repeated `TimeoutError` and `ConnectionError` warnings per
   `(event_type, kind)` via `_ThrottledLog(window=10s, burst=3)`.
3. **First-chunk streaming timeout (`config.py`, `agent/llm.py`)**: `GeminiConfig.stream_first_chunk_timeout_seconds`
   (default 90 s) tightens only the first `queue.get()` in `_drain_blocking_stream` when `include_thoughts` is enabled
   or thinking is disabled, avoiding 300 s stalls before zero-chunk retry while keeping silent thinking runs safe.
4. **WeChat CDN retry backoff & local-file delivery report (`gateway/chatbot/wechat/adapter.py`, `agent/history.py`)**:
   WeChat `send_file_segment` uses `(2, 5, 10)` s backoff and forces JPEG recompression (`force_compress=True`) for
   images starting on attempt 3. `failed_deferred_report` appends a local re-attach hint when `entry["path"]` exists on
   disk.
5. **Quiet lexical prefetch `BUSY` (`gateway/chatbot/app/commands.py`)**: Prefetch concurrency-cap rejections set
   `ProtocolError(..., quiet=True)` so expected backpressure logs at `INFO`.

### 2.9 WeChat HD Image Threshold & UI Multiselect Prompt Hygiene (v0.3.38)

1. **Higher WeChat automatic image compression threshold (`gateway/chatbot/wechat/adapter.py`)**:
   `WECHAT_IMAGE_COMPRESS_THRESHOLD_BYTES` is raised from `1 MiB` to `5 MiB` so high-resolution/print-ready
   images up to `5 MiB` upload lossless without JPEG downscaling, while `> 5 MiB` files auto-compress within
   the `5 MiB` ceiling and CDN-500 retry attempts (`force_compress=True` from attempt 3) retain the `1 MiB`
   JPEG recompression fallback.
2. **Game-agnostic `ui` `multiselect` & anti-repetition guidance (`agent/prompt.py`)**:
   `OUTPUT_FORMATTING_INSTRUCTIONS` instructs models to always set an explicit `max` and organize `multiselect`
   categories via `group`/`mutex_group`, and not to repeat ignored options across consecutive turns.

### 2.10 Pairing Sweep Throttling & Logging Hygiene (v0.3.39)

1. **Throttled & resilient expired-pairing cleanup (`gateway/chatbot/app/pairing.py`)**:
   `PairingService.poll_once` throttles `delete_expired_app_pairings` via an injectable monotonic clock
   (`expiry_sweep_seconds = 30.0`, sweeping immediately on the first poll) and wraps the cleanup in `try/except Exception`
   (logging at `DEBUG` and still advancing `_last_sweep_at`) so transient SQLite write contention never interrupts
   `pair.offer` or `device.revoked` forwarding.
2. **Third-party HTTP INFO log suppression & startup version line (`logger.py`, `utils/version.py`, `cli/entrypoint.py`)**:
   `configure_logging` raises `NOISY_THIRD_PARTY_LOGGERS` (`httpx`, `httpx2`, `httpcore`, `google_genai.models`) to
   `WARNING` by default (`KESOKU_VERBOSE_HTTP=1` restores `INFO`). `get_kesoku_version()` is shared by `app/adapter.py`
   and `cli/entrypoint.py`, which logs `Kesoku v<version> starting (pid <pid>)` on foreground service start.

### 2.11 WeChat Attachment Grace Merge & Stale UI Option Constraints (v0.3.40)

1. **WeChat attachment-only grace merge & crash-safe persistence (`config.py`, `gateway/chatbot/wechat/adapter.py`)**:
   - `WechatConfig.attachment_only_grace_seconds` (default `15.0`, range `0.0–300.0`, `0` disables) holds inbound
     textless `ITEM_IMAGE`/`ITEM_VIDEO`/`ITEM_FILE` messages (explicitly excluding `ITEM_VOICE` and quoted media
     replies) keyed by `(channel_id, sender_id)` so a follow-up text message merges into a single turn (one session
     resolution, one concurrent attachment download, one DB message).
   - Synchronous pre-await registration in `_process_message()` eliminates prompt/role async reordering races, while
     per-key `_inflight_flushes` FIFO task chaining prevents late text or slash commands from overtaking an active
     media-download flush. Consecutive attachments extend the timer up to `max(grace * 3.0, 45.0)` seconds and flush
     immediately upon reaching `MAX_BUFFERED_ATTACHMENTS` (20); slash commands flush buffered attachments before
     executing.
   - `_PendingBatchStore` persists active `buffering` and `flushing` batches atomically (`mkstemp` + `os.replace`,
     mode `0600`, keyed by `batch_id`) to `.wechat_pending_attachments_<chatbot_id>.json` under `agent_working_dir`
     with **at-least-once** delivery semantics: entries transition to `state="flushing"` on disk while downloading and
     are removed only after `ingest_message()` returns normally (`CancelledError` preserves them on disk for
     `start()` startup replay of entries ≤ 24h old; non-cancellation poison errors are logged and dropped). `stop()`
     also sets `_stopping` and performs a best-effort bounded drain (`5.0s`) before closing `_send_session`.
2. **Server-side cross-turn stale ```` ```ui ```` option constraint (`config.py`, `utils/ui_markup.py`, `agent/turn_executor.py`)**:
   - `AgentConfig.stale_ui_option_streak` (default `3`, range `0–20`, `0` disables) activates a domain-agnostic
     staleness detector over uncollapsed session history before `prepare_history_for_llm()`.
   - Structured ```` ```ui ```` options accept an optional `sticky: true` boolean flag for persistent navigation items.
     `extract_ui_option_entries()` strictly reuses `find_first_ui_block()` (matching gateway rendering and
     `is_clicked_option()`) with legacy `[question: ...]` fallback only when no ```` ```ui ```` block exists.
   - `detect_repeated_unpicked_ui_options()` groups turns by `ASSISTANT` text reply paired with all subsequent
     consecutive human `USER` messages (shared `is_human_user_message()` / `is_scaffold_message()` predicates exclude
     `cronjob`/`system`, stop at compacted scaffold boundaries, and union picks per group so consecutive user messages
     never double-count). It skips `sticky: true` items and multilingual reroll/more-options entries, normalizes
     subtitle/badge tweaks into a canonical key, and honors picks via `metadata.ui_pick.choices`, numeric replies,
     multiselect/exact text, and current-turn explicit free-text mentions.
   - `TurnExecutor` computes `stale_ui_options_suffix` once on R1 in `_FrozenContextPrefix` (recomputing only when
     `frozen_key` changes on interruption merge) and appends `<ui_options_constraint>` after `</current_message>` on
     the active user message only — keeping System Prompt, `prepared_all[:-1]` explicit cache prefixes, and R2..RN
     frozen prefixes byte-identical.

---

## 3. Evaluation Benchmark & Headless Testing (`src/kesoku/testing/`, `benchmarks/kesoku_bench/`)

- **Headless Session & Playtest Toolkit (`src/kesoku/testing/`)**: Exports persona-free `BenchSession`, `PlaytestSession`, `TurnOutcome`, `extract_tool_events`, `render_config_toml`, `sanitized_env`, and `MeteredLLM`. `PlaytestSession` drives real or mocked multi-turn sessions in-process with isolated `cfg.shell.env` injection, two-phase deferred media sidecar pickup, direct `run_setup_gm(...)` execution (`USER_TURN=0`), and structured per-turn `snapshot()` inspection.
- **Evaluation Benchmark (`benchmarks/kesoku_bench/`)**: A reproducible benchmark suite (`A1`–`A4` file/diff editing, `B1`–`B4` output truncation & investigation, `C1`–`C4` multi-turn compaction survival, `D1`–`D4` skills, `/compact`, background jobs, and `AGENTS.md` conventions) built on `kesoku.testing` with deterministic behavioral graders, `MeteredLLM` cost/token accounting, and stage ablation support (`baseline`, `p0`, `p1`, `p2`).
