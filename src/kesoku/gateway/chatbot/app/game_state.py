"""Game-state RPC handlers (`character.list`, `roster.*`, `party.update`, `rules.update`) for the app channel.

`GameStateService(host)` owns the game-state mutations (`game/roster.json`, `game/party.json`,
`game/rules.json`), their `.gm.lock` / `skills/gm/gm.py` subprocess helpers, and the character registry
lookup (`<awd>/characters/*/characters.json`). All game-state mutators pass through a single unified
cross-channel read-only guard (`_require_writable_game_session`) so unbound foreign-channel sessions are
read-only while app-owned and taken-over multi-binding sessions remain writable.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import math
import os
import re
import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

from kesoku.agent.memory_writer import atomic_write_text
from kesoku.agent.rules_store import (
    RULE_ID_RE,
    RULE_REASON_MAX_CHARS,
    RULE_SCOPE_RPC_RE,
    RULE_TEXT_MAX_BYTES,
    RULES_ACTIONS,
    RuleStoreError,
    mutate_rules,
)
from kesoku.gateway.chatbot.app.host import AppHost, RequestContext, realpath_within
from kesoku.gateway.chatbot.app.protocol import ProtocolError, require_session_id, require_str
from kesoku.gateway.chatbot.app.segments import media_file_rev
from kesoku.logger import setup_logger

logger = setup_logger(__name__)

ROSTER_KEY_MAX_CHARS = 120
ROSTER_REF_MAX_CHARS = 160
ROSTER_PROMPT_MAX_CHARS = 2000
ROSTER_JSON_MAX_BYTES = 1024 * 1024
CHARACTERS_JSON_MAX_BYTES = 4 * 1024 * 1024
ROSTER_MD_MAX_LINES = 40
ROSTER_MD_MAX_CHARS = 5500
ROSTER_MD_PROMPT_CELL_CHARS = 200
ROSTER_MD_BASE_CELL_CHARS = 80
ROSTER_GM_TIMEOUT_SECONDS = 15.0
PARTY_KEY_MAX_CHARS = 120
PARTY_JSON_MAX_BYTES = 512 * 1024
PARTY_GM_TIMEOUT_SECONDS = 15.0
PARTY_COMBAT_ROLES = frozenset({"player", "active"})
PARTY_MAX_COMBATANTS = 4
# `party.update{action: "dismiss"}`: only off-field members can be dismissed; their equipped gear is sold on the spot.
PARTY_DISMISSIBLE_ROLES = frozenset({"reserve", "support"})
PARTY_ACTIONS = ("deploy", "bench", "swap", "dismiss", "equip_edit")
PARTY_EQUIP_MAX_BYTES = 16 * 1024
SHOP_ACTIONS = ("show", "restock", "twist", "reveal", "idea", "evolve_preview", "checkout")
SHOP_VIBES = ("random", "plot", "roast", "mascot", "epic")
SHOP_MODES = ("ai", "local")
SHOP_DIRECTIONS = ("wilder", "plot", "epic", "persona")
SHOP_SLOTS = ("weapon", "armor", "accessory")
SHOP_GM_TIMEOUT_SECONDS = 48.0
SHOP_FAST_TIMEOUT_SECONDS = 15.0
SHOP_TEXT_MAX_CHARS = 160
SHOP_NOTE_MAX_CHARS = 400
SHOP_ITEM_ID_MAX_CHARS = 64
SHOP_CART_MAX_ITEMS = 16
# Fallback resale rule (mirrors the reference `gm.py party dismiss`): a recorded purchase `cost` sells at 50%;
# otherwise `(base + per_point * points) * tier` with `points` from the item's numeric bonuses and triggers.
PARTY_RESALE_RATIO_PCT = 50
PARTY_SALE_BASE = 20
PARTY_SALE_PER_POINT = 10
PARTY_SALE_TRIGGER_FIELDS = ("on_miss", "on_crit", "combo_gain", "exclusive")
PARTY_SALE_SLOT_ORDER = ("weapon", "armor", "accessory")
PARTY_SALE_MAX_ITEMS = 16
PARTY_EVENT_MAX_ITEMS = 4
PARTY_EVENT_NOTE_MAX_CHARS = 200
_PARTY_DMG_MOD_RE = re.compile(r"([+-])\s*(\d+)\s*$")
_PARTY_DICE_RE = re.compile(r"\d*\s*[dD]\s*\d+")


def _sanitize_event_label(value: str) -> str:
    """Collapse CR/LF and neutralize angle brackets in a pending client-event label."""
    return re.sub(r"[\r\n]+", " ", value).replace("<", "＜").replace(">", "＞").strip()


def iter_character_registry(awd: str) -> list[tuple[str, dict[str, Any]]]:
    """Scan `<awd>/characters/*/characters.json` deterministically (jailed via `realpath_within`)."""
    chars_root = os.path.join(awd, "characters")
    if not os.path.isdir(chars_root) or not realpath_within(awd, chars_root):
        return []
    try:
        subdirs = sorted(os.listdir(chars_root))
    except OSError:
        return []
    found: list[tuple[str, dict[str, Any]]] = []
    for sub in subdirs:
        if not sub or sub.startswith(".") or sub in (".", ".."):
            continue
        cjson = os.path.join(chars_root, sub, "characters.json")
        if not os.path.isfile(cjson) or not realpath_within(chars_root, cjson):
            continue
        try:
            if os.path.getsize(cjson) > CHARACTERS_JSON_MAX_BYTES:
                continue
            with open(cjson, encoding="utf-8") as f:
                entries = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict):
                found.append((sub, entry))
    return found


def resolve_character_asset(
    awd: str,
    chars_root: str,
    sub: str,
    entry: dict[str, Any],
    jail_path: Callable[[str], str | None],
) -> str | None:
    """Resolve a character's `avatar` (preferred) then `image` relative to `$AWD` first, then `characters/<sub>`."""
    for field in ("avatar", "image"):
        raw_val = entry.get(field)
        if not isinstance(raw_val, str):
            continue
        rel = raw_val.strip()
        if not rel or "\x00" in rel or os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
            continue
        for cand in (os.path.join(awd, rel), os.path.join(chars_root, sub, rel)):
            jailed = jail_path(cand)
            if jailed and os.path.isfile(jailed):
                return jailed
    return None


def resolve_character_ref(awd: str, candidate: str) -> str:
    """Resolve `candidate` against `<awd>/characters/*/characters.json` (exact case-insensitive match)."""
    trimmed = candidate.strip()
    if not trimmed:
        return ""
    needle = trimmed.lower()
    for _sub, entry in iter_character_registry(awd):
        name = str(entry.get("name") or "").strip()
        trigger = str(entry.get("trigger") or "").strip()
        names = [name, trigger]
        aliases = entry.get("aliases")
        if isinstance(aliases, list):
            names.extend(str(a).strip() for a in aliases if isinstance(a, str))
        if any(n.lower() == needle for n in names if n):
            return trigger or name or trimmed
    return trimmed


class GameStateService:
    """Game-state RPC service bound to an `AppHost`."""

    def __init__(
        self,
        host: AppHost,
        *,
        scan_state: Callable[[str], Awaitable[Any]] | None = None,
    ) -> None:
        """Bind handlers to the app host.

        Args:
            host: App channel host providing paths, chatbot id, and sync DB access.
            scan_state: Optional async `(session_id)` callback emitting `state.sync` updates.
        """
        self.app = host
        self._scan_state = scan_state

    @property
    def db(self) -> Any:
        """Synchronous database manager."""
        return self.app.sync_db

    async def _get_session(self, session_id: str) -> Any:
        session = await asyncio.to_thread(self.db.get_session, session_id)
        if session is None:
            raise ProtocolError("NOT_FOUND", "session not found")
        return session

    async def _require_writable_game_session(self, session_id: str) -> Any:
        """Fetch `session_id` and reject foreign-channel sessions not bound to this app channel."""
        session = await self._get_session(session_id)
        bindings = await asyncio.to_thread(self.db.list_channel_bindings, session_id)
        bound_chatbots = {b[0] for b in bindings}
        if bound_chatbots and self.app.chatbot_id not in bound_chatbots:
            raise ProtocolError("BAD_REQUEST", "sessions from other channels are read-only here")
        return session

    async def _scan_session_state(self, session_id: str) -> None:
        if self._scan_state is not None:
            await self._scan_state(session_id)
            return
        watcher = getattr(self.app, "state_watcher", None)
        if watcher is not None:
            await watcher.scan(session_id)

    def _asset_roots(self) -> list[str]:
        return [
            self.app.sessions_dir,
            self.app.roles_dir,
            os.path.join(self.app.awd, "user"),
            os.path.join(self.app.awd, "characters"),
            os.path.join(self.app.awd, "games"),
        ]

    def _jail_asset_path(self, candidate: str) -> str | None:
        """Return the real path of `candidate` only when it lies inside an allowed asset root."""
        for root in self._asset_roots():
            if os.path.isdir(root) and realpath_within(root, candidate):
                return os.path.realpath(candidate)
        return None

    # ------------------------------------------------------------------ characters & roster
    async def handle_character_list(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`character.list{}` -> `{characters:[{name, ref, aliases, group, avatar}]}` from `<awd>/characters/*`."""

        def _scan() -> list[dict[str, Any]]:
            chars_root = os.path.join(self.app.awd, "characters")
            awd_real = os.path.realpath(self.app.awd)
            out: list[dict[str, Any]] = []
            for sub, entry in iter_character_registry(self.app.awd):
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                ref = str(entry.get("trigger") or name).strip()
                raw_aliases = entry.get("aliases")
                aliases = (
                    [str(a).strip() for a in raw_aliases if isinstance(a, str) and str(a).strip()]
                    if isinstance(raw_aliases, list)
                    else []
                )
                group = str(entry.get("group") or sub).strip()
                avatar = ""
                avatar_rev: str | None = None
                jailed = resolve_character_asset(self.app.awd, chars_root, sub, entry, self._jail_asset_path)
                if jailed and realpath_within(self.app.awd, jailed):
                    avatar = os.path.relpath(jailed, awd_real).replace(os.sep, "/")
                    avatar_rev = media_file_rev(jailed)
                item: dict[str, Any] = {
                    "name": name,
                    "ref": ref,
                    "aliases": aliases,
                    "group": group,
                    "avatar": avatar,
                }
                if avatar_rev:
                    item["avatar_rev"] = avatar_rev
                out.append(item)
            out.sort(key=lambda c: (c["group"].lower(), c["name"].lower(), c["ref"].lower()))
            return out

        return {"characters": await asyncio.to_thread(_scan)}

    async def _mutate_roster_and_refresh(
        self,
        session_id: str,
        rpc_name: str,
        mutator: Callable[[dict[str, Any]], Any],
    ) -> Any:
        """Mutate `game/roster.json` under `.gm.lock`, refresh `60-roster.md`/`20-scene.md`, and emit `state.sync`."""
        session = await self._require_writable_game_session(session_id)

        staging = os.path.join(self.app.sessions_dir, session.workspace_name)
        gm_py = os.path.join(self.app.awd, "skills", "gm", "gm.py")

        def _apply() -> tuple[Any, dict[str, Any], bool, str | None]:
            if os.path.islink(staging) or not realpath_within(self.app.sessions_dir, staging):
                raise ProtocolError("BAD_REQUEST", "invalid session staging path")
            game_dir = os.path.join(staging, "game")
            roster_path = os.path.join(game_dir, "roster.json")
            lock_path = os.path.join(game_dir, ".gm.lock")
            ctx_dir = os.path.join(staging, "context")
            roster_md_path = os.path.join(ctx_dir, "60-roster.md")

            if os.path.islink(game_dir) or not realpath_within(staging, game_dir):
                raise ProtocolError("NOT_FOUND", "roster.json not found")
            if (
                os.path.islink(roster_path)
                or not realpath_within(staging, roster_path)
                or not os.path.isfile(roster_path)
            ):
                raise ProtocolError("NOT_FOUND", "roster.json not found")
            if os.path.islink(lock_path) or not realpath_within(staging, lock_path):
                raise ProtocolError("BAD_REQUEST", "invalid lock path")

            with _with_gm_lock(lock_path):
                if (
                    os.path.islink(roster_path)
                    or not realpath_within(staging, roster_path)
                    or not os.path.isfile(roster_path)
                ):
                    raise ProtocolError("NOT_FOUND", "roster.json not found")
                try:
                    if os.path.getsize(roster_path) > ROSTER_JSON_MAX_BYTES:
                        raise ProtocolError("BAD_REQUEST", "roster.json too large")
                    with open(roster_path, encoding="utf-8") as f:
                        data = json.load(f)
                except ProtocolError:
                    raise
                except (OSError, ValueError) as e:
                    raise ProtocolError("BAD_REQUEST", "invalid roster.json") from e

                if not isinstance(data, dict) or not isinstance(data.get("members"), dict):
                    raise ProtocolError("BAD_REQUEST", "invalid roster.json structure")

                members: dict[str, Any] = data["members"]
                result = mutator(members)

                atomic_write_text(roster_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")

                os.makedirs(ctx_dir, exist_ok=True)
                if os.path.islink(ctx_dir) or not realpath_within(staging, ctx_dir):
                    raise ProtocolError("BAD_REQUEST", "invalid context directory")
                if os.path.islink(roster_md_path) or not realpath_within(staging, roster_md_path):
                    raise ProtocolError("BAD_REQUEST", "invalid roster context path")

                has_gm_script = (
                    not os.path.islink(gm_py) and os.path.isfile(gm_py) and realpath_within(self.app.awd, gm_py)
                )
                awd_dir = self.app.awd if os.path.isdir(self.app.awd) else None
                if not has_gm_script:
                    atomic_write_text(roster_md_path, _render_roster_markdown(members))
                return result, dict(members), has_gm_script, awd_dir

        result, members_snapshot, has_gm, awd_cwd = await asyncio.to_thread(_apply)
        if has_gm:
            rendered_ok, rc, err_msg = await _run_roster_gm_render(self.app.awd, awd_cwd, gm_py, staging)
            if not rendered_ok:
                if rc == 2:
                    logger.info(
                        "%s: gm.py roster render exited 2 (%s); falling back to in-process renderer",
                        rpc_name,
                        err_msg or "unknown subcommand",
                    )
                else:
                    logger.warning(
                        "%s: gm.py roster render failed (rc=%s, err=%s); falling back to in-process renderer",
                        rpc_name,
                        rc,
                        err_msg,
                    )
                await asyncio.to_thread(_write_roster_markdown_fallback, staging, members_snapshot)
        await self._scan_session_state(session_id)
        return result

    async def handle_roster_update(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`roster.update{session_id, key, ref?, prompt?, fusion?, transform_prompt?}` -> update `game/roster.json`."""
        session_id = require_session_id(payload)
        key = require_str(payload, "key", max_len=ROSTER_KEY_MAX_CHARS)
        if "\x00" in key:
            raise ProtocolError("BAD_REQUEST", "'key' must not contain NUL bytes")

        has_ref = "ref" in payload and payload["ref"] is not None
        has_prompt = "prompt" in payload and payload["prompt"] is not None
        has_fusion = "fusion" in payload and payload["fusion"] is not None
        has_transform_prompt = "transform_prompt" in payload and payload["transform_prompt"] is not None
        if not (has_ref or has_prompt or has_fusion or has_transform_prompt):
            raise ProtocolError("BAD_REQUEST", "at least one of ref, prompt, fusion or transform_prompt is required")

        ref_val: str | None = None
        if has_ref:
            raw_ref = payload["ref"]
            if not isinstance(raw_ref, str) or len(raw_ref) > ROSTER_REF_MAX_CHARS or "\x00" in raw_ref:
                raise ProtocolError("BAD_REQUEST", f"'ref' must be a string (≤ {ROSTER_REF_MAX_CHARS} chars)")
            ref_val = raw_ref

        prompt_val: str | None = None
        if has_prompt:
            raw_prompt = payload["prompt"]
            if not isinstance(raw_prompt, str) or len(raw_prompt) > ROSTER_PROMPT_MAX_CHARS or "\x00" in raw_prompt:
                raise ProtocolError("BAD_REQUEST", f"'prompt' must be a string (≤ {ROSTER_PROMPT_MAX_CHARS} chars)")
            prompt_val = raw_prompt

        transform_prompt_val: str | None = None
        if has_transform_prompt:
            raw_tf = payload["transform_prompt"]
            if not isinstance(raw_tf, str) or len(raw_tf) > ROSTER_PROMPT_MAX_CHARS or "\x00" in raw_tf:
                raise ProtocolError(
                    "BAD_REQUEST", f"'transform_prompt' must be a string (≤ {ROSTER_PROMPT_MAX_CHARS} chars)"
                )
            if not raw_tf.strip():
                raise ProtocolError("BAD_REQUEST", "'transform_prompt' must not be empty")
            transform_prompt_val = raw_tf

        fusion_val: bool | None = None
        if has_fusion:
            raw_fusion = payload["fusion"]
            if not isinstance(raw_fusion, bool):
                raise ProtocolError("BAD_REQUEST", "'fusion' must be a boolean")
            fusion_val = raw_fusion

        resolved_ref: str | None = None
        if ref_val is not None:
            trimmed = ref_val.strip()
            resolved_ref = await asyncio.to_thread(resolve_character_ref, self.app.awd, trimmed) if trimmed else ""

        def _update(members: dict[str, Any]) -> dict[str, Any]:
            card = members.get(key)
            if not isinstance(card, dict):
                raise ProtocolError("NOT_FOUND", f"roster member '{key}' not found")

            base = card.get("base_appearance")
            if not isinstance(base, dict):
                base = {
                    "prompt": str(card.get("prompt") or ""),
                    "ref": str(card.get("ref") or ""),
                }
                card["base_appearance"] = base
            else:
                base.setdefault("prompt", str(card.get("prompt") or ""))
                base.setdefault("ref", str(card.get("ref") or ""))

            tf = card.get("transformed_appearance")
            is_transformed = card.get("form_state") == "transformed" and isinstance(tf, dict)

            if transform_prompt_val is not None and not is_transformed:
                if not (has_ref or has_prompt or has_fusion):
                    raise ProtocolError("BAD_REQUEST", "member is not transformed")

            if resolved_ref is not None:
                base["ref"] = resolved_ref
                card["ref"] = resolved_ref
                if is_transformed and isinstance(tf, dict):
                    tf["ref"] = resolved_ref

            if prompt_val is not None:
                clean_prompt = prompt_val.strip()
                base["prompt"] = clean_prompt
                outfit = str(card.get("outfit") or "").strip()
                if outfit and clean_prompt != outfit and not clean_prompt.endswith("，" + outfit):
                    card.pop("outfit", None)
                if not is_transformed:
                    card["prompt"] = clean_prompt

            if transform_prompt_val is not None and is_transformed and isinstance(tf, dict):
                clean_tf = transform_prompt_val.strip()
                effective_ref = (
                    resolved_ref
                    if resolved_ref is not None
                    else str(tf.get("ref") or base.get("ref") or card.get("ref") or "")
                )
                duration_meta = {
                    k: tf[k]
                    for k in (
                        "duration_turns",
                        "remaining_turns",
                        "created_turn",
                        "expire_turn",
                        "resumed_turn",
                        "created_round",
                        "last_tick_key",
                        "permanent",
                    )
                    if k in tf
                }
                card["transformed_appearance"] = {
                    **duration_meta,
                    "prompt": clean_tf,
                    "ref": effective_ref,
                    "rendered": True,
                }
                card["prompt"] = clean_tf

            if fusion_val is not None:
                if fusion_val:
                    card["fusion"] = True
                else:
                    card.pop("fusion", None)

            return dict(card)

        updated_card = await self._mutate_roster_and_refresh(session_id, "roster.update", _update)
        return {"session_id": session_id, "key": key, "member": updated_card}

    async def handle_roster_delete(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`roster.delete{session_id, key}` -> remove a member from `game/roster.json`."""
        session_id = require_session_id(payload)
        key = require_str(payload, "key", max_len=ROSTER_KEY_MAX_CHARS)
        if "\x00" in key:
            raise ProtocolError("BAD_REQUEST", "'key' must not contain NUL bytes")

        def _delete(members: dict[str, Any]) -> dict[str, Any]:
            if key not in members:
                raise ProtocolError("NOT_FOUND", f"roster member '{key}' not found")
            removed = members.pop(key)
            return dict(removed) if isinstance(removed, dict) else {"name": key}

        removed_card = await self._mutate_roster_and_refresh(session_id, "roster.delete", _delete)
        raw_name = str(removed_card.get("name") or "").strip() or key
        safe_label = _clip_one_line(_sanitize_event_label(raw_name).replace(";", ","), ROSTER_KEY_MAX_CHARS)
        await asyncio.to_thread(
            self.db.append_pending_session_event,
            session_id,
            {"kind": "roster.delete", "summary": f"roster.delete: removed {safe_label}", "ts": time.time()},
        )
        return {"ok": True, "session_id": session_id, "key": key, "deleted": True}

    async def handle_party_update(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`party.update{session_id, action, member, ...}` -> update `game/party.json`.

        `action: "dismiss"` removes an off-field (`reserve` / `support`) member outside combat, selling their
        equipped gear on the spot; the result then carries `sold_items` / `gold_gained` / `gold_total`.
        `action: "equip_edit"` delegates to `gm.py party equip-edit --stdin` to edit one equipped slot at 0 gold.
        """
        session_id = require_session_id(payload)
        action = require_str(payload, "action", max_len=16)
        if action not in PARTY_ACTIONS:
            raise ProtocolError("BAD_REQUEST", "'action' must be 'deploy', 'bench', 'swap', 'dismiss', or 'equip_edit'")

        member = require_str(payload, "member", max_len=PARTY_KEY_MAX_CHARS)
        if "\x00" in member:
            raise ProtocolError("BAD_REQUEST", "'member' must not contain NUL bytes")

        replace_member: str | None = None
        if action == "swap":
            replace_member = require_str(payload, "replace_member", max_len=PARTY_KEY_MAX_CHARS)
            if "\x00" in replace_member:
                raise ProtocolError("BAD_REQUEST", "'replace_member' must not contain NUL bytes")
            if replace_member == member:
                raise ProtocolError("BAD_REQUEST", "'member' and 'replace_member' must differ")
        elif "replace_member" in payload and payload["replace_member"] is not None:
            raise ProtocolError("BAD_REQUEST", "'replace_member' is only valid when action is 'swap'")

        raw_to_role = payload.get("to_role")
        if action == "equip_edit" and raw_to_role is not None:
            raise ProtocolError("BAD_REQUEST", "'to_role' is not valid when action is 'equip_edit'")
        if raw_to_role is None:
            to_role = "reserve"
        elif isinstance(raw_to_role, str) and raw_to_role in ("reserve", "support"):
            to_role = raw_to_role
        else:
            raise ProtocolError("BAD_REQUEST", "'to_role' must be 'reserve' or 'support'")

        slot: str | None = None
        equip_stdin: str | None = None
        if action == "equip_edit":
            slot = require_str(payload, "slot", max_len=24)
            if slot not in SHOP_SLOTS:
                raise ProtocolError("BAD_REQUEST", "'slot' must be 'weapon', 'armor', or 'accessory'")
            raw_equip = payload.get("equip")
            if not isinstance(raw_equip, dict):
                raise ProtocolError("BAD_REQUEST", "'equip' must be an object")
            _validate_equip_json_shape(raw_equip)
            try:
                equip_stdin = json.dumps(
                    {"member": member, "slot": slot, "equip": raw_equip},
                    ensure_ascii=False,
                    allow_nan=False,
                )
                equip_bytes = equip_stdin.encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise ProtocolError("BAD_REQUEST", f"'equip' must be JSON-serializable: {exc}") from exc
            if len(equip_bytes) > PARTY_EQUIP_MAX_BYTES:
                raise ProtocolError("BAD_REQUEST", "'equip' payload is too large")
        else:
            if "slot" in payload and payload["slot"] is not None:
                raise ProtocolError("BAD_REQUEST", "'slot' is only valid when action is 'equip_edit'")
            if "equip" in payload and payload["equip"] is not None:
                raise ProtocolError("BAD_REQUEST", "'equip' is only valid when action is 'equip_edit'")

        session = await self._require_writable_game_session(session_id)
        staging = os.path.join(self.app.sessions_dir, session.workspace_name)
        game_dir = os.path.join(staging, "game")
        party_path = os.path.join(game_dir, "party.json")
        lock_path = os.path.join(game_dir, ".gm.lock")
        gm_py = os.path.join(self.app.awd, "skills", "gm", "gm.py")

        def _precheck() -> tuple[bool, str | None, dict[str, Any]]:
            if os.path.islink(staging) or not realpath_within(self.app.sessions_dir, staging):
                raise ProtocolError("BAD_REQUEST", "invalid session staging path")
            if os.path.islink(game_dir) or not realpath_within(staging, game_dir):
                raise ProtocolError("NOT_FOUND", "party.json not found")
            if os.path.islink(lock_path) or not realpath_within(staging, lock_path):
                raise ProtocolError("BAD_REQUEST", "invalid lock path")
            data = _read_validated_party_json(staging, party_path)
            members: dict[str, Any] = data["members"]
            if not isinstance(members.get(member), dict):
                raise ProtocolError("NOT_FOUND", f"party member '{member}' not found")
            if replace_member is not None and not isinstance(members.get(replace_member), dict):
                raise ProtocolError("NOT_FOUND", f"party member '{replace_member}' not found")
            if action == "dismiss":
                _check_party_dismissible(staging, data, member)
            has_gm_script = not os.path.islink(gm_py) and os.path.isfile(gm_py) and realpath_within(self.app.awd, gm_py)
            if action == "equip_edit":
                if str(members[member].get("role") or "").lower() == "narrator":
                    raise ProtocolError("BAD_REQUEST", f"cannot edit equipment of narrator '{member}'")
                if not has_gm_script:
                    raise ProtocolError("BAD_REQUEST", "equipment editing requires gm skill")
            before_roles = {str(k): v.get("role") for k, v in members.items() if isinstance(v, dict)}
            awd_dir = self.app.awd if os.path.isdir(self.app.awd) else None
            return has_gm_script, awd_dir, before_roles

        has_gm, awd_cwd, before_roles = await asyncio.to_thread(_precheck)
        sale: dict[str, Any] = {}
        receipt: dict[str, Any] = {}
        if has_gm:
            receipt = await _run_party_gm_command(
                self.app.awd,
                awd_cwd,
                gm_py,
                staging,
                action,
                member,
                replace_member,
                to_role,
                stdin_text=equip_stdin,
            )
            updated_data = await asyncio.to_thread(_read_validated_party_json, staging, party_path)
            if action == "dismiss":
                sale = _normalize_party_sale(receipt)
        else:
            updated_data, sale = await asyncio.to_thread(
                _apply_party_update_fallback,
                staging,
                party_path,
                lock_path,
                action,
                member,
                replace_member,
                to_role,
            )

        await self._scan_session_state(session_id)
        members = updated_data["members"]
        after_roles = {str(k): v.get("role") for k, v in members.items() if isinstance(v, dict)}
        if action == "equip_edit":
            safe_member = _clip_one_line(_sanitize_event_label(member).replace(";", ","), 60)
            eq_out = receipt.get("equipped") if isinstance(receipt.get("equipped"), dict) else {}
            eq_name = _clip_one_line(_sanitize_event_label(str(eq_out.get("name") or "")).replace(";", ","), 60)
            summary = (
                f"party.update: edited {safe_member} {slot}「{eq_name}」 "
                "(already saved in party.json/45-party.md, do NOT re-run party equip or charge gold, "
                "reflect updated fx/effects in narration)"
            )
            await asyncio.to_thread(
                self.db.append_pending_session_event,
                session_id,
                {"kind": "party.update", "summary": summary, "ts": time.time()},
            )
        elif before_roles != after_roles:
            safe_member = _sanitize_event_label(member)
            if action == "swap":
                safe_replace = _sanitize_event_label(replace_member or "")
                summary = f"party.update: swapped {safe_member} (active) in for {safe_replace} ({to_role})"
            elif action == "deploy":
                summary = f"party.update: deployed {safe_member} (active)"
            elif action == "dismiss":
                summary = _party_dismiss_summary(safe_member, sale)
            else:
                summary = f"party.update: benched {safe_member} ({to_role})"
            await asyncio.to_thread(
                self.db.append_pending_session_event,
                session_id,
                {"kind": "party.update", "summary": summary, "ts": time.time()},
            )
        active_party = [
            str(k) for k, v in members.items() if isinstance(v, dict) and v.get("role") in PARTY_COMBAT_ROLES
        ]
        reserve_party = [str(k) for k, v in members.items() if isinstance(v, dict) and v.get("role") == "reserve"]
        support_party = [str(k) for k, v in members.items() if isinstance(v, dict) and v.get("role") == "support"]
        result: dict[str, Any] = {
            "ok": True,
            "session_id": session_id,
            "action": action,
            "member": member,
            "members": members,
            "active_party": active_party,
            "reserve_party": reserve_party,
            "support_party": support_party,
        }
        if action == "dismiss":
            result.update({k: v for k, v in sale.items() if k != "note"})
        elif action == "equip_edit":
            result["slot"] = slot
            if isinstance(receipt.get("equipped"), dict):
                result["equipped"] = receipt["equipped"]
            notice = str(receipt.get("notice") or "").strip()
            if notice:
                result["notice"] = notice
        return result

    async def handle_shop_action(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`shop.action{session_id, action, ...}` -> delegate TRPG shop actions to `<awd>/skills/gm/gm.py shop`."""
        session_id = require_session_id(payload)
        action = require_str(payload, "action", max_len=24)
        if action not in SHOP_ACTIONS:
            raise ProtocolError("BAD_REQUEST", f"'action' must be one of {', '.join(SHOP_ACTIONS)}")

        def _opt_str(field: str, max_len: int) -> str:
            raw = payload.get(field)
            if raw is None:
                return ""
            if not isinstance(raw, str) or "\x00" in raw or len(raw) > max_len:
                raise ProtocolError("BAD_REQUEST", f"'{field}' must be a string (≤ {max_len} chars)")
            return raw.strip()

        def _resolve_shop_paths(workspace_name: str, need_gm: bool) -> tuple[str, str, str | None]:
            st = os.path.join(self.app.sessions_dir, workspace_name)
            if os.path.islink(st) or not realpath_within(self.app.sessions_dir, st):
                raise ProtocolError("BAD_REQUEST", "invalid session staging path")
            gm_path = os.path.join(self.app.awd, "skills", "gm", "gm.py")
            if need_gm and (
                os.path.islink(gm_path)
                or not os.path.isfile(gm_path)
                or not realpath_within(self.app.awd, gm_path)
            ):
                raise ProtocolError("NOT_FOUND", "shop engine unavailable in current workspace")
            cwd = self.app.awd if os.path.isdir(self.app.awd) else None
            return st, gm_path, cwd

        if action == "show":
            is_foreign_ro = False
            try:
                session = await self._require_writable_game_session(session_id)
            except ProtocolError as exc:
                if exc.code == "BAD_REQUEST" and "read-only" in exc.message:
                    session = await self._get_session(session_id)
                    is_foreign_ro = True
                else:
                    raise
            staging, gm_py, awd_cwd = await asyncio.to_thread(
                _resolve_shop_paths, session.workspace_name, not is_foreign_ro
            )
            # Foreign read-only sessions: serve shop snapshot directly without spawning gm.py write hooks.
            if is_foreign_ro:
                def _read_ro_shop() -> dict[str, Any]:
                    def _load(rel: str) -> dict[str, Any]:
                        p = os.path.join(staging, rel)
                        if os.path.islink(p) or not os.path.isfile(p) or not realpath_within(staging, p):
                            return {}
                        try:
                            with open(p, encoding="utf-8") as fh:
                                data = json.load(fh)
                            return data if isinstance(data, dict) else {}
                        except (OSError, ValueError):
                            return {}

                    sdata = _load("game/shop.json")
                    ldata = _load("game/ledger.json")
                    pdata = _load("game/party.json")
                    g_val = (
                        (ldata.get("global") or {}).get("gold")
                        if isinstance(ldata.get("global"), dict)
                        else None
                    )
                    if not isinstance(g_val, int):
                        g_val = pdata.get("gold") if isinstance(pdata.get("gold"), int) else 0
                    return {
                        "ok": True,
                        "session_id": session_id,
                        "action": "show",
                        "shop": sdata,
                        "gold": max(0, int(g_val)),
                    }

                return await asyncio.to_thread(_read_ro_shop)
        else:
            session = await self._require_writable_game_session(session_id)
            staging, gm_py, awd_cwd = await asyncio.to_thread(_resolve_shop_paths, session.workspace_name, True)

        argv: list[str] = [
            sys.executable,
            gm_py,
            "--staging-dir",
            staging,
            "--games-dir",
            os.path.join(self.app.awd, "games"),
            "shop",
        ]
        stdin_text: str | None = None
        timeout_secs = SHOP_FAST_TIMEOUT_SECONDS

        if action == "show":
            argv.append("show")
        elif action == "restock":
            timeout_secs = SHOP_GM_TIMEOUT_SECONDS
            actor = _opt_str("actor", PARTY_KEY_MAX_CHARS)
            vibe = _opt_str("vibe", 24) or "random"
            if vibe not in SHOP_VIBES:
                raise ProtocolError("BAD_REQUEST", f"'vibe' must be one of {', '.join(SHOP_VIBES)}")
            wish = _opt_str("wish", SHOP_TEXT_MAX_CHARS)
            mode = _opt_str("mode", 16) or "ai"
            if mode not in SHOP_MODES:
                raise ProtocolError("BAD_REQUEST", "'mode' must be 'ai' or 'local'")
            raw_mys = payload.get("include_mystery", True)
            if not isinstance(raw_mys, bool):
                raise ProtocolError("BAD_REQUEST", "'include_mystery' must be a boolean")
            argv.extend(["restock", f"--vibe={vibe}", f"--mode={mode}"])
            if actor:
                argv.append(f"--actor={actor}")
            if wish:
                argv.append(f"--wish={wish}")
            if not raw_mys:
                argv.append("--no-mystery")
        elif action == "twist":
            timeout_secs = SHOP_GM_TIMEOUT_SECONDS
            item_id = _opt_str("item_id", SHOP_ITEM_ID_MAX_CHARS)
            if not item_id:
                raise ProtocolError("BAD_REQUEST", "'item_id' is required")
            wish = _opt_str("wish", SHOP_TEXT_MAX_CHARS)
            direction = _opt_str("direction", 24) or "wilder"
            if direction not in SHOP_DIRECTIONS:
                raise ProtocolError("BAD_REQUEST", f"'direction' must be one of {', '.join(SHOP_DIRECTIONS)}")
            mode = _opt_str("mode", 16) or "ai"
            if mode not in SHOP_MODES:
                raise ProtocolError("BAD_REQUEST", "'mode' must be 'ai' or 'local'")
            argv.extend(["twist", f"--direction={direction}", f"--mode={mode}"])
            if wish:
                argv.append(f"--wish={wish}")
            argv.extend(["--", item_id])
        elif action == "reveal":
            item_id = _opt_str("item_id", SHOP_ITEM_ID_MAX_CHARS)
            if not item_id:
                raise ProtocolError("BAD_REQUEST", "'item_id' is required")
            argv.extend(["reveal", "--", item_id])
        elif action == "idea":
            timeout_secs = SHOP_GM_TIMEOUT_SECONDS
            actor = _opt_str("actor", PARTY_KEY_MAX_CHARS)
            slot = _opt_str("slot", 24) or "weapon"
            if slot not in SHOP_SLOTS:
                raise ProtocolError("BAD_REQUEST", f"'slot' must be one of {', '.join(SHOP_SLOTS)}")
            seed = _opt_str("seed", 80)
            vibe = _opt_str("vibe", 24) or "random"
            if vibe not in SHOP_VIBES:
                raise ProtocolError("BAD_REQUEST", f"'vibe' must be one of {', '.join(SHOP_VIBES)}")
            mode = _opt_str("mode", 16) or "ai"
            if mode not in SHOP_MODES:
                raise ProtocolError("BAD_REQUEST", "'mode' must be 'ai' or 'local'")
            argv.extend(["idea", f"--slot={slot}", f"--vibe={vibe}", f"--mode={mode}"])
            if actor:
                argv.append(f"--actor={actor}")
            if seed:
                argv.append(f"--seed={seed}")
        elif action == "evolve_preview":
            timeout_secs = SHOP_GM_TIMEOUT_SECONDS
            actor = _opt_str("actor", PARTY_KEY_MAX_CHARS)
            slot = _opt_str("slot", 24)
            if not actor:
                raise ProtocolError("BAD_REQUEST", "'actor' is required")
            if slot not in SHOP_SLOTS:
                raise ProtocolError("BAD_REQUEST", f"'slot' must be one of {', '.join(SHOP_SLOTS)}")
            wish = _opt_str("wish", SHOP_TEXT_MAX_CHARS)
            avoid = _opt_str("avoid", SHOP_NOTE_MAX_CHARS)
            mode = _opt_str("mode", 16) or "ai"
            if mode not in SHOP_MODES:
                raise ProtocolError("BAD_REQUEST", "'mode' must be 'ai' or 'local'")
            argv.extend(["evolve-preview", f"--actor={actor}", f"--slot={slot}", f"--mode={mode}"])
            if wish:
                argv.append(f"--wish={wish}")
            if avoid:
                argv.append(f"--avoid={avoid}")
        else:  # checkout
            raw_items = payload.get("items")
            if not isinstance(raw_items, list) or not raw_items or len(raw_items) > SHOP_CART_MAX_ITEMS:
                raise ProtocolError("BAD_REQUEST", f"'items' must be a list of 1..{SHOP_CART_MAX_ITEMS} entries")
            if any(not isinstance(it, dict) for it in raw_items):
                raise ProtocolError("BAD_REQUEST", "each cart item must be an object")
            note = _opt_str("note", SHOP_NOTE_MAX_CHARS)
            argv.extend(["checkout", "--stdin"])
            stdin_text = json.dumps({"items": raw_items, "note": note}, ensure_ascii=False)

        env = os.environ.copy()
        env["GM_DIRECTOR"] = "0"
        env.pop("USER_TURN", None)
        rc, parsed, err_msg = await _exec_gm_subprocess(
            argv,
            awd_cwd=awd_cwd,
            env=env,
            timeout_secs=timeout_secs,
            label=f"shop {action}",
            stdin_text=stdin_text,
        )
        if rc != 0:
            raise ProtocolError("BAD_REQUEST", err_msg)

        receipt = parsed if isinstance(parsed, dict) else {}
        if action in ("restock", "twist", "reveal", "checkout"):
            await self._scan_session_state(session_id)

        if action == "checkout":
            summary_raw = str(receipt.get("summary") or "").strip()
            safe_summary = _clip_one_line(_sanitize_event_label(summary_raw).replace(";", ","), 1400)
            event_summary = (
                f"shop.checkout: {safe_summary} "
                "(already equipped & paid in party.json/ledger.json; do NOT re-run party equip/item add "
                "or re-charge gold; honor every custom_req in narration & visuals)"
            )
            await asyncio.to_thread(
                self.db.append_pending_session_event,
                session_id,
                {"kind": "shop.checkout", "summary": event_summary, "ts": time.time()},
            )

        return {
            "ok": True,
            "session_id": session_id,
            "action": action,
            **{k: v for k, v in receipt.items() if k not in ("ok", "session_id", "action")},
        }

    async def handle_rules_update(self, ctx: RequestContext, payload: dict[str, Any]) -> dict[str, Any]:
        """`rules.update{session_id, action, rule_id?, text?, scope?, reason?, pinned?, force_revive?}`."""
        session_id = require_session_id(payload)
        action = require_str(payload, "action", max_len=16)
        if action not in RULES_ACTIONS:
            raise ProtocolError("BAD_REQUEST", "'action' must be 'add', 'update', 'retire', 'revive', or 'pin'")

        rule_id: str | None = None
        has_rule_id = "rule_id" in payload and payload["rule_id"] is not None
        if action == "add":
            if has_rule_id:
                raise ProtocolError("BAD_REQUEST", "'rule_id' is not valid when action is 'add'")
        else:
            if not has_rule_id:
                raise ProtocolError("BAD_REQUEST", f"'rule_id' is required when action is '{action}'")
            raw_id = payload["rule_id"]
            if (
                not isinstance(raw_id, str)
                or "\x00" in raw_id
                or len(raw_id) > 32
                or not RULE_ID_RE.fullmatch(raw_id.strip())
            ):
                raise ProtocolError("BAD_REQUEST", "invalid 'rule_id'")
            norm_id = raw_id.strip().upper()
            rule_id = norm_id if norm_id.startswith("R") else f"R{norm_id}"

        has_text = "text" in payload and payload["text"] is not None
        clean_text: str | None = None
        if action in ("retire", "pin"):
            if has_text:
                raise ProtocolError("BAD_REQUEST", f"'text' is not valid when action is '{action}'")
        elif action in ("add", "update") or has_text:
            raw_text = payload.get("text")
            if not isinstance(raw_text, str) or "\x00" in raw_text or len(raw_text) > 4096:
                raise ProtocolError("BAD_REQUEST", "'text' must be a non-empty string")
            stripped = raw_text.strip()
            if not stripped:
                raise ProtocolError("BAD_REQUEST", "'text' must not be empty")
            if len(stripped.encode("utf-8")) > RULE_TEXT_MAX_BYTES:
                raise ProtocolError("VALIDATION_ERROR", f"rule text exceeds {RULE_TEXT_MAX_BYTES} UTF-8 bytes")
            clean_text = stripped

        scope: str | None = "global" if action == "add" else None
        if "scope" in payload and payload["scope"] is not None:
            raw_scope = payload["scope"]
            if not isinstance(raw_scope, str) or not RULE_SCOPE_RPC_RE.fullmatch(raw_scope):
                raise ProtocolError("BAD_REQUEST", "invalid 'scope'")
            scope = raw_scope

        reason: str | None = None
        if "reason" in payload and payload["reason"] is not None:
            if action != "retire":
                raise ProtocolError("BAD_REQUEST", "'reason' is only valid when action is 'retire'")
            raw_reason = payload["reason"]
            if not isinstance(raw_reason, str) or "\x00" in raw_reason or len(raw_reason) > RULE_REASON_MAX_CHARS:
                raise ProtocolError("BAD_REQUEST", f"'reason' must be a string (≤ {RULE_REASON_MAX_CHARS} chars)")
            reason = raw_reason.strip()

        pinned: bool | None = None
        if "pinned" in payload and payload["pinned"] is not None:
            if action != "pin":
                raise ProtocolError("BAD_REQUEST", "'pinned' is only valid when action is 'pin'")
            if not isinstance(payload["pinned"], bool):
                raise ProtocolError("BAD_REQUEST", "'pinned' must be a boolean")
            pinned = payload["pinned"]

        force_revive = False
        if "force_revive" in payload and payload["force_revive"] is not None:
            if not isinstance(payload["force_revive"], bool):
                raise ProtocolError("BAD_REQUEST", "'force_revive' must be a boolean")
            if payload["force_revive"] and action not in ("add", "update"):
                raise ProtocolError("BAD_REQUEST", "'force_revive' is only valid when action is 'add' or 'update'")
            force_revive = payload["force_revive"]

        session = await self._require_writable_game_session(session_id)
        staging = os.path.join(self.app.sessions_dir, session.workspace_name)

        def _apply() -> dict[str, Any]:
            if os.path.islink(staging) or not realpath_within(self.app.sessions_dir, staging):
                raise RuleStoreError("BAD_REQUEST", "invalid session staging path")
            return mutate_rules(
                staging,
                action=action,
                rule_id=rule_id,
                text=clean_text,
                scope=scope,
                reason=reason,
                pinned=pinned,
                force_revive=force_revive,
                allow_instance_hash=False,
                require_visible_scope=False,
            )

        try:
            mut = await asyncio.to_thread(_apply)
        except RuleStoreError as e:
            raise ProtocolError(e.code, e.message, details=e.details) from e

        target_rule = mut["rule"]
        is_duplicate = bool(mut["duplicate"])
        is_revived = bool(mut["revived"])
        is_already_active = bool(mut["already_active"])
        pin_changed = bool(mut["pin_changed"])
        similar_tombstone = mut["similar_tombstone"]

        await self._scan_session_state(session_id)

        should_enqueue = not is_duplicate and not is_already_active and (action != "pin" or pin_changed)
        if should_enqueue:
            summary = _format_rules_event_summary(action, target_rule, revived=is_revived)
            await asyncio.to_thread(
                self.db.append_pending_session_event,
                session_id,
                {"kind": "rules.update", "summary": summary, "ts": time.time()},
            )

        all_rules = [dict(r) for r in mut["rules"] if isinstance(r, dict)]
        counter = max(0, _party_int(mut.get("counter", len(all_rules))))
        result: dict[str, Any] = {
            "ok": True,
            "session_id": session_id,
            "action": action,
            "rule": dict(target_rule),
            "rules": all_rules,
            "counter": counter,
        }
        if is_duplicate:
            result["duplicate"] = True
        if is_revived:
            result["revived"] = True
        if is_already_active:
            result["already_active"] = True
        if similar_tombstone is not None:
            result["similar_tombstone"] = similar_tombstone
        return result


@contextlib.contextmanager
def _with_gm_lock(lock_path: str) -> Iterator[None]:
    """Acquire an exclusive `fcntl.flock` on `<staging>/game/.gm.lock` (run on worker threads only)."""
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(lock_path, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _clip_one_line(text: Any, limit: int) -> str:
    """Collapse whitespace/newlines to single spaces and clip `text` to `limit` characters."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _escape_roster_cell(value: Any) -> str:
    """Escape a value for safe display inside a single Markdown table cell."""
    if value is None:
        return "-"
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text:
        return "-"
    return text.replace("|", r"\|")


def _render_roster_markdown(members: dict[str, Any]) -> str:
    """Render `context/60-roster.md` matching `gm/roster.py`'s 5-column table (≤ 40 lines, ≤ 5500 chars)."""
    fm_lines = ["---", "memory_policy: real_facts_only", "---"]
    header = [
        "# 登场角色与形象设定 (Roster)",
        (
            "- **生图说明**: 用 `ai-image` 生图时，直接将下表中的「参考图绑定 (Ref)」全名与"
            "「当前形象与设定 Prompt」写进 `--prompt`，并把入画真人 Ref 全名传给 "
            '`--cast "<Ref1>,<Ref2>"` 即可（对于「像 XX 的 YY」复合形象角色，'
            '须通过 `--ref "<XX>"` 绑定 `<XX>` 参考图并在 Prompt 中写明具有 `<XX>` '
            "本人五官/发型特征与 `<YY>` 的身体形态/物种/角色神态；"
            "若画面中仅有「像 XX 的 YY」融合角色出场而独立真人 `<Ref>` 本人未出场，"
            "须在 `--prompt` 中显式注明 "
            "`(IMPORTANT: the reference photo of <Ref> is used strictly for the facial/hairstyle "
            "features on the <YY> character(s); do NOT draw a standalone human <Ref> in this scene)`）。"
        ),
        "| 角色名称 (Name) | 参考图绑定 (Ref) | 形态 | 当前形象与设定 Prompt | 基础外表 |",
        "|---|---|---|---|---|",
    ]
    rows: list[tuple[str, str]] = []
    for mkey, m in members.items():
        if not isinstance(m, dict):
            continue
        disp_raw = str(m.get("name") or mkey)
        disp_name = _escape_roster_cell(disp_raw)
        base_obj = m.get("base_appearance") if isinstance(m.get("base_appearance"), dict) else {}
        tf_obj = m.get("transformed_appearance") if isinstance(m.get("transformed_appearance"), dict) else None
        is_tf = m.get("form_state") == "transformed" and tf_obj is not None
        ref_str = _escape_roster_cell(m.get("ref") or base_obj.get("ref") or "-")
        form = "🔮已变身" if is_tf else "基础形态"
        base_prompt = str(base_obj.get("prompt") or ("" if is_tf else m.get("prompt") or "")).strip()
        if is_tf and tf_obj is not None:
            active_prompt = str(m.get("prompt") or tf_obj.get("prompt") or "").strip()
        else:
            active_prompt = str(m.get("prompt") if "prompt" in m else base_prompt).strip()
        tf_suffix = next((sfx for sfx in ("（生图用 ", "（保留 ") if sfx in active_prompt), "")
        if is_tf and tf_suffix and active_prompt.endswith("）"):
            head_tf, sep_tf, tail_tf = active_prompt.rpartition(tf_suffix)
            keep_suffix = f"{sep_tf}{tail_tf}"
            clipped_head = _clip_one_line(head_tf, max(40, ROSTER_MD_PROMPT_CELL_CHARS - len(keep_suffix)))
            prompt_str = _escape_roster_cell(f"{clipped_head}{keep_suffix}")
        else:
            prompt_str = _escape_roster_cell(_clip_one_line(active_prompt, ROSTER_MD_PROMPT_CELL_CHARS) or "-")
        base_str = (
            _escape_roster_cell(_clip_one_line(base_prompt, ROSTER_MD_BASE_CELL_CHARS) or "-") if is_tf else "（同左）"
        )
        rows.append((disp_raw, f"| {disp_name} | {ref_str} | {form} | {prompt_str} | {base_str} |"))

    if not rows:
        all_lines = [*fm_lines, *header, "| - | - | - | （暂无登记角色） | - |"]
        return "\n".join(all_lines) + "\n"

    full_lines = [*fm_lines, *header, *(r for _, r in rows)]
    if len(full_lines) <= ROSTER_MD_MAX_LINES and len("\n".join(full_lines)) + 1 <= ROSTER_MD_MAX_CHARS:
        return "\n".join(full_lines) + "\n"

    kept_rows: list[str] = []
    for idx, (_name, row) in enumerate(rows):
        omitted = [n for n, _ in rows[idx + 1 :]]
        footer = f"（另有 {len(omitted)} 人未列出：{_clip_one_line('、'.join(omitted), 80)}）" if omitted else ""
        candidate = [*fm_lines, *header, *kept_rows, row, *([footer] if footer else [])]
        if len(candidate) <= ROSTER_MD_MAX_LINES and len("\n".join(candidate)) + 1 <= ROSTER_MD_MAX_CHARS:
            kept_rows.append(row)
        else:
            break
    omitted_names = [n for n, _ in rows[len(kept_rows) :]]
    footer = f"（另有 {len(omitted_names)} 人未列出：{_clip_one_line('、'.join(omitted_names), 80)}）"
    all_lines = [*fm_lines, *header, *kept_rows, footer]
    return "\n".join(all_lines) + "\n"


def _read_validated_party_json(staging: str, party_path: str) -> dict[str, Any]:
    """Load and validate `<staging>/game/party.json`, rejecting symlinks, oversize files, or bad schemas."""
    if os.path.islink(party_path) or not realpath_within(staging, party_path) or not os.path.isfile(party_path):
        raise ProtocolError("NOT_FOUND", "party.json not found")
    try:
        if os.path.getsize(party_path) > PARTY_JSON_MAX_BYTES:
            raise ProtocolError("BAD_REQUEST", "party.json too large")
        with open(party_path, encoding="utf-8") as f:
            data = json.load(f)
    except ProtocolError:
        raise
    except (OSError, ValueError) as e:
        raise ProtocolError("BAD_REQUEST", "invalid party.json") from e
    if not isinstance(data, dict) or not isinstance(data.get("members"), dict):
        raise ProtocolError("BAD_REQUEST", "invalid party.json structure")
    return data


async def _exec_gm_subprocess(
    argv: list[str],
    *,
    awd_cwd: str | None,
    env: dict[str, str],
    timeout_secs: float,
    label: str,
    stdin_text: str | None = None,
) -> tuple[int, dict[str, Any] | None, str]:
    """Execute `<awd>/skills/gm/gm.py` without shell interpolation and return `(rc, parsed_json, err_msg)`."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=awd_cwd,
        env=env,
    )
    try:
        stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
        stdout, stderr = await asyncio.wait_for(proc.communicate(input=stdin_bytes), timeout=timeout_secs)
    except TimeoutError as e:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        raise ProtocolError("INTERNAL", f"{label} timed out") from e

    out_text = (stdout or b"").decode("utf-8", errors="replace").strip()
    parsed: dict[str, Any] | None = None
    if out_text:
        try:
            raw = json.loads(out_text)
            if isinstance(raw, dict):
                parsed = raw
        except ValueError:
            parsed = None

    err_msg = ""
    if proc.returncode != 0:
        if parsed and isinstance(parsed.get("error"), str):
            err_msg = parsed["error"].strip()
        if not err_msg:
            err_lines = (stderr or b"").decode("utf-8", errors="replace").strip().splitlines()
            err_msg = " ".join(err_lines[-3:]).strip() or f"{label} failed (exit {proc.returncode})"
    return int(proc.returncode or 0), parsed, err_msg


def _write_roster_markdown_fallback(staging: str, fallback_members: dict[str, Any]) -> None:
    """Write `context/60-roster.md` via `_render_roster_markdown` under `.gm.lock` after a gm.py fallback."""
    game_dir = os.path.join(staging, "game")
    roster_path = os.path.join(game_dir, "roster.json")
    lock_path = os.path.join(game_dir, ".gm.lock")
    ctx_dir = os.path.join(staging, "context")
    roster_md_path = os.path.join(ctx_dir, "60-roster.md")
    if os.path.islink(lock_path) or not realpath_within(staging, lock_path):
        raise ProtocolError("BAD_REQUEST", "invalid lock path")
    with _with_gm_lock(lock_path):
        members = fallback_members
        if not os.path.islink(roster_path) and realpath_within(staging, roster_path) and os.path.isfile(roster_path):
            try:
                if os.path.getsize(roster_path) <= ROSTER_JSON_MAX_BYTES:
                    with open(roster_path, encoding="utf-8") as f:
                        latest = json.load(f)
                    if isinstance(latest, dict) and isinstance(latest.get("members"), dict):
                        members = latest["members"]
            except (OSError, ValueError):
                pass
        os.makedirs(ctx_dir, exist_ok=True)
        if os.path.islink(ctx_dir) or not realpath_within(staging, ctx_dir):
            raise ProtocolError("BAD_REQUEST", "invalid context directory")
        if os.path.islink(roster_md_path) or not realpath_within(staging, roster_md_path):
            raise ProtocolError("BAD_REQUEST", "invalid roster context path")
        atomic_write_text(roster_md_path, _render_roster_markdown(members))


async def _run_roster_gm_render(
    awd: str,
    awd_cwd: str | None,
    gm_py: str,
    staging: str,
) -> tuple[bool, int | None, str]:
    """Delegate `roster.update` context refresh to `<awd>/skills/gm/gm.py roster render`.

    Returns `(ok, returncode, err_msg)` without raising on subprocess failures or timeouts so the caller
    can log and fall back to `_render_roster_markdown` cleanly.
    """
    argv: list[str] = [
        sys.executable,
        gm_py,
        "--staging-dir",
        staging,
        "--games-dir",
        os.path.join(awd, "games"),
        "roster",
        "render",
    ]
    env = os.environ.copy()
    env["GM_DIRECTOR"] = "0"
    env.pop("USER_TURN", None)
    try:
        rc, parsed, err_msg = await _exec_gm_subprocess(
            argv,
            awd_cwd=awd_cwd,
            env=env,
            timeout_secs=ROSTER_GM_TIMEOUT_SECONDS,
            label="roster render",
        )
    except (ProtocolError, OSError) as exc:
        return False, None, str(exc)
    if rc != 0:
        return False, rc, err_msg
    if parsed is not None and parsed.get("ok") is False:
        return False, rc, str(parsed.get("error") or "roster render returned ok=false")
    return True, rc, ""


def _validate_equip_json_shape(value: Any, *, max_depth: int = 8, max_nodes: int = 256) -> None:
    """Iteratively reject NUL bytes, excessive nesting, or huge node counts in `equip` payloads."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise ProtocolError("BAD_REQUEST", "'equip' payload is too deeply nested")
        nodes += 1
        if nodes > max_nodes:
            raise ProtocolError("BAD_REQUEST", "'equip' payload has too many entries")
        if isinstance(cur, str):
            if "\x00" in cur:
                raise ProtocolError("BAD_REQUEST", "'equip' must not contain NUL bytes")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str) and "\x00" in k:
                    raise ProtocolError("BAD_REQUEST", "'equip' must not contain NUL bytes")
                stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for item in cur:
                stack.append((item, depth + 1))


async def _run_party_gm_command(
    awd: str,
    awd_cwd: str | None,
    gm_py: str,
    staging: str,
    action: str,
    member: str,
    replace_member: str | None,
    to_role: str,
    *,
    stdin_text: str | None = None,
) -> dict[str, Any]:
    """Delegate `party.update` to `<awd>/skills/gm/gm.py` without shell interpolation; return its JSON receipt."""
    argv: list[str] = [
        sys.executable,
        gm_py,
        "--staging-dir",
        staging,
        "--games-dir",
        os.path.join(awd, "games"),
        "party",
    ]
    if action == "deploy":
        argv.extend(["deploy", "--", member])
    elif action == "bench":
        argv.append("bench")
        if to_role == "support":
            argv.append("--support")
        argv.extend(["--", member])
    elif action == "dismiss":
        argv.extend(["dismiss", "--no-image", "--no-flip", "--", member])
    elif action == "equip_edit":
        argv.extend(["equip-edit", "--stdin"])
    else:
        argv.append("swap")
        if to_role == "support":
            argv.append("--support")
        argv.extend(["--no-image", "--no-flip", "--", member, str(replace_member or "")])

    env = os.environ.copy()
    env["GM_DIRECTOR"] = "0"
    env.pop("USER_TURN", None)

    rc, parsed, err_msg = await _exec_gm_subprocess(
        argv,
        awd_cwd=awd_cwd,
        env=env,
        timeout_secs=PARTY_GM_TIMEOUT_SECONDS,
        label="party update",
        stdin_text=stdin_text,
    )
    if rc != 0:
        raise ProtocolError("BAD_REQUEST", err_msg)
    return parsed if parsed is not None else {}


def _party_int(raw: Any) -> int:
    """`int(raw)` for finite numbers / numeric strings, else 0 (bools and NaN are ignored)."""
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) else 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and re.fullmatch(r"\s*-?\d+\s*", raw):
        return int(raw)
    return 0


def _party_living_enemies(data: dict[str, Any]) -> bool:
    """True when `party.json` lists an enemy with `hp > 0`."""
    enemies = data.get("enemies")
    if not isinstance(enemies, dict):
        return False
    return any(isinstance(e, dict) and _party_int(e.get("hp")) > 0 for e in enemies.values())


def _session_in_combat_phase(staging: str) -> bool:
    """True when an active instance in `game/games.json` has `slots.phase == "combat"` (best effort)."""
    path = os.path.join(staging, "game", "games.json")
    if os.path.islink(path) or not os.path.isfile(path) or not realpath_within(staging, path):
        return False
    try:
        if os.path.getsize(path) > PARTY_JSON_MAX_BYTES:
            return False
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return False
    insts = raw.get("instances") if isinstance(raw, dict) else raw
    if not isinstance(insts, list):
        return False

    def _phase(inst: dict[str, Any]) -> str:
        slots = inst.get("slots")
        raw = slots.get("phase") if isinstance(slots, dict) else None
        if isinstance(raw, dict):  # typed slot shape `{"value": ...}`
            raw = raw.get("value")
        return str(raw or "").strip().lower() if isinstance(raw, str) else ""

    return any(
        isinstance(i, dict) and i.get("active", True) is not False and not i.get("archived") and _phase(i) == "combat"
        for i in insts
    )


def _check_party_dismissible(staging: str, data: dict[str, Any], member: str) -> None:
    """Reject dismissing a protagonist / on-field member, a non off-field role, or anyone during combat."""
    target = data["members"].get(member)
    if not isinstance(target, dict):
        raise ProtocolError("NOT_FOUND", f"party member '{member}' not found")
    role = target.get("role")
    if role == "player" or target.get("protagonist") is True:
        raise ProtocolError("BAD_REQUEST", f"player '{member}' cannot be dismissed")
    if role in PARTY_COMBAT_ROLES:
        raise ProtocolError("BAD_REQUEST", f"'{member}' is on the field; bench them before dismissing")
    if role not in PARTY_DISMISSIBLE_ROLES:
        raise ProtocolError("BAD_REQUEST", f"'{member}' is not off-field (reserve / support) and cannot be dismissed")
    if _party_living_enemies(data) or _session_in_combat_phase(staging):
        raise ProtocolError("BAD_REQUEST", "cannot dismiss party members during combat")


def _party_item_sale_price(item: dict[str, Any], level: Any) -> int:
    """Resale price (>= 1) of an equipped item: 50% of a recorded `cost`, else a stat-based estimate."""
    cost = _party_int(item.get("cost"))
    if cost > 0:
        return max(1, cost * PARTY_RESALE_RATIO_PCT // 100)
    points = abs(_party_int(item.get("hit"))) + abs(_party_int(item.get("ac")))
    dmg = str(item.get("dmg") or "").strip()
    if dmg:
        if dmg.isdigit():
            points += int(dmg)
        else:
            mod = _PARTY_DMG_MOD_RE.search(dmg)
            if mod:
                points += int(mod.group(2))
            if _PARTY_DICE_RE.search(dmg):
                points += 1
    points += 2 * sum(1 for f in PARTY_SALE_TRIGGER_FIELDS if item.get(f))
    tier = 1 + (max(1, _party_int(level) or 1) - 1) // 2
    return max(1, (PARTY_SALE_BASE + PARTY_SALE_PER_POINT * points) * tier)


def _party_member_sale(member: dict[str, Any]) -> list[dict[str, Any]]:
    """`[{slot, name, price}]` for every named item in the member's `equip` map (known slots first)."""
    equip = member.get("equip") if isinstance(member.get("equip"), dict) else {}
    slots = [s for s in PARTY_SALE_SLOT_ORDER if s in equip] + [s for s in equip if s not in PARTY_SALE_SLOT_ORDER]
    sold: list[dict[str, Any]] = []
    for slot in slots:
        item = equip.get(slot)
        name = str(item.get("name") or "").strip() if isinstance(item, dict) else ""
        if name:
            sold.append({"slot": str(slot), "name": name, "price": _party_item_sale_price(item, member.get("level"))})
    return sold


def _normalize_party_sale(receipt: dict[str, Any]) -> dict[str, Any]:
    """Sanitize a dismissal receipt into `{sold_items, gold_gained, gold_total, currency?}` for the client."""
    items: list[dict[str, Any]] = []
    raw_items = receipt.get("sold_items") if isinstance(receipt.get("sold_items"), list) else []
    for it in raw_items[:PARTY_SALE_MAX_ITEMS]:
        if not isinstance(it, dict):
            continue
        name = _clip_one_line(it.get("name"), PARTY_KEY_MAX_CHARS)
        if not name:
            continue
        items.append(
            {"slot": _clip_one_line(it.get("slot"), 32), "name": name, "price": max(0, _party_int(it.get("price")))}
        )
    raw_total = receipt.get("gold_total")
    has_total = isinstance(raw_total, (int, float, str)) and not isinstance(raw_total, bool)
    gold_total = _party_int(raw_total) if has_total else None
    out: dict[str, Any] = {
        "sold_items": items,
        "gold_gained": max(0, _party_int(receipt.get("gold_gained"))),
        "gold_total": gold_total,
    }
    currency = _clip_one_line(receipt.get("currency"), 24)
    if currency:
        out["currency"] = currency
    note = _clip_one_line(receipt.get("gm_note"), PARTY_EVENT_NOTE_MAX_CHARS)
    if note:
        out["note"] = note
    return out


def _party_dismiss_summary(safe_member: str, sale: dict[str, Any]) -> str:
    """Game-agnostic `pending_events` line for a dismissal.

    Lists the sale (already applied; at most `PARTY_EVENT_MAX_ITEMS` items) and relays the engine's own
    `gm_note` verbatim when the game engine returned one. `;` (the report item separator) is replaced.
    """
    items = sale.get("sold_items") or []
    if not items:
        detail = "no equipped gear to sell"
    else:
        shown = ", ".join(f"{it['name']} {it['price']}" for it in items[:PARTY_EVENT_MAX_ITEMS])
        if len(items) > PARTY_EVENT_MAX_ITEMS:
            shown += f", +{len(items) - PARTY_EVENT_MAX_ITEMS} more"
        total = sale.get("gold_total")
        tail = f", total {total}" if isinstance(total, int) else ""
        currency = sale.get("currency") or "gold"
        detail = f"sold {shown} for +{sale.get('gold_gained', 0)} {currency}{tail}, already credited"
    note = f" note: {sale['note']}" if sale.get("note") else ""
    return _sanitize_event_label(f"party.update: dismissed {safe_member} ({detail}).{note}").replace(";", ",")


def _apply_party_update_fallback(
    staging: str,
    party_path: str,
    lock_path: str,
    action: str,
    member: str,
    replace_member: str | None,
    to_role: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fallback `party.update` mutator when `skills/gm/gm.py` is absent in standalone workspaces.

    Returns `(party_data, sale)`; `sale` is `{}` except for `dismiss`, which sells the member's gear into the
    top-level `party.json` `gold` (created when absent) and removes the member and any combo naming them.
    """
    sale: dict[str, Any] = {}
    with _with_gm_lock(lock_path):
        data = _read_validated_party_json(staging, party_path)
        members: dict[str, Any] = data["members"]
        target = members.get(member)
        if not isinstance(target, dict):
            raise ProtocolError("NOT_FOUND", f"party member '{member}' not found")

        def _other_combatants(exclude: str) -> int:
            return sum(
                1
                for k, v in members.items()
                if k != exclude and isinstance(v, dict) and v.get("role") in PARTY_COMBAT_ROLES
            )

        if action == "deploy":
            role = target.get("role")
            if role == "narrator":
                raise ProtocolError("BAD_REQUEST", f"'{member}' is narrator and cannot deploy")
            if role not in PARTY_COMBAT_ROLES:
                if _other_combatants(member) >= PARTY_MAX_COMBATANTS:
                    raise ProtocolError("BAD_REQUEST", f"combat party is full (max {PARTY_MAX_COMBATANTS})")
                target["role"] = "active"
        elif action == "bench":
            role = target.get("role")
            if role == "player":
                raise ProtocolError("BAD_REQUEST", f"player '{member}' cannot be benched")
            if role == "narrator":
                raise ProtocolError("BAD_REQUEST", f"narrator '{member}' cannot be benched")
            target["role"] = to_role
        elif action == "dismiss":
            _check_party_dismissible(staging, data, member)
            sold = _party_member_sale(target)
            proceeds = sum(int(it["price"]) for it in sold)
            gold_total: int | None = None
            if "gold" in data or proceeds > 0:
                gold_total = _party_int(data.get("gold")) + proceeds
                data["gold"] = gold_total
            members.pop(member, None)
            combos = data.get("combos")
            if isinstance(combos, list):
                data["combos"] = [
                    c
                    for c in combos
                    if not (isinstance(c, dict) and isinstance(c.get("members"), list) and member in c["members"])
                ]
            sale = {"sold_items": sold, "gold_gained": proceeds, "gold_total": gold_total}
        else:
            leave_entry = members.get(str(replace_member or ""))
            if not isinstance(leave_entry, dict):
                raise ProtocolError("NOT_FOUND", f"party member '{replace_member}' not found")
            if target.get("role") not in ("reserve", "support"):
                raise ProtocolError("BAD_REQUEST", f"'{member}' is already active or cannot be deployed")
            leave_role = leave_entry.get("role")
            if leave_role == "player":
                raise ProtocolError("BAD_REQUEST", f"player '{replace_member}' cannot be swapped out")
            if leave_role != "active":
                raise ProtocolError("BAD_REQUEST", f"'{replace_member}' is not active and cannot be swapped out")
            leave_entry["role"] = to_role
            if _other_combatants(member) >= PARTY_MAX_COMBATANTS:
                raise ProtocolError("BAD_REQUEST", f"combat party is full (max {PARTY_MAX_COMBATANTS})")
            target["role"] = "active"

        atomic_write_text(party_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        return data, sale


def _format_rules_event_summary(action: str, rule: dict[str, Any], *, revived: bool = False) -> str:
    """Build a game-agnostic, sanitized `<delivery_report>` summary line for `rules.update`."""
    rid = _sanitize_event_label(str(rule.get("id") or ""))
    r_scope = _sanitize_event_label(str(rule.get("scope") or "global"))
    safe_text = _sanitize_event_label(str(rule.get("text") or "")).replace(";", ",")
    if len(safe_text) > 120:
        safe_text = safe_text[:119] + "…"
    version = max(1, _party_int(rule.get("version") or 1))
    if action == "add":
        prefix = "force-revived" if revived else "added"
        raw = f"rules.update: {prefix} {rid} [{r_scope}]: {safe_text}"
    elif action == "update":
        prefix = "force-revived & updated" if revived else "updated"
        raw = f"rules.update: {prefix} {rid} v{version} [{r_scope}]: {safe_text}"
    elif action == "retire":
        safe_reason = _sanitize_event_label(str(rule.get("retire_reason") or "")).replace(";", ",")
        tail = f" ({safe_reason})" if safe_reason else ""
        raw = f"rules.update: retired {rid}{tail}"
    elif action == "revive":
        raw = f"rules.update: revived {rid} v{version} [{r_scope}]: {safe_text}"
    else:
        state = "pinned" if rule.get("pinned") else "unpinned"
        raw = f"rules.update: {state} {rid}"
    return _sanitize_event_label(raw).replace(";", ",")
