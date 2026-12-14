"""Native LLM tool `manage_rules` for persistent per-session rules and tombstones."""

import asyncio
import json
import os
from typing import Any, Literal

from kesoku.agent.rules_store import RuleStoreError, list_rules, mutate_rules
from kesoku.agent.tools.registry import ToolContext, default_registry
from kesoku.config import get_config
from kesoku.utils.path import PathResolver, realpath_within

_VALID_ACTIONS = frozenset({"list", "add", "update", "pin", "retire", "revive"})


def _json_error(code: str, message: str, *, details: dict[str, Any] | None = None) -> str:
    payload: dict[str, Any] = {"ok": False, "code": code, "error": message}
    if details is not None:
        payload["details"] = details
    return json.dumps(payload, ensure_ascii=False)


@default_registry.register
async def manage_rules(
    action: Literal["list", "add", "update", "pin", "retire", "revive"],
    rule_id: str | None = None,
    text: str | None = None,
    scope: str | None = None,
    reason: str | None = None,
    pinned: bool | None = None,
    force_revive: bool = False,
    context: ToolContext | None = None,
) -> str:
    """Manage persistent per-session rules and retired tombstones injected via `<context name="rules">`.

    Args:
        action: Operation to perform: "list", "add", "update", "pin", "retire", or "revive".
        rule_id: Target rule ID such as "R1" (required for update, pin, retire, revive; omitted for add/list).
        text: Concise rule text (<= 600 UTF-8 bytes; required for add/update, optional for revive).
        scope: Rule scope (defaults to "global"; pass an active mode/instance scope only when active in context).
        reason: Optional retirement reason (<= 200 chars; only valid for action="retire").
        pinned: Explicit pin state True/False for action="pin" (omit to toggle).
        force_revive: Set True only when the user explicitly asks to restore a retired tombstone rule on add/update.
        context: Framework-injected session execution context.
    """
    if context is None:
        return _json_error("BAD_REQUEST", "Missing session context.")

    workspace = (context.session_workspace or context.session_id or "").strip()
    if not workspace:
        return _json_error("BAD_REQUEST", "Missing session workspace or session_id.")

    if not isinstance(action, str) or action not in _VALID_ACTIONS:
        return _json_error("BAD_REQUEST", "'action' must be one of: list, add, update, pin, retire, revive.")

    if context.is_subagent and action != "list":
        return _json_error("FORBIDDEN", "Sub-agents may only inspect rules (action='list').")

    def _resolve_and_run() -> dict[str, Any]:
        sessions_base = PathResolver.resolve(get_config().workspace.sessions_dir)
        staging_dir = PathResolver.get_session_staging_dir(workspace, create=False)
        if os.path.islink(staging_dir) or not realpath_within(sessions_base, staging_dir):
            raise RuleStoreError("BAD_REQUEST", "Invalid session staging path.")
        if action != "list":
            staging_dir = PathResolver.get_session_staging_dir(workspace, create=True)
        if action == "list":
            return list_rules(staging_dir, scope=scope)
        return mutate_rules(
            staging_dir,
            action=action,
            rule_id=rule_id,
            text=text,
            scope=scope,
            reason=reason,
            pinned=pinned,
            force_revive=force_revive,
            user_turn=context.user_turn,
            allow_instance_hash=True,
            require_visible_scope=True,
        )

    try:
        res = await asyncio.to_thread(_resolve_and_run)
    except RuleStoreError as err:
        return _json_error(err.code, err.message, details=err.details)

    if action == "list":
        return json.dumps(res, ensure_ascii=False)

    all_rules = res.get("rules") or []
    active_count = sum(1 for r in all_rules if isinstance(r, dict) and r.get("status") == "active")
    retired_count = sum(1 for r in all_rules if isinstance(r, dict) and r.get("status") == "retired")
    out = {
        "ok": True,
        "action": res["action"],
        "rule": res["rule"],
        "active_count": active_count,
        "retired_count": retired_count,
        "duplicate": res["duplicate"],
        "revived": res["revived"],
        "already_active": res["already_active"],
        "pin_changed": res["pin_changed"],
        "similar_tombstone": res["similar_tombstone"],
        "warning": res["warning"],
    }
    return json.dumps(out, ensure_ascii=False)
