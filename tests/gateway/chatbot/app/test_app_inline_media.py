"""AppChatbot pre-flight acceptance of replies rewritten by inline ```media blocks."""

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import kesoku.config
from kesoku.agent.inline_media import InlineMediaDispatcher
from kesoku.config import AppConfig, AppModeConfig, InlineMediaRule, KesokuConfig, WorkspaceConfig
from kesoku.constants import MessageRole, MessageStatus, MessageType
from kesoku.context import KesokuContext
from kesoku.db import DatabaseManager, Message
from kesoku.gateway.chatbot.app.adapter import AppChatbot
from kesoku.gateway.chatbot.app.segments import to_wire_segments
from kesoku.gateway.chatbot.base import DeliveryAbortedError, parse_message_content
from kesoku.gateway.gateway import Gateway

# Two-phase handler: writes `<target>.pending.json` (deferred) or fails without producing anything.
HANDLER_SOURCE = r'''
import json, sys, time
spec = json.load(open(sys.argv[1], encoding="utf-8"))
out = sys.argv[2]
if spec.get("mode") == "fail":
    sys.exit(5)
with open(out + ".pending.json", "w", encoding="utf-8") as fh:
    json.dump({"job_id": "job-x", "created_at": time.time(), "pid": 0, "timeout_sec": 60}, fh)
'''


class _Link:
    """Minimal relay link stand-in (pre-flight never talks to the relay)."""

    connected = True

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send(self, envelope: dict[str, Any]) -> bool:
        self.sent.append(envelope)
        return True

    async def run(self) -> None:
        await asyncio.Event().wait()

    async def stop(self) -> None:
        self.connected = False


@pytest.fixture
async def app_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    db_path = str(tmp_path / "kesoku.db")
    cfg = KesokuConfig(
        workspace=WorkspaceConfig(
            db_path=db_path,
            roles_dir=str(tmp_path / "roles"),
            sessions_dir=str(tmp_path / "sessions"),
            skills_dir=str(tmp_path / "skills"),
        )
    )
    cfg.agent_working_dir = str(tmp_path)
    app_cfg = AppConfig(enabled=True, default_role="helper", lexical_prewarm=False,
                        modes=[AppModeConfig(id="chat", title="Chat")])
    cfg.chatbots.app = [app_cfg]
    monkeypatch.setattr(kesoku.config, "_global_config", cfg)
    DatabaseManager(db_path).init_tables()
    gw = Gateway(context=KesokuContext(config=cfg))
    bot = AppChatbot("app", gw, app_cfg, link=_Link())
    script = tmp_path / "handler.py"
    script.write_text(HANDLER_SOURCE, encoding="utf-8")
    return {"bot": bot, "gw": gw, "tmp": tmp_path, "script": str(script)}


async def test_preflight_accepts_finalized_inline_media(app_env: dict[str, Any]) -> None:
    bot, gw = app_env["bot"], app_env["gw"]
    sid = "sess_app_media"
    await gw.create_session(sid, title="media")
    session = await gw.db.get_session(sid)
    staging = str(Path(bot.sessions_dir) / session.workspace_name)
    Path(staging).mkdir(parents=True, exist_ok=True)

    command = [sys.executable, app_env["script"], "{spec_file}", "{output_path}"]
    rules = [
        InlineMediaRule(kind="image", ext=".png", command=command),
        InlineMediaRule(kind="voice", tag="voice", ext=".wav", command=command),
    ]
    dispatcher = InlineMediaDispatcher(
        rules, role="helper", awd=str(app_env["tmp"]), staging_dir=staging, supports_deferred_media=True
    )
    final = await dispatcher.finalize(
        "Scene\n```media\nkind: image\nprompt: dusk\noutput: scene.png\n```\n"
        "> line\n<spoiler>translation</spoiler>\n```media\nkind: voice\ntext: hi\noutput: line.wav\nmode: fail\n```"
    )
    assert final == "Scene\n[file: scene.png]\n> line\n<spoiler>translation</spoiler>\n[voice: line.wav]"
    assert Path(staging, "scene.png.pending.json").exists()
    assert json.loads(Path(staging, "line.wav.error.json").read_text(encoding="utf-8"))["error"]

    user = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", content="hi", role=MessageRole.USER,
                   type=MessageType.TEXT, sender="dev-1", status=MessageStatus.PROCESSED)
    await gw.db.save_message(user)
    reply = Message(session_id=sid, chatbot_id="app", channel_id=f"app:{sid}", content=final,
                    role=MessageRole.ASSISTANT, type=MessageType.TEXT, sender="Kesoku", parent_id=user.id,
                    status=MessageStatus.PENDING, timestamp=time.time())
    await gw.db.save_message(reply)
    _, jobs = to_wire_segments(
        parse_message_content(final, rich_blocks=True),
        message_id=reply.id,
        live=True,
        workspace_dir=str(app_env["tmp"]),
        staging_dir=staging,
    )
    assert sorted(j.ref for j in jobs) == ["line.wav", "scene.png"]
    # Pending and failed inline media are both accepted: no self-healing retry, no abort.
    await bot._preflight_self_healing(reply, jobs)
    # Sanity: a bare reference to a file nobody produces still aborts.
    _, missing = to_wire_segments(
        parse_message_content("[file: ghost.png]", rich_blocks=True), message_id=reply.id, live=True,
        workspace_dir=str(app_env["tmp"]), staging_dir=staging,
    )
    with pytest.raises(DeliveryAbortedError):
        await bot._preflight_self_healing(reply, missing)
