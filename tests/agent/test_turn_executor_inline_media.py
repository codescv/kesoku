"""TurnExecutor integration tests for config-driven inline ```media blocks (streaming + non-streaming)."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from kesoku.agent.hooks import HookOutcome
from kesoku.agent.llm import BaseLLM, LLMResponse, ToolCallRequest
from kesoku.agent.turn_executor import TurnExecutor
from kesoku.config import DiscordChannelOverride, KesokuConfig, StopHook, WorkspaceConfig
from kesoku.constants import REPLY_MARKER, MessageRole, MessageStatus, MessageType
from kesoku.context import KesokuContext
from kesoku.db import DatabaseManager, Message
from kesoku.gateway.gateway import Gateway

HANDLER_SOURCE = r'''
import json, os, sys, time
spec_path, out = sys.argv[1], sys.argv[2]
with open(spec_path, encoding="utf-8") as fh:
    spec = json.load(fh)
log = os.path.join(os.path.dirname(os.environ["STAGING_DIR"]), "handler_log.jsonl")
with open(log, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"pid": os.getpid(), "start": time.time(), "output": os.path.basename(out)}) + "\n")
time.sleep(float(spec.get("delay", 0)))
if spec.get("mode") == "fail":
    sys.stderr.write("backend unavailable\n")
    sys.exit(4)
with open(out, "wb") as fh:
    fh.write(b"media")
with open(log + ".done", "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"pid": os.getpid(), "end": time.time()}) + "\n")
'''

SID = "sess_inline_media"


class _Env:
    """Gateway + executor wiring with an inline media rule backed by a generic handler script."""

    def __init__(self, tmp_path: Path, *, stream: bool, roles: list[str] | None = None,
                 reply_channel: bool = False) -> None:
        db_path = str(tmp_path / "te.db")
        DatabaseManager(db_path).init_tables()
        script = tmp_path / "handler.py"
        script.write_text(HANDLER_SOURCE, encoding="utf-8")
        awd = tmp_path / "awd"
        awd.mkdir()
        self.staging = tmp_path / "sessions" / SID
        self.staging.mkdir(parents=True)
        self.log = tmp_path / "sessions" / "handler_log.jsonl"
        self.cfg = KesokuConfig(
            workspace=WorkspaceConfig(db_path=db_path, sessions_dir=str(tmp_path / "sessions")),
            agent={
                "inline_media": [
                    {
                        "kind": "image",
                        "ext": ".png",
                        "command": [sys.executable, str(script), "{spec_file}", "{output_path}"],
                        "required_fields": ["prompt"],
                        "roles": roles or [],
                    }
                ]
            },
        )
        self.cfg.agent_working_dir = str(awd)
        self.chatbot_id = "discord" if stream else "cli"
        self.channel_id = "flash"
        if stream:
            self.cfg.discord.channels = [
                DiscordChannelOverride(channels=["flash"], stream=True, reply_channel=reply_channel)
            ]
        self.gw = Gateway(context=KesokuContext(config=self.cfg))
        self.previews: list[str | None] = []

        async def capture(ch: str, sess: str, turn: str, text: str | None) -> None:
            self.previews.append(text)

        if stream:
            self.gw.register_stream_handler("discord", capture)

    async def run(self, llm: BaseLLM, *, rounds: int = 1, deferred: bool | None = None,
                  exec_tool: Any = None) -> TurnExecutor:
        await self.gw.create_session(SID, title="Inline media")
        user_msg = Message(
            session_id=SID, chatbot_id=self.chatbot_id, channel_id=self.channel_id, sender="u1",
            role=MessageRole.USER, content="Draw something", status="pending_agent",
        )
        await self.gw.post(user_msg)
        tool_runner = MagicMock()
        tool_runner.tool_registry.get_tools_list.return_value = []
        tool_runner.tool_context = MagicMock(transitioned_to_session=None)
        if exec_tool is not None:
            tool_runner.execute_tool.side_effect = exec_tool
        executor = TurnExecutor(SID, self.gw, tool_runner, None, context=KesokuContext(config=self.cfg, llm=llm))
        executor._resolve_stream_min_interval = lambda chatbot_id: 0.0  # type: ignore[method-assign]
        if deferred is not None:
            executor._resolve_supports_deferred_media = lambda chatbot_id: deferred  # type: ignore[method-assign]
        worker = MagicMock()
        type(worker).running = PropertyMock(side_effect=[True] * rounds + [False])

        async def pivot(m: Message) -> Message:
            return m

        worker.drain_queue_and_pivot.side_effect = pivot
        worker.queue_empty.return_value = True
        with patch("kesoku.agent.compressor.HistoryCompressor.auto_compact_session", return_value=False):
            await executor.process_turn(user_msg, worker, str(self.staging))
        return executor

    def records(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        return [json.loads(x) for x in self.log.read_text(encoding="utf-8").splitlines() if x.strip()]

    def done(self) -> list[dict[str, Any]]:
        path = Path(str(self.log) + ".done")
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    async def finals(self) -> list[Message]:
        msgs = await self.gw.db.get_session_history(SID, limit=0)
        return [
            m for m in msgs
            if m.role == MessageRole.ASSISTANT and m.type == MessageType.TEXT and m.status == MessageStatus.PENDING
        ]


async def _wait_for(predicate: Any, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.02)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except OSError:
        return True


def _block(**fields: Any) -> str:
    return "```media\n" + "\n".join(f"{k}: {v}" for k, v in fields.items()) + "\n```"


class _ScriptedLLM(BaseLLM):
    """LLM whose rounds are async callables `(on_stream_chunk) -> LLMResponse`."""

    def __init__(self, rounds: list[Any]) -> None:
        self.rounds = rounds
        self.calls = 0

    async def generate(self, prompt: str | None = None, system_prompt: str | None = None,
                       history: list[Message] | None = None, tools: list[Any] | None = None,
                       cached_content: str | None = None, stream: bool = False,
                       on_stream_chunk: Any = None, **kwargs: Any) -> LLMResponse:
        fn = self.rounds[self.calls]
        self.calls += 1
        return await fn(on_stream_chunk)


async def _stream(on_chunk: Any, pieces: list[str]) -> str:
    acc = ""
    for piece in pieces:
        acc += piece
        await on_chunk(piece, acc)
    return acc


async def test_streaming_dispatches_before_stream_finishes_and_hides_yaml(tmp_path: Path) -> None:
    env = _Env(tmp_path, stream=True)
    marks: dict[str, Any] = {}

    async def round1(on_chunk: Any) -> LLMResponse:
        pieces = ["Intro\n", "``", "`me", "dia\nkind: image\n", "prompt: a cat\noutput: cat.png\n", "```", "\n"]
        acc = await _stream(on_chunk, pieces)
        # The handler starts while the model is still streaming the rest of the reply.
        await _wait_for(lambda: len(env.records()) == 1)
        marks["started_before_end"] = True
        marks["finals_during_stream"] = len(await env.finals())
        acc += "Outro"
        await on_chunk("Outro", acc)
        return LLMResponse(content=acc, total_tokens=5)

    await env.run(_ScriptedLLM([round1]))
    assert marks == {"started_before_end": True, "finals_during_stream": 0}
    finals = await env.finals()
    assert [m.content for m in finals] == ["Intro\n[file: cat.png]\nOutro"]
    assert len(env.records()) == 1
    assert (env.staging / "cat.png").read_bytes() == b"media"
    shown = [p for p in env.previews if p]
    assert shown and shown[-1] == "Intro\nOutro"
    for text in shown:
        assert "`" not in text and "kind:" not in text and "prompt:" not in text


async def test_non_streaming_reply_runs_blocks_concurrently(tmp_path: Path) -> None:
    env = _Env(tmp_path, stream=False)
    content = (
        "Here you go:\n"
        + _block(kind="image", prompt="one", output="one.png", delay="0.6")
        + "\n\n"
        + _block(kind="image", prompt="two", output="two.png", delay="0.6")
    )

    async def round1(on_chunk: Any) -> LLMResponse:
        assert on_chunk is None
        return LLMResponse(content=content, total_tokens=5)

    executor = await env.run(_ScriptedLLM([round1]))
    assert executor._inline_media is not None
    finals = await env.finals()
    assert [m.content for m in finals] == ["Here you go:\n[file: one.png]\n\n[file: two.png]"]
    recs, done = env.records(), env.done()
    assert len(recs) == 2 and len(done) == 2
    assert max(r["start"] for r in recs) < min(d["end"] for d in done)
    history_text = "\n".join(m.content for m in await env.gw.db.get_session_history(SID, limit=0))
    assert "```media" not in history_text


async def test_tool_call_round_cancels_speculative_runs(tmp_path: Path) -> None:
    env = _Env(tmp_path, stream=True)
    seen: dict[str, Any] = {}

    async def round1(on_chunk: Any) -> LLMResponse:
        acc = await _stream(on_chunk, ["Let me check\n", _block(kind="image", prompt="x", output="slow.png",
                                                                 delay="30") + "\n"])
        await _wait_for(lambda: len(env.records()) == 1)
        return LLMResponse(content=acc, tool_calls=[ToolCallRequest(name="ping", arguments={}, tool_call_id="t1")])

    async def round2(on_chunk: Any) -> LLMResponse:
        await on_chunk("Done.", "Done.")
        return LLMResponse(content="Done.")

    async def exec_tool(call: Any, tc_msg: Message, **kwargs: Any) -> Message:
        seen["alive_during_tool"] = _pid_alive(env.records()[0]["pid"])
        return Message(
            session_id=SID, chatbot_id=tc_msg.chatbot_id, channel_id=tc_msg.channel_id, sender="ping",
            role=MessageRole.TOOL, type=MessageType.TOOL_RESULT, content="pong", status="responded",
            parent_id=tc_msg.id,
        )

    executor = await env.run(_ScriptedLLM([round1, round2]), rounds=2, exec_tool=exec_tool)
    await _wait_for(lambda: not _pid_alive(env.records()[0]["pid"]), timeout=5)
    assert seen == {"alive_during_tool": False}
    assert [m.content for m in await env.finals()] == ["Done."]
    assert not (env.staging / "slow.png").exists()
    assert executor._inline_media is not None and executor._inline_media.inflight == 0


async def test_stop_hook_retry_cancels_speculative_runs(tmp_path: Path) -> None:
    env = _Env(tmp_path, stream=True)
    env.cfg.hooks.stop = [StopHook(name="gate", when_tools_used=["x"], command="true", max_retries=1)]
    hook = AsyncMock(side_effect=[[HookOutcome(name="gate", exit_code=1, output="fix it")], []])

    async def round1(on_chunk: Any) -> LLMResponse:
        acc = await _stream(on_chunk, [_block(kind="image", prompt="draft", output="draft.png", delay="30") + "\n"])
        await _wait_for(lambda: len(env.records()) == 1)
        return LLMResponse(content=acc + "Draft")

    async def round2(on_chunk: Any) -> LLMResponse:
        acc = await _stream(on_chunk, ["Fixed\n", _block(kind="image", prompt="final", output="final.png")])
        return LLMResponse(content=acc)

    with patch("kesoku.agent.turn_executor.run_stop_hooks", hook):
        await env.run(_ScriptedLLM([round1, round2]), rounds=2)
    first = env.records()[0]
    await _wait_for(lambda: not _pid_alive(first["pid"]), timeout=5)
    assert [m.content for m in await env.finals()] == ["Fixed\n[file: final.png]"]
    assert not (env.staging / "draft.png").exists()
    assert (env.staging / "final.png").exists()
    assert [r["output"] for r in env.records()] == ["draft.png", "final.png"]


@pytest.mark.parametrize("deferred", [True, False])
async def test_handler_failure_never_breaks_turn(tmp_path: Path, deferred: bool) -> None:
    env = _Env(tmp_path, stream=False)

    async def round1(on_chunk: Any) -> LLMResponse:
        return LLMResponse(content="Pic:\n" + _block(kind="image", prompt="x", output="bad.png", mode="fail"))

    await env.run(_ScriptedLLM([round1]), deferred=deferred)
    finals = await env.finals()
    assert len(finals) == 1
    err = json.loads((env.staging / "bad.png.error.json").read_text(encoding="utf-8"))
    assert "exited with code 4" in err["error"]
    if deferred:
        assert finals[0].content == "Pic:\n[file: bad.png]"
    else:
        assert finals[0].content.startswith("Pic:\n⚠️ ") and "bad.png" in finals[0].content
        assert "[file:" not in finals[0].content


async def test_missing_required_field_writes_error_and_completes(tmp_path: Path) -> None:
    env = _Env(tmp_path, stream=False)

    async def round1(on_chunk: Any) -> LLMResponse:
        return LLMResponse(content=_block(kind="image", output="np.png") + "\nText")

    await env.run(_ScriptedLLM([round1]), deferred=True)
    assert [m.content for m in await env.finals()] == ["[file: np.png]\nText"]
    assert env.records() == []
    assert (env.staging / "np.png.error.json").exists()


async def test_rules_for_other_roles_leave_turn_untouched(tmp_path: Path) -> None:
    env = _Env(tmp_path, stream=False, roles=["someone_else"])
    content = "Raw\n" + _block(kind="image", prompt="x", output="x.png")

    async def round1(on_chunk: Any) -> LLMResponse:
        return LLMResponse(content=content)

    executor = await env.run(_ScriptedLLM([round1]))
    assert executor._inline_media is None
    assert [m.content for m in await env.finals()] == [content]
    assert env.records() == []


async def test_reply_channel_private_blocks_never_dispatch(tmp_path: Path) -> None:
    env = _Env(tmp_path, stream=True, reply_channel=True)

    async def round1(on_chunk: Any) -> LLMResponse:
        private = "planning\n" + _block(kind="image", prompt="secret", output="secret.png") + "\n"
        acc = await _stream(on_chunk, [private, f"{REPLY_MARKER}\n", "Public\n",
                                       _block(kind="image", prompt="shown", output="public.png") + "\n", "End"])
        await _wait_for(lambda: len(env.records()) == 1)
        return LLMResponse(content=acc)

    await env.run(_ScriptedLLM([round1]))
    assert [r["output"] for r in env.records()] == ["public.png"]
    assert [m.content for m in await env.finals()] == ["Public\n[file: public.png]\nEnd"]
    assert not (env.staging / "secret.png").exists()
    for text in env.previews:
        assert not text or ("`" not in text and "secret" not in text)


async def test_context_inline_media_limits_enforced_after_round1_tool_writes_context(tmp_path: Path) -> None:
    """`inline_media_limits: image=1` created in round 1 caps round 2 to one image while keeping voice."""
    env = _Env(tmp_path, stream=True)
    voice_script = tmp_path / "handler.py"
    env.cfg.agent.inline_media.append(
        type(env.cfg.agent.inline_media[0])(
            kind="voice",
            tag="voice",
            ext=".wav",
            command=[sys.executable, str(voice_script), "{spec_file}", "{output_path}"],
            required_fields=["text"],
        )
    )

    async def exec_tool(call: Any, tc_msg: Message, **kwargs: Any) -> Message:
        ctx_dir = env.staging / "context"
        ctx_dir.mkdir(parents=True, exist_ok=True)
        (ctx_dir / "10-game-gal#1.md").write_text(
            "---\nmemory_policy: confirm_only\ninline_media_limits: image=1\n---\n# Date\n",
            encoding="utf-8",
        )
        return Message(
            session_id=SID, chatbot_id=tc_msg.chatbot_id, channel_id=tc_msg.channel_id, sender="run_shell_command",
            role=MessageRole.TOOL, type=MessageType.TOOL_RESULT, content="started", status="responded",
            parent_id=tc_msg.id,
        )

    async def round1(on_chunk: Any) -> LLMResponse:
        return LLMResponse(
            content="",
            tool_calls=[ToolCallRequest(tool_call_id="c1", name="run_shell_command", arguments={"command": "start"})],
        )

    async def round2(on_chunk: Any) -> LLMResponse:
        acc = await _stream(
            on_chunk,
            [
                "Beat 1\n",
                _block(kind="image", prompt="first cg", output="cg1.png") + "\n",
                "Beat 2\n",
                _block(kind="image", prompt="second cg", output="cg2.png") + "\n",
                _block(kind="voice", text="好きだよ", output="v1.wav") + "\n",
            ],
        )
        return LLMResponse(content=acc)

    await env.run(_ScriptedLLM([round1, round2]), rounds=2, exec_tool=exec_tool)
    assert {r["output"] for r in env.records()} == {"cg1.png", "v1.wav"}
    assert (env.staging / "cg1.png").exists()
    assert not (env.staging / "cg2.png").exists()
    assert not (env.staging / "cg2.png.error.json").exists()
    assert (env.staging / "v1.wav").exists()
    finals = await env.finals()
    assert len(finals) == 1
    assert "[file: cg1.png]" in finals[0].content
    assert "cg2.png" not in finals[0].content
    assert "[voice: v1.wav]" in finals[0].content
