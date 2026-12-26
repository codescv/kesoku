"""Unit tests for `kesoku.agent.inline_media` (config-driven ```media blocks dispatched while streaming)."""

import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from kesoku.agent.inline_media import (
    InlineMediaDispatcher,
    build_inline_media_dispatcher,
    find_media_blocks,
    parse_media_body,
    resolve_active_inline_media_rules,
    sanitize_output_name,
    strip_inline_media_for_preview,
)
from kesoku.agent.prompt import (
    OUTPUT_FORMATTING_INSTRUCTIONS,
    apply_reply_channel_rule,
    build_inline_media_section,
    build_sys_prompt,
)
from kesoku.config import AgentConfig, InlineMediaRule, KesokuConfig

HANDLER_SOURCE = r'''
import json, os, sys, time
spec_path, out = sys.argv[1], sys.argv[2]
with open(spec_path, encoding="utf-8") as fh:
    spec = json.load(fh)
log = os.path.join(os.path.dirname(os.environ["STAGING_DIR"]), "handler_log.jsonl")
rec = {
    "argv": sys.argv[1:],
    "spec_file": spec_path,
    "pid": os.getpid(),
    "start": time.time(),
    "cwd": os.getcwd(),
    "env": {k: os.environ.get(k) for k in ("AWD", "STAGING_DIR", "USER_TURN", "KESOKU_DEFERRED_MEDIA", "EXTRA_VAR")},
    "spec": spec,
}
with open(log, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec) + "\n")
mode = spec.get("mode", "ok")
time.sleep(float(spec.get("delay", 0)))
if mode == "ok":
    with open(out, "wb") as fh:
        fh.write(b"media-bytes")
elif mode == "fail":
    sys.stderr.write("something went wrong\nAPI_KEY=supersecretvalue backend refused\n")
    sys.exit(3)
elif mode == "pending":
    with open(out + ".pending.json", "w", encoding="utf-8") as fh:
        json.dump({"job_id": "job-1", "created_at": time.time(), "pid": 0}, fh)
elif mode == "fail_after_pending":
    with open(out + ".pending.json", "w", encoding="utf-8") as fh:
        json.dump({"job_id": "job-2", "created_at": time.time(), "pid": 0}, fh)
    sys.exit(2)
elif mode == "detach":
    import subprocess
    # A detached Phase-2 style worker that inherits this handler's stdout/stderr and outlives it.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True)
    with open(log + ".child", "w", encoding="utf-8") as fh:
        fh.write(str(child.pid))
    with open(out + ".pending.json", "w", encoding="utf-8") as fh:
        json.dump({"job_id": "job-3", "created_at": time.time(), "pid": child.pid}, fh)
with open(log + ".done", "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"pid": os.getpid(), "end": time.time()}) + "\n")
'''


@pytest.fixture
def media_env(tmp_path: Path) -> dict[str, Any]:
    """Temp AWD + staging dir and a generic handler script driven by fields of the media block."""
    awd = tmp_path / "awd"
    awd.mkdir()
    staging = tmp_path / "sessions" / "s1"
    staging.mkdir(parents=True)
    script = tmp_path / "handler.py"
    script.write_text(HANDLER_SOURCE, encoding="utf-8")
    return {
        "awd": str(awd),
        "staging": str(staging),
        "script": str(script),
        "log": tmp_path / "sessions" / "handler_log.jsonl",
        "tmp": tmp_path,
    }


def _rule(env: dict[str, Any], kind: str = "image", **kw: Any) -> InlineMediaRule:
    defaults: dict[str, Any] = {
        "kind": kind,
        "tag": "file",
        "ext": ".png",
        "command": [sys.executable, env["script"], "{spec_file}", "{output_path}"],
    }
    defaults.update(kw)
    return InlineMediaRule(**defaults)


def _dispatcher(env: dict[str, Any], rules: list[InlineMediaRule], **kw: Any) -> InlineMediaDispatcher:
    defaults: dict[str, Any] = {
        "role": "default",
        "awd": env["awd"],
        "staging_dir": env["staging"],
        "user_turn": 4,
        "supports_deferred_media": True,
        "max_per_turn": 6,
    }
    defaults.update(kw)
    return InlineMediaDispatcher(rules, **defaults)


def _records(env: dict[str, Any]) -> list[dict[str, Any]]:
    log: Path = env["log"]
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _done(env: dict[str, Any]) -> list[dict[str, Any]]:
    log = Path(str(env["log"]) + ".done")
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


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
    body = "\n".join(f"{k}: {v}" for k, v in fields.items())
    return f"```media\n{body}\n```"


# ------------------------------------------------------------------------------------------------- config


def test_rule_normalizes_kind_ext_roles_and_fields() -> None:
    rule = InlineMediaRule(
        kind=" Image ", ext="PNG", command=["gen", "{prompt}"], roles=["Alice", "alice", " Bob "],
        required_fields=["Prompt"], description="  multi\n line  ",
    )
    assert rule.kind == "image"
    assert rule.ext == ".png"
    assert rule.roles == ["alice", "bob"]
    assert rule.required_fields == ["prompt"]
    assert rule.description == "multi line"
    assert rule.applies_to("ALICE") and not rule.applies_to("carol")
    assert InlineMediaRule(kind="voice", command=["x"]).applies_to(None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "", "command": ["x"]},
        {"kind": "9bad", "command": ["x"]},
        {"kind": "has space", "command": ["x"]},
        {"kind": "image", "command": []},
        {"kind": "image", "command": [""]},
        {"kind": "image", "command": ["x", "{a.b}"]},
        {"kind": "image", "command": ["x", "{a[0]}"]},
        {"kind": "image", "command": ["x", "{0}"]},
        {"kind": "image", "command": ["x", "{}"]},
        {"kind": "image", "command": ["x", "{prompt!r}"]},
        {"kind": "image", "command": ["x", "{prompt:>10}"]},
        {"kind": "image", "command": ["x", "{unclosed"]},
        {"kind": "image", "command": ["x"], "ext": "../png"},
        {"kind": "image", "command": ["x"], "roles": [""]},
        {"kind": "image", "command": ["x"], "required_fields": ["bad-field"]},
        {"kind": "image", "command": ["x"], "timeout_seconds": 0},
    ],
)
def test_rule_rejects_invalid_definitions(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        InlineMediaRule(**kwargs)


def test_agent_config_rejects_ambiguous_rules_but_allows_role_override() -> None:
    ok = AgentConfig(
        inline_media=[
            {"kind": "image", "command": ["a"]},
            {"kind": "image", "command": ["b"], "roles": ["artist"]},
            {"kind": "image", "command": ["c"], "roles": ["painter"]},
        ]
    )
    assert len(ok.inline_media) == 3
    assert ok.inline_media_max_per_turn == 6
    with pytest.raises(ValidationError):
        AgentConfig(inline_media=[{"kind": "image", "command": ["a"]}, {"kind": "image", "command": ["b"]}])
    with pytest.raises(ValidationError):
        AgentConfig(
            inline_media=[
                {"kind": "image", "command": ["a"], "roles": ["x", "y"]},
                {"kind": "image", "command": ["b"], "roles": ["Y"]},
            ]
        )
    with pytest.raises(ValidationError):
        AgentConfig(inline_media_max_per_turn=-1)


def test_config_loads_inline_media_from_toml_dict() -> None:
    cfg = KesokuConfig(
        agent={"inline_media": [{"kind": "voice", "tag": "voice", "ext": "wav", "command": ["tts", "{text}"]}]}
    )
    assert cfg.agent.inline_media[0].ext == ".wav"
    assert cfg.agent.inline_media[0].tag == "voice"


def test_resolve_active_rules_role_specific_wins(media_env: dict[str, Any]) -> None:
    glob = _rule(media_env, "image", command=["global"])
    scoped = _rule(media_env, "image", command=["scoped"], roles=["Artist"])
    voice_other = _rule(media_env, "voice", ext=".wav", roles=["singer"])
    rules = [glob, scoped, voice_other]
    assert resolve_active_inline_media_rules(rules, "artist") == [scoped]
    assert resolve_active_inline_media_rules(rules, "ARTIST") == [scoped]
    assert resolve_active_inline_media_rules(rules, "nobody") == [glob]
    assert [r.kind for r in resolve_active_inline_media_rules(rules, "singer")] == ["image", "voice"]
    assert resolve_active_inline_media_rules([], "x") == []
    assert build_inline_media_dispatcher([voice_other], "nobody", awd="/", staging_dir="/tmp") is None


# ------------------------------------------------------------------------------------------------- parsing


def test_find_media_blocks_multiple_indented_and_nested() -> None:
    text = (
        "Intro\n"
        "  ```media  \nkind: image\nprompt: one\n  ```  \n"
        "middle\n"
        "````markdown\n```media\nkind: image\nprompt: example only\n```\n````\n"
        "```media\nkind: voice\ntext: two\n```"
    )
    blocks = find_media_blocks(text)
    assert [b.body for b in blocks] == ["kind: image\nprompt: one\n", "kind: voice\ntext: two\n"]
    assert [b.index for b in blocks] == [0, 1]
    assert find_media_blocks("no media here") == []
    assert find_media_blocks("```media\nkind: image\n") == []


def test_parse_media_body_strict_and_lenient() -> None:
    assert parse_media_body("kind: image\nprompt: a cat\nattach: false") == {
        "kind": "image", "prompt": "a cat", "attach": False,
    }
    # `: ` inside an unquoted value trips strict YAML; the lenient parser keeps everything after the first colon.
    assert parse_media_body("Kind: image\nprompt: Title: a cat: sitting\noutput: cat.png") == {
        "kind": "image", "prompt": "Title: a cat: sitting", "output": "cat.png",
    }
    assert parse_media_body("kind: voice\ntext: |\n  line one\n  line two\n")["text"] == "line one\nline two\n"
    lenient = parse_media_body("kind: voice\ntext: a: b\n  continued here\nnote: 'quoted: x'")
    assert lenient == {"kind": "voice", "text": "a: b continued here", "note": "quoted: x"}
    assert parse_media_body("just a sentence without keys") is None
    assert parse_media_body("") is None


def test_parse_media_body_keeps_free_text_values_as_strings() -> None:
    data = parse_media_body(
        "kind: image\naspect: 16:9\ntext: no\nmode: on\ncode: 0755\nwhen: 2026-01-02\nspeed: 1.5\ncount: 3\n"
        "attach: False\ncast: [A, B]\nnothing: ~"
    )
    assert data == {
        "kind": "image", "aspect": "16:9", "text": "no", "mode": "on", "code": "0755", "when": "2026-01-02",
        "speed": 1.5, "count": 3, "attach": False, "cast": ["A", "B"], "nothing": None,
    }


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            "prompt: Scene: a bar, lighting: neon cyan glow, 16:9 framing",
            "Scene: a bar, lighting: neon cyan glow, 16:9 framing",
        ),
        ("prompt: a red dress #FF0000 with a #1 badge", "a red dress #FF0000 with a #1 badge"),
        ("prompt: calm night   # a real comment", "calm night"),
        ("prompt: @someone waves", "@someone waves"),
        ("prompt: *bold* move", "*bold* move"),
        ("prompt: - leading dash", "- leading dash"),
        ("prompt: > not a block", "> not a block"),
        ("prompt: [Image 1] runs ahead", "[Image 1] runs ahead"),
        ("prompt: 「こんにちは」と言った：はい", "「こんにちは」と言った：はい"),
        ("prompt: '%s quoted: kept'", "%s quoted: kept"),
    ],
)
def test_parse_media_body_survives_model_written_values(line: str, expected: str) -> None:
    data = parse_media_body(f"kind: image\n{line}\naspect: 16:9   # or 9:16")
    assert data is not None
    assert data["prompt"] == expected
    assert data["aspect"] == "16:9"


def test_parse_media_body_dedents_indented_blocks() -> None:
    body = "  kind: image\n  aspect: 16:9\n  prompt: Scene: a bar, lighting: neon cyan glow\n  cast: Alpha One\n"
    assert parse_media_body(body) == {
        "kind": "image", "aspect": "16:9", "prompt": "Scene: a bar, lighting: neon cyan glow", "cast": "Alpha One",
    }
    assert parse_media_body("    kind: voice\n    text: |\n      one\n      two\n")["text"] == "one\ntwo\n"


def test_parse_media_body_lenient_quotes_lists_and_node_properties() -> None:
    quoted = parse_media_body('kind: image\nprompt: "HAHAHA" sign above stage: crowd yells "ENCORE!"')
    assert quoted["prompt"] == '"HAHAHA" sign above stage: crowd yells "ENCORE!"'
    listed = parse_media_body("kind: image\nprompt: Scene: neon bar\ncast:\n  - Alpha One\n  - 'Beta: Two'\n")
    assert listed == {"kind": "image", "prompt": "Scene: neon bar", "cast": ["Alpha One", "Beta: Two"]}
    for text in ("&ampersand test", "*star* power", "!important note"):
        assert parse_media_body(f"kind: voice\ntext: {text}") == {"kind": "voice", "text": text}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("neon sign #1 in #FF00AA glow with #cyberpunk vibe", "neon sign #1 in #FF00AA glow with #cyberpunk vibe"),
        ("neon sign: #1 in #FF00AA glow with #cyberpunk vibe", "neon sign: #1 in #FF00AA glow with #cyberpunk vibe"),
        ("calm # comment", "calm"),
        ("calm  #comment", "calm"),
        ("calm #", "calm"),
    ],
)
def test_parse_media_body_hash_handling(value: str, expected: str) -> None:
    assert parse_media_body(f"kind: image\nprompt: {value}")["prompt"] == expected


async def test_indented_block_with_lenient_fields_runs_and_keeps_indent(media_env: dict[str, Any]) -> None:
    rule = _rule(
        media_env, command=[sys.executable, media_env["script"], "{spec_file}", "{output_path}", "{cast}"]
    )
    d = _dispatcher(media_env, [rule])
    text = (
        "- item:\n"
        "  ```media\n"
        "  kind: image\n"
        "  prompt: Scene: a bar, lighting: neon\n"
        "  cast:\n"
        "    - Alpha One\n"
        "    - Beta Two\n"
        "  output: ind.png\n"
        "  ```\n"
        "- next"
    )
    assert await d.finalize(text) == "- item:\n  [file: ind.png]\n- next"
    rec = _records(media_env)[0]
    assert rec["argv"][2] == "Alpha One, Beta Two"
    assert rec["spec"]["cast"] == ["Alpha One", "Beta Two"]
    assert rec["spec"]["prompt"] == "Scene: a bar, lighting: neon"


# ------------------------------------------------------------------------------------------------- preview


def test_preview_strips_complete_block_and_collapses_blank_lines() -> None:
    text = "Hello\n\n```media\nkind: image\nprompt: x\n```\n\n\nWorld"
    assert strip_inline_media_for_preview(text) == "Hello\n\nWorld"
    assert strip_inline_media_for_preview("```media\nkind: image\n```\n\nAfter") == "After"


def test_preview_strips_unclosed_trailing_block() -> None:
    assert strip_inline_media_for_preview("Hi there\n\n```media\nkind: image\nprompt: a ca") == "Hi there"


@pytest.mark.parametrize("tail", ["`", "``", "```", "```m", "```me", "```med", "```medi", "```media", "```media  "])
def test_preview_strips_partial_opening_fence(tail: str) -> None:
    assert strip_inline_media_for_preview(f"Line one\n{tail}") == "Line one"


@pytest.mark.parametrize(
    "text",
    [
        "Code:\n```python\nprint('x')\n```",
        "Code:\n```python\nprint('x')\n",
        "Code:\n```python\nprint('x')\n```\nmore",
        "```ui\ntype: select\nprompt: Pick\noptions:\n  - A\n```",
        "```bilingual\nja: こんにちは\nzh: 你好\nvoice: hi.wav\n```",
        "Plain text with `inline code` only",
        "Line\n```py",
    ],
)
def test_preview_leaves_non_media_code_untouched(text: str) -> None:
    assert strip_inline_media_for_preview(text) == text


def test_preview_keeps_other_blocks_while_removing_media() -> None:
    text = "```python\nx = 1\n```\n```media\nkind: image\n```\n```ui\nprompt: q\noptions: [a]\n```"
    assert strip_inline_media_for_preview(text) == "```python\nx = 1\n```\n```ui\nprompt: q\noptions: [a]\n```"


# ------------------------------------------------------------------------------------------------- output jail


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("cat.png", "cat.png"),
        ("../../etc/passwd", "passwd.png"),
        ("/abs/dir/x.png", "x.png"),
        ("..\\..\\win\\evil.png", "evil.png"),
        ("ev\x00il.png", "evil.png"),
        (".hidden.png", "hidden.png"),
        ("..png", "png.png"),
        ("photo.jpg", "photo.png"),
        ("noext", "noext.png"),
        ("spaces and; $(rm).png", "spaces_and_rm_.png"),
        ("猫の絵.png", "猫の絵.png"),
    ],
)
def test_sanitize_output_name_jails_to_safe_basename(media_env: dict[str, Any], raw: str, expected: str) -> None:
    assert sanitize_output_name(raw, _rule(media_env), "seed") == expected


@pytest.mark.parametrize("raw", [None, "", "   ", "..", "/", "...", "../..", True, ["a.png"]])
def test_sanitize_output_name_falls_back_to_deterministic_name(media_env: dict[str, Any], raw: Any) -> None:
    rule = _rule(media_env)
    name = sanitize_output_name(raw, rule, "seed-1")
    assert name.startswith("media_image_") and name.endswith(".png") and len(name) == len("media_image_") + 8 + 4
    assert sanitize_output_name(raw, rule, "seed-1") == name
    assert sanitize_output_name(raw, rule, "seed-2") != name


def test_sanitize_output_name_rejects_sidecar_suffix_without_ext(media_env: dict[str, Any]) -> None:
    rule = _rule(media_env, ext="")
    assert sanitize_output_name("x.pending.json", rule, "s").startswith("media_image_")
    assert sanitize_output_name("x.bin", rule, "s") == "x.bin"


async def test_traversal_output_is_written_inside_staging(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    out = await d.finalize("Look:\n" + _block(kind="image", prompt="x", output="../../escape.png"))
    assert out == "Look:\n[file: escape.png]"
    assert os.path.isfile(os.path.join(media_env["staging"], "escape.png"))
    assert not (media_env["tmp"] / "escape.png").exists()
    assert not (media_env["tmp"] / "sessions" / "escape.png").exists()


# ------------------------------------------------------------------------------------------------- dispatch


async def test_finalize_runs_blocks_concurrently_with_shell_env(
    media_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KESOKU_DEFERRED_MEDIA", "stale")
    d = _dispatcher(media_env, [_rule(media_env)], extra_env={"EXTRA_VAR": "from-shell-env"})
    text = (
        "Two pictures:\n"
        + _block(kind="image", prompt="one", output="one.png", delay="0.6")
        + "\nand\n"
        + _block(kind="image", prompt="two", output="two.png", delay="0.6")
    )
    out = await d.finalize(text)
    assert out == "Two pictures:\n[file: one.png]\nand\n[file: two.png]"
    recs, done = _records(media_env), _done(media_env)
    assert len(recs) == 2 and len(done) == 2
    # Both handlers overlapped (gathered concurrently).
    assert max(r["start"] for r in recs) < min(x["end"] for x in done)
    for rec in recs:
        assert rec["env"] == {
            "AWD": media_env["awd"],
            "STAGING_DIR": media_env["staging"],
            "USER_TURN": "4",
            "KESOKU_DEFERRED_MEDIA": "1",
            "EXTRA_VAR": "from-shell-env",
        }
        assert os.path.realpath(rec["cwd"]) == os.path.realpath(media_env["awd"])
        # Temp spec file lived outside the staging dir and was removed after the handler exited.
        assert not os.path.realpath(rec["spec_file"]).startswith(os.path.realpath(media_env["staging"]))
        assert not os.path.exists(rec["spec_file"])
        assert rec["spec"]["output_path"] == rec["argv"][1]
        assert rec["spec"]["role"] == "default" and rec["spec"]["kind"] == "image"
    assert sorted(os.listdir(media_env["staging"])) == ["one.png", "two.png"]


async def test_sync_mode_omits_deferred_env(media_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KESOKU_DEFERRED_MEDIA", "1")
    d = _dispatcher(media_env, [_rule(media_env)], supports_deferred_media=False, user_turn=None)
    assert await d.finalize(_block(kind="image", prompt="x", output="a.png")) == "[file: a.png]"
    env = _records(media_env)[0]["env"]
    assert env["KESOKU_DEFERRED_MEDIA"] is None
    assert env["USER_TURN"] is None


async def test_scalar_fields_fill_command_placeholders(media_env: dict[str, Any]) -> None:
    rule = _rule(
        media_env,
        "voice",
        tag="voice",
        ext=".wav",
        command=[sys.executable, media_env["script"], "{spec_file}", "{output_path}", "--text={text}", "{Speed}",
                 "{role}", "{kind}", "{output_name}"],
    )
    d = _dispatcher(media_env, [rule], role="narrator")
    out = await d.finalize(_block(kind="voice", text="'hello; rm -rf / $(x)'", speed=1.5, output="hi"))
    assert out == "[voice: hi.wav]"
    argv = _records(media_env)[0]["argv"]
    assert argv[2:] == ["--text=hello; rm -rf / $(x)", "1.5", "narrator", "voice", "hi.wav"]


async def test_missing_placeholder_field_fails_cleanly(media_env: dict[str, Any]) -> None:
    rule = _rule(media_env, command=[sys.executable, media_env["script"], "{spec_file}", "{output_path}", "{style}"])
    d = _dispatcher(media_env, [rule])
    out = await d.finalize(_block(kind="image", prompt="x", output="p.png"))
    assert out == "[file: p.png]"
    assert _records(media_env) == []
    err = json.loads(Path(media_env["staging"], "p.png.error.json").read_text(encoding="utf-8"))
    assert "style" in err["error"] and err["job_id"] and err["created_at"] > 0


async def test_missing_required_field_writes_error_without_running(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env, required_fields=["prompt"])])
    out = await d.finalize("Here\n" + _block(kind="image", output="r.png"))
    assert out == "Here\n[file: r.png]"
    assert _records(media_env) == []
    assert "prompt" in json.loads(Path(media_env["staging"], "r.png.error.json").read_text(encoding="utf-8"))["error"]


async def test_on_stream_text_dispatches_early_and_finalize_reuses_task(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    partial = "Intro\n" + _block(kind="image", prompt="cat", output="cat.png", delay="0.3") + "\nstill writ"
    assert d.on_stream_text(partial) == 1
    assert d.on_stream_text(partial + "ing the rest") == 0  # same block, never spawned twice
    await _wait_for(lambda: len(_records(media_env)) == 1)
    assert not _done(media_env)  # the handler is running while the "stream" continues
    out = await d.finalize(partial + "ing the rest.")
    assert out == "Intro\n[file: cat.png]\nstill writing the rest."
    assert len(_records(media_env)) == 1
    assert d.inflight == 0


async def test_on_stream_text_ignores_incomplete_blocks_and_respects_limit(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)], max_per_turn=1)
    assert d.on_stream_text("```media\nkind: image\nprompt: x\n") == 0
    text = _block(kind="image", prompt="a", output="a.png") + "\n" + _block(kind="image", prompt="b", output="b.png")
    assert d.on_stream_text(text) == 1
    out = await d.finalize(text)
    assert out == "[file: a.png]"
    assert len(_records(media_env)) == 1


async def test_finalize_matches_speculative_task_by_body_when_index_shifts(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    target_block = _block(kind="image", prompt="b", output="b.png")
    d.on_stream_text(_block(kind="voice", text="private") + "\n" + target_block)
    await _wait_for(lambda: len(_records(media_env)) == 1)
    out = await d.finalize("Reply\n" + target_block)
    assert out == "Reply\n[file: b.png]"
    assert len(_records(media_env)) == 1


async def test_cancel_round_terminates_handler_processes(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    d.on_stream_text(_block(kind="image", prompt="slow", output="slow.png", delay="30"))
    await _wait_for(lambda: len(_records(media_env)) == 1)
    rec = _records(media_env)[0]
    assert _pid_alive(rec["pid"])
    await d.cancel_round()
    await _wait_for(lambda: not _pid_alive(rec["pid"]), timeout=5)
    assert d.inflight == 0
    assert not os.path.exists(rec["spec_file"])
    assert not os.path.exists(os.path.join(media_env["staging"], "slow.png"))
    # The next round re-dispatches the same block from scratch.
    assert d.on_stream_text(_block(kind="image", prompt="fast", output="fast.png")) == 1
    assert await d.finalize(_block(kind="image", prompt="fast", output="fast.png")) == "[file: fast.png]"


async def test_finalize_cancels_stale_speculative_runs(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    d.on_stream_text(_block(kind="image", prompt="draft", output="draft.png", delay="30"))
    await _wait_for(lambda: len(_records(media_env)) == 1)
    pid = _records(media_env)[0]["pid"]
    assert await d.finalize("No media after all.") == "No media after all."
    await _wait_for(lambda: not _pid_alive(pid), timeout=5)


# ------------------------------------------------------------------------------------------------- rewrite


async def test_attach_false_removes_block(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    text = "See pic.png above.\n\n" + _block(kind="image", prompt="x", output="pic.png", attach="false") + "\n\nBye"
    assert await d.finalize(text) == "See pic.png above.\n\nBye"
    assert os.path.isfile(os.path.join(media_env["staging"], "pic.png"))


async def test_bilingual_voice_reference_deduplicates(media_env: dict[str, Any]) -> None:
    rule = _rule(media_env, "voice", tag="voice", ext=".wav")
    d = _dispatcher(media_env, [rule])
    bilingual = "```bilingual\nja: こんにちは\nzh: 你好\nvoice: hello.wav\n```"
    text = f"{bilingual}\n" + _block(kind="voice", text="こんにちは", output="hello.wav")
    assert await d.finalize(text) == bilingual
    assert os.path.isfile(os.path.join(media_env["staging"], "hello.wav"))


async def test_existing_tag_reference_deduplicates(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    text = _block(kind="image", prompt="x", output="dup.png") + "\n[file: dup.png]"
    assert await d.finalize(text) == "[file: dup.png]"
    # A name that merely shares a prefix is not a reference.
    d2 = _dispatcher(media_env, [_rule(media_env)])
    text2 = "old dup2.png.bak and dup2.pngx\n" + _block(kind="image", prompt="x", output="dup2.png")
    assert await d2.finalize(text2) == "old dup2.png.bak and dup2.pngx\n[file: dup2.png]"


async def test_inline_bilingual_quote_three_lines_preserved(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env, "voice", tag="voice", ext=".wav")])
    voice = _block(kind="voice", text="おはよう", output="x.wav")
    text = "> おはよう\n<spoiler>早上好</spoiler>\n" + voice + "\n\nNext"
    assert await d.finalize(text) == "> おはよう\n<spoiler>早上好</spoiler>\n[voice: x.wav]\n\nNext"


async def test_reply_made_only_of_attach_false_block_still_attaches(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    assert await d.finalize(_block(kind="image", prompt="x", output="solo.png", attach="no")) == "[file: solo.png]"


async def test_duplicate_output_runs_once_and_attaches_once(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    block = _block(kind="image", prompt="x", output="same.png")
    assert await d.finalize(f"A\n{block}\nB\n{block}\nC") == "A\n[file: same.png]\nB\nC"
    assert len(_records(media_env)) == 1


async def test_unknown_and_other_role_kinds_are_removed(media_env: dict[str, Any]) -> None:
    image = _rule(media_env)
    voice_other_role = _rule(media_env, "voice", ext=".wav", roles=["singer"])
    d = build_inline_media_dispatcher(
        [image, voice_other_role], "default", awd=media_env["awd"], staging_dir=media_env["staging"]
    )
    assert d is not None and set(d.rules) == {"image"}
    text = (
        "Start\n\n"
        + _block(kind="voice", text="not for this role", output="v.wav")
        + "\n\n"
        + _block(kind="video", prompt="unknown kind")
        + "\n\nEnd"
    )
    assert await d.finalize(text) == "Start\n\nEnd"
    assert _records(media_env) == []
    assert os.listdir(media_env["staging"]) == []


async def test_missing_kind_defaults_to_single_rule(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    assert await d.finalize(_block(prompt="x", output="k.png")) == "[file: k.png]"


async def test_blocks_over_limit_are_dropped(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)], max_per_turn=2)
    blocks = [_block(kind="image", prompt=str(i), output=f"{i}.png") for i in range(3)]
    assert await d.finalize("\n".join(blocks)) == "[file: 0.png]\n[file: 1.png]"
    assert len(_records(media_env)) == 2


# ------------------------------------------------------------------------------------------------- failures


async def test_nonzero_exit_writes_scrubbed_error_sidecar(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    out = await d.finalize("Pic:\n" + _block(kind="image", prompt="x", output="bad.png", mode="fail"))
    assert out == "Pic:\n[file: bad.png]"
    err = json.loads(Path(media_env["staging"], "bad.png.error.json").read_text(encoding="utf-8"))
    assert "exited with code 3" in err["error"]
    assert "supersecretvalue" not in err["error"] and "[REDACTED]" in err["error"]
    assert set(err) == {"job_id", "error", "created_at"}


async def test_failure_without_deferred_support_renders_notice(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)], supports_deferred_media=False)
    out = await d.finalize("Pic:\n" + _block(kind="image", prompt="x", output="bad.png", mode="fail"))
    assert out.startswith("Pic:\n⚠️ ") and "bad.png" in out and "[file:" not in out
    assert "supersecretvalue" not in out


async def test_timeout_kills_handler_and_writes_error(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env, timeout_seconds=0.5)])
    out = await d.finalize(_block(kind="image", prompt="x", output="late.png", delay="30"))
    assert out == "[file: late.png]"
    err = json.loads(Path(media_env["staging"], "late.png.error.json").read_text(encoding="utf-8"))
    assert "timed out" in err["error"]
    await _wait_for(lambda: not _pid_alive(_records(media_env)[0]["pid"]), timeout=5)


async def test_pending_sidecar_counts_as_success(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    out = await d.finalize(
        _block(kind="image", prompt="x", output="p1.png", mode="pending")
        + "\n"
        + _block(kind="image", prompt="y", output="p2.png", mode="fail_after_pending")
    )
    assert out == "[file: p1.png]\n[file: p2.png]"
    for name in ("p1.png", "p2.png"):
        assert os.path.isfile(os.path.join(media_env["staging"], f"{name}.pending.json"))
        assert not os.path.exists(os.path.join(media_env["staging"], f"{name}.error.json"))


async def test_detached_worker_holding_inherited_fds_never_blocks(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env, timeout_seconds=8)])
    t0 = time.monotonic()
    out = await d.finalize(_block(kind="image", prompt="x", output="bg.png", mode="detach"))
    elapsed = time.monotonic() - t0
    child_pid = int(Path(str(media_env["log"]) + ".child").read_text(encoding="utf-8"))
    try:
        assert out == "[file: bg.png]"
        assert elapsed < 3.0, f"finalize waited {elapsed:.2f}s for a detached worker"
        assert _pid_alive(child_pid)
        assert not Path(media_env["staging"], "bg.png.error.json").exists()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child_pid, signal.SIGKILL)


async def test_failure_reason_uses_last_stderr_line_from_large_output(media_env: dict[str, Any]) -> None:
    script = media_env["tmp"] / "noisy.py"
    script.write_text(
        "import sys\nsys.stderr.write('noise\\n' * 50000)\nsys.stderr.write('final reason here\\n')\nsys.exit(7)\n",
        encoding="utf-8",
    )
    d = _dispatcher(media_env, [_rule(media_env, command=[sys.executable, str(script), "{output_path}"])])
    await d.finalize(_block(kind="image", prompt="x", output="noisy.png"))
    err = json.loads(Path(media_env["staging"], "noisy.png.error.json").read_text(encoding="utf-8"))
    assert err["error"] == "handler exited with code 7: final reason here"


async def test_zero_exit_without_output_is_a_failure(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    await d.finalize(_block(kind="image", prompt="x", output="none.png", mode="noop"))
    err = json.loads(Path(media_env["staging"], "none.png.error.json").read_text(encoding="utf-8"))
    assert "no output" in err["error"]


async def test_stale_error_sidecar_is_cleared_before_run(media_env: dict[str, Any]) -> None:
    stale = Path(media_env["staging"], "again.png.error.json")
    stale.write_text(json.dumps({"job_id": "old", "error": "old failure"}), encoding="utf-8")
    d = _dispatcher(media_env, [_rule(media_env)])
    assert await d.finalize(_block(kind="image", prompt="x", output="again.png")) == "[file: again.png]"
    assert not stale.exists()


async def test_missing_executable_never_raises(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env, command=["/nonexistent/handler-binary", "{output_path}"])])
    assert await d.finalize(_block(kind="image", prompt="x", output="nx.png")) == "[file: nx.png]"
    assert Path(media_env["staging"], "nx.png.error.json").exists()


async def test_finalize_without_blocks_is_identity(media_env: dict[str, Any]) -> None:
    d = _dispatcher(media_env, [_rule(media_env)])
    text = "Plain reply\n```python\nprint(1)\n```\n"
    assert await d.finalize(text) == text


# ------------------------------------------------------------------------------------------------- prompt


def _prompt_cfg(tmp_path: Path, rules: list[dict[str, Any]]) -> KesokuConfig:
    cfg = KesokuConfig(agent={"inline_media": rules, "disabled_tools": ["use_skill"]})
    cfg.agent_working_dir = str(tmp_path)
    return cfg


def test_prompt_section_absent_without_rules(tmp_path: Path) -> None:
    cfg = _prompt_cfg(tmp_path, [])
    assert build_inline_media_section("default", cfg) == ""
    with patch("kesoku.agent.prompt.get_config", return_value=cfg):
        prompt = build_sys_prompt(role="default")
    assert "# Inline Media" not in prompt
    assert "```media" not in prompt
    scoped = _prompt_cfg(tmp_path, [{"kind": "voice", "command": ["x"], "roles": ["singer"]}])
    with patch("kesoku.agent.prompt.get_config", return_value=scoped):
        assert build_sys_prompt(role="default") == prompt


def test_prompt_section_rendered_after_formatting_rules(tmp_path: Path) -> None:
    cfg = _prompt_cfg(
        tmp_path,
        [
            {"kind": "image", "ext": ".png", "command": ["x"], "required_fields": ["prompt"],
             "description": "Illustration of the current scene"},
            {"kind": "voice", "tag": "voice", "ext": ".wav", "command": ["y"], "required_fields": ["text"],
             "roles": ["singer"]},
        ],
    )
    section = build_inline_media_section("default", cfg)
    assert section.startswith("# Inline Media")
    assert "`image`" in section and "Illustration of the current scene" in section and "`prompt`" in section
    assert "`voice`" not in section
    assert "attach: false" in section and "`output`" in section and "[file: <name>]" in section
    assert "`voice` (renders as `[voice: <name>]`" in build_inline_media_section("Singer", cfg)
    with patch("kesoku.agent.prompt.get_config", return_value=cfg):
        prompt = build_sys_prompt(role="default")
    formatting = OUTPUT_FORMATTING_INSTRUCTIONS.strip()
    assert prompt.index(formatting) + len(formatting) + 2 == prompt.index(section)
    # The reply-channel rule still anchors right after the formatting rules.
    with_rule = apply_reply_channel_rule(prompt, "<<<REPLY>>>")
    assert with_rule.index("<<<REPLY>>>") < with_rule.index("# Inline Media")


def test_prompt_section_absent_when_limit_is_zero(tmp_path: Path) -> None:
    cfg = KesokuConfig(agent={"inline_media": [{"kind": "image", "command": ["x"]}], "inline_media_max_per_turn": 0})
    assert build_inline_media_section(None, cfg) == ""


@pytest.mark.asyncio
async def test_bracket_media_block_stray_tag_preview_and_unclosed_prose_safety(tmp_path: Path) -> None:
    """V8: `[media]...[/media]` parses, stray `[media]` before fence is stripped, unclosed never swallows prose."""
    handler = tmp_path / "gen.py"
    handler.write_text(
        "import pathlib, sys\npathlib.Path(sys.argv[1]).write_bytes(b'PNG')\n",
        encoding="utf-8",
    )
    rule = InlineMediaRule(
        kind="image",
        tag="file",
        default_ext=".png",
        command=[sys.executable, str(handler), "{output}"],
        sync_timeout_seconds=10.0,
    )

    # 1. Complete `[media]...[/media]` block is recognized, dispatched, and rewritten to `[file: ...]`.
    bracket_text = "前文\n[media]\nkind: image\nprompt: sunset\noutput: b1.png\n[/media]\n后文"
    assert len(find_media_blocks(bracket_text)) == 1
    assert strip_inline_media_for_preview(bracket_text) == "前文\n后文"
    disp1 = InlineMediaDispatcher(
        [rule], role=None, awd=str(tmp_path), staging_dir=str(tmp_path), supports_deferred_media=False
    )
    out1 = await disp1.finalize(bracket_text)
    assert "[file: b1.png]" in out1 and "[media]" not in out1 and "[/media]" not in out1
    assert (tmp_path / "b1.png").is_file()

    # 2. Stray `[media]` immediately before ```media fence produces 1 block and leaves no residual `[media]`.
    stray_before_fence = "开场\n[media]\n```media\nkind: image\nprompt: tower\noutput: b2.png\n```\n结尾"
    assert len(find_media_blocks(stray_before_fence)) == 1
    assert "[media]" not in strip_inline_media_for_preview(stray_before_fence)
    disp2 = InlineMediaDispatcher(
        [rule], role=None, awd=str(tmp_path), staging_dir=str(tmp_path), supports_deferred_media=False
    )
    out2 = await disp2.finalize(stray_before_fence)
    assert out2 == "开场\n[file: b2.png]\n结尾"

    # 3. Streaming partial bracket openers are hidden, and `[media]` inside ```text is ignored.
    assert strip_inline_media_for_preview("你好\n[me") == "你好"
    assert strip_inline_media_for_preview("你好\n[media]\nkind: image\nprompt: cat") == "你好"
    in_code = "示例：\n```text\n[media]\nkind: image\n[/media]\n```"
    assert find_media_blocks(in_code) == []
    assert strip_inline_media_for_preview(in_code) == in_code

    # 4. Unclosed `[media]` in final reply removes ONLY the `[media]` line and preserves all prose intact.
    unclosed_prose = "第一段。\n[media]\n第二段正文必须完整保留。\n第三段也不能丢。"
    assert find_media_blocks(unclosed_prose) == []
    assert "第二段正文必须完整保留。" in strip_inline_media_for_preview(unclosed_prose)
    disp4 = InlineMediaDispatcher(
        [rule], role=None, awd=str(tmp_path), staging_dir=str(tmp_path), supports_deferred_media=False
    )
    out4 = await disp4.finalize(unclosed_prose)
    assert out4.count("[media]") == 0
    assert "第一段。" in out4 and "第二段正文必须完整保留。" in out4 and "第三段也不能丢。" in out4


async def test_cross_turn_existing_output_is_disambiguated_to_preserve_history(media_env: dict[str, Any]) -> None:
    """K1: Reusing an explicit `output` name from an earlier turn never overwrites historical media on disk."""
    staging = Path(media_env["staging"])
    prior = staging / "shot1.png"
    prior.write_bytes(b"historical-turn-bytes")

    # Turn 10 reuses `output: shot1.png` -> streaming + finalize share one disambiguated name; prior file stays intact.
    d = _dispatcher(media_env, [_rule(media_env)], user_turn=10)
    block = _block(kind="image", prompt="new scene", output="shot1.png", delay="0.2")
    assert d.on_stream_text("Intro\n" + block) == 1
    out = await d.finalize("Intro\n" + block)
    assert out.startswith("Intro\n[file: shot1_") and out.endswith(".png]")
    new_name = out.split("[file: ", 1)[1].rstrip("]")
    assert new_name != "shot1.png"
    assert prior.read_bytes() == b"historical-turn-bytes"
    assert (staging / new_name).read_bytes() == b"media-bytes"
    assert len(_records(media_env)) == 1

    # Active `.pending.json` from another job also triggers disambiguation.
    (staging / "shot2.png.pending.json").write_text('{"job_id": "other"}', encoding="utf-8")
    d2 = _dispatcher(media_env, [_rule(media_env)], user_turn=11)
    out2 = await d2.finalize(_block(kind="image", prompt="another scene", output="shot2.png"))
    assert out2.startswith("[file: shot2_") and out2.endswith(".png]")
    assert out2 != "[file: shot2.png]"
    assert (staging / "shot2.png.pending.json").exists()

    # Explicit `attach: false` keeps exact requested path (caller referenced it explicitly).
    d3 = _dispatcher(media_env, [_rule(media_env)], user_turn=12)
    out3 = await d3.finalize(
        "Ref shot1.png\n" + _block(kind="image", prompt="overwrite", output="shot1.png", attach="false")
    )
    assert out3 == "Ref shot1.png"
    assert prior.read_bytes() == b"media-bytes"


@pytest.mark.asyncio
async def test_inline_media_attaches_cleaned_context_before_scoped_per_kind(media_env: dict[str, Any]) -> None:
    """`context_before` carries cleaned preceding narrative scoped since the last block of the same kind."""
    img_rule = _rule(media_env, kind="image", tag="file", ext=".png")
    voice_rule = _rule(media_env, kind="voice", tag="voice", ext=".wav")
    d = _dispatcher(media_env, [img_rule, voice_rule], user_turn=20)

    reply = (
        "第一段：小鸟上半身挤进出货口挡板，圆屁股卡在外头蹬空气。\n"
        "[file: roles/companion/stickers/01.gif]\n"
        "<details><summary>回执</summary>dice 1d20</details>\n"
        + _block(kind="voice", text="助けてよ", output="v1.wav")
        + "\n紧接着挡板咔哒一响。\n"
        + _block(kind="image", prompt="bird stuck in chute", output="img1.png", context_before="spoofed")
        + "\n第二段：转场后她对着主箱微微晃了晃尾羽。\n"
        + _block(kind="image", prompt="bird wiggling tail", output="img2.png")
    )
    assert d.on_stream_text(reply) == 3
    await d.finalize(reply)

    recs = {r["spec"]["output"]: r["spec"] for r in _records(media_env)}
    ctx1 = recs["img1.png"]["context_before"]
    assert "上半身挤进出货口挡板" in ctx1
    assert "紧接着挡板咔哒一响" in ctx1
    assert "stickers/01.gif" not in ctx1
    assert "dice 1d20" not in ctx1
    assert "助けてよ" not in ctx1
    assert ctx1 != "spoofed"

    ctx2 = recs["img2.png"]["context_before"]
    assert "对着主箱微微晃了晃尾羽" in ctx2
    assert "上半身挤进出货口挡板" not in ctx2


@pytest.mark.asyncio
async def test_inline_media_context_before_truncates_cleanly_on_long_prose(media_env: dict[str, Any]) -> None:
    """Long preceding text keeps the freshest tail snapped to a sentence boundary without over-trimming."""
    d = _dispatcher(media_env, [_rule(media_env)], user_turn=21)
    filler = "旧段落铺垫内容。" * 120
    fresh = "最新动作：小鸟圆屁股往玻璃柜门缝前狠狠一撅！"
    reply = filler + "\n\n" + fresh + "\n" + _block(kind="image", prompt="blast", output="tail.png")
    await d.finalize(reply)

    recs = _records(media_env)
    ctx = recs[0]["spec"]["context_before"]
    assert len(ctx) <= 800
    assert fresh in ctx
    assert not ctx.startswith("容。")

    # Exact-boundary tail must not drop the first valid sentence.
    d2 = _dispatcher(media_env, [_rule(media_env)], user_turn=22)
    first_keep = "必须保留的首句内容。"
    exact_tail = first_keep + "甲" * (800 - len(first_keep))
    reply2 = "前文。\n" + exact_tail + "\n" + _block(kind="image", prompt="exact", output="exact.png")
    await d2.finalize(reply2)
    ctx2 = _records(media_env)[-1]["spec"]["context_before"]
    assert ctx2.startswith(first_keep)


@pytest.mark.asyncio
async def test_inline_media_context_before_handles_fences_orphans_and_malformed_blocks(
    media_env: dict[str, Any],
) -> None:
    """Line-anchored code/tilde fences, stray `[media]` lines, and malformed blocks never corrupt `context_before`."""
    img_rule = _rule(media_env, kind="image", tag="file", ext=".png", required_fields=["prompt"])
    d = _dispatcher(media_env, [img_rule], user_turn=23)
    reply = (
        "行内代码 ```cmd``` 后的关键动作必须保留。\n"
        "~~~yaml\nfoo: secret_tilde\n~~~\n"
        "````markdown\n```text\ninner_code\n```\n````\n"
        "Malformed block below must not wipe context:\n"
        + _block(kind="image", output="bad.png")
        + "\n[media]\n"
        + _block(kind="image", prompt="valid shot", output="good.png")
    )
    await d.finalize(reply)
    recs = {r["spec"]["output"]: r["spec"] for r in _records(media_env)}
    ctx = recs["good.png"]["context_before"]
    assert "行内代码 ```cmd``` 后的关键动作必须保留。" in ctx
    assert "secret_tilde" not in ctx
    assert "inner_code" not in ctx
    assert "[media]" not in ctx


@pytest.mark.asyncio
async def test_inline_media_max_per_kind_caps_images_without_blocking_voice(media_env: dict[str, Any]) -> None:
    """Per-kind limits drop excess `image` blocks during streaming and finalize while leaving `voice` unaffected."""
    img_rule = _rule(media_env, kind="image", tag="file", ext=".png", required_fields=["prompt"])
    voice_rule = _rule(media_env, kind="voice", tag="voice", ext=".wav", required_fields=["text"])
    limits: dict[str, int] = {}
    d = _dispatcher(
        media_env,
        [img_rule, voice_rule],
        user_turn=24,
        max_per_kind_resolver=lambda: dict(limits),
    )

    # Round 1 (no limit yet) populates `_round_max_per_kind`, then `cancel_round` clears it before round 2 sets image=1.
    r1_block = _block(kind="image", prompt="r1 draft", output="r1.png") + "\n"
    assert d.on_stream_text(r1_block) == 1
    await d.cancel_round()
    limits["image"] = 1
    first = "First scene.\n" + _block(kind="image", prompt="shot 1", output="s1.png") + "\n"
    second = "Second beat.\n" + _block(kind="image", prompt="shot 2", output="s2.png") + "\n"
    voiced = "Spoken line.\n" + _block(kind="voice", text="おはよう", output="v1.wav") + "\n"

    assert d.on_stream_text(first) == 1
    assert d.on_stream_text(first + second) == 0  # 2nd image never spawns speculatively
    assert d.on_stream_text(first + second + voiced) == 1  # voice still dispatches

    rendered = await d.finalize(first + second + voiced)
    assert rendered == "First scene.\n[file: s1.png]\nSecond beat.\nSpoken line.\n[voice: v1.wav]\n"
    outputs = {r["spec"]["output"] for r in _records(media_env) if r["spec"]["output"] != "r1.png"}
    assert outputs == {"s1.png", "v1.wav"}
    staging = Path(media_env["staging"])
    assert (staging / "s1.png").exists()
    assert not (staging / "s2.png").exists()
    assert not (staging / "s2.png.error.json").exists()
    assert (staging / "v1.wav").exists()


@pytest.mark.asyncio
async def test_inline_media_max_per_kind_zero_drops_all_of_that_kind(media_env: dict[str, Any]) -> None:
    """A per-kind limit of 0 suppresses every block of that kind cleanly without writing error sidecars."""
    img_rule = _rule(media_env, kind="image", tag="file", ext=".png", required_fields=["prompt"])
    d = _dispatcher(media_env, [img_rule], user_turn=25, max_per_kind={"image": 0})
    reply = "Text only.\n" + _block(kind="image", prompt="blocked", output="no.png") + "\nEnd."
    assert d.on_stream_text(reply) == 0
    assert await d.finalize(reply) == "Text only.\nEnd."
    assert _records(media_env) == []
    assert not (Path(media_env["staging"]) / "no.png.error.json").exists()


@pytest.mark.asyncio
async def test_inline_media_max_per_kind_ignores_bad_resolver_values_and_bools(media_env: dict[str, Any]) -> None:
    """Malformed resolver outputs or `bool` values never break dispatch or wipe valid media blocks."""
    img_rule = _rule(media_env, kind="image", tag="file", ext=".png", required_fields=["prompt"])
    d = _dispatcher(
        media_env,
        [img_rule],
        user_turn=26,
        max_per_kind_resolver=lambda: {"image": "not-an-int", "voice": True},  # type: ignore[dict-item]
    )
    reply = "Ok.\n" + _block(kind="image", prompt="safe", output="safe.png")
    assert await d.finalize(reply) == "Ok.\n[file: safe.png]"
    assert (Path(media_env["staging"]) / "safe.png").exists()



