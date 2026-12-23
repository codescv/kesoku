"""Unit and integration tests for Japanese lexical prefetch, sense-group parsing, and proactive pre-warming."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

import pytest
from google.genai import types

import kesoku.config
import kesoku.gateway.chatbot.app.commands as commands_mod
from kesoku.agent.llm import GeminiLLM, LLMTurn, TextBlock
from kesoku.config import AppConfig, GeminiConfig, KesokuConfig, WorkspaceConfig
from kesoku.constants import MessageRole, MessageStatus
from kesoku.context import KesokuContext
from kesoku.db import DatabaseManager, Message
from kesoku.gateway.chatbot.app.adapter import AppChatbot
from kesoku.gateway.chatbot.app.lexical import (
    DEFAULT_LEXICAL_MODEL,
    LEXICAL_MAX_CONCURRENT,
    LEXICAL_MAX_WORDS_PER_GROUP,
    LEXICAL_PREFETCH_CAP,
    _match_lex_token,
    _parse_lexical_tokens,
    _render_lex_markdown,
    attach_spans,
    build_lexical_prompt,
    extract_japanese_sentences_from_segments,
    lexical_thinking_config_for_model,
    normalize_sentence_key,
    sanitize_lex_text,
    strip_ruby,
)
from kesoku.gateway.chatbot.app.protocol import ProtocolError, make_envelope, new_id
from kesoku.gateway.gateway import Gateway


class FakeLink:
    """Minimal in-memory relay link for lexical adapter tests."""

    def __init__(self) -> None:
        self.connected = True
        self.sent: list[dict[str, Any]] = []

    async def send(self, envelope: dict[str, Any]) -> bool:
        self.sent.append(envelope)
        return True

    async def stop(self) -> None:
        self.connected = False

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.sent if e.get("type") == event_type]


@pytest.fixture
async def lex_env(tmp_path, monkeypatch):
    """Build a gateway + AppChatbot wired to FakeLink for lexical RPC tests."""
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
    app_cfg = AppConfig(enabled=True, default_role="default")
    cfg.chatbots.app = [app_cfg]
    monkeypatch.setattr(kesoku.config, "_global_config", cfg)
    DatabaseManager(db_path).init_tables()
    (tmp_path / "roles" / "default").mkdir(parents=True)
    (tmp_path / "roles" / "default" / "intro.md").write_text("# default\n", encoding="utf-8")
    ctx = KesokuContext(config=cfg)
    gw = Gateway(context=ctx)
    link = FakeLink()
    bot = AppChatbot("app", gw, app_cfg, link=link)
    await asyncio.to_thread(bot.policy.seed_defaults_sync)
    yield {"bot": bot, "link": link, "gw": gw, "cfg": cfg, "ctx": ctx, "tmp": tmp_path}
    await bot.shutdown()


async def _rpc(e: dict[str, Any], event_type: str, payload: dict[str, Any], device: str = "dev-1") -> dict[str, Any]:
    req = make_envelope(event_type, payload, device_id=device, event_id=new_id("req"))
    await e["bot"].dispatch_request(req)
    replies = [m for m in e["link"].sent if m.get("reply_to") == req["id"]]
    assert replies, f"no reply for {event_type}"
    return replies[-1]


async def _create_session(e: dict[str, Any]) -> str:
    rep = await _rpc(e, "session.create", {})
    return rep["payload"]["session_id"]


# ------------------------------------------------------------------ pure helpers


def test_strip_ruby_and_sanitize() -> None:
    ruby_html = "<ruby>今日<rt>きょう</rt></ruby>は<ruby>晴<rp>(</rp><rt>は</rt><rp>)</rp></ruby>れ"
    assert strip_ruby(ruby_html) == "今日は晴れ"
    assert strip_ruby("今日(きょう)は晴（は）れ") == "今日は晴れ"
    assert strip_ruby("{音響|おんきょう}の{電源|でんげん}") == "音響の電源"
    # Non-kana parenthetical notes must be preserved.
    assert strip_ruby("東京（日本）") == "東京（日本）"
    # Idempotent stripping & extended kanji class (〆, 〇).
    assert strip_ruby("日本(にほん)(にっぽん)") == "日本"
    assert strip_ruby("〆(しめ)と〇(まる)") == "〆と〇"
    assert normalize_sentence_key("今日<br>は晴れ") == normalize_sentence_key("今日(きょう)は晴れ")
    assert sanitize_lex_text("<b><script>alert</script>マイク切って</b>  ") == "alertマイク切って"


def test_parse_json_with_nested_words_and_placeholders() -> None:
    words_many = [{"surface": f"語{i}", "reading": f"ご{i}", "gloss_zh": f"词{i}"} for i in range(15)]
    raw = json.dumps(
        [
            {
                "surface": "<b>音響の電源</b>",
                "reading": "おんきょうのでんげん",
                "pos": "名词短语",
                "gloss_zh": "音响的电源",
                "lemma": "-",
                "conj": "なし",
                "textbook": "「の」连接两个名词构成定语。",
                "colloquial": "舞台现场常直接说电源。",
                "note": "N/A",
                "words": words_many,
            },
            {
                "surface": "抜いてってば",
                "reading": "ぬいてってば",
                "pos": "动词短语",
                "gloss_zh": "快拔掉啦",
                "lemma": "抜く",
                "conj": "て形 + ってば",
                "words": [
                    {
                        "surface": "抜いて",
                        "reading": "ぬいて",
                        "pos": "动词",
                        "lemma": "抜く",
                        "conj": "て形",
                        "gloss_zh": "拔掉",
                    },
                    {
                        "surface": "ってば",
                        "reading": "ってば",
                        "pos": "终助词",
                        "lemma": "none",
                        "gloss_zh": "都说了啦",
                    },
                ],
            },
        ],
        ensure_ascii=False,
    )
    sentence = "音響の電源抜いてってば！"
    tokens = _parse_lexical_tokens("", raw, sentence=sentence)
    assert len(tokens) == 2

    first = tokens[0]
    assert first["surface"] == "音響の電源"
    assert first["start"] == 0 and first["end"] == 5
    # Empty placeholders stripped for optional fields.
    assert "lemma" not in first and "conj" not in first and "note" not in first
    # Capped at LEXICAL_MAX_WORDS_PER_GROUP (12).
    assert len(first["words"]) == LEXICAL_MAX_WORDS_PER_GROUP

    second = tokens[1]
    assert second["start"] == 5 and second["end"] == 11
    assert len(second["words"]) == 2
    assert "lemma" not in second["words"][1]

    md = _render_lex_markdown(second)
    assert "**抜いてってば**（ぬいてってば） · 动词短语" in md
    assert "- 释义：快拔掉啦" in md
    assert "- 逐词拆解：" in md and "抜いて（ぬいて） 拔掉" in md


def test_parse_json_code_fence_and_lenient_yaml_and_unparseable() -> None:
    fenced_json = (
        'Here is the analysis:\n```json\n'
        '{"tokens": [{"surface": "ちょっと", "reading": "ちょっと", "gloss_zh": "稍微"}]}\n```'
    )
    parsed = _parse_lexical_tokens("", fenced_json, sentence="ちょっと待って")
    assert len(parsed) == 1 and parsed[0]["surface"] == "ちょっと" and parsed[0]["start"] == 0 and parsed[0]["end"] == 4

    # Lenient YAML with unquoted colons & chatter.
    lenient_yaml = """分析结果如下：
- surface: マイク切って
  reading: まいくきって
  gloss_zh: 关掉麦克风: 口语省略を
  note: 提醒: 尽快处理
"""
    parsed_yaml = _parse_lexical_tokens("", lenient_yaml, sentence="マイク切って！")
    assert len(parsed_yaml) == 1
    assert parsed_yaml[0]["surface"] == "マイク切って"
    assert parsed_yaml[0]["gloss_zh"] == "关掉麦克风: 口语省略を"
    assert parsed_yaml[0]["start"] == 0 and parsed_yaml[0]["end"] == 6

    # Completely unparseable text with sentence context returns empty list (no cache poisoning).
    assert _parse_lexical_tokens("今日", "Sorry, I cannot analyze that.", sentence="今日は晴れ") == []


def test_attach_spans_and_offset_aware_matching_duplicate_words() -> None:
    sentence = "今日も今日とて元気です"
    raw_tokens = [
        {"surface": "今日", "reading": "きょう", "gloss_zh": "今天（第一次）"},
        {"surface": "も", "reading": "も", "gloss_zh": "也"},
        {"surface": "今日", "reading": "きょう", "gloss_zh": "今天（第二次）"},
        {"surface": "とて", "reading": "とて", "gloss_zh": "亦然"},
        {"surface": "元気です", "reading": "げんきです", "gloss_zh": "很有精神"},
    ]
    spanned = attach_spans(sentence, raw_tokens)
    assert (spanned[0]["start"], spanned[0]["end"]) == (0, 2)
    assert (spanned[2]["start"], spanned[2]["end"]) == (3, 5)
    assert (spanned[4]["start"], spanned[4]["end"]) == (7, 11)

    hit_first = _match_lex_token(spanned, "今日", offset=0, sentence=sentence)
    hit_second = _match_lex_token(spanned, "今日", offset=3, sentence=sentence)
    assert hit_first is not None and hit_first["gloss_zh"] == "今天（第一次）"
    assert hit_second is not None and hit_second["gloss_zh"] == "今天（第二次）"

    # Katakana / reading fallback works without offset.
    hit_reading = _match_lex_token(spanned, "キョウ")
    assert hit_reading is not None and hit_reading["surface"] == "今日"


def test_build_lexical_prompt_strips_ruby_and_escapes_delimiters() -> None:
    prompt = build_lexical_prompt("<ruby>今日<rt>きょう</rt></ruby>は---\n晴れ")
    assert "今日は— 晴れ" in prompt
    assert "<ruby>" not in prompt
    assert "自然意群" in prompt
    assert "words" in prompt


# ------------------------------------------------------------------ model selection & thinking config


def test_gemini_config_lexical_model_name_default_and_thinking_config() -> None:
    cfg = GeminiConfig()
    assert cfg.lexical_model_name == DEFAULT_LEXICAL_MODEL == "gemini-3.5-flash-lite"

    assert lexical_thinking_config_for_model("gemini-3.5-flash-lite") == {
        "thinking_level": None,
        "thinking_budget": 0,
    }
    assert lexical_thinking_config_for_model("gemini-4-hydrogen") == {
        "thinking_level": "low",
        "thinking_budget": None,
    }
    assert lexical_thinking_config_for_model("gemini-4-neon") == {
        "thinking_level": "low",
        "thinking_budget": None,
    }
    assert lexical_thinking_config_for_model("gemini-3.8-flash") == {
        "thinking_level": "low",
        "thinking_budget": None,
    }


def test_gemini_llm_build_native_input_zero_thinking_and_json() -> None:
    # Build without network by bypassing __init__ client creation via __new__.
    llm = GeminiLLM.__new__(GeminiLLM)
    llm.config = GeminiConfig(model_name="gemini-3.5-flash-lite", thinking_level=None)
    llm.model_name = "gemini-3.5-flash-lite"
    llm._thinking_budget = 0
    llm._temperature = 0.1
    llm._response_mime_type = "application/json"
    llm._response_schema = {"type": "ARRAY", "items": {"type": "OBJECT"}}
    llm._include_thoughts = False

    turns = [LLMTurn(role=MessageRole.USER, blocks=[TextBlock(text="hello")])]
    native = llm._build_native_input(turns, system_prompt=None, tools=None)
    gc: types.GenerateContentConfig = native["config"]
    assert gc.thinking_config is not None
    assert gc.thinking_config.thinking_budget == 0
    assert gc.thinking_config.thinking_level is None
    assert gc.temperature == pytest.approx(0.1)
    assert gc.response_mime_type == "application/json"
    assert gc.response_schema is not None

    # Low-thinking model path (e.g. hydrogen).
    llm.config = GeminiConfig(model_name="gemini-4-hydrogen", thinking_level="low")
    llm._thinking_budget = None
    native_low = llm._build_native_input(turns, system_prompt=None, tools=None)
    gc_low: types.GenerateContentConfig = native_low["config"]
    assert gc_low.thinking_config is not None
    assert gc_low.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert gc_low.thinking_config.include_thoughts is False


async def test_get_lexical_llm_selects_fast_gemini_and_falls_back_cleanly(lex_env, monkeypatch) -> None:
    bot = lex_env["bot"]
    created: list[dict[str, Any]] = []

    class FakeGeminiLLM:
        def __init__(self, config=None, **kwargs):
            self.config = config
            self.model_name = config.model_name
            self.kwargs = kwargs
            created.append({"config": config, **kwargs})

    monkeypatch.setattr(commands_mod, "GeminiLLM", FakeGeminiLLM)

    # 1. Default lexical_model_name ("gemini-3.5-flash-lite") -> thinking_budget=0, temperature=0.1, json
    llm1, model1 = bot.requests._get_lexical_llm()
    assert model1 == "gemini-3.5-flash-lite"
    assert created[-1]["thinking_budget"] == 0
    assert created[-1]["config"].thinking_level is None
    assert created[-1]["temperature"] == pytest.approx(0.1)
    assert created[-1]["response_mime_type"] == "application/json"
    assert created[-1]["response_schema"]["type"] == "ARRAY"
    assert created[-1]["include_thoughts"] is False
    # Subsequent call reuses cached instance.
    llm1_again, _ = bot.requests._get_lexical_llm()
    assert llm1_again is llm1
    assert len(created) == 1

    # 2. Fallback to search_model_name when lexical_model_name is unset.
    lex_env["cfg"].gemini.lexical_model_name = None
    lex_env["cfg"].gemini.search_model_name = "gemini-4-hydrogen"
    _llm2, model2 = bot.requests._get_lexical_llm()
    assert model2 == "gemini-4-hydrogen"
    assert created[-1]["thinking_budget"] is None
    assert created[-1]["config"].thinking_level == "low"

    # 3. Non-Gemini provider falls back to context.get_llm().
    lex_env["cfg"].agent.llm = "claude"
    fallback_sentinel = type("ClaudeStub", (), {"model_name": "claude-stub"})()
    seen_calls: list[dict[str, Any]] = []

    def fake_get_llm(*args, **kwargs):
        seen_calls.append(kwargs)
        return fallback_sentinel

    monkeypatch.setattr(lex_env["ctx"], "get_llm", fake_get_llm)
    llm3, model3 = bot.requests._get_lexical_llm()
    assert llm3 is fallback_sentinel
    assert model3 == "claude-stub"
    assert seen_calls == [{"thinking_level": "low"}]


# ------------------------------------------------------------------ RPC prefetch, spans, caps, dedup


class _StubLexLLM:
    def __init__(self, handler, model_name: str = "stub-flash-lite") -> None:
        self.handler = handler
        self.model_name = model_name
        self.calls: list[str] = []

    async def generate(self, prompt: str | None = None, **kwargs: Any) -> Any:
        self.calls.append(prompt or "")
        content = await self.handler(prompt or "")
        return type("Res", (), {"content": content})()


async def test_lexical_prefetch_ruby_cache_sharing_and_offset_disambiguation(lex_env, monkeypatch) -> None:
    sid = await _create_session(lex_env)

    payload_json = json.dumps(
        [
            {"surface": "今日", "reading": "きょう", "pos": "名词", "gloss_zh": "今天（首）"},
            {"surface": "も", "reading": "も", "pos": "助词", "gloss_zh": "也"},
            {"surface": "今日", "reading": "きょう", "pos": "名词", "gloss_zh": "今天（次）"},
            {"surface": "とて", "reading": "とて", "pos": "助词", "gloss_zh": "亦然"},
        ],
        ensure_ascii=False,
    )

    async def _gen(_prompt: str) -> str:
        return payload_json

    llm = _StubLexLLM(_gen)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)

    # 1. Prefetch with ruby-annotated text and NO token.
    pref = await _rpc(
        lex_env,
        "lexical.explain",
        {"session_id": sid, "text": "<ruby>今日<rt>きょう</rt></ruby>も今日(きょう)とて", "prefetch": True},
    )
    assert pref["type"] == "lexical.explain.result", pref
    pbody = pref["payload"]
    assert pbody["prefetched"] is True
    assert pbody["cached"] is False
    assert "token" not in pbody
    assert len(pbody["tokens"]) == 4
    assert (pbody["tokens"][0]["start"], pbody["tokens"][0]["end"]) == (0, 2)
    assert (pbody["tokens"][2]["start"], pbody["tokens"][2]["end"]) == (3, 5)
    assert len(llm.calls) == 1

    # 2. Second prefetch on plain text hits cache (zero extra LLM calls).
    pref2 = await _rpc(
        lex_env,
        "lexical.explain",
        {"session_id": sid, "text": "今日も今日とて", "prefetch": True},
    )
    assert pref2["payload"]["prefetched"] is True
    assert pref2["payload"]["cached"] is True
    assert len(llm.calls) == 1

    # 3. Interactive tap on plain text hits the ruby-prefetched cache and disambiguates by offset!
    tap0 = await _rpc(
        lex_env,
        "lexical.explain",
        {"session_id": sid, "text": "今日も今日とて", "token": "今日", "offset": 0},
    )
    tap3 = await _rpc(
        lex_env,
        "lexical.explain",
        {"session_id": sid, "text": "今日も今日とて", "token": "今日", "offset": 3},
    )
    assert tap0["payload"]["cached"] is True
    assert tap0["payload"]["token"]["gloss_zh"] == "今天（首）"
    assert tap3["payload"]["cached"] is True
    assert tap3["payload"]["token"]["gloss_zh"] == "今天（次）"
    assert len(llm.calls) == 1

    # 4. Model switch uses separate cache namespace.
    llm.model_name = "stub-model-v2"
    tap_v2 = await _rpc(
        lex_env,
        "lexical.explain",
        {"session_id": sid, "text": "今日も今日とて", "token": "今日", "offset": 0},
    )
    assert tap_v2["payload"]["cached"] is False
    assert len(llm.calls) == 2

    # 5. Validation errors: non-prefetch without token, negative offset, non-bool prefetch.
    bad_no_tok = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "今日も今日とて"})
    assert bad_no_tok["type"] == "error" and bad_no_tok["payload"]["code"] == "BAD_REQUEST"
    bad_off = await _rpc(
        lex_env, "lexical.explain", {"session_id": sid, "text": "今日も今日とて", "token": "今日", "offset": -1}
    )
    assert bad_off["type"] == "error" and bad_off["payload"]["code"] == "BAD_REQUEST"
    bad_pref = await _rpc(
        lex_env, "lexical.explain", {"session_id": sid, "text": "今日も今日とて", "prefetch": "yes"}
    )
    assert bad_pref["type"] == "error" and bad_pref["payload"]["code"] == "BAD_REQUEST"


async def test_lexical_inflight_sharing_and_failed_prefetch_retry(lex_env, monkeypatch) -> None:
    sid = await _create_session(lex_env)

    # Case 1: Prefetch succeeds while interactive tap awaits the same in-flight future.
    gate = asyncio.Event()
    started = asyncio.Event()

    async def _slow_ok(_prompt: str) -> str:
        started.set()
        await gate.wait()
        return json.dumps([{"surface": "おはよう", "reading": "おはよう", "gloss_zh": "早安"}], ensure_ascii=False)

    llm_ok = _StubLexLLM(_slow_ok)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm_ok)

    t_pref = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "おはよう！", "prefetch": True})
    )
    await started.wait()
    t_tap = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "おはよう！", "token": "おはよう", "offset": 0})
    )
    await asyncio.sleep(0.02)
    gate.set()
    r_pref, r_tap = await asyncio.gather(t_pref, t_tap)
    assert r_pref["type"] == "lexical.explain.result"
    assert r_tap["type"] == "lexical.explain.result"
    assert r_tap["payload"]["token"]["gloss_zh"] == "早安"
    assert r_tap["payload"]["cached"] is True
    assert len(llm_ok.calls) == 1

    # Case 2: Prefetch fails (unparseable/error) -> awaiting interactive tap retries cleanly & succeeds!
    gate2 = asyncio.Event()
    started2 = asyncio.Event()
    attempt = 0

    async def _fail_then_ok(_prompt: str) -> str:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            started2.set()
            await gate2.wait()
            return "not valid json or yaml at all"
        return json.dumps([{"surface": "おやすみ", "reading": "おやすみ", "gloss_zh": "晚安"}], ensure_ascii=False)

    llm_retry = _StubLexLLM(_fail_then_ok)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm_retry)

    t_pref2 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "おやすみ！", "prefetch": True})
    )
    await started2.wait()
    t_tap2 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "おやすみ！", "token": "おやすみ", "offset": 0})
    )
    await asyncio.sleep(0.02)
    gate2.set()
    r_pref2, r_tap2 = await asyncio.gather(t_pref2, t_tap2)
    assert r_pref2["type"] == "error"
    assert r_tap2["type"] == "lexical.explain.result"
    assert r_tap2["payload"]["token"]["gloss_zh"] == "晚安"
    assert attempt == 2
    assert lex_env["bot"].requests._lexical_active_calls == 0


async def test_lexical_concurrency_caps_return_busy(lex_env, monkeypatch) -> None:
    sid = await _create_session(lex_env)
    release = asyncio.Event()
    entered = 0
    all_two = asyncio.Event()
    all_four = asyncio.Event()

    async def _blocked(prompt: str) -> str:
        nonlocal entered
        entered += 1
        if entered >= LEXICAL_PREFETCH_CAP:
            all_two.set()
        if entered >= LEXICAL_MAX_CONCURRENT:
            all_four.set()
        await release.wait()
        return json.dumps([{"surface": "テスト", "reading": "てすと", "gloss_zh": "测试"}], ensure_ascii=False)

    llm = _StubLexLLM(_blocked)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)

    # Start 2 prefetches (fills LEXICAL_PREFETCH_CAP=2).
    p1 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト一", "prefetch": True})
    )
    p2 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト二", "prefetch": True})
    )
    await all_two.wait()

    # 3rd prefetch hits prefetch concurrency cap -> BUSY.
    p3 = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト三", "prefetch": True})
    assert p3["type"] == "error"
    assert p3["payload"]["code"] == "BUSY"
    assert "prefetch" in p3["payload"]["message"]

    # Interactive taps still have 2 slots left (up to LEXICAL_MAX_CONCURRENT=4).
    t3 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト三", "token": "テスト"})
    )
    t4 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト四", "token": "テスト"})
    )
    await all_four.wait()

    # 5th interactive tap hits LEXICAL_MAX_CONCURRENT -> BUSY.
    t5 = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト五", "token": "テスト"})
    assert t5["type"] == "error"
    assert t5["payload"]["code"] == "BUSY"

    release.set()
    results = await asyncio.gather(p1, p2, t3, t4)
    assert all(r["type"] == "lexical.explain.result" for r in results)
    assert lex_env["bot"].requests._lexical_active_calls == 0


async def test_lexical_does_not_poison_cache_on_unparseable_or_fallback(lex_env, monkeypatch) -> None:
    sid = await _create_session(lex_env)
    responses = iter(
        [
            "completely unparseable prose",
            json.dumps([{"surface": "晴れ", "reading": "はれ", "gloss_zh": "晴天"}], ensure_ascii=False),
        ]
    )

    async def _gen(_prompt: str) -> str:
        return next(responses)

    llm = _StubLexLLM(_gen)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)

    first = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "晴れです", "token": "晴れ"})
    assert first["type"] == "error"
    assert len(lex_env["bot"].requests._sentence_lexical_cache) == 0

    # Direct fallback-only write is also ignored.
    lex_env["bot"].requests._store_sentence_tokens(
        ("stub-flash-lite", "晴れです"),
        [{"surface": "晴れ", "fallback": True}],
    )
    assert len(lex_env["bot"].requests._sentence_lexical_cache) == 0

    # Retry succeeds and populates cache cleanly.
    second = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "晴れです", "token": "晴れ"})
    assert second["type"] == "lexical.explain.result"
    assert second["payload"]["token"]["gloss_zh"] == "晴天"


# ------------------------------------------------------------------ proactive pre-warm


def test_extract_japanese_sentences_from_segments() -> None:
    segs = [
        {"type": "bilingual", "ja_plain": "今日は晴れです", "ja": "今日(きょう)は晴れです", "zh": "今天晴天"},
        {"type": "bilingual", "jp_ruby": "<ruby>今日<rt>きょう</rt></ruby>は晴れです", "zh": "duplicate"},
        {
            "type": "card",
            "kind": "translation",
            "data": {"source": "你好世界", "target": "こんにちは、世界！"},
        },
        {
            "type": "card",
            "kind": "translation",
            "data": {"source": "Hello world", "target": "你好世界"},  # no Japanese kana -> skipped
        },
        {
            "type": "card",
            "kind": "lesson_card",
            "data": {
                "examples": [
                    {"ja": "駅(えき)まで歩(ある)く", "zh": "走到车站"},
                    {"ja": "電車に乗ります", "zh": "坐电车"},
                    {"ja": "これは5番目なのでスキップ", "zh": "超过4条上限"},
                ]
            },
        },
    ]
    extracted = extract_japanese_sentences_from_segments(segs)
    assert extracted == [
        "今日は晴れです",
        "こんにちは、世界！",
        "駅まで歩く",
        "電車に乗ります",
    ]

    variant_segs = [
        {
            "type": "card",
            "kind": "translation",
            "data": {
                "source": "我吃完了",
                "target": "すみません、これ、下げてもらえますか？",
                "variants": [
                    {"label": "结账致谢", "target": "ごちそうさまでした。"},
                    {"label": "更口语", "target": "もう食べ終わったよ！"},
                    {"label": "English", "target": "I'm done eating."},
                ],
            },
        },
    ]
    assert extract_japanese_sentences_from_segments(variant_segs) == [
        "すみません、これ、下げてもらえますか？",
        "ごちそうさまでした。",
        "もう食べ終わったよ！",
    ]


async def test_proactive_prewarm_on_message_final_populates_cache_and_bounds_concurrency(lex_env, monkeypatch) -> None:
    sid = await _create_session(lex_env)
    bot, gw = lex_env["bot"], lex_env["gw"]

    active = 0
    max_active = 0
    done_event = asyncio.Event()
    calls: list[str] = []

    async def _gen(prompt: str) -> str:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        calls.append(prompt)
        try:
            await asyncio.sleep(0.03)
            return json.dumps(
                [
                    {"surface": "今日", "reading": "きょう", "gloss_zh": "今天"},
                    {"surface": "また明日", "reading": "またあした", "gloss_zh": "明天见"},
                    {"surface": "駅まで歩く", "reading": "えきまであるく", "gloss_zh": "走到车站"},
                ],
                ensure_ascii=False,
            )
        finally:
            active -= 1
            if len(calls) >= 3 and active == 0:
                done_event.set()

    llm = _StubLexLLM(_gen)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)

    content = (
        "```bilingual\nja: 今日(きょう)は晴れ\nzh: 今天晴天\n```\n"
        "```card\nkind: translation\nsource: 明天见\ntarget: また明日！\n```\n"
        "```card\nkind: lesson_card\nexamples:\n  - ja: 駅まで歩く\n    zh: 走到车站\n```\n"
    )
    msg = Message(
        id=uuid.uuid4().hex,
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content=content,
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(msg)
    await bot.render_outgoing_message(msg)

    # message.final is delivered immediately before pre-warm completes.
    assert len(lex_env["link"].of_type("message.final")) == 1

    await asyncio.wait_for(done_event.wait(), timeout=2.0)
    # Yield once for store step after generate returns.
    await asyncio.sleep(0.02)

    assert len(calls) == 3
    assert max_active <= LEXICAL_PREFETCH_CAP

    # Subsequent tap hits the pre-warmed cache with zero extra LLM calls!
    tap = await _rpc(
        lex_env,
        "lexical.explain",
        {"session_id": sid, "text": "今日は晴れ", "token": "今日", "offset": 0},
    )
    assert tap["type"] == "lexical.explain.result"
    assert tap["payload"]["cached"] is True
    assert len(calls) == 3


async def test_proactive_prewarm_cancelled_cleanly_on_shutdown(lex_env, monkeypatch) -> None:
    sid = await _create_session(lex_env)
    bot, gw = lex_env["bot"], lex_env["gw"]
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _hang(_prompt: str) -> str:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "[]"

    llm = _StubLexLLM(_hang)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)

    msg = Message(
        id=uuid.uuid4().hex,
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="```bilingual\nja: マイク切って\nzh: 关掉麦克风\n```",
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(msg)
    await bot.render_outgoing_message(msg)
    await asyncio.wait_for(started.wait(), timeout=1.0)

    await bot.shutdown()
    await asyncio.wait_for(cancelled.wait(), timeout=1.0)
    await asyncio.sleep(0.01)
    assert not bot.requests._prewarm_tasks
    assert bot.requests._lexical_active_calls == 0


async def test_client_prefetch_joins_queued_prewarm_without_busy_and_tap_promotes(lex_env, monkeypatch) -> None:
    """S1 regression: 4-sentence prewarm queues 3 & 4 in `_sentence_inflight` so client prefetch never gets BUSY."""
    sid = await _create_session(lex_env)
    bot, gw = lex_env["bot"], lex_env["gw"]

    gate_12 = asyncio.Event()
    started_12 = asyncio.Event()
    started_sentences: list[str] = []

    async def _gen(prompt: str) -> str:
        for s in ("文一です", "文二です", "文三です", "文四です"):
            if s in prompt:
                started_sentences.append(s)
                if len(started_sentences) >= 2:
                    started_12.set()
                if s in ("文一です", "文二です"):
                    await gate_12.wait()
                return json.dumps(
                    [{"surface": s, "reading": s, "gloss_zh": f"释义:{s}"}],
                    ensure_ascii=False,
                )
        return "[]"

    llm = _StubLexLLM(_gen)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)

    content = "\n".join(
        f"```bilingual\nja: {s}\nzh: 中文{i}\n```"
        for i, s in enumerate(("文一です", "文二です", "文三です", "文四です"), 1)
    )
    msg = Message(
        id=uuid.uuid4().hex,
        session_id=sid,
        chatbot_id="app",
        channel_id=f"app:{sid}",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content=content,
        status=MessageStatus.PENDING,
    )
    await gw.db.save_message(msg)
    await bot.render_outgoing_message(msg)
    await asyncio.wait_for(started_12.wait(), timeout=1.0)

    # Sentences 1 & 2 are active (active_calls=2), sentences 3 & 4 are queued in `_sentence_inflight`.
    assert bot.requests._lexical_active_calls == LEXICAL_PREFETCH_CAP

    # Client prefetch for queued sentence 4 must join cleanly (NOT return BUSY).
    t_pref4 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "文四です", "prefetch": True})
    )
    # Interactive tap for queued sentence 3 promotes immediately while 1 & 2 are still blocked!
    tap3 = await asyncio.wait_for(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "文三です", "token": "文三です", "offset": 0}),
        timeout=1.0,
    )
    assert tap3["type"] == "lexical.explain.result"
    assert tap3["payload"]["token"]["gloss_zh"] == "释义:文三です"

    # Unblock 1 & 2 -> sentence 4 finishes on prewarm semaphore and resolves client prefetch 4!
    gate_12.set()
    r_pref4 = await asyncio.wait_for(t_pref4, timeout=1.0)
    assert r_pref4["type"] == "lexical.explain.result", r_pref4
    assert r_pref4["payload"]["prefetched"] is True
    assert r_pref4["payload"]["cached"] is True
    assert r_pref4["payload"]["tokens"][0]["surface"] == "文四です"

    await asyncio.sleep(0.02)
    # Exactly 4 total LLM calls (zero duplicates across prewarm, promoted tap, and client prefetch).
    assert len(started_sentences) == 4
    assert bot.requests._lexical_active_calls == 0


async def test_prewarm_gating_non_gemini_and_config_flag_and_cache_key_parity(lex_env, monkeypatch) -> None:
    """S2/S3/S4/S5 regression: config flag, non-Gemini skip, single-entry LLM cache, and tag-stripped key parity."""
    bot = lex_env["bot"]

    # Default Gemini config with lexical_prewarm=True -> enabled.
    assert bot._should_prewarm_lexical() is True

    # S3: Explicit AppConfig flag disables prewarm cleanly.
    bot.app_config.lexical_prewarm = False
    assert bot._should_prewarm_lexical() is False
    bot.app_config.lexical_prewarm = True

    # S2: Non-Gemini production provider (e.g. Claude) does NOT auto-prewarm.
    lex_env["cfg"].agent.llm = "claude"
    assert bot._should_prewarm_lexical() is False
    lex_env["cfg"].agent.llm = "gemini"

    # S4: Prewarm and handler share identical key even with `<br>` tags.
    sid = await _create_session(lex_env)

    async def _gen(_prompt: str) -> str:
        return json.dumps(
            [{"surface": "今日は晴れ", "reading": "きょうははれ", "gloss_zh": "今天晴"}],
            ensure_ascii=False,
        )

    llm = _StubLexLLM(_gen)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)
    warmed = await bot.requests.prewarm_lexical_sentences(["今日(きょう)<br>は晴れ"])
    assert warmed == 1
    tap = await _rpc(
        lex_env, "lexical.explain", {"session_id": sid, "text": "今日<br>は晴れ", "token": "今日は晴れ", "offset": 0}
    )
    assert tap["type"] == "lexical.explain.result"
    assert tap["payload"]["cached"] is True
    assert len(llm.calls) == 1


async def test_thinking_budget_zero_rejected_falls_back_to_low_then_unset(lex_env, monkeypatch) -> None:
    """S6 + S5 regression: thinking_budget=0 rejection falls back cleanly and single-entry LLM cache updates."""
    sid = await _create_session(lex_env)
    bot = lex_env["bot"]
    attempts: list[tuple[str, int | None, str | None]] = []

    class _FallbackGeminiLLM:
        def __init__(self, config=None, *, thinking_budget=None, **kwargs):
            self.config = config
            self.model_name = config.model_name
            self._thinking_budget = thinking_budget

        async def generate(self, prompt: str | None = None, **kwargs: Any) -> Any:
            attempts.append((self.model_name, self._thinking_budget, self.config.thinking_level))
            if self._thinking_budget == 0:
                raise RuntimeError("400 INVALID_ARGUMENT: thinking_budget 0 is not supported by this model")
            if self.config.thinking_level == "low":
                raise RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported")
            return type(
                "Res",
                (),
                {
                    "content": json.dumps(
                        [{"surface": "元気", "reading": "げんき", "gloss_zh": "健康"}],
                        ensure_ascii=False,
                    )
                },
            )()

    monkeypatch.setattr(commands_mod, "GeminiLLM", _FallbackGeminiLLM)
    lex_env["cfg"].gemini.lexical_model_name = "gemini-custom-test"

    res = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "元気です", "token": "元気"})
    assert res["type"] == "lexical.explain.result", res
    assert res["payload"]["token"]["gloss_zh"] == "健康"
    assert attempts == [
        ("gemini-custom-test", 0, None),
        ("gemini-custom-test", None, "low"),
        ("gemini-custom-test", None, None),
    ]
    # Single-entry cache updated to the working config; next sentence goes straight to (None, None).
    assert bot.requests._lexical_llm_entry is not None
    res2 = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "元気かな", "token": "元気"})
    assert res2["type"] == "lexical.explain.result"
    assert attempts[-1] == ("gemini-custom-test", None, None)
    assert len(attempts) == 4


async def test_lexical_prefetch_busy_is_quiet_while_interactive_busy_warns(
    lex_env, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """K6: prefetch BUSY rejections log at INFO (quiet=True), while interactive BUSY logs at WARNING."""
    import logging

    sid = await _create_session(lex_env)
    entered = 0
    all_two = asyncio.Event()
    all_four = asyncio.Event()
    release = asyncio.Event()

    async def _blocked(_prompt: str) -> str:
        nonlocal entered
        entered += 1
        if entered >= LEXICAL_PREFETCH_CAP:
            all_two.set()
        if entered >= LEXICAL_MAX_CONCURRENT:
            all_four.set()
        await release.wait()
        return json.dumps([{"surface": "テスト", "reading": "てすと", "gloss_zh": "测试"}], ensure_ascii=False)

    llm = _StubLexLLM(_blocked)
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.app.adapter"), "propagate", True)

    p1 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト甲", "prefetch": True})
    )
    p2 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト乙", "prefetch": True})
    )
    await all_two.wait()

    # Prefetch BUSY -> INFO only, zero WARNINGs.
    with caplog.at_level(logging.INFO, logger="kesoku.gateway.chatbot.app.adapter"):
        p3 = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト丙", "prefetch": True})
    assert p3["type"] == "error" and p3["payload"]["code"] == "BUSY"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(r.levelno == logging.INFO and "BUSY" in r.getMessage() for r in caplog.records)

    # Interactive BUSY -> WARNING.
    t3 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト丙", "token": "テスト"})
    )
    t4 = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト丁", "token": "テスト"})
    )
    await all_four.wait()

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="kesoku.gateway.chatbot.app.adapter"):
        t5 = await _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト戊", "token": "テスト"})
    assert t5["type"] == "error" and t5["payload"]["code"] == "BUSY"
    assert any(r.levelno == logging.WARNING and "BUSY" in r.getMessage() for r in caplog.records)

    release.set()
    await asyncio.gather(p1, p2, t3, t4)


async def test_lexical_queued_inflight_entry_busy_quiet_for_prefetch_only(
    lex_env, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """K6a: `_execute_inflight_entry` BUSY via shared future is quiet for prefetch and warns for interactive."""
    import logging

    from kesoku.gateway.chatbot.app.commands import _InflightLexical
    from kesoku.gateway.chatbot.app.protocol import ProtocolError

    sid = await _create_session(lex_env)
    bot = lex_env["bot"]
    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.app.adapter"), "propagate", True)

    llm = _StubLexLLM(lambda _p: asyncio.sleep(0, result="[]"))
    monkeypatch.setattr(lex_env["ctx"], "get_llm", lambda *a, **k: llm)

    # 1. Queued prefetch entry rejected inside `_execute_inflight_entry` -> waiter gets quiet BUSY (INFO, 0 WARNINGs).
    model_key = llm.model_name
    pref_key = (model_key, "テスト己")
    loop = asyncio.get_running_loop()
    pref_entry = _InflightLexical(future=loop.create_future(), prefetch=True, queued=True)
    bot.requests._sentence_inflight[pref_key] = pref_entry
    bot.requests._lexical_active_calls = LEXICAL_PREFETCH_CAP

    waiter_pref = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト己", "prefetch": True})
    )
    await asyncio.sleep(0.02)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="kesoku.gateway.chatbot.app.adapter"):
        with pytest.raises(ProtocolError) as pref_exc:
            await bot.requests._execute_inflight_entry(
                pref_key, pref_entry, "テスト己", "", llm=llm, is_prefetch=True
            )
        pref_res = await waiter_pref

    assert pref_exc.value.code == "BUSY" and pref_exc.value.quiet is True
    assert pref_res["type"] == "error" and pref_res["payload"]["code"] == "BUSY"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(r.levelno == logging.INFO and "BUSY" in r.getMessage() for r in caplog.records)

    # 2. Queued interactive entry rejected inside `_execute_inflight_entry` -> waiter gets non-quiet BUSY (WARNING).
    inter_key = (model_key, "テスト庚")
    inter_entry = _InflightLexical(future=loop.create_future(), prefetch=False, queued=True)
    bot.requests._sentence_inflight[inter_key] = inter_entry
    bot.requests._lexical_active_calls = LEXICAL_MAX_CONCURRENT

    waiter_inter = asyncio.create_task(
        _rpc(lex_env, "lexical.explain", {"session_id": sid, "text": "テスト庚", "token": "テスト"})
    )
    await asyncio.sleep(0.02)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="kesoku.gateway.chatbot.app.adapter"):
        with pytest.raises(ProtocolError) as inter_exc:
            await bot.requests._execute_inflight_entry(
                inter_key, inter_entry, "テスト庚", "テスト", llm=llm, is_prefetch=False
            )
        inter_res = await waiter_inter

    bot.requests._lexical_active_calls = 0
    assert inter_exc.value.code == "BUSY" and inter_exc.value.quiet is False
    assert inter_res["type"] == "error" and inter_res["payload"]["code"] == "BUSY"
    assert any(r.levelno == logging.WARNING and "BUSY" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_lexical_unparseable_response_logs_single_line_raw_preview(
    lex_env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """K3: unparseable lexical LLM responses log a single-line WARNING preview truncated to 160 chars."""
    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.app.commands"), "propagate", True)
    raw_bad = "not-json line1\nline2 " + ("X" * 200) + "TAIL_MARKER"
    llm = _StubLexLLM(lambda _p: asyncio.sleep(0, result=raw_bad))

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kesoku.gateway.chatbot.app.commands"):
        with pytest.raises(ProtocolError) as exc_info:
            await lex_env["bot"].requests._generate_sentence_tokens("今日は晴れです", "今日", llm=llm)

    assert exc_info.value.code == "INTERNAL"
    assert exc_info.value.message == "unparseable lexical analysis response"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    msg = warnings[0]
    assert "\n" not in msg and "\r" not in msg
    assert repr(raw_bad[:160]) in msg
    assert "TAIL_MARKER" not in msg
    assert f"len={len(raw_bad)}" in msg


@pytest.mark.asyncio
async def test_lexical_json_repair_and_bounded_retry_on_truncated_json(
    lex_env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """K2: trailing commas/control chars parse cleanly; truncated JSON retries once without caching partials."""
    # 1. Trailing comma + raw newline inside string + trailing prose after `]` parses cleanly on first try.
    messy_json = (
        '[\n  {\n    "surface": "もう",\n    "reading": "もう",\n    "pos": "副词",\n'
        '    "gloss_zh": "真是的",\n    "colloquial": "表示抱怨\n或无奈",\n  },\n]\nExtra trailing note [ignored]'
    )
    parsed = _parse_lexical_tokens("もう", messy_json, sentence="もう！")
    assert len(parsed) == 1 and parsed[0]["surface"] == "もう" and parsed[0]["gloss_zh"] == "真是的"

    # 2. Truncated JSON prefix never parses into partial tokens; `_generate_sentence_tokens` retries once and succeeds.
    truncated = '[\n  {\n    "surface": "もう",\n    "reading": "もう",\n    "colloquial": "日常对话中表示抱怨'
    assert _parse_lexical_tokens("もう", truncated, sentence="もう！") == []

    valid = json.dumps(
        [{"surface": "もう", "reading": "もう", "pos": "副词", "gloss_zh": "真是的"}],
        ensure_ascii=False,
    )
    calls = 0

    class _RetryingStubLLM:
        model_name = "stub-flash-lite"

        async def generate(self, prompt: str | None = None, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                return type("Res", (), {"content": truncated, "finish_reason": "MAX_TOKENS"})()
            return type("Res", (), {"content": valid, "finish_reason": "STOP"})()

    tokens = await lex_env["bot"].requests._generate_sentence_tokens("もう！", "もう", llm=_RetryingStubLLM())
    assert calls == 2
    assert len(tokens) == 1 and tokens[0]["gloss_zh"] == "真是的"

    # 3. Persistent truncated JSON fails after 1 retry (2 total calls) and logs len + finish_reason in 1 WARNING.
    monkeypatch.setattr(logging.getLogger("kesoku.gateway.chatbot.app.commands"), "propagate", True)
    fail_calls = 0

    class _AlwaysTruncatedLLM:
        model_name = "stub-flash-lite"

        async def generate(self, prompt: str | None = None, **kwargs: Any) -> Any:
            nonlocal fail_calls
            fail_calls += 1
            return type("Res", (), {"content": truncated, "finish_reason": "MAX_TOKENS"})()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kesoku.gateway.chatbot.app.commands"):
        with pytest.raises(ProtocolError) as exc_info:
            await lex_env["bot"].requests._generate_sentence_tokens("もう！", "もう", llm=_AlwaysTruncatedLLM())
    assert fail_calls == 2
    assert exc_info.value.code == "INTERNAL"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f"len={len(truncated)}" in warnings[0] and "finish_reason=MAX_TOKENS" in warnings[0]


def test_lexical_json_repairs_stray_bullet_and_diff_prefixes() -> None:
    """Play-Log v32 K1: stray `- {` / `+ {` line prefixes emitted inside JSON arrays parse cleanly."""
    raw_with_stray = """[
  {
    "surface": "あーもう",
    "reading": "あーもう",
    "pos": "感叹词",
    "gloss_zh": "啊真是够了",
    "words": [
      {"surface": "あー", "reading": "あー", "pos": "感叹词", "gloss_zh": "啊"},
      - {"surface": "もう", "reading": "もう", "pos": "副词", "gloss_zh": "够了"}
    ]
  },
  +  {
    "surface": "見たくない",
    "reading": "みたくない",
    "pos": "形容词短语",
    "gloss_zh": "不想看",
    "words": [
      {"surface": "見", "reading": "み", "pos": "动词", "gloss_zh": "看"},
      + {"surface": "たくない", "reading": "たくない", "pos": "助动词", "gloss_zh": "不想"}
    ]
  }
]"""
    parsed = _parse_lexical_tokens("見たくない", raw_with_stray, sentence="あーもう！見たくない")
    assert [t["surface"] for t in parsed] == ["あーもう", "見たくない"]
    assert [w["surface"] for w in parsed[0]["words"]] == ["あー", "もう"]
    assert [w["surface"] for w in parsed[1]["words"]] == ["見", "たくない"]



