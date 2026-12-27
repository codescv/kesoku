"""Unit tests for kesoku.utils.ui_markup (```ui blocks, <details>, multiselect answers)."""

from kesoku.utils.ui_markup import (
    UiQuestion,
    collapse_ui_blocks,
    extract_ui_options,
    find_first_ui_block,
    format_multi_selection,
    parse_multi_selection,
    parse_ui_block_body,
    render_details_as_text,
    render_question_as_text,
)


def test_parse_select_body() -> None:
    """A strict-YAML select body parses with max=1."""
    q = parse_ui_block_body("type: select\nprompt: P?\noptions:\n  - a\n  - b [x]\n")
    assert q == UiQuestion(prompt="P?", options=["a", "b [x]"], multi=False, max=1)


def test_parse_select_ignores_max() -> None:
    """max is only meaningful for multiselect."""
    q = parse_ui_block_body("type: select\nprompt: P\noptions: [a, b]\nmax: 2\n")
    assert q is not None and q.max == 1


def test_parse_multiselect_body() -> None:
    """Multiselect max defaults to len(options), is clamped, and accepts numeric strings."""
    assert parse_ui_block_body("type: multiselect\nprompt: P\noptions: [a, b, c]\n").max == 3
    assert parse_ui_block_body("type: multiselect\nprompt: P\noptions: [a, b, c]\nmax: 0\n").max == 1
    assert parse_ui_block_body("type: MultiSelect\nprompt: P\noptions: [a, b, c]\nmax: '2'\n").max == 2


def test_parse_with_comments_like_prompt_example() -> None:
    """YAML comments (as in the prompt example) are ignored."""
    body = "type: multiselect   # select | multiselect\nprompt: P\noptions:\n  - a\n  - b\nmax: 1   # only multi\n"
    q = parse_ui_block_body(body)
    assert q is not None and q.multi and q.max == 1 and q.options == ["a", "b"]


def test_lenient_fallback_keeps_options_verbatim() -> None:
    """Options that YAML would turn into lists/bools/numbers are read verbatim from their lines."""
    q = parse_ui_block_body('type: select\nprompt: "Q: x"\noptions:\n  - [a] first\n  - yes\n  - 2\n  - "quoted"\n')
    assert q is not None
    assert q.options == ["[a] first", "yes", "2", "quoted"]


def test_parse_drops_empty_options_and_rejects_invalid() -> None:
    """Blank options are dropped; missing pieces return None; omitted type defaults to select."""
    assert parse_ui_block_body("type: select\nprompt: P\noptions:\n  - ''\n  - a\n").options == ["a"]
    assert parse_ui_block_body("type: select\nprompt: P\noptions: []\n") is None
    assert parse_ui_block_body("type: select\nprompt: ''\noptions: [a]\n") is None
    assert parse_ui_block_body("prompt: P\noptions: [a]\n") == UiQuestion(prompt="P", options=["a"], multi=False, max=1)
    assert parse_ui_block_body("type: unknown\nprompt: P\noptions: [a]\n") is None
    assert parse_ui_block_body("- just\n- a list\n") is None


def test_find_first_ui_block() -> None:
    """Only the first fenced block is returned; text without blocks returns (None, None)."""
    text = "x\n```ui\ntype: select\nprompt: A\noptions: [1]\n```\n```ui\ntype: select\nprompt: B\noptions: [2]\n```"
    match, q = find_first_ui_block(text)
    assert match is not None and q is not None and q.prompt == "A"
    assert find_first_ui_block("no blocks") == (None, None)
    assert find_first_ui_block(None) == (None, None)
    # Inline mention without a fenced line is not a block.
    assert find_first_ui_block("use ```ui blocks") == (None, None)


def test_find_first_ui_block_invalid_returns_match_without_question() -> None:
    """An invalid first block yields a match but no question."""
    match, q = find_first_ui_block("```ui\nnot: valid\n```")
    assert match is not None and q is None


def test_extract_ui_options() -> None:
    """Options and multi flag of the interactive block."""
    assert extract_ui_options("```ui\ntype: multiselect\nprompt: P\noptions: [a, b]\n```") == (["a", "b"], True)
    assert extract_ui_options("plain") == ([], False)


def test_multi_selection_round_trip() -> None:
    """Multiselect answers are formatted as 选择：A；B and parsed back."""
    text = format_multi_selection(["A", "B C"])
    assert text == "选择：A；B C"
    assert parse_multi_selection(text) == ["A", "B C"]
    assert parse_multi_selection("  选择：A；；B ") == ["A", "B"]
    assert parse_multi_selection("A；B") is None
    assert parse_multi_selection("选择：") is None
    assert parse_multi_selection(None) is None


def test_parse_multi_selection_respects_parentheses_and_separate_stacks() -> None:
    """Semicolons inside balanced () or （） subtitles do not split choices; stray ASCII parens do not hijack （）."""
    assert parse_multi_selection("选择：选项A（效果：回血；消耗：10MP）；选项B（普通）") == [
        "选项A（效果：回血；消耗：10MP）",
        "选项B（普通）",
    ]
    assert parse_multi_selection("选择：选项A（开心 :)；好感+2）；选项B") == [
        "选项A（开心 :)；好感+2）",
        "选项B",
    ]
    assert parse_multi_selection("选择：选项A（先看这里；详情 (未闭合）；选项B") == [
        "选项A（先看这里；详情 (未闭合）",
        "选项B",
    ]
    assert parse_multi_selection("选择：Plan A (step 1；step 2)；Plan B") == [
        "Plan A (step 1；step 2)",
        "Plan B",
    ]


def test_collapse_ui_blocks() -> None:
    """Valid blocks collapse to plain prompt text (stripping fences and options); invalid blocks stay."""
    first = "```ui\ntype: select\nprompt: A?\noptions: [x, y]\n```"
    second = "```ui\nprompt: B?\noptions: [x, z]\n```"
    invalid = "```ui\nbroken\n```"
    out = collapse_ui_blocks(f"t\n{first}\n{second}\n{invalid}")
    assert out == f"t\nA?\nB?\n{invalid}"
    assert collapse_ui_blocks(out) == out  # idempotent on collapsed output
    assert collapse_ui_blocks("plain") == "plain"
    assert collapse_ui_blocks(first) == "A?"


def test_render_fallbacks() -> None:
    """Plain-text renderings for platforms without interactive components."""
    assert render_details_as_text(" T ", "\nB\n") == "**T**\n\nB"
    assert render_details_as_text("", "B") == "B"
    assert render_details_as_text("T", "") == "**T**"
    assert render_question_as_text("Q?", ["a", "b"]) == "Q?\n1. a\n2. b"
    assert render_question_as_text("Q?", ["a", "b"], multi=True, max_choices=2) == "Q?\n(select up to 2)\n1. a\n2. b"


def test_inline_bilingual_with_spoiler_and_voice() -> None:
    from kesoku.gateway.chatbot.base import parse_message_content

    raw = (
        "舞台灯光亮起。\n\n"
        "> 今夜(こんや)はどの物語(ものがたり)にしようか、小張(シャオジャン)？\n"
        "<spoiler>今晚要听哪一个故事呀，小张？</spoiler>\n"
        "[voice: /tmp/theater_open.wav]\n\n"
        "选一个方向吧。"
    )
    segs = parse_message_content(raw, rich_blocks=True)
    bilinguals = [s for s in segs if s["type"] == "bilingual"]
    voices = [s for s in segs if s["type"] == "voice"]
    assert len(bilinguals) == 1
    assert len(voices) == 0  # folded into bilingual segment
    b = bilinguals[0]
    assert b["ja_plain"] == "今夜はどの物語にしようか、小張？"
    assert b["zh"] == "今晚要听哪一个故事呀，小张？"
    assert b["voice"] == {"ref": "/tmp/theater_open.wav"}


def test_inline_bilingual_fullwidth_ruby_and_plain_zh() -> None:
    from kesoku.gateway.chatbot.base import parse_message_content

    raw = (
        "> 「……ふふ、そんなに熱心（ねっしん）に見（み）つめられたら、ちょっと照（て）れちゃうじゃない。」\n"
        "“……呵呵，被你这么热切地盯着看，我也会有点害羞的呀。”"
    )
    segs = parse_message_content(raw, rich_blocks=True)
    assert len(segs) == 1
    b = segs[0]
    assert b["type"] == "bilingual"
    assert "熱心" in b["ja_plain"]
    assert any(p.get("rt") == "ねっしん" for p in b["ruby_parts"])
    assert b["zh"] == "“……呵呵，被你这么热切地盯着看，我也会有点害羞的呀。”"


_MULTI_LINE_QUOTE = (
    "### ① 原文\n"
    "> 森(もり)さんは　毎晩(まいばん)　テレビを　見(み)る。\n"
    "> 甲(こう)：明日(あした)　ボーリングに　行(い)かない？ / "
    "乙(おつ)：ごめん。　明日(あした)は　仕事(しごと)が　あるから…\n"
    "<spoiler>森先生每天晚上看电视。\n"
    "甲：明天去打保龄球怎么样？ / 乙：抱歉，明天还有工作……</spoiler>\n\n"
    "### ② 下一题"
)


def test_inline_bilingual_multi_line_quote_and_multi_line_spoiler() -> None:
    """Consecutive `> ja` lines + a `<spoiler>` spanning lines become ONE bilingual segment keeping `\\n`."""
    from kesoku.gateway.chatbot.base import parse_message_content

    segs = parse_message_content(_MULTI_LINE_QUOTE, rich_blocks=True)
    assert [s["type"] for s in segs] == ["text", "bilingual", "text"]
    b = segs[1]
    assert b["ja_plain"] == (
        "森さんは　毎晩　テレビを　見る。\n甲：明日　ボーリングに　行かない？ / 乙：ごめん。　明日は　仕事が　あるから…"
    )
    assert b["zh"] == "森先生每天晚上看电视。\n甲：明天去打保龄球怎么样？ / 乙：抱歉，明天还有工作……"
    assert "\n" in b["ja_html"] and "<ruby>森<rt>もり</rt></ruby>" in b["ja_html"]
    assert any(p["base"] == "仕事" and p.get("rt") == "しごと" for p in b["ruby_parts"])
    assert "".join(p["base"] for p in b["ruby_parts"]) == b["ja_plain"]
    assert "speaker" not in b  # multi-line quotes never guess a speaker
    assert all("<spoiler>" not in (s.get("content") or "") for s in segs)
    assert segs[2]["content"].strip() == "### ② 下一题"


def test_inline_bilingual_multi_line_variants() -> None:
    """Single-line spoiler after multiple quote lines, `||bar||`, voice tag, and the kana requirement."""
    from kesoku.gateway.chatbot.base import parse_message_content
    from kesoku.utils.ui_markup import INLINE_BILINGUAL_RE, parse_inline_bilingual_match

    raw = "> 今日(きょう)は\n> いい天気(てんき)ですね。\n<spoiler>今天天气真好。</spoiler>\n[voice: /tmp/a.wav]"
    segs = parse_message_content(raw, rich_blocks=True)
    assert len(segs) == 1 and segs[0]["type"] == "bilingual"
    assert segs[0]["ja_plain"] == "今日は\nいい天気ですね。"
    assert segs[0]["zh"] == "今天天气真好。"
    assert segs[0]["voice"] == {"ref": "/tmp/a.wav"}

    bar = parse_message_content("> 行(い)こう。\n> 早(はや)く！\n||走吧。\n快点！||", rich_blocks=True)
    assert bar[0]["type"] == "bilingual" and bar[0]["zh"] == "走吧。\n快点！"

    # Kana only on the second quote line still counts.
    m = INLINE_BILINGUAL_RE.search("> 東京\n> へ行きます\n<spoiler>去东京</spoiler>")
    assert m is not None
    seg = parse_inline_bilingual_match(m)
    assert seg is not None and seg["ja_plain"] == "東京\nへ行きます"

    # A quote with no kana at all is never a bilingual pair.
    assert INLINE_BILINGUAL_RE.search("> 中文引用\n> 第二行\n<spoiler>翻译</spoiler>") is None
    # A spoiler body is capped (no runaway match across a code fence).
    fenced = "> 行(い)こう。\n<spoiler>走吧\n```\ncode\n```\n</spoiler>"
    assert all(s["type"] != "bilingual" for s in parse_message_content(fenced, rich_blocks=True))


def test_inline_bilingual_single_line_behaviour_unchanged() -> None:
    """The classic 2-line form keeps speaker extraction."""
    from kesoku.gateway.chatbot.base import parse_message_content

    segs = parse_message_content("> ハナ：おはよう！\n<spoiler>花：早上好！</spoiler>", rich_blocks=True)
    assert segs[0]["type"] == "bilingual"
    assert segs[0]["speaker"] == "花" and segs[0]["ja_plain"] == "おはよう！" and segs[0]["zh"] == "早上好！"


def test_parse_structured_option_items_and_layout() -> None:
    """Dict options derive canonical string values while metadata goes to `option_items`."""
    body = (
        "type: select\n"
        "prompt: Pick a partner\n"
        "layout: Cards\n"
        "options:\n"
        "  - {name: Alpha, subtitle: Lead, avatar: '[file: chars/alpha.png]'}\n"
        "  - {label: Beta}\n"
        "  - {value: gamma-id, name: Gamma, desc: Support}\n"
        "  - Plain option\n"
        "  - {subtitle: no name}\n"
    )
    q = parse_ui_block_body(body)
    assert q is not None
    assert q.options == ["Alpha（Lead）", "Beta", "gamma-id", "Plain option"]
    assert all(isinstance(o, str) for o in q.options)
    assert q.layout == "cards"
    assert q.option_items == (
        {"value": "Alpha（Lead）", "name": "Alpha", "subtitle": "Lead", "avatar": "chars/alpha.png"},
        {"value": "Beta", "name": "Beta"},
        {"value": "gamma-id", "name": "Gamma", "subtitle": "Support"},
        {"value": "Plain option"},
    )
    seg = q.to_segment(rich=True)
    assert seg["layout"] == "cards" and seg["option_items"][0]["avatar"] == "chars/alpha.png"
    plain = q.to_segment()
    assert "layout" not in plain and "option_items" not in plain
    assert plain["choices"] == q.options


def test_plain_options_keep_legacy_shape() -> None:
    """Without dict options `option_items` stays empty; unknown layouts are dropped; numbers stay verbatim."""
    q = parse_ui_block_body("prompt: P\nlayout: grid\noptions:\n  - 1.10\n  - b\n")
    assert q is not None and q.options == ["1.10", "b"]
    assert q.layout is None and q.option_items == ()
    assert q.to_segment(rich=True) == q.to_segment()
    listed = parse_ui_block_body("prompt: P\nlayout: list\noptions: [a, b]\n")
    assert listed is not None and listed.layout == "list" and listed.to_segment(rich=True)["layout"] == "list"


def test_structured_options_stay_compatible_with_plain_helpers() -> None:
    """`extract_ui_options` / `collapse_ui_blocks` keep working with dict options."""
    text = "Intro\n```ui\nprompt: Who?\noptions:\n  - {name: Alpha, subtitle: Lead}\n  - Other\n```\n"
    assert extract_ui_options(text) == (["Alpha（Lead）", "Other"], False)
    assert collapse_ui_blocks(text).strip() == "Intro\nWho?"


def test_accidental_yaml_mapping_options_stay_verbatim() -> None:
    """`- Beta [file: x]` (a YAML mapping by accident) and unknown-key dicts keep the legacy verbatim parsing."""
    q = parse_ui_block_body("prompt: P\noptions:\n  - Alpha\n  - Beta [file: /tmp/x.png]\n  - 'Note: later'\n")
    assert q is not None and q.options == ["Alpha", "Beta [file: /tmp/x.png]", "Note: later"]
    assert q.option_items == ()
    mixed = parse_ui_block_body("prompt: P\noptions:\n  - {Name: Alpha, Avatar: a.png}\n  - Other\n")
    assert mixed is not None and mixed.option_items[0] == {"value": "Alpha", "name": "Alpha", "avatar": "a.png"}


def test_parse_multiselect_option_groups_and_subtitles() -> None:
    """Structured options preserve `group` and `subtitle` in `option_items` and `to_segment(rich=True)`."""
    body = (
        "type: multiselect\n"
        "prompt: Choose upgrades\n"
        "options:\n"
        "  - {name: Slash, subtitle: 'Replace Strike (+2 dmg)', group: Alice}\n"
        "  - {name: Guard, desc: 'Keep current kit', Group: Alice}\n"
        "  - {name: Fireball, subtitle: 'AoE', group: Bob}\n"
        "  - {name: Extra Potion, group: '   '}\n"
        "  - Plain bonus\n"
    )
    q = parse_ui_block_body(body)
    assert q is not None
    assert q.multi is True
    assert q.max == 5
    assert q.layout is None
    assert q.options == [
        "Slash（Replace Strike (+2 dmg)）",
        "Guard（Keep current kit）",
        "Fireball（AoE）",
        "Extra Potion",
        "Plain bonus",
    ]
    assert q.option_items == (
        {
            "value": "Slash（Replace Strike (+2 dmg)）",
            "name": "Slash",
            "subtitle": "Replace Strike (+2 dmg)",
            "group": "Alice",
        },
        {
            "value": "Guard（Keep current kit）",
            "name": "Guard",
            "subtitle": "Keep current kit",
            "group": "Alice",
        },
        {
            "value": "Fireball（AoE）",
            "name": "Fireball",
            "subtitle": "AoE",
            "group": "Bob",
        },
        {"value": "Extra Potion", "name": "Extra Potion"},
        {"value": "Plain bonus"},
    )
    rich_seg = q.to_segment(rich=True)
    assert "layout" not in rich_seg
    assert rich_seg["option_items"][0]["group"] == "Alice"
    assert rich_seg["option_items"][2]["group"] == "Bob"
    assert "group" not in rich_seg["option_items"][3]
    plain_seg = q.to_segment()
    assert "option_items" not in plain_seg


def test_parse_structured_options_with_colon_in_prompt() -> None:
    """An unquoted ASCII `: ` in `prompt:` still preserves structured options (both block and flow mappings)."""
    block_body = (
        "type: multiselect\n"
        "prompt: Level up: pick upgrades\n"
        "options:\n"
        "  - name: Slash\n"
        "    subtitle: '+2 dmg'\n"
        "    group: Alice\n"
        "  - name: Alice: Keep\n"
        "    group: Alice\n"
    )
    q_block = parse_ui_block_body(block_body)
    assert q_block is not None
    assert q_block.prompt == "Level up: pick upgrades"
    assert q_block.options == ["Slash（+2 dmg）", "Alice: Keep"]
    assert q_block.option_items == (
        {"value": "Slash（+2 dmg）", "name": "Slash", "subtitle": "+2 dmg", "group": "Alice"},
        {"value": "Alice: Keep", "name": "Alice: Keep", "group": "Alice"},
    )

    flow_body = (
        "type: multiselect\n"
        "prompt: Pick: style\n"
        "options:\n"
        "  - {name: Fast, subtitle: Quick, group: g1}\n"
        "  - {name: Heavy, group: g1}\n"
    )
    q_flow = parse_ui_block_body(flow_body)
    assert q_flow is not None
    assert q_flow.prompt == "Pick: style"
    assert q_flow.options == ["Fast（Quick）", "Heavy"]
    assert q_flow.option_items == (
        {"value": "Fast（Quick）", "name": "Fast", "subtitle": "Quick", "group": "g1"},
        {"value": "Heavy", "name": "Heavy", "group": "g1"},
    )


def test_inline_bilingual_normalizes_html_br_in_zh() -> None:
    """`parse_inline_bilingual_match` normalizes `<br>` / `<br/>` / `<br />` / `<BR>` in `zh`."""
    from kesoku.utils.ui_markup import INLINE_BILINGUAL_RE, parse_inline_bilingual_match

    raw = (
        "> 吉田：日本(にほん)の生活(せいかつ)はどうですか。\n"
        "> 李：温泉(おんせん)に入(はい)って、とても楽(たの)しかったです。\n"
        "<spoiler>\n"
        "吉田：日本的生活怎么样？<br>\n"
        "李：泡了温泉，非常愉快。<br/>\n"
        "</spoiler>"
    )
    m = INLINE_BILINGUAL_RE.search(raw)
    assert m is not None
    seg = parse_inline_bilingual_match(m)
    assert seg is not None
    assert seg["zh"] == "吉田：日本的生活怎么样？\n李：泡了温泉，非常愉快。"
    assert "<br" not in seg["zh"].lower()

    single = "> 今日(きょう)は雨(あめ)です。\n<spoiler><br>今天下雨。<br />带伞吧。<BR>路上小心。<br></spoiler>"
    m_single = INLINE_BILINGUAL_RE.search(single)
    assert m_single is not None
    seg_single = parse_inline_bilingual_match(m_single)
    assert seg_single is not None
    assert seg_single["zh"] == "今天下雨。\n带伞吧。\n路上小心。"


# ---------------------------------------------------------------------------------------------------------------
# Structured options for `select` + parser hardening (verbatim YAML-sensitive scalars) + text-only labels
# ---------------------------------------------------------------------------------------------------------------


def _items_by_name(q: UiQuestion | None) -> dict[str, dict[str, str]]:
    """Map option item names to their metadata (helper for the hardening cases)."""
    assert q is not None and q.option_items
    return {item.get("name", item["value"]): item for item in q.option_items}


def test_select_accepts_flow_and_block_structured_options() -> None:
    """`select` options may be flow or block mappings; `options` use `value`, metadata keeps name/subtitle/group."""
    body = (
        "type: select\n"
        "prompt: How to travel?\n"
        "options:\n"
        "  - {name: Taxi, subtitle: 'cost: $40', value: Taxi, group: Fast}\n"
        "  - name: Bus\n"
        "    subtitle: slow but cheap\n"
        "    value: Bus\n"
        "    group: Cheap\n"
        "  - Walk\n"
    )
    q = parse_ui_block_body(body)
    assert q is not None and not q.multi and q.max == 1
    assert q.options == ["Taxi", "Bus", "Walk"]
    assert q.option_items == (
        {"value": "Taxi", "name": "Taxi", "subtitle": "cost: $40", "group": "Fast"},
        {"value": "Bus", "name": "Bus", "subtitle": "slow but cheap", "group": "Cheap"},
        {"value": "Walk"},
    )
    rich = q.to_segment(rich=True)
    assert rich["choices"] == ["Taxi", "Bus", "Walk"]
    assert rich["option_items"][1]["group"] == "Cheap"


def test_block_option_with_leading_bracket_keeps_mapping() -> None:
    """`subtitle: [cost] $40` (YAML flow-sequence start) stays a verbatim subtitle instead of degrading."""
    body = "type: select\nprompt: P?\noptions:\n  - name: Taxi\n    subtitle: [cost] $40\n  - name: Bus\n"
    items = _items_by_name(parse_ui_block_body(body))
    assert items["Taxi"]["subtitle"] == "[cost] $40"
    assert items["Taxi"]["value"] == "Taxi（[cost] $40）"
    assert "name: Taxi" not in (parse_ui_block_body(body).options)


def test_block_option_with_alias_like_name_keeps_mapping() -> None:
    """`name: *bold*` (YAML alias start) keeps the option structured and verbatim."""
    body = "type: select\nprompt: P?\noptions:\n  - name: *Taxi*\n    subtitle: fast\n  - name: Bus\n"
    q = parse_ui_block_body(body)
    items = _items_by_name(q)
    assert items["*Taxi*"]["subtitle"] == "fast"
    assert q is not None and q.options == ["*Taxi*（fast）", "Bus"]


def test_block_option_with_hash_is_not_truncated() -> None:
    """`subtitle: saves 2h #1 pick` keeps the ` #...` part instead of treating it as a YAML comment."""
    body = "type: select\nprompt: P?\noptions:\n  - name: Taxi\n    subtitle: saves 2h #1 pick\n  - name: Bus\n"
    items = _items_by_name(parse_ui_block_body(body))
    assert items["Taxi"]["subtitle"] == "saves 2h #1 pick"


def test_flow_option_with_colon_in_value_keeps_mapping() -> None:
    """`{name: Taxi, subtitle: risk: traffic}` parses to a mapping with a verbatim subtitle."""
    body = (
        "type: select\nprompt: P?\noptions:\n"
        "  - {name: Taxi, subtitle: risk: traffic}\n"
        "  - {name: Bus, subtitle: slow}\n"
    )
    q = parse_ui_block_body(body)
    items = _items_by_name(q)
    assert items["Taxi"]["subtitle"] == "risk: traffic"
    assert items["Bus"]["subtitle"] == "slow"
    assert q is not None and not any(opt.startswith("{") for opt in q.options)


def test_flow_option_with_comma_in_value_keeps_mapping() -> None:
    """`{name: Taxi, subtitle: fast, costs $40}` keeps the comma inside the subtitle."""
    body = "type: select\nprompt: P?\noptions:\n  - {name: Taxi, subtitle: fast, costs $40}\n  - {name: Bus}\n"
    q = parse_ui_block_body(body)
    items = _items_by_name(q)
    assert items["Taxi"]["subtitle"] == "fast, costs $40"
    assert q is not None and q.options == ["Taxi（fast, costs $40）", "Bus"]


def test_flow_option_lenient_values_strip_one_quote_pair_and_keep_hash() -> None:
    """Lenient flow values drop one pair of quotes and never cut at ` #`."""
    body = (
        "type: select\nprompt: P?\noptions:\n"
        "  - {name: 'Taxi', subtitle: risk: x #2, value: \"taxi-id\"}\n"
        "  - {name: Bus}\n"
    )
    q = parse_ui_block_body(body)
    assert q is not None
    assert q.option_items[0] == {"value": "taxi-id", "name": "Taxi", "subtitle": "risk: x #2"}


def test_structured_multiselect_hardening_keeps_groups() -> None:
    """The hardening also applies to multiselect options with groups (mixed flow + block, one broken flow item)."""
    body = (
        "type: multiselect\nprompt: Plan?\noptions:\n"
        "  - {name: Early, subtitle: risk: fatigue, group: Alice, value: 'Alice: Early'}\n"
        "  - name: Late\n"
        "    subtitle: [note] misses the start\n"
        "    group: Alice\n"
        "    value: 'Alice: Late'\n"
        "  - {name: Early, group: Bob, value: 'Bob: Early'}\n"
    )
    q = parse_ui_block_body(body)
    assert q is not None and q.multi
    assert q.options == ["Alice: Early", "Alice: Late", "Bob: Early"]
    assert [i.get("group") for i in q.option_items] == ["Alice", "Alice", "Bob"]
    assert q.option_items[0]["subtitle"] == "risk: fatigue"
    assert q.option_items[1]["subtitle"] == "[note] misses the start"


def test_lenient_block_options_and_block_scalar() -> None:
    """When strict YAML fails, block option mappings (incl. a `|` block scalar) are still recognized."""
    body = (
        "type: select\nprompt: P?\noptions:\n"
        "  - {name: Taxi, subtitle: a: b}\n"  # forces the lenient path
        "  - name: Bus\n"
        "    subtitle: |\n"
        "      line one\n"
        "      line two\n"
        "    value: bus\n"
        "  - Note: plain text\n"
    )
    q = parse_ui_block_body(body)
    assert q is not None
    assert q.options == ["Taxi（a: b）", "bus", "Note: plain text"]
    assert q.option_items[1] == {"value": "bus", "name": "Bus", "subtitle": "line one\nline two"}
    assert q.option_items[2] == {"value": "Note: plain text"}


def test_hardening_keeps_plain_options_and_block_scalars() -> None:
    """`- Note: text` / `- Beta [file: x]` stay plain strings and `subtitle: |` stays a multi-line block scalar."""
    plain = parse_ui_block_body("type: select\nprompt: P?\noptions:\n  - Note: text\n  - Beta [file: x]\n")
    assert plain is not None and plain.options == ["Note: text", "Beta [file: x]"] and plain.option_items == ()
    block = parse_ui_block_body(
        "type: select\nprompt: P?\noptions:\n"
        "  - name: Taxi\n"
        "    subtitle: |\n"
        "      name: not a field\n"
        "      [kept] #verbatim\n"
        "  - name: Bus\n"
        "    subtitle: >-\n"
        "      folded\n"
        "      text\n"
    )
    assert block is not None
    assert block.option_items[0]["subtitle"] == "name: not a field\n[kept] #verbatim"
    assert block.option_items[1]["subtitle"] == "folded text"


def test_hardening_leaves_prompt_block_scalar_and_top_level_untouched() -> None:
    """Lines inside a top-level `prompt: |` block are never quoted; top-level comments still work."""
    q = parse_ui_block_body(
        "type: select   # select | multiselect\n"
        "prompt: |\n"
        "  Pick one\n"
        "  name: [inside prompt]\n"
        "options:\n"
        "  - a\n"
        "  - b\n"
    )
    assert q is not None
    assert q.prompt == "Pick one\nname: [inside prompt]"
    assert q.options == ["a", "b"]


def test_display_labels_and_text_segment_choice_labels() -> None:
    """Structured questions expose `name — subtitle` labels; plain questions keep today's segment exactly."""
    q = parse_ui_block_body(
        "type: select\nprompt: P?\noptions:\n"
        "  - {name: Taxi, subtitle: 'cost: $40', value: Taxi}\n"
        "  - {name: Bus, value: bus-1}\n"
        "  - Walk\n"
    )
    assert q is not None
    assert q.display_labels() == ["Taxi — cost: $40", "Bus", "Walk"]
    seg = q.to_segment()
    assert seg["choices"] == ["Taxi", "bus-1", "Walk"]
    assert seg["choice_labels"] == ["Taxi — cost: $40", "Bus", "Walk"]
    # Rich segments carry `option_items` instead and never `choice_labels`.
    assert "choice_labels" not in q.to_segment(rich=True)

    plain = parse_ui_block_body("type: select\nprompt: P?\noptions:\n  - a\n  - b\n")
    assert plain is not None and plain.display_labels() == []
    assert plain.to_segment() == {"type": "question", "question": "P?", "choices": ["a", "b"], "multi": False, "max": 1}
    # Structured options whose labels equal their values add nothing either.
    same = parse_ui_block_body("type: select\nprompt: P?\noptions:\n  - {name: a}\n  - {value: b}\n")
    assert same is not None and same.display_labels() == [] and "choice_labels" not in same.to_segment()


def test_collapse_ui_blocks_collapses_structured_select() -> None:
    """A structured `select` block (incl. the hardened YAML cases) collapses to its prompt in history."""
    text = (
        "Before\n```ui\ntype: select\nprompt: Which way?\noptions:\n"
        "  - name: Taxi\n    subtitle: [cost] $40\n    value: Taxi\n"
        "  - {name: Bus, subtitle: risk: delay}\n```\nAfter"
    )
    assert collapse_ui_blocks(text) == "Before\nWhich way?\nAfter"


def _q(options_yaml: str, ui_type: str = "select") -> UiQuestion:
    """Parse a ui body with the given `options:` lines (helper for the review cases)."""
    q = parse_ui_block_body(f"type: {ui_type}\nprompt: P?\noptions:\n{options_yaml}")
    assert q is not None
    return q


def test_non_text_yaml_values_are_kept_verbatim() -> None:
    """Fields YAML would load as list/mapping/bool/date are kept as text instead of vanishing."""
    q = _q("  - {name: [tag] Taxi, subtitle: slow}\n  - {name: Bus, subtitle: fast}\n")
    assert q.options == ["[tag] Taxi（slow）", "Bus（fast）"]
    q = _q("  - {name: Taxi, subtitle: [cost]}\n  - {name: Bus, subtitle: {risk: high}}\n")
    assert [i["subtitle"] for i in q.option_items] == ["[cost]", "{risk: high}"]
    for body in (
        "  - {name: Yes, subtitle: proceed}\n  - {name: Maybe, subtitle: later}\n",
        "  - name: Yes\n    subtitle: proceed\n  - name: Maybe\n    subtitle: no\n",
    ):
        q = _q(body)
        assert [i["name"] for i in q.option_items] == ["Yes", "Maybe"]
        assert q.option_items[0]["subtitle"] == "proceed"
    q = _q("  - name: Off\n    subtitle: 2024-01-01\n  - name: On\n")
    assert q.option_items[0] == {"value": "Off（2024-01-01）", "name": "Off", "subtitle": "2024-01-01"}


def test_leading_hash_dash_and_question_mark_values_are_kept() -> None:
    """`#1 choice`, `- minus`, `? maybe`, `,x` and a lone `-` stay verbatim block-style values."""
    q = _q(
        "  - name: Taxi\n    subtitle: #1 choice\n"
        "  - name: Bus\n    subtitle: - 3 minutes\n"
        "  - name: Walk\n    subtitle: ? unsure\n"
        "  - name: Bike\n    subtitle: -\n"
    )
    assert [i["subtitle"] for i in q.option_items] == ["#1 choice", "- 3 minutes", "? unsure", "-"]


def test_header_like_values_without_body_are_text() -> None:
    """`>50`, `>3` (valid header but no indented body) and `> #1` are text, not empty block scalars."""
    q = _q(
        "  - name: Taxi\n    subtitle: >50\n"
        "  - name: Bus\n    subtitle: >3\n    value: bus\n"
        "  - name: Walk\n    subtitle: > #1 fastest\n"
    )
    assert [i["subtitle"] for i in q.option_items] == [">50", ">3", "> #1 fastest"]
    assert q.options[1] == "bus"
    # Valid headers with a body still parse as block scalars (incl. indentation/chomping indicators).
    q = _q("  - name: Taxi\n    subtitle: |-\n      a\n      b\n  - name: Bus\n    subtitle: >+\n      c\n")
    assert q.option_items[0]["subtitle"] == "a\nb"
    assert q.option_items[1]["subtitle"] == "c"


def test_mid_quoted_scalars_are_not_corrupted() -> None:
    """`"A" vs "B"` keeps its quotes (block and plain-option lenient paths); real quoted scalars are unquoted."""
    q = _q("  - name: Taxi\n    subtitle: \"A\" vs \"B\"\n  - name: Bus\n    subtitle: 'it''s fine'\n")
    assert [i["subtitle"] for i in q.option_items] == ['"A" vs "B"', "it's fine"]
    plain = parse_ui_block_body('type: select\nprompt: P: x\noptions:\n  - "A" vs "B"\n  - "quoted"\n')
    assert plain is not None and plain.options == ['"A" vs "B"', "quoted"]


def test_lenient_top_level_block_prompt_and_dash_only_items() -> None:
    """In lenient mode a `prompt: |` block keeps its text and a bare `-` item collects its field lines."""
    q = parse_ui_block_body(
        "type: select\nprompt: |\n  Line 1\n  Line 2\noptions:\n"
        "  - {name: Taxi, subtitle: risk: x}\n"  # forces the lenient path
        "  -\n    name: Bus\n    subtitle: slow\n"
    )
    assert q is not None
    assert q.prompt == "Line 1\nLine 2"
    assert q.options == ["Taxi（risk: x）", "Bus（slow）"]


# ---------------------------------------------------------------------------
# Option badges and cross-group mutex keys
# ---------------------------------------------------------------------------


def test_badges_and_mutex_strict_yaml_block_style() -> None:
    """Block-style options keep `badge`, a known `badge_tone` (lowercased) and `mutex_group`."""
    q = parse_ui_block_body(
        "type: multiselect\nprompt: P\noptions:\n"
        "  - name: Alpha\n    badge: new\n    badge_tone: Accent\n    group: G1\n    mutex_group: m\n"
        "  - name: Beta\n    group: G2\n    mutex_group: m\n"
    )
    assert q is not None
    assert q.option_items == (
        {"value": "Alpha", "name": "Alpha", "group": "G1", "badge": "new", "badge_tone": "accent", "mutex_group": "m"},
        {"value": "Beta", "name": "Beta", "group": "G2", "mutex_group": "m"},
    )
    assert q.options == ["Alpha", "Beta"]


def test_badge_prepass_quoting_keeps_brackets_colons_and_bool_words() -> None:
    """Unquoted badges with YAML indicators, `: ` or bool words survive the pre-pass verbatim."""
    q = parse_ui_block_body(
        "prompt: P\noptions:\n"
        "  - name: A\n    badge: [new]\n"
        "  - name: B\n    badge: risk: high\n"
        "  - name: C\n    badge: Yes\n"
        "  - name: D\n    badge: -2\n"
    )
    assert q is not None
    assert [i.get("badge") for i in q.option_items] == ["[new]", "risk: high", "Yes", "-2"]


def test_badges_in_flow_options_and_mutex_alias() -> None:
    """Flow mappings accept badge fields (values verbatim) and `mutex` aliases `mutex_group`."""
    q = parse_ui_block_body(
        "type: multiselect\nprompt: P\noptions:\n"
        "  - {name: A, badge: hot: x, badge_tone: danger, mutex: z}\n"
        "  - {name: B, mutex: z}\n"
        "  - Plain\n"
    )
    assert q is not None
    assert q.option_items == (
        {"value": "A", "name": "A", "badge": "hot: x", "badge_tone": "danger", "mutex_group": "z"},
        {"value": "B", "name": "B", "mutex_group": "z"},
        {"value": "Plain"},
    )


def test_unknown_badge_tone_is_dropped_without_failing() -> None:
    """An unrecognized `badge_tone` is silently ignored; the badge and the question survive."""
    q = parse_ui_block_body("prompt: P\noptions:\n  - name: A\n    badge: x\n    badge_tone: rainbow\n  - B\n")
    assert q is not None
    assert q.option_items[0] == {"value": "A", "name": "A", "badge": "x"}
    assert q.options == ["A", "B"]


def test_display_labels_prefix_badges_and_plain_questions_stay_empty() -> None:
    """`display_labels()` prefixes `[badge] `; plain questions and badge-free identical labels return []."""
    q = parse_ui_block_body(
        "prompt: P\noptions:\n  - {name: A, subtitle: s, badge: new}\n  - {value: B, badge: \"-1\"}\n  - C\n"
    )
    assert q is not None
    assert q.display_labels() == ["[new] A — s", "[-1] B", "C"]
    assert q.to_segment()["choice_labels"] == ["[new] A — s", "[-1] B", "C"]
    plain = parse_ui_block_body("prompt: P\noptions:\n  - a\n  - b\n")
    assert plain is not None and plain.display_labels() == []
    same = parse_ui_block_body("prompt: P\noptions:\n  - {value: a, mutex_group: m}\n  - b\n")
    assert same is not None and same.display_labels() == []


def test_tricky_scalars_in_badge_and_mutex_and_lenient_fallback() -> None:
    """Tricky YAML scalars in `badge`/`mutex_group`/`mutex` survive pre-pass, retry, lenient fallback, and collapse."""
    # Unquoted and quoted `[+1] #risk`, bool words, and `: ` inside both badge and mutex_group/mutex.
    block = (
        "type: multiselect\n"
        "prompt: Pick: now\n"
        "options:\n"
        "  - name: A\n"
        "    badge: [+1] #risk\n"
        "    badge_tone: WARN\n"
        "    mutex_group: a: b\n"
        "  - name: B\n"
        '    badge: "[+1] #risk"\n'
        "    badge_tone: true\n"
        "    mutex: Yes\n"
        "  - {name: C, badge: [+1] #risk, mutex_group: primary_k, mutex: fallback_k}\n"
    )
    q = parse_ui_block_body(block)
    assert q is not None
    assert q.prompt == "Pick: now"
    assert q.option_items == (
        {"value": "A", "name": "A", "badge": "[+1] #risk", "badge_tone": "warn", "mutex_group": "a: b"},
        {"value": "B", "name": "B", "badge": "[+1] #risk", "mutex_group": "Yes"},
        {"value": "C", "name": "C", "badge": "[+1] #risk", "mutex_group": "primary_k"},
    )
    assert collapse_ui_blocks(f"Intro\n```ui\n{block}```\nOutro") == "Intro\nPick: now\nOutro"

    # Lenient block fallback (`_OPTION_FIELD_LINE_RE`) keeps all badge/mutex fields and all 5 valid tones.
    lenient_body = (
        "prompt: P\noptions:\n"
        "  - [plain] item\n"
        "  - name: T1\n    badge: a\n    badge_tone: accent\n    mutex_group: m1\n"
        "  - name: T2\n    badge: b\n    badge_tone: warn\n    mutex: m1\n"
        "  - name: T3\n    badge: c\n    badge_tone: danger\n"
        "  - name: T4\n    badge: d\n    badge_tone: primary\n"
        "  - name: T5\n    badge: e\n    badge_tone: muted\n"
    )
    lq = parse_ui_block_body(lenient_body)
    assert lq is not None
    assert [i.get("badge_tone") for i in lq.option_items[1:]] == ["accent", "warn", "danger", "primary", "muted"]
    assert lq.option_items[1]["mutex_group"] == "m1" and lq.option_items[2]["mutex_group"] == "m1"
    assert collapse_ui_blocks(f"```ui\n{lenient_body}```") == "P"


def test_shop_layout_allows_optional_prompt_and_empty_or_followup_options() -> None:
    """`layout: shop` is valid with follow-up options, empty options, or omitted prompt/options."""
    q_empty = parse_ui_block_body("type: select\nlayout: shop\n")
    assert q_empty is not None
    assert q_empty.layout == "shop"
    assert q_empty.prompt == ""
    assert q_empty.options == []
    assert q_empty.max == 1
    assert q_empty.to_segment(rich=True) == {
        "type": "question",
        "question": "",
        "choices": [],
        "multi": False,
        "max": 1,
        "layout": "shop",
    }

    q_follow = parse_ui_block_body(
        "type: select\nlayout: SHOP\nprompt: 逛完了吗？\noptions:\n"
        "  - name: 先不买了\n    subtitle: 回到茶水间查加密柜\n"
    )
    assert q_follow is not None
    assert q_follow.layout == "shop"
    assert q_follow.prompt == "逛完了吗？"
    assert q_follow.options == ["先不买了（回到茶水间查加密柜）"]
    assert q_follow.option_items == (
        {"value": "先不买了（回到茶水间查加密柜）", "name": "先不买了", "subtitle": "回到茶水间查加密柜"},
    )
    # Strict YAML handles omitted `prompt` with quoted commas in flow list `options`.
    q_no_prompt = parse_ui_block_body('type: select\nlayout: shop\noptions: ["先不买, 回茶水间", "打听线索"]\n')
    assert q_no_prompt is not None
    assert q_no_prompt.layout == "shop"
    assert q_no_prompt.prompt == ""
    assert q_no_prompt.options == ["先不买, 回茶水间", "打听线索"]
    # Non-shop layouts still require both prompt and non-empty options.
    assert parse_ui_block_body("type: select\nlayout: list\n") is None
    assert parse_ui_block_body("type: select\nprompt: Hi\noptions: []\n") is None

