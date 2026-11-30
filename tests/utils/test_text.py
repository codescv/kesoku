"""Unit tests for the text and markdown processing utility functions."""

from kesoku.utils.text import (
    extract_grep_snippet,
    format_text,
    normalize_html_br,
    normalize_spoiler_html_br,
    render_spoilers,
    split_text_into_chunks,
    truncate_middle,
)


def test_format_text_headers_shifting() -> None:
    """Test shifting and clamping of markdown headers."""
    # Case 1: Headers start at level 2 -> shifted to level 1, clamp levels > 3
    input_text = "## Header A\n### Header B\n#### Header C\n##### Header D\n"
    expected = "# Header A\n\n## Header B\n\n### Header C\n\n### Header D\n"
    assert format_text(input_text) == expected

    # Case 2: Headers already start at level 1 -> no shifting, only clamp levels > 3
    input_text_2 = "# Header A\n## Header B\n#### Header C\n"
    expected_2 = "# Header A\n\n## Header B\n\n### Header C\n"
    assert format_text(input_text_2) == expected_2


def test_format_text_consecutive_newlines_and_spacing() -> None:
    """Test collapsing consecutive newlines and ensuring spacing before headers."""
    input_text = "Some text.\n## Header A\n\n\nOther text.\n"
    # Note: format_text preserves trailing newlines,
    # and ensures exactly one blank line before headings if not at the start.
    expected = "Some text.\n\n# Header A\n\nOther text.\n"
    assert format_text(input_text) == expected


def test_format_text_code_blocks_ignored() -> None:
    """Test that formatting is not applied to content inside code blocks."""
    input_text = (
        "## Header A\n"
        "```python\n"
        "## This heading inside code block should not be shifted\n"
        "\n"
        "\n"
        "def foo():\n"
        "    pass\n"
        "```\n"
    )
    # Outer heading ## Header A shifts to # Header A.
    # Inner heading and inner blank lines remain intact.
    expected = (
        "# Header A\n"
        "```python\n"
        "## This heading inside code block should not be shifted\n"
        "\n"
        "\n"
        "def foo():\n"
        "    pass\n"
        "```\n"
    )
    assert format_text(input_text) == expected


def test_split_text_into_chunks_code_block() -> None:
    """Test splitting text into chunks while preserving and wrapping code blocks."""
    text = "Some introduction.\n```python\nline1\nline2\nline3\n```\nConclusion."
    # With max_length set so that it splits in the middle of the python code block:
    # e.g. max_length = 45.
    chunks = split_text_into_chunks(text, max_length=45)

    # The first chunk should contain "Some introduction." and the start of code block,
    # and automatically close with "```".
    # The second chunk should automatically open with "```python" and contain the rest.
    assert len(chunks) > 1
    for chunk in chunks:
        # If chunk contains code lines, it must be wrapped in ```
        if "line1" in chunk or "line2" in chunk or "line3" in chunk:
            assert chunk.startswith("```python") or chunk.endswith("```")


def test_clean_latex() -> None:
    """Test cleaning of LaTeX formulas to readable unicode/plain text."""
    from kesoku.utils.text import clean_latex

    # Test inline math $...$
    assert clean_latex(r"Let $x = \alpha + \beta^2$.") == "Let x = α + β²."

    # Test inline math with braces and subscripts
    assert clean_latex(r"We have $x_{i} = y_{j+1}$.") == "We have xᵢ = yⱼ₊₁."

    # Test fractions
    assert clean_latex(r"Ratio is $\frac{a}{b}$.") == "Ratio is (a)/(b)."

    # Test square roots
    assert clean_latex(r"Value is $\sqrt{x} + \sqrt[3]{y}$.") == "Value is √(x) + ³√(y)."

    # Test block math $$...$$
    block_input = "Formula:\n$$\nE = mc^2\n$$"
    expected_block = "Formula:\n\n> E = mc²\n"
    assert clean_latex(block_input) == expected_block

    # Test code block preservation
    code_input = "Math $x^2$ and code:\n```python\nx = y ** 2\n```\nMore math $y^3$."
    expected_code = "Math x² and code:\n```python\nx = y ** 2\n```\nMore math y³."
    assert clean_latex(code_input) == expected_code

    # Test blackboard bold (\mathbb) with and without braces
    assert clean_latex(r"Real $x \in \mathbb{R}^n$ and $\mathbb N$.") == "Real x ∈ ℝⁿ and ℕ."

    # Test calligraphic (\mathcal, \mathscr) and text styles
    assert clean_latex(r"Big $O(\mathcal{N})$ and $\textbf{bold}$.") == "Big O(𝒩) and **bold**."

    # Test delimiter sizing (\left, \right)
    assert clean_latex(r"Scale $\left( \frac{a}{b} \right)$.") == "Scale ( (a)/(b) )."


def test_truncate_middle() -> None:
    """Test truncate_middle text helper."""
    # Under limit
    assert truncate_middle("Hello World", max_len=20) == "Hello World"
    # Over limit, requires middle truncation
    text = "Hello\nWorld\nLonger\nContent"
    res = truncate_middle(text, max_len=15, placeholder="...")
    assert "Hello" in res
    assert "Content" in res


def test_extract_grep_snippet() -> None:
    """Test extract_grep_snippet text helper."""
    # Case 1: Query in the middle
    text = "This is a very long string that contains the keyword in the middle of it."
    query = "keyword"
    res = extract_grep_snippet(text, query, window=10)
    assert res == "...tains the keyword in the mi..."

    # Case 2: Query near the start
    text = "Keyword is at the start of this string."
    query = "keyword"
    res = extract_grep_snippet(text, query, window=10)
    assert res == "Keyword is at the..."

    # Case 3: Query near the end
    text = "This string ends with the keyword"
    query = "keyword"
    res = extract_grep_snippet(text, query, window=10)
    assert res == "...with the keyword"

    # Case 4: Query not found (fallback to start)
    text = "This string does not contain it."
    query = "missing"
    res = extract_grep_snippet(text, query, window=10)
    assert res == "This string does not..."

    # Case 5: Short text
    text = "Short"
    query = "Short"
    res = extract_grep_snippet(text, query, window=10)
    assert res == "Short"

    # Case 6: Case insensitivity
    text = "Contains KEYWORD here"
    query = "keyword"
    res = extract_grep_snippet(text, query, window=5)
    assert res == "...ains KEYWORD here"


def test_chunk_message_text() -> None:
    """Test chunk_message_text helper splits conversational message text properly."""
    from kesoku.utils.text import chunk_message_text

    # Case 1: Simple text under threshold
    text = "Hello world."
    assert chunk_message_text(text, threshold=20) == ["Hello world."]

    # Case 2: Split by sentence punctuation
    text = "嗨，小张！今天天气真不错。你吃晚饭了吗？\n我还没吃呢，打算去吃火锅。"
    # Atoms:
    # 1. '嗨，小张！' (len 5)
    # 2. '今天天气真不错。' (len 8)
    # 3. '你吃晚饭了吗？' (len 7 after strip, len 8 with \n)
    # 4. '我还没吃呢，打算去吃火锅。' (len 13)
    chunks = chunk_message_text(text, threshold=15)
    assert chunks == [
        "嗨，小张！今天天气真不错。",
        "你吃晚饭了吗？",
        "我还没吃呢，打算去吃火锅。",
    ]

    # Case 3: Empty text
    assert chunk_message_text("", threshold=10) == []
    assert chunk_message_text(None, threshold=10) == []

    # Case 4: Long single sentence exceeding threshold
    text = "这是一个非常非常长而且没有任何标点符号的长句子直接超过了阈值。"
    chunks = chunk_message_text(text, threshold=10)
    assert chunks == ["这是一个非常非常长而且没有任何标点符号的长句子直接超过了阈值。"]


def test_parse_search_keywords() -> None:
    """Test parse_search_keywords parsing whitespace, OR operators, and quoted phrases."""
    from kesoku.utils.text import parse_search_keywords

    # 1. Empty and None
    assert parse_search_keywords("") == []
    assert parse_search_keywords(None) == []

    # 2. Single keyword
    assert parse_search_keywords("python") == ["python"]

    # 3. Space-separated keywords (implicit OR)
    assert parse_search_keywords("python 异步 教程") == ["python", "异步", "教程"]

    # 4. Explicit OR / or / | keywords
    assert parse_search_keywords("python OR 异步 or rust | c++") == ["python", "异步", "rust", "c++"]
    assert parse_search_keywords("python|golang") == ["python", "golang"]

    # 5. Quoted phrases (exact phrases with spaces)
    assert parse_search_keywords('"hello world" OR "quick brown fox" test') == [
        "hello world",
        "quick brown fox",
        "test",
    ]

    # 6. Deduplication preserving order
    assert parse_search_keywords("python OR python or Python") == ["python"]

    # 7. Wildcard string
    assert parse_search_keywords("*") == ["*"]




# --- <spoiler> hidden-text markup & HTML <br> normalization -----------------------------------

LESSON_23_SPOILER_RAW = (
    "<spoiler>\n"
    "吉田：日本的生活怎么样？<br>\n"
    "李：泡了温泉，还看了歌舞伎，（过得）非常愉快。<br>\n"
    "吉田：你告诉你父母什么时候回去了吗？<br>\n"
    "李：嗯，昨天用电子邮件告诉我母亲了。\n"
    "</spoiler>"
)
LESSON_23_SPOILER_CLEAN_LINES = (
    "吉田：日本的生活怎么样？\n"
    "李：泡了温泉，还看了歌舞伎，（过得）非常愉快。\n"
    "吉田：你告诉你父母什么时候回去了吗？\n"
    "李：嗯，昨天用电子邮件告诉我母亲了。"
)


def test_render_spoilers_default_strips_tags_and_keeps_content() -> None:
    text = "> 今日は早く起きなさいよ\n<spoiler>今天给我早点起床啊</spoiler>"
    assert render_spoilers(text) == "> 今日は早く起きなさいよ\n今天给我早点起床啊"


def test_render_spoilers_with_platform_delimiters() -> None:
    assert render_spoilers("答案是 <spoiler>42</spoiler>。", "||", "||") == "答案是 ||42||。"


def test_render_spoilers_multiline_and_case_insensitive() -> None:
    text = "A <SPOILER>line1\nline2</SPOILER> B"
    assert render_spoilers(text, "||", "||") == "A ||line1\nline2|| B"


def test_render_spoilers_leaves_unmatched_tags_and_plain_text_alone() -> None:
    assert render_spoilers("no markup here") == "no markup here"
    assert render_spoilers("<spoiler>unterminated") == "<spoiler>unterminated"


def test_render_spoilers_drops_empty_spoiler() -> None:
    assert render_spoilers("x <spoiler>  </spoiler> y", "||", "||") == "x  y"


def test_normalize_html_br_variants_and_whitespace() -> None:
    assert normalize_html_br("A<br>B") == "A\nB"
    assert normalize_html_br("A<br/>B<br />C<BR>D<Br   />E") == "A\nB\nC\nD\nE"
    assert normalize_html_br("line1<br>\nline2<br/>\r\nline3") == "line1\nline2\nline3"
    assert normalize_html_br("A <br> B") == "A\nB"
    assert normalize_html_br("A<br>\n  B") == "A\n  B"
    assert normalize_html_br("A<br><br>B") == "A\n\nB"
    assert normalize_html_br("A<br>\n\nB") == "A\n\nB"
    assert normalize_html_br("A\n<br>\nB") == "A\n\nB"


def test_normalize_html_br_preserves_inline_and_fenced_code() -> None:
    text = (
        "Before<br>\n"
        "Use `<br>` or `` `<br/>` `` in prose.<br>\n"
        "```html\n"
        "<div>A<br>B</div>\n"
        "```\n"
        "~~~\n"
        "C<br>D\n"
        "~~~\n"
        "Unmatched ` backtick<br>still normalizes."
    )
    expected = (
        "Before\n"
        "Use `<br>` or `` `<br/>` `` in prose.\n"
        "```html\n"
        "<div>A<br>B</div>\n"
        "```\n"
        "~~~\n"
        "C<br>D\n"
        "~~~\n"
        "Unmatched ` backtick\nstill normalizes."
    )
    assert normalize_html_br(text) == expected


def test_normalize_spoiler_html_br_lesson_23_and_variants() -> None:
    out = normalize_spoiler_html_br(LESSON_23_SPOILER_RAW)
    assert out == f"<spoiler>\n{LESSON_23_SPOILER_CLEAN_LINES}\n</spoiler>"
    assert "<br" not in out.lower()
    assert "\n\n" not in out

    assert normalize_spoiler_html_br("<spoiler>A<br>B</spoiler>") == "<spoiler>A\nB</spoiler>"
    assert normalize_spoiler_html_br("<spoiler>A<br/>B<br />C<BR>D</spoiler>") == "<spoiler>A\nB\nC\nD</spoiler>"
    assert normalize_spoiler_html_br("<spoiler><br>A<br></spoiler>") == "<spoiler>A</spoiler>"
    assert normalize_spoiler_html_br("<spoiler>\n<br>\nA<br>\nB<br>\n</spoiler>") == "<spoiler>\nA\nB\n</spoiler>"
    assert (
        normalize_spoiler_html_br("<spoiler>\nA<br>\nB<br>\n<br>\n</spoiler>")
        == "<spoiler>\nA\nB\n</spoiler>"
    )
    assert normalize_spoiler_html_br("<spoiler>A<br><br>B</spoiler>") == "<spoiler>A\n\nB</spoiler>"
    assert normalize_spoiler_html_br("<spoiler>\nA<br>\n\nB\n</spoiler>") == "<spoiler>\nA\n\nB\n</spoiler>"
    assert normalize_spoiler_html_br("<spoiler><br></spoiler>") == "<spoiler></spoiler>"
    assert normalize_spoiler_html_br("<spoiler>\n<br>\n</spoiler>") == "<spoiler></spoiler>"


def test_normalize_spoiler_html_br_preserves_tables_and_code() -> None:
    md = (
        "| Col1 | Col2 |\n"
        "| --- | --- |\n"
        "| A<br>B | C |\n\n"
        "Inline `<br>` outside and `<spoiler>X<br>Y</spoiler>` in code.\n\n"
        "```html\n"
        "<spoiler>A<br>B</spoiler>\n"
        "```\n\n"
        "<spoiler>\n"
        "<br>\n"
        "Literal `<br>` kept<br>\n"
        "```html\n"
        "keep<br>here\n"
        "```\n"
        "Next<br>\n"
        "</spoiler>"
    )
    expected = (
        "| Col1 | Col2 |\n"
        "| --- | --- |\n"
        "| A<br>B | C |\n\n"
        "Inline `<br>` outside and `<spoiler>X<br>Y</spoiler>` in code.\n\n"
        "```html\n"
        "<spoiler>A<br>B</spoiler>\n"
        "```\n\n"
        "<spoiler>\n"
        "Literal `<br>` kept\n"
        "```html\n"
        "keep<br>here\n"
        "```\n"
        "Next\n"
        "</spoiler>"
    )
    assert normalize_spoiler_html_br(md) == expected


def test_render_spoilers_normalizes_br_and_preserves_code_and_tables() -> None:
    discord_out = render_spoilers(LESSON_23_SPOILER_RAW, "||", "||")
    assert discord_out == f"||{LESSON_23_SPOILER_CLEAN_LINES}||"
    assert "<br" not in discord_out.lower()
    assert "\n\n" not in discord_out

    plain_out = render_spoilers(LESSON_23_SPOILER_RAW)
    assert plain_out == LESSON_23_SPOILER_CLEAN_LINES

    assert render_spoilers("<spoiler><br>A<br/>B<br />C<BR>D<br></spoiler>", "||", "||") == "||A\nB\nC\nD||"
    assert render_spoilers("<spoiler>A<br><br>B</spoiler>", "||", "||") == "||A\n\nB||"
    assert render_spoilers("<spoiler><br></spoiler>", "||", "||") == ""
    assert render_spoilers("<spoiler>use `<br>`<br>next</spoiler>", "||", "||") == "||use `<br>`\nnext||"

    preserved = (
        "| A<br>B | C |\n"
        "`<spoiler>X<br>Y</spoiler>`\n"
        "```html\n"
        "<spoiler>A<br>B</spoiler>\n"
        "```\n"
        "<spoiler>One<br>\nTwo<br></spoiler>"
    )
    assert render_spoilers(preserved, "||", "||") == (
        "| A<br>B | C |\n"
        "`<spoiler>X<br>Y</spoiler>`\n"
        "```html\n"
        "<spoiler>A<br>B</spoiler>\n"
        "```\n"
        "||One\nTwo||"
    )


def test_normalize_spoiler_html_br_does_not_split_inline_enclosing_markdown_blocks() -> None:
    """Mid-line `<br>` inside inline spoilers embedded in lists/quotes/headings/tables/paragraphs stays single-line."""
    cases = [
        "- 答案：<spoiler>A<br>B</spoiler>",
        "1. <spoiler>A<br>B</spoiler>",
        "> Q <spoiler>A<br>B</spoiler>",
        "## <spoiler>A<br>B</spoiler>",
        "| <spoiler>A<br>B</spoiler> | C |",
        "<spoiler>A<br>B</spoiler> 尾巴",
        "<spoiler>A<br>B</spoiler> <spoiler>C<br>D</spoiler>",
    ]
    for case in cases:
        assert normalize_spoiler_html_br(case) == case

    # Boundary `<br>` and `<br>\n` inside inline spoilers are still cleaned without inserting new lines.
    assert normalize_spoiler_html_br("- 答案：<spoiler><br>A<br>B<br></spoiler>") == "- 答案：<spoiler>A<br>B</spoiler>"
    assert (
        normalize_spoiler_html_br("- 答案：<spoiler>\nA<br>\nB<br>\n</spoiler>")
        == "- 答案：<spoiler>\nA\nB\n</spoiler>"
    )
    # `render_spoilers` (Discord/plain) still turns inline spoiler `<br>` into `\n`.
    assert render_spoilers("- 答案：<spoiler>A<br>B</spoiler>", "||", "||") == "- 答案：||A\nB||"


def test_code_span_does_not_cross_blank_lines_and_linear_time_on_adversarial_inputs() -> None:
    """Unmatched backticks across blank lines never swallow spoilers, and adversarial inputs stay fast."""
    import time

    cross_para = "Use `a\n\n<spoiler>\nX<br>\nY\n</spoiler>\n\nb`"
    assert normalize_spoiler_html_br(cross_para) == "Use `a\n\n<spoiler>\nX\nY\n</spoiler>\n\nb`"

    # Adversarial trailing whitespace inside spoiler (previously quadratic).
    ws_payload = "<spoiler>a<br>" + " \n" * 40000 + "b</spoiler>"
    t0 = time.monotonic()
    ws_out = normalize_spoiler_html_br(ws_payload)
    assert time.monotonic() - t0 < 1.0
    assert ws_out.startswith("<spoiler>a\n") and ws_out.endswith("b</spoiler>")

    # Adversarial unmatched backtick runs of distinct lengths (~80KB).
    bt_payload = " ".join("`" * i for i in range(1, 400)) + "\n\n<spoiler>\nA<br>\nB\n</spoiler>"
    t1 = time.monotonic()
    bt_out = normalize_spoiler_html_br(bt_payload)
    assert time.monotonic() - t1 < 1.0
    assert bt_out.endswith("<spoiler>\nA\nB\n</spoiler>")


def test_truncate_middle_head_snaps_to_last_newline() -> None:
    """A4: a head marker at char ~180 of a 16K text survives a 500-char middle-out cut."""
    lines = [f"line {i:03d} " + "y" * 20 for i in range(6)]  # ~30 chars each -> marker line ends ~200
    head = "\n".join(lines) + "\nHEAD_MARKER_X\n"
    text = head + ("z" * 60 + "\n") * 260 + "TAIL_MARKER\n"
    assert 150 < text.index("HEAD_MARKER_X") < 200
    out = truncate_middle(text, 500, "\n...\n")
    assert len(out) <= 500
    assert "HEAD_MARKER_X" in out and "TAIL_MARKER" in out
    prefixed = "Command failed with exit code 2.\n" + text
    assert "HEAD_MARKER_X" in truncate_middle(prefixed, 500 + 33, "\n...\n")


def test_truncate_middle_cuts_on_line_boundaries() -> None:
    text = "".join(f"row {i:04d} abcdefghij\n" for i in range(1000))
    out = truncate_middle(text, 400, "\n[cut]\n")
    head, tail = out.split("\n[cut]\n")
    assert all(line.startswith("row ") and len(line) == 19 for line in head.splitlines())
    assert all(line.startswith("row ") and len(line) == 19 for line in tail.splitlines())
