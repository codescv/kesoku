"""Unit tests for per-turn context directory injection (kesoku.agent.context_dir)."""

from pathlib import Path
from unittest.mock import patch

import pytest

from kesoku.agent import context_dir
from kesoku.agent.context_dir import (
    CONTEXT_FILE_MAX_CHARS,
    SESSION_TITLE_MAX_CHARS,
    TRUNCATED_MARKER,
    ContextEntry,
    apply_total_budget,
    build_context_prefix,
    collect_context_entries,
    context_block_name,
    extract_context_session_title,
    extract_context_session_title_sync,
    insert_extra_entries,
    render_context_blocks,
    truncate_context_content,
)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("20-scene.md", "scene"),
        ("99-test.md", "test"),
        ("05_todo.md", "todo"),
        ("notes.md", "notes"),
        ("plain.md", "plain"),
        ("10-multi-part-name.md", "multi-part-name"),
        ("2024.md", "2024"),
        ("42-.md", "42-"),
    ],
)
def test_context_block_name(filename: str, expected: str) -> None:
    """Leading numeric prefixes and the .md extension are stripped."""
    assert context_block_name(filename) == expected


def test_context_block_name_escapes_quotes() -> None:
    """Double quotes are replaced so the name attribute stays well-formed."""
    assert '"' not in context_block_name('10-a"b.md')


def test_truncate_context_content() -> None:
    """Content over the per-file cap is cut at the tail and marked."""
    assert truncate_context_content("short") == "short"
    long = "x" * (CONTEXT_FILE_MAX_CHARS + 100)
    out = truncate_context_content(long)
    assert out.endswith(TRUNCATED_MARKER)
    assert out.startswith("x" * CONTEXT_FILE_MAX_CHARS)
    assert len(out) == CONTEXT_FILE_MAX_CHARS + 1 + len(TRUNCATED_MARKER)


@pytest.mark.asyncio
async def test_collect_empty_or_missing(tmp_path: Path) -> None:
    """No notes and no context dir (or an empty one) yield no entries."""
    assert await collect_context_entries(str(tmp_path)) == []
    (tmp_path / "context").mkdir()
    assert await collect_context_entries(str(tmp_path)) == []
    assert await build_context_prefix(str(tmp_path)) == ""
    assert await collect_context_entries("") == []


@pytest.mark.asyncio
async def test_collect_sorted_ignores_staging_notes_md(tmp_path: Path) -> None:
    """context/*.md files are sorted by filename; staging-root notes.md, non-md, and empty files are skipped."""
    (tmp_path / "notes.md").write_text("  - legacy ignored note  \n")
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "30-todo.md").write_text("todo list")
    (ctx / "10-rules.md").write_text("rule text")
    (ctx / "20-scene.md").write_text("scene text")
    (ctx / "40-empty.md").write_text("   \n")
    (ctx / "data.json").write_text("{}")
    (ctx / "sub.md").mkdir()

    entries = await collect_context_entries(str(tmp_path))
    assert [e.name for e in entries] == ["rules", "scene", "todo"]
    assert entries[0].content == "rule text"
    sync_entries = context_dir.collect_context_entries_sync(str(tmp_path))
    assert [e.name for e in sync_entries] == ["rules", "scene", "todo"]


@pytest.mark.asyncio
async def test_collect_truncates_each_file(tmp_path: Path) -> None:
    """Each file is individually capped."""
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "big.md").write_text("y" * (CONTEXT_FILE_MAX_CHARS * 2))
    entries = await collect_context_entries(str(tmp_path))
    assert entries[0].content.endswith(TRUNCATED_MARKER)
    assert len(entries[0].content) < CONTEXT_FILE_MAX_CHARS + 20


def test_apply_total_budget_drops_from_end() -> None:
    """Entries at the end of the sorted list are dropped first, with a warning."""
    entries = [ContextEntry("notes", "a" * 10), ContextEntry("b", "b" * 10), ContextEntry("c", "c" * 10)]
    with patch.object(context_dir.logger, "warning") as warn:
        kept = apply_total_budget(entries, 25)
    assert [e.name for e in kept] == ["notes", "b"]
    warn.assert_called_once()
    assert "dropped" in warn.call_args[0][0]
    assert apply_total_budget(entries, 30) == entries
    assert apply_total_budget(entries, 5) == []


def test_render_context_blocks() -> None:
    """Entries render as consecutive <context name="..."> blocks."""
    out = render_context_blocks([ContextEntry("notes", "n"), ContextEntry("test", "今天的暗号是🍊")])
    assert out == '<context name="notes">\nn\n</context>\n<context name="test">\n今天的暗号是🍊\n</context>\n'
    assert render_context_blocks([]) == ""


@pytest.mark.asyncio
async def test_build_context_prefix_end_to_end(tmp_path: Path) -> None:
    """Full pipeline: sorting, legacy notes.md ignored, and the total budget."""
    (tmp_path / "notes.md").write_text("legacy note ignored")
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "10-first.md").write_text("head")
    (ctx / "99-test.md").write_text("今天的暗号是🍊")
    (ctx / "50-big.md").write_text("z" * 5000)

    prefix = await build_context_prefix(str(tmp_path), 20000)
    assert '<context name="notes">' not in prefix
    assert prefix.index('<context name="first">') < prefix.index('<context name="big">')
    assert prefix.index('<context name="big">') < prefix.index('<context name="test">')
    assert "<session_notes>" not in prefix

    # A tight budget drops the last file in sort order first (test), then big.
    prefix_small = await build_context_prefix(str(tmp_path), 5010)
    assert '<context name="test">' not in prefix_small
    assert '<context name="big">' in prefix_small
    prefix_tiny = await build_context_prefix(str(tmp_path), 10)
    assert prefix_tiny == '<context name="first">\nhead\n</context>\n'


@pytest.mark.asyncio
async def test_build_context_prefix_extra_entries_prepended_before_context_files(tmp_path: Path) -> None:
    """Extra (system snapshot) entries are prepended at index 0 before context/*.md, in the given order."""
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "10-tool.md").write_text("tool data")
    extras = [ContextEntry("running_jobs", "jobs"), ContextEntry("staging_artifacts", "files")]

    prefix = await build_context_prefix(str(tmp_path), 20000, extra_entries=extras)
    order = [
        prefix.index('<context name="running_jobs">'),
        prefix.index('<context name="staging_artifacts">'),
        prefix.index('<context name="tool">'),
    ]
    assert order == sorted(order)


@pytest.mark.asyncio
async def test_build_context_prefix_extra_entries_skip_empty(tmp_path: Path) -> None:
    """Empty extra entries are skipped; works cleanly even without a context dir."""
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "10-tool.md").write_text("tool data")
    extras = [ContextEntry("running_jobs", "jobs"), ContextEntry("staging_artifacts", "")]
    prefix = await build_context_prefix(str(tmp_path), extra_entries=extras)
    assert prefix.startswith('<context name="running_jobs">\njobs\n</context>\n')
    assert "staging_artifacts" not in prefix
    assert '<context name="tool">' in prefix

    # Only extras, empty staging dir.
    empty = tmp_path / "empty"
    empty.mkdir()
    only = await build_context_prefix(str(empty), extra_entries=[ContextEntry("running_jobs", "jobs")])
    assert only == '<context name="running_jobs">\njobs\n</context>\n'
    # Default (no extras) is unchanged behaviour.
    assert await build_context_prefix(str(empty)) == ""


@pytest.mark.asyncio
async def test_build_context_prefix_budget_drops_tool_files_before_extras(tmp_path: Path) -> None:
    """The drop-from-the-end budget sacrifices context/*.md files before the system snapshots."""
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "10-tool.md").write_text("t" * 100)
    extras = [ContextEntry("running_jobs", "j" * 50)]

    prefix = await build_context_prefix(str(tmp_path), 70, extra_entries=extras)
    assert '<context name="running_jobs">' in prefix
    assert '<context name="tool">' not in prefix


def test_insert_extra_entries() -> None:
    """insert_extra_entries does not mutate its input and always prepends non-empty extras at index 0."""
    entries = [ContextEntry("rules", "r"), ContextEntry("a", "a")]
    out = insert_extra_entries(entries, [ContextEntry("x", "x"), ContextEntry("empty", "")])
    assert [e.name for e in out] == ["x", "rules", "a"]
    assert [e.name for e in entries] == ["rules", "a"]
    assert insert_extra_entries(entries, ()) == entries


@pytest.mark.asyncio
async def test_extract_context_session_title(tmp_path: Path) -> None:
    """The first sorted context file declaring `session_title` wins; values are single-line and capped."""
    assert await extract_context_session_title(str(tmp_path)) is None
    assert extract_context_session_title_sync(str(tmp_path)) is None
    assert await extract_context_session_title("") is None
    assert extract_context_session_title_sync("") is None
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "05-plain.md").write_text("no frontmatter here")
    (ctx / "10-empty-title.md").write_text("---\nsession_title: \"  \"\n---\nbody")
    (ctx / "30-later.md").write_text("---\nsession_title: Later Theme\n---\nbody")
    (ctx / "20-scene.md").write_text("---\nmemory_policy: full\nsession_title: 'Harbor Mystery'\n---\nScene body")
    assert await extract_context_session_title(str(tmp_path)) == "Harbor Mystery"
    assert extract_context_session_title_sync(str(tmp_path)) == "Harbor Mystery"

    (ctx / "01-long.md").write_text("---\nsession_title: " + "长" * 60 + "\n---\nbody")
    long_title = await extract_context_session_title(str(tmp_path))
    assert long_title == "长" * SESSION_TITLE_MAX_CHARS
    assert extract_context_session_title_sync(str(tmp_path)) == long_title


@pytest.mark.asyncio
async def test_session_title_frontmatter_never_leaks_into_context_blocks(tmp_path: Path) -> None:
    """`session_title` frontmatter is stripped from the rendered `<context>` blocks."""
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "20-scene.md").write_text("---\nsession_title: Hidden Title\n---\nScene body")
    entries = await collect_context_entries(str(tmp_path))
    assert [(e.name, e.content) for e in entries] == [("scene", "Scene body")]
    assert "Hidden Title" not in await build_context_prefix(str(tmp_path))
    assert all("Hidden Title" not in e.content for e in context_dir.collect_context_entries_sync(str(tmp_path)))


@pytest.mark.asyncio
async def test_inline_media_limits_frontmatter_parsing_and_resolution(tmp_path: Path) -> None:
    """`inline_media_limits` frontmatter parses per-kind caps, takes the strictest cap, and never leaks into body."""
    assert context_dir.resolve_session_inline_media_limits(str(tmp_path)) == {}
    assert context_dir.resolve_session_inline_media_limits("") == {}

    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "10-game-gal#1.md").write_text(
        "---\nmemory_policy: confirm_only\n"
        "inline_media_limits: image=1, bogus, bad=abc, neg=-2, uni=², voice=3\n---\nDate rules",
        encoding="utf-8",
    )
    (ctx / "20-nested.md").write_text(
        "---\ninline_media_limits: image=2, voice=2\n---\n",
        encoding="utf-8",
    )

    entries = await collect_context_entries(str(tmp_path), include_policy_only=True)
    assert len(entries) == 2
    assert entries[0].inline_media_limits == (("image", 1), ("voice", 3))
    assert entries[1].inline_media_limits == (("image", 2), ("voice", 2))
    assert context_dir.resolve_inline_media_limits(entries) == {"image": 1, "voice": 2}
    assert context_dir.resolve_session_inline_media_limits(str(tmp_path)) == {"image": 1, "voice": 2}

    rendered = await build_context_prefix(str(tmp_path))
    assert "inline_media_limits" not in rendered
    assert "Date rules" in rendered
