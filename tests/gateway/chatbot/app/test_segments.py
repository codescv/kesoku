"""Unit tests for question `choice_items` enrichment in `kesoku.gateway.chatbot.app.segments`."""

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pytest

from kesoku.constants import MessageRole
from kesoku.db import Message
from kesoku.gateway.chatbot.app import segments as seg_mod
from kesoku.gateway.chatbot.app.segments import (
    load_character_registry,
    match_character_option,
    media_file_rev,
    message_to_record,
    to_wire_segments,
)
from kesoku.gateway.chatbot.base import parse_message_content


def _write_registry(root: Path, folder: str, entries: list[dict[str, Any]], images: list[str] = ()) -> None:
    """Write `characters/<folder>/characters.json` plus empty image files (workspace-relative)."""
    d = root / "characters" / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "characters.json").write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    for rel in images:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"img")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A workspace with a generic character registry (a solo companion folder and a roster folder)."""
    _write_registry(
        tmp_path,
        "a_solo",
        [
            {
                "name": "Hoshino Rin",
                "draftable": False,
                "aliases": ["Rin", "星野凛", "星野 凛"],
                "image": "characters/a_solo/images/rin_solo.jpg",
            }
        ],
        ["characters/a_solo/images/rin_solo.jpg"],
    )
    _write_registry(
        tmp_path,
        "z_roster",
        [
            {"name": "Hoshino Rin", "aliases": ["星野凛"], "image": "characters/z_roster/images/rin.jpg"},
            {"name": "Aoki Mei", "aliases": ["青木芽衣", "Mei"], "image": "characters/z_roster/images/mei.jpg"},
            {"name": "Kudo Sora", "aliases": ["工藤空"], "image": "characters/z_roster/images/sora.jpg"},
            {"name": "Noimage Taro", "aliases": ["无图太郎"], "image": "characters/z_roster/images/missing.jpg"},
            {"name": "Mo", "aliases": ["墨"]},  # one-char CJK alias is ignored
        ],
        ["characters/z_roster/images/rin.jpg", "characters/z_roster/images/mei.jpg",
         "characters/z_roster/images/sora.jpg"],
    )
    _write_registry(
        tmp_path,
        "player",
        [{"name": "Player One", "draftable": False, "aliases": ["玩家一号"], "image": "characters/player/p.jpg"}],
        ["characters/player/p.jpg"],
    )
    seg_mod._registry_cache.clear()
    return tmp_path


def _question(choices: list[str], **extra: Any) -> dict[str, Any]:
    return {"type": "question", "question": "Pick", "choices": choices, "multi": False, "max": 1, **extra}


def _wire(seg: dict[str, Any], ws: Path) -> dict[str, Any]:
    wire, _ = to_wire_segments([seg], message_id="m1", live=False, workspace_dir=str(ws))
    return wire[0]


def test_registry_first_folder_wins_and_draftable_merges(workspace: Path) -> None:
    """Folders load alphabetically: the first folder's avatar wins while draftability is merged per key."""
    keys, refs = load_character_registry(str(workspace))
    rin = refs["星野凛"]
    assert rin.avatar == "characters/a_solo/images/rin_solo.jpg" and rin.draftable is True
    assert refs["hoshino rin"].avatar == "characters/a_solo/images/rin_solo.jpg"
    assert "rin" not in refs and "mei" not in refs  # Latin aliases are not detection keys
    assert "墨" not in refs
    assert refs["无图太郎"].avatar == ""
    assert refs["玩家一号"].draftable is False
    assert keys == sorted(keys, key=len, reverse=True)


def test_registry_cache_reloads_on_mtime_change(workspace: Path) -> None:
    """The registry is cached by file mtimes and rebuilt when a characters.json changes."""
    _, refs1 = load_character_registry(str(workspace))
    _, refs2 = load_character_registry(str(workspace))
    assert refs1 is refs2
    path = workspace / "characters" / "z_roster" / "characters.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.append({"name": "New Face", "aliases": ["新面孔"]})
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    _, refs3 = load_character_registry(str(workspace))
    assert "新面孔" in refs3 and refs3 is not refs1


def test_match_character_option_parsing(workspace: Path) -> None:
    """Leading index/emoji are stripped and `name（subtitle）` / delimiter forms are parsed."""
    keys, refs = load_character_registry(str(workspace))
    m = match_character_option("1. 星野凛（主唱·冷静）", keys, refs, draftable_only=True)
    assert m == {"name": "星野凛", "subtitle": "主唱·冷静", "avatar": "characters/a_solo/images/rin_solo.jpg"}
    assert match_character_option("🌸 青木芽衣 · 吉他手", keys, refs, draftable_only=True)["subtitle"] == "吉他手"
    assert match_character_option("Aoki Mei (guitar)", keys, refs, draftable_only=True)["name"] == "Aoki Mei"
    assert match_character_option("工藤空", keys, refs, draftable_only=True)["name"] == "工藤空"
    # Non-draftable entries are skipped for auto detection but usable for explicit cards.
    assert match_character_option("玩家一号", keys, refs, draftable_only=True) is None
    explicit = match_character_option("玩家一号", keys, refs, draftable_only=False)
    assert explicit is not None and explicit["avatar"] == "characters/player/p.jpg"
    # Action sentences never match: name not at the start, glued text, or a long pre-paren prefix.
    assert match_character_option("跟星野凛去二楼调查", keys, refs, draftable_only=True) is None
    assert match_character_option("星野凛去二楼调查", keys, refs, draftable_only=True) is None
    long_action = "星野凛 跟我一起去二楼仔细调查那个奇怪的房间"
    assert match_character_option(long_action, keys, refs, draftable_only=True) is None


def test_auto_cards_for_character_candidates(workspace: Path) -> None:
    """Mostly-character options render as cards; the reroll option stays as a plain item."""
    choices = ["星野凛（主唱）", "青木芽衣（吉他）", "工藤空（鼓手）", "🎲 再帮我想 8 个不同的候选"]
    item = _wire(_question(choices), workspace)
    assert item["layout"] == "cards"
    assert [c["value"] for c in item["choice_items"]] == item["choices"]
    assert item["choice_items"][0] == {
        "value": "星野凛（主唱）",
        "name": "星野凛",
        "subtitle": "主唱",
        "avatar": "characters/a_solo/images/rin_solo.jpg",
        "avatar_rev": media_file_rev(str(workspace / "characters/a_solo/images/rin_solo.jpg")),
    }
    assert item["choice_items"][3] == {"value": "🎲 再帮我想 8 个不同的候选", "name": "🎲 再帮我想 8 个不同的候选"}


def test_auto_cards_thresholds(workspace: Path) -> None:
    """Cards need >= 2 avatar matches (1 for a single option) covering >= 50% of non-reroll options."""
    single = _wire(_question(["青木芽衣（吉他）"]), workspace)
    assert single["layout"] == "cards"
    one_of_two = _wire(_question(["青木芽衣（吉他）", "随便聊聊"]), workspace)
    assert "choice_items" not in one_of_two
    minority = _wire(_question(["星野凛", "青木芽衣", "看海", "散步", "吃饭"]), workspace)
    assert "choice_items" not in minority
    no_avatar = _wire(_question(["无图太郎", "青木芽衣", "看海"]), workspace)
    assert "choice_items" not in no_avatar
    players = _wire(_question(["玩家一号", "玩家一号（备用）"]), workspace)
    assert "choice_items" not in players


def test_no_cards_for_gameplay_actions(workspace: Path) -> None:
    """Normal gameplay action options that mention characters never become cards."""
    item = _wire(_question(["跟星野凛去二楼调查", "让青木芽衣先走", "独自留在大厅"]), workspace)
    assert "layout" not in item and "choice_items" not in item


def test_explicit_cards_layout_and_avatars(workspace: Path) -> None:
    """Explicit `layout: cards` / explicit avatars always emit cards, filling missing avatars from the registry."""
    content = (
        "```ui\nprompt: Who joins?\nlayout: cards\noptions:\n"
        "  - {name: 玩家一号, subtitle: 自己}\n"
        "  - {name: Custom Hero, avatar: '[file: art/hero.png]'}\n"
        "  - 随便\n```"
    )
    segs = parse_message_content(content, rich_blocks=True)
    q = next(s for s in segs if s["type"] == "question")
    assert q["layout"] == "cards" and len(q["option_items"]) == 3
    item = _wire(q, workspace)
    assert item["layout"] == "cards"
    assert item["choice_items"] == [
        {
            "value": "玩家一号（自己）",
            "name": "玩家一号",
            "subtitle": "自己",
            "avatar": "characters/player/p.jpg",
            "avatar_rev": media_file_rev(str(workspace / "characters/player/p.jpg")),
        },
        {"value": "Custom Hero", "name": "Custom Hero", "avatar": "art/hero.png"},
        {"value": "随便", "name": "随便"},
    ]
    # Plain (non-rich) parsing never carries the presentation metadata.
    plain_q = next(s for s in parse_message_content(content) if s["type"] == "question")
    assert "layout" not in plain_q and "option_items" not in plain_q


def test_explicit_list_layout_disables_auto_detection(workspace: Path) -> None:
    """`layout: list` keeps character options as a plain list."""
    item = _wire(_question(["星野凛", "青木芽衣"], layout="list"), workspace)
    assert item["layout"] == "list" and "choice_items" not in item


def test_missing_registry_and_default_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a registry nothing is enriched; `workspace_dir` defaults to the current directory."""
    seg_mod._registry_cache.clear()
    assert "choice_items" not in _wire(_question(["星野凛", "青木芽衣"]), tmp_path)
    monkeypatch.chdir(tmp_path)
    wire, _ = to_wire_segments([_question(["a", "b"])], message_id="m", live=True)
    assert wire[0]["choices"] == ["a", "b"] and "choice_items" not in wire[0]


def test_history_record_enrichment(workspace: Path) -> None:
    """`message_to_record` (session history) enriches question segments like live finals."""
    msg = Message(
        session_id="s",
        chatbot_id="app",
        channel_id="app:s",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content=(
            "选一位：\n```ui\ntype: select\nprompt: 选谁？\noptions:\n"
            "  - 星野凛（主唱）\n  - 青木芽衣（吉他）\n```"
        ),
    )
    rec = message_to_record(msg, "app", workspace_dir=str(workspace))
    q = next(s for s in rec["segments"] if s["type"] == "question")
    assert q["layout"] == "cards" and q["choice_items"][1]["avatar"] == "characters/z_roster/images/mei.jpg"


def test_structured_group_and_subtitle_emit_choice_items_without_forcing_cards(tmp_path: Path) -> None:
    """Options with `group`/`subtitle` emit `choice_items` even without avatars, registry, or `layout: cards`."""
    seg_mod._registry_cache.clear()
    content = (
        "```ui\n"
        "type: multiselect\n"
        "prompt: Skill upgrades\n"
        "options:\n"
        "  - {name: 烈风斩, subtitle: 替换普通斩击, group: 成员甲}\n"
        "  - {name: 保持现有招式, group: 成员甲}\n"
        "  - {name: 冰霜新星, subtitle: 群体减速, group: 成员乙}\n"
        "  - 额外补给\n"
        "```"
    )
    segs = parse_message_content(content, rich_blocks=True)
    q = next(s for s in segs if s["type"] == "question")
    item = _wire(q, tmp_path)
    assert "layout" not in item
    assert item["choice_items"] == [
        {"value": "烈风斩（替换普通斩击）", "name": "烈风斩", "subtitle": "替换普通斩击", "group": "成员甲"},
        {"value": "保持现有招式", "name": "保持现有招式", "group": "成员甲"},
        {"value": "冰霜新星（群体减速）", "name": "冰霜新星", "subtitle": "群体减速", "group": "成员乙"},
        {"value": "额外补给"},
    ]


def test_list_layout_and_cards_layout_both_preserve_group_metadata(workspace: Path) -> None:
    """`layout: list` keeps list layout with `choice_items`; `layout: cards` keeps cards with `group`."""
    list_content = (
        "```ui\ntype: multiselect\nprompt: Pick\nlayout: list\noptions:\n"
        "  - {name: 星野凛, subtitle: 主唱, group: Slot 1}\n"
        "  - {name: 青木芽衣, subtitle: 吉他, group: Slot 1}\n```"
    )
    list_q = next(s for s in parse_message_content(list_content, rich_blocks=True) if s["type"] == "question")
    list_wire = _wire(list_q, workspace)
    assert list_wire["layout"] == "list"
    assert list_wire["choice_items"] == [
        {"value": "星野凛（主唱）", "name": "星野凛", "subtitle": "主唱", "group": "Slot 1"},
        {"value": "青木芽衣（吉他）", "name": "青木芽衣", "subtitle": "吉他", "group": "Slot 1"},
    ]

    cards_content = (
        "```ui\ntype: multiselect\nprompt: Pick\nlayout: cards\noptions:\n"
        "  - {name: 星野凛, subtitle: 主唱, group: Slot 1}\n"
        "  - {name: 青木芽衣, subtitle: 吉他, group: Slot 1}\n```"
    )
    cards_q = next(s for s in parse_message_content(cards_content, rich_blocks=True) if s["type"] == "question")
    cards_wire = _wire(cards_q, workspace)
    assert cards_wire["layout"] == "cards"
    assert cards_wire["choice_items"][0]["group"] == "Slot 1"
    assert cards_wire["choice_items"][0]["avatar"] == "characters/a_solo/images/rin_solo.jpg"


def test_duplicate_option_labels_across_groups_keep_positional_groups(tmp_path: Path) -> None:
    """Identical option labels in different groups (e.g. 'Keep current') retain their per-position group."""
    seg_mod._registry_cache.clear()
    content = (
        "```ui\ntype: multiselect\nprompt: Level up\noptions:\n"
        "  - {name: New Move A, group: Alice}\n"
        "  - {name: Keep current, group: Alice}\n"
        "  - {name: New Move B, group: Bob}\n"
        "  - {name: Keep current, group: Bob}\n```"
    )
    q = next(s for s in parse_message_content(content, rich_blocks=True) if s["type"] == "question")
    wire = _wire(q, tmp_path)
    assert [c["group"] for c in wire["choice_items"]] == ["Alice", "Alice", "Bob", "Bob"]


def test_grouped_character_options_skip_auto_cards_to_preserve_mutex(workspace: Path) -> None:
    """Grouped options matching registered characters skip auto-cards (unless `layout: cards`/avatar is explicit)."""
    content = (
        "```ui\ntype: multiselect\nprompt: Pick per slot\noptions:\n"
        "  - {name: 星野凛, subtitle: 主唱, group: Slot 1}\n"
        "  - {name: 青木芽衣, subtitle: 吉他, group: Slot 1}\n```"
    )
    q = next(s for s in parse_message_content(content, rich_blocks=True) if s["type"] == "question")
    wire = _wire(q, workspace)
    assert "layout" not in wire
    assert wire["choice_items"] == [
        {"value": "星野凛（主唱）", "name": "星野凛", "subtitle": "主唱", "group": "Slot 1"},
        {"value": "青木芽衣（吉他）", "name": "青木芽衣", "subtitle": "吉他", "group": "Slot 1"},
    ]


def test_media_file_rev_changes_on_size_or_mtime_and_rejects_invalid(tmp_path: Path) -> None:
    """`media_file_rev` returns a deterministic 12-char hex digest that changes on mtime_ns or size updates."""
    f = tmp_path / "sticker.gif"
    f.write_bytes(b"GIF89a_v1")
    rev1 = media_file_rev(str(f))
    assert rev1 is not None and re.fullmatch(r"[0-9a-f]{12}", rev1)
    assert media_file_rev(str(f)) == rev1

    # Same size, updated mtime_ns -> different fingerprint.
    st = f.stat()
    f.write_bytes(b"GIF89a_v2")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    rev2 = media_file_rev(str(f))
    assert rev2 is not None and re.fullmatch(r"[0-9a-f]{12}", rev2) and rev2 != rev1

    # Same mtime_ns, different size -> different fingerprint.
    st2 = f.stat()
    f.write_bytes(b"GIF89a_v3_longer")
    os.utime(f, ns=(st2.st_atime_ns, st2.st_mtime_ns))
    rev3 = media_file_rev(str(f))
    assert rev3 is not None and rev3 != rev2 and rev3 != rev1

    # Invalid / non-regular / missing paths return None.
    assert media_file_rev("") is None
    assert media_file_rev(None) is None
    assert media_file_rev(str(tmp_path / "missing.gif")) is None
    assert media_file_rev(str(tmp_path)) is None
    assert media_file_rev(f"{f}\x00bad") is None


def test_to_wire_segments_emits_rev_for_jailed_files_and_skips_voice_pending_and_traversal(tmp_path: Path) -> None:
    """Live and history file segments emit `rev` for jailed media files and omit it for voice, pending, or escapes."""
    ws = tmp_path / "ws"
    staging = tmp_path / "sessions" / "s1"
    sticker = ws / "roles" / "helper" / "stickers" / "01_wave.gif"
    sticker.parent.mkdir(parents=True)
    sticker.write_bytes(b"GIF89a-first")

    pkmn_art = ws / "games" / "pokemon_assistant" / "data" / "art" / "0025.webp"
    pkmn_art.parent.mkdir(parents=True)
    pkmn_art.write_bytes(b"WEBP-art")

    staging.mkdir(parents=True)
    scene = staging / "scene.png"
    scene.write_bytes(b"\x89PNG-scene")

    pending_img = staging / "pending.png"
    pending_img.write_bytes(b"\x89PNG-old")
    (staging / "pending.png.pending.json").write_text('{"job_id":"j1"}', encoding="utf-8")

    # Symlink alias inside staging with `.pending.json` on the unresolved alias candidate.
    out_dir = staging / "out"
    out_dir.mkdir(parents=True)
    real_target = out_dir / "real.png"
    real_target.write_bytes(b"\x89PNG-real")
    alias_link = staging / "alias.png"
    os.symlink(real_target, alias_link)
    alias_marker = staging / "alias.png.pending.json"
    alias_marker.write_text('{"job_id":"j2"}', encoding="utf-8")

    wav = staging / "line.wav"
    wav.write_bytes(b"RIFF....WAVE")

    # Outside files + escaping symlink + dotfile at workspace root must never be fingerprinted.
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"TOPSECRET")
    (ws / ".env").write_text("SECRET=1", encoding="utf-8")
    escape_link = ws / "roles" / "helper" / "escape.png"
    os.symlink(outside, escape_link)

    segs = [
        {"type": "file", "path": "roles/helper/stickers/01_wave.gif"},
        {"type": "file", "path": "pkmn/0025.webp"},
        {"type": "file", "path": "scene.png"},
        {"type": "file", "path": "pending.png"},
        {"type": "file", "path": "alias.png"},
        {"type": "file", "path": "$STAGING_DIR/alias.png"},
        {"type": "file", "path": str(alias_link)},
        {"type": "file", "path": "missing.png"},
        {"type": "file", "path": "line.wav"},
        {"type": "voice", "path": "line.wav"},
        {"type": "file", "path": "../secret.png"},
        {"type": "file", "path": str(outside)},
        {"type": "file", "path": ".env"},
        {"type": "file", "path": "roles/helper/escape.png"},
    ]
    for live in (True, False):
        wire, _ = to_wire_segments(segs, message_id="m1", live=live, workspace_dir=str(ws), staging_dir=str(staging))
        by_ref = {(w["type"], w["ref"]): w for w in wire}
        assert by_ref[("file", "roles/helper/stickers/01_wave.gif")]["rev"] == media_file_rev(str(sticker))
        assert by_ref[("file", "pkmn/0025.webp")]["rev"] == media_file_rev(str(pkmn_art))
        assert by_ref[("file", "scene.png")]["rev"] == media_file_rev(str(scene))
        for omitted in (
            ("file", "pending.png"),
            ("file", "alias.png"),
            ("file", "$STAGING_DIR/alias.png"),
            ("file", str(alias_link)),
            ("file", "missing.png"),
            ("file", "line.wav"),
            ("voice", "line.wav"),
            ("file", "../secret.png"),
            ("file", str(outside)),
            ("file", ".env"),
            ("file", "roles/helper/escape.png"),
        ):
            assert "rev" not in by_ref[omitted], (live, omitted)

    # Once the candidate pending marker is removed, the symlink alias emits rev normally.
    alias_marker.unlink()
    wire_ready, _ = to_wire_segments(
        [{"type": "file", "path": "alias.png"}],
        message_id="m2",
        live=False,
        workspace_dir=str(ws),
        staging_dir=str(staging),
    )
    assert wire_ready[0]["rev"] == media_file_rev(str(real_target))

    # Replacing sticker in place immediately changes rev in `message_to_record`.
    old_rev = media_file_rev(str(sticker))
    st = sticker.stat()
    sticker.write_bytes(b"GIF89a-replaced-version")
    os.utime(sticker, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))
    new_rev = media_file_rev(str(sticker))
    assert new_rev != old_rev

    msg = Message(
        session_id="s1",
        chatbot_id="app",
        channel_id="app:s1",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="[file: roles/helper/stickers/01_wave.gif]\n[file: scene.png]",
    )
    rec = message_to_record(msg, "app", workspace_dir=str(ws), staging_dir=str(staging))
    files = [s for s in rec["segments"] if s["type"] == "file"]
    assert files[0]["rev"] == new_rev
    assert files[1]["rev"] == media_file_rev(str(scene))


def test_choice_avatar_rev_updates_on_inplace_replacement_without_editing_registry(tmp_path: Path) -> None:
    """Replacing an avatar `.webp` in place updates `avatar_rev` immediately even while `_registry_cache` hits."""
    _write_registry(
        tmp_path,
        "cast",
        [
            {"name": "Hero A", "aliases": ["角色甲"], "avatar": "characters/cast/hero_a.webp"},
            {"name": "Hero B", "aliases": ["角色乙"], "avatar": "characters/cast/hero_b.webp"},
        ],
        ["characters/cast/hero_a.webp", "characters/cast/hero_b.webp"],
    )
    seg_mod._registry_cache.clear()
    avatar_a = tmp_path / "characters" / "cast" / "hero_a.webp"
    avatar_a.write_bytes(b"WEBP-v1")

    q = _question(["角色甲（先锋）", "角色乙（辅助）"])
    wire1 = _wire(q, tmp_path)
    rev1 = wire1["choice_items"][0]["avatar_rev"]
    assert rev1 == media_file_rev(str(avatar_a))

    # Replace avatar_a in place WITHOUT touching characters.json (registry cache must stay hit).
    _, refs_before = load_character_registry(str(tmp_path))
    st = avatar_a.stat()
    avatar_a.write_bytes(b"WEBP-v2-updated-bytes")
    os.utime(avatar_a, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    _, refs_after = load_character_registry(str(tmp_path))
    assert refs_after is refs_before

    wire2 = _wire(q, tmp_path)
    rev2 = wire2["choice_items"][0]["avatar_rev"]
    assert rev2 == media_file_rev(str(avatar_a)) and rev2 != rev1

    # Explicit option with path-traversal avatar never receives `avatar_rev`.
    outside = tmp_path.parent / f"escape_{tmp_path.name}.png"
    outside.write_bytes(b"SECRET")
    try:
        explicit_q = _question(
            ["Evil"],
            layout="cards",
            option_items=[{"value": "Evil", "name": "Evil", "avatar": f"../{outside.name}"}],
        )
        wire_evil = _wire(explicit_q, tmp_path)
        assert "avatar_rev" not in wire_evil["choice_items"][0]
    finally:
        outside.unlink(missing_ok=True)


def test_to_wire_segments_and_history_normalize_spoiler_html_br_without_breaking_tables_or_code() -> None:
    """Both live `to_wire_segments` and historical `message_to_record` normalize `<br>` inside spoilers only."""
    lesson_23 = (
        "| 日语 | 中文 |\n"
        "| --- | --- |\n"
        "| 温泉<br>歌舞伎 | 温泉<br>歌舞伎 |\n\n"
        "```html\n"
        "<spoiler>A<br>B</spoiler>\n"
        "```\n\n"
        "<spoiler>\n"
        "吉田：日本的生活怎么样？<br>\n"
        "李：泡了温泉，还看了歌舞伎，（过得）非常愉快。<br>\n"
        "吉田：你告诉你父母什么时候回去了吗？<br>\n"
        "李：嗯，昨天用电子邮件告诉我母亲了。\n"
        "</spoiler>\n\n"
        "<spoiler>保留 `<br>` 标签<br>下一行<br/></spoiler>\n\n"
        "<details><summary>参考译文</summary><spoiler>甲<br>\n乙<br></spoiler></details>"
    )
    expected_markdown = (
        "| 日语 | 中文 |\n"
        "| --- | --- |\n"
        "| 温泉<br>歌舞伎 | 温泉<br>歌舞伎 |\n\n"
        "```html\n"
        "<spoiler>A<br>B</spoiler>\n"
        "```\n\n"
        "<spoiler>\n"
        "吉田：日本的生活怎么样？\n"
        "李：泡了温泉，还看了歌舞伎，（过得）非常愉快。\n"
        "吉田：你告诉你父母什么时候回去了吗？\n"
        "李：嗯，昨天用电子邮件告诉我母亲了。\n"
        "</spoiler>\n\n"
        "<spoiler>保留 `<br>` 标签\n下一行</spoiler>\n\n"
    )

    live_wire, _ = to_wire_segments(
        parse_message_content(lesson_23, rich_blocks=True),
        message_id="m_live",
        live=True,
    )
    msg = Message(
        session_id="s1",
        chatbot_id="app",
        channel_id="app:s1",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content=lesson_23,
    )
    hist_rec = message_to_record(msg, "app")

    for segments in (live_wire, hist_rec["segments"]):
        text_seg = next(s for s in segments if s["type"] == "text")
        details_seg = next(s for s in segments if s["type"] == "details")
        assert text_seg["markdown"] == expected_markdown
        assert details_seg["body_markdown"] == "<spoiler>甲\n乙</spoiler>"


def test_single_select_structured_options_emit_all_metadata_without_cards(tmp_path: Path) -> None:
    """`multi=false` questions with `{name, subtitle, value, group}` emit full `choice_items`; choices are values."""
    seg_mod._registry_cache.clear()
    content = (
        "```ui\n"
        "type: select\n"
        "prompt: How to travel?\n"
        "options:\n"
        "  - {name: Taxi, subtitle: 'cost: $40', value: taxi, group: Fast}\n"
        "  - name: Bus\n"
        "    subtitle: [note] slow\n"
        "    value: bus\n"
        "    group: Cheap\n"
        "```"
    )
    segs = parse_message_content(content, rich_blocks=True)
    q = next(s for s in segs if s["type"] == "question")
    assert q["multi"] is False
    item = _wire(q, tmp_path)
    assert item["choices"] == ["taxi", "bus"]
    assert "layout" not in item
    assert item["choice_items"] == [
        {"value": "taxi", "name": "Taxi", "subtitle": "cost: $40", "group": "Fast"},
        {"value": "bus", "name": "Bus", "subtitle": "[note] slow", "group": "Cheap"},
    ]


def test_badges_and_mutex_groups_forwarded_in_choice_items(tmp_path: Path) -> None:
    """`badge`, `badge_tone` and `mutex_group` reach the wire `choice_items` (metadata-only, no forced cards)."""
    seg_mod._registry_cache.clear()
    content = (
        "```ui\ntype: multiselect\nprompt: Pick\noptions:\n"
        "  - {name: A, badge: new, badge_tone: warn, mutex_group: m}\n"
        "  - {name: B, mutex: m}\n"
        "  - C\n```"
    )
    q = next(s for s in parse_message_content(content, rich_blocks=True) if s["type"] == "question")
    wire = _wire(q, tmp_path)
    assert "layout" not in wire
    assert wire["choice_items"] == [
        {"value": "A", "name": "A", "badge": "new", "badge_tone": "warn", "mutex_group": "m"},
        {"value": "B", "name": "B", "mutex_group": "m"},
        {"value": "C"},
    ]


def test_badge_only_options_count_as_rich_metadata(tmp_path: Path) -> None:
    """A badge alone (identical name/value, no subtitle/group) still emits `choice_items`."""
    seg_mod._registry_cache.clear()
    content = "```ui\nprompt: Pick\noptions:\n  - {value: A, badge: hot}\n  - B\n```"
    q = next(s for s in parse_message_content(content, rich_blocks=True) if s["type"] == "question")
    assert _wire(q, tmp_path)["choice_items"] == [{"value": "A", "badge": "hot"}, {"value": "B"}]


def test_explicit_cards_forward_badges_and_mutex_groups(workspace: Path) -> None:
    """Explicit `layout: cards` keeps badge / mutex metadata next to registry avatars."""
    content = (
        "```ui\ntype: multiselect\nprompt: Pick\nlayout: cards\noptions:\n"
        "  - {name: 星野凛, badge: lead, badge_tone: primary, mutex_group: m}\n"
        "  - {name: 青木芽衣, mutex_group: m}\n```"
    )
    q = next(s for s in parse_message_content(content, rich_blocks=True) if s["type"] == "question")
    wire = _wire(q, workspace)
    assert wire["layout"] == "cards"
    first, second = wire["choice_items"]
    assert (first["badge"], first["badge_tone"], first["mutex_group"]) == ("lead", "primary", "m")
    assert second["mutex_group"] == "m" and "badge" not in second
    assert first["avatar"] == "characters/a_solo/images/rin_solo.jpg"


def test_mutex_grouped_character_options_skip_auto_cards(workspace: Path) -> None:
    """Options with `mutex_group` (and no `group`) matching registered characters skip auto-cards."""
    content = (
        "```ui\ntype: multiselect\nprompt: Pick\noptions:\n"
        "  - {name: 星野凛, mutex_group: m}\n"
        "  - {name: 青木芽衣, mutex_group: m}\n```"
    )
    q = next(s for s in parse_message_content(content, rich_blocks=True) if s["type"] == "question")
    wire = _wire(q, workspace)
    assert "layout" not in wire
    assert wire["choice_items"] == [
        {"value": "星野凛", "name": "星野凛", "mutex_group": "m"},
        {"value": "青木芽衣", "name": "青木芽衣", "mutex_group": "m"},
    ]


def test_list_layout_and_mutex_only_emit_choice_items(workspace: Path) -> None:
    """`layout: list` with badge/mutex and mutex-only options both count as rich meta and emit `choice_items`."""
    list_md = (
        "```ui\ntype: multiselect\nprompt: Pick\nlayout: list\noptions:\n"
        "  - {name: 星野凛, badge: new, badge_tone: muted, mutex_group: k}\n"
        "  - {name: 青木芽衣, mutex_group: k}\n```"
    )
    q1 = next(s for s in parse_message_content(list_md, rich_blocks=True) if s["type"] == "question")
    wire1 = _wire(q1, workspace)
    assert wire1["layout"] == "list"
    assert wire1["choice_items"] == [
        {"value": "星野凛", "name": "星野凛", "badge": "new", "badge_tone": "muted", "mutex_group": "k"},
        {"value": "青木芽衣", "name": "青木芽衣", "mutex_group": "k"},
    ]

    mutex_only_md = "```ui\ntype: multiselect\nprompt: Pick\noptions:\n  - {value: A, mutex_group: k}\n  - B\n```"
    q2 = next(s for s in parse_message_content(mutex_only_md, rich_blocks=True) if s["type"] == "question")
    wire2 = _wire(q2, workspace)
    assert "layout" not in wire2
    assert wire2["choice_items"] == [{"value": "A", "mutex_group": "k"}, {"value": "B"}]


# ------------------------------------------------------------------------------ deferred `pending` wire flag


def _pending_marker(path: Path, *, created_at: float | None = None, job_id: str = "j1", **extra: Any) -> Path:
    marker = Path(f"{path}.pending.json")
    marker.write_text(
        json.dumps({"v": 1, "job_id": job_id, "created_at": time.time() if created_at is None else created_at,
                    "pid": 0, **extra}),
        encoding="utf-8",
    )
    return marker


def test_to_wire_segments_flags_pending_file_voice_and_bilingual_live_and_history(tmp_path: Path) -> None:
    """Active `.pending.json` sidecars set `pending: True` (no `rev`) for live finals and history alike."""
    ws = tmp_path / "ws"
    (ws / "roles").mkdir(parents=True)
    staging = tmp_path / "sessions" / "s1"
    staging.mkdir(parents=True)
    img_marker = _pending_marker(staging / "yoda_ice_trap.png")
    _pending_marker(staging / "line.wav")
    _pending_marker(staging / "bi.wav")
    (staging / "ready.png").write_bytes(b"\x89PNG-ready")
    segs = [
        {"type": "file", "path": "yoda_ice_trap.png"},
        {"type": "file", "path": "$STAGING_DIR/yoda_ice_trap.png"},
        {"type": "file", "path": str(staging / "yoda_ice_trap.png")},
        {"type": "voice", "path": "line.wav"},
        {"type": "bilingual", "ja": "はい", "zh": "是", "voice": {"ref": "bi.wav"}},
        {"type": "file", "path": "ready.png"},
    ]
    for live in (True, False):
        wire, jobs = to_wire_segments(segs, message_id="m1", live=live, workspace_dir=str(ws), staging_dir=str(staging))
        assert [w.get("pending") for w in wire[:4]] == [True, True, True, True], live
        assert all("rev" not in w for w in wire[:4])
        assert wire[4]["voice"]["pending"] is True
        assert "pending" not in wire[5] and wire[5]["rev"] == media_file_rev(str(staging / "ready.png"))
        assert len(jobs) == (6 if live else 0)
        if live:
            assert all("placeholder_id" in w for w in wire[:4])

    # Strictly read-only: inspecting never removed or rewrote the sidecar.
    assert img_marker.exists()

    # Once the producer writes the target (mtime >= created_at) the flag disappears and `rev` is emitted, even
    # though the marker has not been cleaned up yet.
    target = staging / "yoda_ice_trap.png"
    target.write_bytes(b"\x89PNG-fresh")
    wire, _ = to_wire_segments(segs[:1], message_id="m1", live=False, workspace_dir=str(ws), staging_dir=str(staging))
    assert "pending" not in wire[0] and wire[0].get("rev") is None  # marker still on disk -> no rev yet
    assert img_marker.exists()
    img_marker.unlink()
    wire, _ = to_wire_segments(segs[:1], message_id="m1", live=False, workspace_dir=str(ws), staging_dir=str(staging))
    assert "pending" not in wire[0] and wire[0]["rev"] == media_file_rev(str(target))


def test_to_wire_segments_pending_flag_ignores_stale_failed_reused_and_escaping_markers(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "games" / "pokemon_assistant" / "data" / "art").mkdir(parents=True)
    (ws / "roles" / "helper").mkdir(parents=True)
    staging = tmp_path / "sessions" / "s1"
    staging.mkdir(parents=True)

    # Failed: matching `.error.json` next to the marker.
    _pending_marker(staging / "failed.png", job_id="jf")
    (staging / "failed.png.error.json").write_text(json.dumps({"job_id": "jf", "error": "boom"}), encoding="utf-8")
    # Stale: created long before its timeout window.
    _pending_marker(staging / "stale.png", created_at=time.time() - 3600, timeout_sec=60)
    # Reused filename with an old file: still pending (old mtime < created_at).
    old = staging / "reused.png"
    old.write_bytes(b"old")
    os.utime(old, (time.time() - 600, time.time() - 600))
    _pending_marker(old)
    # Workspace roots and pkmn art are honoured.
    _pending_marker(ws / "roles" / "helper" / "gen.png")
    _pending_marker(ws / "games" / "pokemon_assistant" / "data" / "art" / "0150.webp")
    # Outside any jailed root: never flagged.
    _pending_marker(tmp_path / "outside.png")

    segs = [
        {"type": "file", "path": "failed.png"},
        {"type": "file", "path": "stale.png"},
        {"type": "file", "path": "reused.png"},
        {"type": "file", "path": "roles/helper/gen.png"},
        {"type": "file", "path": "pkmn/0150.webp"},
        {"type": "file", "path": "../outside.png"},
        {"type": "file", "path": str(tmp_path / "outside.png")},
        {"type": "file", "path": "nothing_here.png"},
    ]
    wire, _ = to_wire_segments(segs, message_id="m1", live=False, workspace_dir=str(ws), staging_dir=str(staging))
    assert [bool(w.get("pending")) for w in wire] == [False, False, True, True, True, False, False, False]
    assert (staging / "failed.png.pending.json").exists() and (staging / "failed.png.error.json").exists()


def test_message_to_record_history_carries_pending_flag(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    staging = tmp_path / "sessions" / "s1"
    staging.mkdir(parents=True)
    _pending_marker(staging / "cg.png")
    msg = Message(
        session_id="s1",
        chatbot_id="app",
        channel_id="app:s1",
        sender="Kesoku",
        role=MessageRole.ASSISTANT,
        content="text\n[file: cg.png]",
    )
    rec = message_to_record(msg, "app", workspace_dir=str(ws), staging_dir=str(staging))
    files = [s for s in rec["segments"] if s["type"] == "file"]
    assert files == [{"type": "file", "ref": "cg.png", "name": "cg.png", "mime": "image/png", "pending": True}]


def test_to_wire_segments_preserves_shop_layout_with_empty_and_followup_options(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _write_registry(
        ws,
        "hero",
        [
            {"name": "林小夏", "avatar": "characters/hero/hero.png"},
            {"name": "陈小秋", "avatar": "characters/hero/ally.png"},
        ],
        ["characters/hero/hero.png", "characters/hero/ally.png"],
    )

    # Empty options shop block still emits `layout: "shop"`.
    empty_segs = [
        {"type": "question", "question": "随便逛逛", "choices": [], "multi": False, "max": 1, "layout": "shop"}
    ]
    wire_empty, _ = to_wire_segments(empty_segs, message_id="m_shop_1", live=False, workspace_dir=str(ws))
    assert wire_empty == [
        {
            "type": "question",
            "prompt": "随便逛逛",
            "choices": [],
            "multi": False,
            "max": 1,
            "question_message_id": "m_shop_1",
            "layout": "shop",
        }
    ]

    # Without `layout: "shop"`, these character-prefixed options auto-convert to `layout: "cards"`.
    plain_segs = [
        {
            "type": "question",
            "question": "找谁聊？",
            "choices": ["林小夏（先离开地摊）", "陈小秋（去查账本）"],
            "multi": False,
            "max": 1,
        }
    ]
    wire_plain, _ = to_wire_segments(plain_segs, message_id="m_plain_1", live=False, workspace_dir=str(ws))
    assert wire_plain[0].get("layout") == "cards"

    # With `layout: "shop"`, follow-up options keep rich metadata and NEVER auto-convert to character `cards`.
    follow_segs = [
        {
            "type": "question",
            "question": "挑完再去哪？",
            "choices": ["林小夏（先离开地摊）", "陈小秋（去查账本）"],
            "multi": False,
            "max": 1,
            "layout": "shop",
            "option_items": [
                {"value": "林小夏（先离开地摊）", "name": "林小夏", "subtitle": "先离开地摊"},
                {"value": "陈小秋（去查账本）", "name": "陈小秋", "subtitle": "去查账本"},
            ],
        }
    ]
    wire_follow, _ = to_wire_segments(follow_segs, message_id="m_shop_2", live=False, workspace_dir=str(ws))
    assert wire_follow[0]["layout"] == "shop"
    assert wire_follow[0]["choice_items"] == [
        {"value": "林小夏（先离开地摊）", "name": "林小夏", "subtitle": "先离开地摊"},
        {"value": "陈小秋（去查账本）", "name": "陈小秋", "subtitle": "去查账本"},
    ]

