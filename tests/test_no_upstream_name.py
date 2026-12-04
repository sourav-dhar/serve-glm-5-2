"""Guard: two names must never appear in publishable files.

1. The starter code's original publisher is named only in LICENSE (MIT requires
   the notice there). Everywhere else the origin is "MIT-licensed starter code
   (see LICENSE)".
2. The private reference plan's folder name appears nowhere in public files,
   LICENSE included. It is excluded per machine through .git/info/exclude.

The names are stored only as SHA-256 digests (see tools/guard_names.py), so this
file and the helper stay clean, and a failure reports label, path and line only,
never the offending text (CI logs of a public repo are public).

The meta-tests below use a sentinel word, not the real names.
"""

from __future__ import annotations

import gzip
import os
from pathlib import Path

import pytest
from guard_names import (
    BANNED,
    PRIVATE_FOLDER,
    PUBLISHER,
    banned_with_env_sentinel,
    candidate_files,
    find_matches,
    make_banned,
    text_matches,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SENTINEL = make_banned("sentinel", "sentinelprobe")


def _hits(tmp_path: Path, names: list[str], banned=(SENTINEL,)) -> list[str]:
    return find_matches(names, root=tmp_path, banned=banned)


# --- the real tree -------------------------------------------------------------


def test_banned_names_absent_from_publishable_files() -> None:
    # SCRUB_EXTRA_SENTINEL lets the CI proof job plant a harmless string and watch this fail.
    banned = banned_with_env_sentinel(BANNED)
    hits = find_matches(candidate_files(REPO_ROOT), root=REPO_ROOT, banned=banned)
    assert not hits, "banned name in publishable files:\n" + "\n".join(hits)


def test_license_keeps_original_notice() -> None:
    """The guard must not be satisfied by deleting the notice from LICENSE."""
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text_matches(PUBLISHER, text), "LICENSE must keep the original copyright notice"


def test_private_folder_name_is_banned_even_in_license() -> None:
    assert PRIVATE_FOLDER.allowed_files == frozenset()
    assert PUBLISHER.allowed_files == frozenset({"LICENSE"})


# --- the SCRUB_EXTRA_SENTINEL hook --------------------------------------------


def test_env_sentinel_unset_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SCRUB_EXTRA_SENTINEL", raising=False)
    assert banned_with_env_sentinel(BANNED) == BANNED
    monkeypatch.setenv("SCRUB_EXTRA_SENTINEL", "   ")
    assert banned_with_env_sentinel(BANNED) == BANNED


def test_env_sentinel_is_added_as_a_banned_plain_string(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SCRUB_EXTRA_SENTINEL", "sentinelprobe")
    banned = banned_with_env_sentinel(())
    (tmp_path / "planted.md").write_text("see SENTINEL-Probe here\n", encoding="utf-8")
    (tmp_path / "clean.md").write_text("nothing\n", encoding="utf-8")
    assert find_matches(["planted.md", "clean.md"], root=tmp_path, banned=banned) == [
        "planted.md:1: banned name 'sentinel'"
    ]


def test_env_sentinel_with_no_letters_or_digits_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SCRUB_EXTRA_SENTINEL", "---")
    with pytest.raises(ValueError):
        banned_with_env_sentinel(())


def test_real_tree_check_fails_when_the_env_sentinel_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SCRUB_EXTRA_SENTINEL", "pytest")  # certainly present in this repo
    with pytest.raises(AssertionError) as exc:
        test_banned_names_absent_from_publishable_files()
    assert "banned name 'sentinel'" in str(exc.value)


# --- meta-tests: the matcher itself --------------------------------------------


def test_plain_match_reports_path_and_line_not_the_text(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("hello\nmade by SentinelProbe Labs\n", encoding="utf-8")
    hits = _hits(tmp_path, ["notes.md"])
    assert hits == ["notes.md:2: banned name 'sentinel'"]
    assert "probe" not in "\n".join(hits).lower().replace("sentinel'", "")


def test_allowed_file_is_skipped_only_for_its_own_name(tmp_path: Path) -> None:
    allowed = make_banned("sentinel", "sentinelprobe", allowed=("LICENSE",))
    (tmp_path / "LICENSE").write_text("Copyright sentinelprobe\n", encoding="utf-8")
    (tmp_path / "other.md").write_text("sentinelprobe\n", encoding="utf-8")
    assert _hits(tmp_path, ["LICENSE", "other.md"], banned=(allowed,)) == [
        "other.md:1: banned name 'sentinel'"
    ]


def test_clean_file_has_no_hits(tmp_path: Path) -> None:
    (tmp_path / "clean.md").write_text("nothing to see\n", encoding="utf-8")
    assert _hits(tmp_path, ["clean.md"]) == []


def test_file_name_is_checked(tmp_path: Path) -> None:
    (tmp_path / "sentinelprobe-notes.md").write_text("clean\n", encoding="utf-8")
    hits = _hits(tmp_path, ["sentinelprobe-notes.md"])
    assert len(hits) == 1 and hits[0].endswith("banned name 'sentinel' (file name)")


def test_a_path_containing_the_name_is_redacted_in_every_report(tmp_path: Path) -> None:
    """CI logs are public: when the name is in the path, the path itself must not be printed."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "sentinelprobe-notes.md").write_text("sentinelprobe\n", encoding="utf-8")
    hits = _hits(tmp_path, ["docs/sentinelprobe-notes.md"])
    assert len(hits) == 2  # file name and content
    assert all("sentinel" not in h.lower().replace("'sentinel'", "") for h in hits)
    assert all("redacted" in h for h in hits)


def test_utf16_text_is_caught(tmp_path: Path) -> None:
    (tmp_path / "w.txt").write_bytes("see sentinelprobe\n".encode("utf-16"))
    assert len(_hits(tmp_path, ["w.txt"])) == 1


def test_url_encoded_name_is_caught(tmp_path: Path) -> None:
    (tmp_path / "u.md").write_text("https://x.example/sentinel%70robe\n", encoding="utf-8")
    assert len(_hits(tmp_path, ["u.md"])) == 1


def test_html_entity_name_is_caught(tmp_path: Path) -> None:
    (tmp_path / "e.html").write_text("<p>sentinel&#112;robe</p>\n", encoding="utf-8")
    assert len(_hits(tmp_path, ["e.html"])) == 1


def test_name_split_across_lines_is_caught(tmp_path: Path) -> None:
    (tmp_path / "s.md").write_text("sentinel-\nprobe\n", encoding="utf-8")
    assert len(_hits(tmp_path, ["s.md"])) == 1


def test_separators_and_zero_width_characters_do_not_hide_the_name(tmp_path: Path) -> None:
    (tmp_path / "z.md").write_text("s e n t i n e l​probe\n", encoding="utf-8")
    assert len(_hits(tmp_path, ["z.md"])) == 1


def test_gzip_content_is_caught(tmp_path: Path) -> None:
    (tmp_path / "x.svgz").write_bytes(gzip.compress(b"<svg>sentinelprobe</svg>"))
    assert len(_hits(tmp_path, ["x.svgz"])) == 1


def test_symlink_target_text_is_caught(tmp_path: Path) -> None:
    if not hasattr(os, "symlink"):  # pragma: no cover
        return
    link = tmp_path / "link"
    try:
        link.symlink_to("../sentinelprobe-target")
    except (OSError, NotImplementedError):  # e.g. Windows without privilege
        return
    assert len(_hits(tmp_path, ["link"])) == 1


def test_missing_and_directory_entries_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    assert _hits(tmp_path, ["d", "gone.md"]) == []


def test_exact_mode_ignores_loose_wording_but_catches_the_exact_form(tmp_path: Path) -> None:
    """A banned folder name matches in its hyphenated form, not when merely spelled as words."""
    exact = make_banned("folder", "alpha-beta-gamma", exact=True)
    (tmp_path / "title.md").write_text("# Alpha Beta Gamma\n", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("x/\nALPHA-beta-GAMMA/\n", encoding="utf-8")
    assert _hits(tmp_path, ["title.md"], banned=(exact,)) == []
    assert _hits(tmp_path, ["ignore.txt"], banned=(exact,)) == [
        "ignore.txt:2: banned name 'folder'"
    ]


def test_fullwidth_letters_are_caught(tmp_path: Path) -> None:
    (tmp_path / "f.md").write_text(
        "\uff53\uff45\uff4e\uff54\uff49\uff4e\uff45\uff4c probe\n", encoding="utf-8"
    )
    assert len(_hits(tmp_path, ["f.md"])) == 1


def test_bom_prefixed_file_that_is_not_utf16_is_still_scanned(tmp_path: Path) -> None:
    (tmp_path / "b.bin").write_bytes(b"\xff\xfe" + b"plain sentinelprobe text\n")
    assert len(_hits(tmp_path, ["b.bin"])) == 1


def test_oversized_file_fails_loudly_instead_of_being_skipped(tmp_path: Path) -> None:
    (tmp_path / "big.bin").write_bytes(b"x" * 2048)
    hits = find_matches(["big.bin"], root=tmp_path, banned=(SENTINEL,), max_bytes=1024)
    assert hits == [
        "big.bin: not scanned, larger than 1024 bytes; raise MAX_BYTES or exclude the file"
    ]
