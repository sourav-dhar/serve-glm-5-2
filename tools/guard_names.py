"""Matcher behind tests/test_no_upstream_name.py.

A banned name is stored only as the SHA-256 digest of its normalised form.
Default mode keeps lowercase letters and digits and removes everything else, so
the check is blind to case, separators, zero-width characters and line breaks
inside the name. "Exact" mode only lowercases (used for a folder name whose
loose wording, e.g. a public title, is legitimate). Both modes look through HTML
entities, percent-encoding, UTF-16 and gzip, and compare sliding windows.

Reports contain a label, a path and a line number, never the matched text. When
the name is in the path itself, the path is replaced by a short digest too.

Known limits (not detected): base64 and data URIs, deflated zip containers
(.docx, .pptx, .epub), double encodings, JSON \\uXXXX escapes and look-alike
(homoglyph) letters. Fullwidth and other compatibility forms are normalised.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import html
import os
import re
import subprocess
import unicodedata
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_NON_ALNUM = re.compile(r"[^a-z0-9]")


def normalise(text: str) -> str:
    return _NON_ALNUM.sub("", text.lower())


@dataclass(frozen=True)
class Banned:
    label: str
    digest: str
    length: int
    allowed_files: frozenset[str] = frozenset()
    exact: bool = False

    def prep(self, text: str) -> str:
        return text.lower() if self.exact else normalise(text)


def make_banned(
    label: str, plain: str, allowed: tuple[str, ...] = (), exact: bool = False
) -> Banned:
    prepared = plain.lower() if exact else normalise(plain)
    return Banned(
        label,
        hashlib.sha256(prepared.encode()).hexdigest(),
        len(prepared),
        frozenset(allowed),
        exact,
    )


# Digests only: the names themselves must not appear in this repository's files.
PUBLISHER = Banned(
    "publisher",
    "2f9407ff9f6237503d298be842a879781d621aec16b80e81fd6d56cd04f13b65",
    7,
    frozenset({"LICENSE"}),
)
PRIVATE_FOLDER = Banned(
    "private-folder",
    "bd074dae170e1b34f690216678b4ef2c020bf8623e41b57870e50e9aea56e486",
    21,
    exact=True,
)
BANNED = (PUBLISHER, PRIVATE_FOLDER)

SENTINEL_ENV = "SCRUB_EXTRA_SENTINEL"


def banned_with_env_sentinel(
    base: tuple[Banned, ...] = BANNED, environ: Mapping[str, str] | None = None
) -> tuple[Banned, ...]:
    """`base` plus the plain string in $SCRUB_EXTRA_SENTINEL, if set (CI proof runs only).

    The sentinel is matched like any banned name (case, separators and encodings ignored).
    A sentinel with no letters or digits would match everything, so it is rejected.
    """
    env = os.environ if environ is None else environ
    raw = env.get(SENTINEL_ENV, "").strip()
    if not raw:
        return base
    if not normalise(raw):
        raise ValueError(f"{SENTINEL_ENV} must contain at least one letter or digit")
    return (*base, make_banned("sentinel", raw))


def _contains(banned: Banned, normalised: str) -> bool:
    n = banned.length
    sha = hashlib.sha256
    return any(
        sha(normalised[i : i + n].encode()).hexdigest() == banned.digest
        for i in range(len(normalised) - n + 1)
    )


def _views(banned: Banned, text: str) -> list[str]:
    """Prepared variants of one piece of text: as-is, HTML-unescaped, percent-decoded."""
    text = unicodedata.normalize("NFKC", text)
    forms = {text, html.unescape(text), urllib.parse.unquote(text)}
    forms.add(urllib.parse.unquote(html.unescape(text)))
    return [banned.prep(f) for f in forms]


def text_matches(banned: Banned, text: str) -> bool:
    return any(_contains(banned, v) for v in _views(banned, text))


def _decode(data: bytes) -> list[str]:
    """Every plausible reading of the bytes; a file with a UTF-16 BOM may not be UTF-16."""
    out = [data.decode("utf-8", "replace")]
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        out.append(data.decode("utf-16", "replace"))
    if b"\0" in data[:8192]:
        # BOM-less UTF-16 or a binary blob: drop the NULs and read the rest as Latin-1.
        out.append(data.replace(b"\0", b"").decode("latin-1"))
    return out


def _payloads(data: bytes) -> list[str]:
    out = _decode(data)
    if data[:2] == b"\x1f\x8b":
        with contextlib.suppress(OSError, EOFError):
            out.extend(_decode(gzip.decompress(data)))
    return out


MAX_BYTES = 8 * 1024 * 1024  # the sliding-window hash costs about 1 s per MB of binary


def _shown(rel: str, banned: tuple[Banned, ...]) -> str:
    """The path to print: redacted if the path itself contains a banned name."""
    if any(text_matches(b, rel) for b in banned):
        return f"<path redacted sha256:{hashlib.sha256(rel.encode()).hexdigest()[:12]}>"
    return rel


def candidate_files(root: Path) -> list[str]:
    """Tracked files plus untracked-but-not-ignored files, as repo-relative paths."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout
    return sorted({p for p in out.decode("utf-8").split("\0") if p})


def find_matches(
    paths: list[str],
    root: Path,
    banned: tuple[Banned, ...] = BANNED,
    max_bytes: int = MAX_BYTES,
) -> list[str]:
    """Return one report per banned name found in a file name, symlink target or content."""
    hits: list[str] = []
    for rel in paths:
        active = [b for b in banned if rel not in b.allowed_files]
        if not active:
            continue
        path = root / rel
        shown = _shown(rel, banned)
        for b in active:
            if text_matches(b, rel):
                hits.append(f"{shown}: banned name '{b.label}' (file name)")
        if path.is_symlink():
            target = os.readlink(path)
            for b in active:
                if text_matches(b, target):
                    hits.append(f"{shown}: banned name '{b.label}' (symlink target)")
            continue
        if not path.is_file():
            continue
        if path.stat().st_size > max_bytes:
            hits.append(
                f"{shown}: not scanned, larger than {max_bytes} bytes; raise MAX_BYTES or exclude the file"
            )
            continue
        payloads = _payloads(path.read_bytes())
        for b in active:
            if not any(text_matches(b, p) for p in payloads):
                continue
            lines = [
                n
                for p in payloads
                for n, line in enumerate(p.splitlines(), 1)
                if text_matches(b, line)
            ]
            where = f":{lines[0]}" if lines else ""
            note = "" if lines else " (split across lines)"
            hits.append(f"{shown}{where}: banned name '{b.label}'{note}")
    return hits
