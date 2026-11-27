"""Disambiguator fonetik berbasis kamus SQLite.

Membantu AI Agent memilih bacaan pepet/taling dan dh/th sebelum memanggil
``encode()``. Tiga lapis: lookup exact, fallback morfologis konservatif, lalu
deteksi OOV.
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

__all__ = ["DEFAULT_DB", "disambiguate", "tokenize"]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "jv_lexicon.sqlite"

#: Prefiks umum -> bentuk fonetisnya.
PREFIXES: dict[str, str] = {
    "di": "di",
    "ke": "kê",
    "pe": "pê",
    "tak": "tak",
    "kok": "kok",
}

#: Sufiks (terpanjang lebih dulu) -> bentuk fonetisnya.
SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ake", "aké"),
    ("an", "an"),
    ("ne", "né"),
    ("ku", "ku"),
    ("mu", "mu"),
    ("i", "i"),
    ("e", "é"),
)

_TAG_RE = re.compile(r"^\[[MSR]:[^\]]*\]$")
_TOKEN_RE = re.compile(
    r"\s+|\[[MSR]:[^\]]*\]|[^\W\d_]+|\d+|[^\w\s]",
    re.UNICODE,
)


def tokenize(text: str) -> list[tuple[str, str]]:
    """Pecah teks menjadi (jenis, token) tanpa menghilangkan karakter apa pun.

    Jenis: ``space``, ``tag``, ``word``, ``number``, ``punct``, ``other``.
    """
    tokens: list[tuple[str, str]] = []
    position = 0
    for match in _TOKEN_RE.finditer(text):
        if match.start() > position:
            tokens.append(("other", text[position : match.start()]))
        raw = match.group(0)
        if raw.isspace():
            kind = "space"
        elif _TAG_RE.match(raw):
            kind = "tag"
        elif raw.isdigit():
            kind = "number"
        elif raw.isalpha():
            kind = "word"
        else:
            kind = "punct"
        tokens.append((kind, raw))
        position = match.end()
    if position < len(text):
        tokens.append(("other", text[position:]))
    return tokens


def _database_path(db_path: str | os.PathLike[str] | None) -> Path:
    if db_path is not None:
        path = Path(db_path)
    elif os.environ.get("AKSARA_LEXICON_DB"):
        path = Path(os.environ["AKSARA_LEXICON_DB"])
    else:
        path = DEFAULT_DB
    if not path.exists():
        raise FileNotFoundError(
            "kamus fonetik tidak ditemukan di %s; jalankan "
            "`python scripts/build_lexicon.py` terlebih dahulu" % path
        )
    return path


def _connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _lookup(connection: sqlite3.Connection, surface: str) -> list[tuple[str, str]]:
    """Kembalikan daftar (phonetic, gloss) unik, urut priority desc lalu id."""
    rows = connection.execute(
        "SELECT phonetic, gloss FROM lexicon WHERE surface = ? "
        "ORDER BY priority DESC, id ASC",
        (surface,),
    ).fetchall()
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    for phonetic, gloss in rows:
        if phonetic in seen:
            continue
        seen.add(phonetic)
        candidates.append((phonetic, gloss or ""))
    return candidates


def _affix_resolve(
    word: str, connection: sqlite3.Connection
) -> str | None:
    """Terapkan bacaan fonetis bentuk dasar bila hasilnya unik (konservatif)."""

    def single(base: str) -> str | None:
        if len(base) < 3:
            return None
        candidates = _lookup(connection, base)
        if len(candidates) == 1:
            return candidates[0][0]
        return None

    # Sufiks saja.
    for suffix, suffix_phonetic in SUFFIXES:
        if word.endswith(suffix):
            base_phonetic = single(word[: -len(suffix)])
            if base_phonetic is not None:
                return base_phonetic + suffix_phonetic

    # Prefiks saja, atau prefiks + sufiks.
    for prefix, prefix_phonetic in PREFIXES.items():
        if not word.startswith(prefix):
            continue
        rest = word[len(prefix) :]
        base_phonetic = single(rest)
        if base_phonetic is not None:
            return prefix_phonetic + base_phonetic
        for suffix, suffix_phonetic in SUFFIXES:
            if not rest.endswith(suffix):
                continue
            base_phonetic = single(rest[: -len(suffix)])
            if base_phonetic is not None:
                return prefix_phonetic + base_phonetic + suffix_phonetic
    return None


def _apply_case(surface: str, phonetic: str) -> str:
    if len(surface) > 1 and surface.isupper():
        return phonetic.upper()
    if surface[:1].isupper():
        return phonetic[:1].upper() + phonetic[1:]
    return phonetic


def _default_pepet(surface: str) -> str:
    return surface.replace("e", "ê").replace("E", "Ê")


def disambiguate(
    text: str,
    db_path: str | os.PathLike[str] | None = None,
) -> dict:
    """Disambiguasi teks Latin dan kembalikan laporan siap-JSON."""
    path = _database_path(db_path)
    connection = _connect(path)

    auto_resolved: list[dict] = []
    ambiguous: list[dict] = []
    needs_agent: list[dict] = []
    seen_auto: set[tuple[str, str]] = set()
    seen_ambiguous: set[str] = set()
    seen_needs: set[str] = set()
    output: list[str] = []

    def record_auto(surface: str, phonetic: str, confidence: str) -> None:
        if phonetic.lower() == surface.lower():
            return
        key = (surface.lower(), phonetic.lower())
        if key in seen_auto:
            return
        seen_auto.add(key)
        auto_resolved.append(
            {"surface": surface, "phonetic": phonetic, "confidence": confidence}
        )

    try:
        for kind, token in tokenize(text):
            if kind != "word":
                output.append(token)
                continue

            surface = token
            lowered = surface.lower()
            candidates = _lookup(connection, lowered)

            if len(candidates) == 1:
                phonetic = _apply_case(surface, candidates[0][0])
                record_auto(surface, phonetic, "exact")
                output.append(phonetic)
                continue

            if len(candidates) > 1:
                output.append("[AMBIG:%s]" % surface)
                key = lowered
                if key not in seen_ambiguous:
                    seen_ambiguous.add(key)
                    ambiguous.append(
                        {
                            "token": surface,
                            "candidates": [
                                {"phonetic": phonetic, "gloss": gloss}
                                for phonetic, gloss in candidates
                            ],
                        }
                    )
                continue

            affixed = _affix_resolve(lowered, connection)
            if affixed is not None:
                phonetic = _apply_case(surface, affixed)
                record_auto(surface, phonetic, "affix")
                output.append(phonetic)
                continue

            if "e" in lowered:
                phonetic = _apply_case(surface, _default_pepet(surface))
                output.append(phonetic)
                if lowered not in seen_needs:
                    seen_needs.add(lowered)
                    needs_agent.append(
                        {"token": surface, "reason": "contains_unmarked_e"}
                    )
                continue

            output.append(surface)
    finally:
        connection.close()

    return {
        "input": text,
        "resolved_text": "".join(output),
        "ready_to_encode": not ambiguous and not needs_agent,
        "auto_resolved": auto_resolved,
        "ambiguous": ambiguous,
        "needs_agent": needs_agent,
    }
