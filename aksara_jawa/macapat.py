"""Formatter dan validator metrum Tembang Macapat (11 pupuh standar)."""

from __future__ import annotations

import re

from . import constants as C
from .engine import encode

__all__ = [
    "PUPUH",
    "count_syllables",
    "last_vowel",
    "check_metrum",
    "format_macapat",
]

#: pupuh -> daftar (guru wilangan, guru lagu) per gatra
PUPUH: dict[str, list[tuple[int, str]]] = {
    "pocung": [(12, "u"), (6, "a"), (8, "i"), (12, "a")],
    "maskumambang": [(12, "i"), (6, "a"), (8, "i"), (8, "a")],
    "megatruh": [(12, "u"), (8, "i"), (8, "u"), (8, "i"), (8, "o")],
    "gambuh": [(7, "u"), (10, "u"), (12, "i"), (8, "u"), (8, "o")],
    "mijil": [(10, "i"), (6, "o"), (10, "é"), (10, "i"), (6, "i"), (6, "u")],
    "kinanthi": [(8, "u"), (8, "i"), (8, "a"), (8, "i"), (8, "a"), (8, "i")],
    "asmarandana": [(8, "i"), (8, "a"), (8, "é"), (8, "a"), (7, "a"), (8, "u"), (8, "a")],
    "durma": [(12, "a"), (7, "i"), (6, "a"), (7, "a"), (8, "i"), (5, "a"), (7, "i")],
    "pangkur": [(8, "a"), (11, "i"), (8, "u"), (7, "a"), (12, "u"), (8, "a"), (8, "i")],
    "sinom": [
        (8, "a"), (8, "i"), (8, "a"), (8, "i"), (7, "i"),
        (8, "u"), (7, "a"), (8, "i"), (12, "a"),
    ],
    "dhandhanggula": [
        (10, "i"), (10, "a"), (8, "é"), (7, "u"), (9, "i"),
        (7, "a"), (6, "u"), (8, "a"), (12, "i"), (7, "a"),
    ],
}

PUPUH_ALIASES: dict[str, str] = {
    "pocung": "pocung",
    "maskumambang": "maskumambang",
    "megatruh": "megatruh",
    "gambuh": "gambuh",
    "mijil": "mijil",
    "kinanthi": "kinanthi",
    "asmarandana": "asmarandana",
    "durma": "durma",
    "pangkur": "pangkur",
    "sinom": "sinom",
    "dhandhanggula": "dhandhanggula",
    "dhandanggula": "dhandhanggula",
    "dandanggula": "dhandhanggula",
}

_VOWEL_RE = re.compile(r"[aiueoéèêx]", re.IGNORECASE)
_POSITIONS = ("full", "purwa", "madya", "wasana", "none")


def normalize_pupuh(name: str) -> str:
    key = name.strip().lower().replace(" ", "")
    if key not in PUPUH_ALIASES:
        raise ValueError(
            "pupuh tidak dikenal: %r (pilih: %s)"
            % (name, ", ".join(sorted(PUPUH)))
        )
    return PUPUH_ALIASES[key]


def count_syllables(line: str) -> int:
    """Hitung guru wilangan (jumlah inti vokal) pada satu gatra Latin."""
    return len(_VOWEL_RE.findall(line))


def last_vowel(line: str) -> str:
    """Guru lagu: vokal terakhir, dinormalisasi (é/ê/e -> e)."""
    matches = _VOWEL_RE.findall(line)
    if not matches:
        return ""
    vowel = matches[-1].lower()
    if vowel in ("é", "è", "ê", "x"):
        return "e"
    return vowel


def check_metrum(lines: list[str], pupuh: str) -> dict:
    """Periksa guru gatra, guru wilangan, dan guru lagu.

    Mengembalikan dict siap-JSON dengan kunci ``metrum_valid``,
    ``metrum_report``, ``pupuh``, dan ``errors``.
    """
    key = normalize_pupuh(pupuh)
    table = PUPUH[key]
    errors: list[str] = []
    report: list[dict] = []

    if len(lines) != len(table):
        errors.append(
            "guru gatra salah: %d gatra, seharusnya %d" % (len(lines), len(table))
        )

    for index in range(max(len(lines), len(table))):
        text = lines[index] if index < len(lines) else ""
        if index < len(table):
            expected_wilangan, expected_lagu = table[index]
        else:
            expected_wilangan, expected_lagu = None, None

        syllables = count_syllables(text) if text else 0
        vowel = last_vowel(text) if text else ""
        ok_wilangan = expected_wilangan is not None and syllables == expected_wilangan
        ok_lagu = expected_lagu is not None and vowel == expected_lagu

        entry = {
            "gatra": index + 1,
            "text": text,
            "syllables": syllables,
            "expected_wilangan": expected_wilangan,
            "ok_wilangan": ok_wilangan,
            "last_vowel": vowel,
            "expected_lagu": expected_lagu,
            "ok_lagu": ok_lagu,
        }
        report.append(entry)

        if index < len(lines):
            if expected_wilangan is None:
                errors.append("gatra %d berlebih" % (index + 1))
            else:
                if not ok_wilangan:
                    errors.append(
                        "gatra %d: guru wilangan %d, seharusnya %d"
                        % (index + 1, syllables, expected_wilangan)
                    )
                if not ok_lagu:
                    errors.append(
                        "gatra %d: guru lagu %r, seharusnya %r"
                        % (index + 1, vowel, expected_lagu)
                    )

    return {
        "metrum_valid": not errors,
        "metrum_report": report,
        "pupuh": key,
        "errors": errors,
    }


def format_macapat(
    lines: list[str],
    pupuh: str,
    position: str = "full",
    standard: str = C.DEFAULT_STANDARD,
    murda: str = "strict",
    swara: bool = True,
    rekan: bool = True,
) -> str:
    """Format gatra Macapat menjadi satu string Aksara Jawa.

    ``position``:
      - ``"purwa"`` / ``"madya"``: awalan ꧋꧆꧋, ditutup ꧉
      - ``"wasana"``: awalan ꧋꧆꧋, ditutup ꧉꧆꧉
      - ``"full"``: awalan ꧋꧆꧋ dan penutup ꧉꧆꧉
      - ``"none"``: tanpa tanda pupuh, ditutup ꧉
    """
    normalize_pupuh(pupuh)  # validasi nama pupuh
    if position not in _POSITIONS:
        raise ValueError(
            "position harus salah satu dari: %s" % ", ".join(_POSITIONS)
        )

    encoded = [
        encode(
            line,
            standard=standard,
            murda=murda,
            swara=swara,
            rekan=rekan,
            paragraph=False,
        ).text
        for line in lines
    ]
    body = C.PADA_LINGSA.join(encoded)

    if position == "none":
        return body + C.PADA_LUNGSI

    prefix = C.PURWA_PADA if position in ("full", "purwa") else C.MADYA_PADA
    suffix = C.WASANA_PADA if position in ("full", "wasana") else C.PADA_LUNGSI
    return prefix + body + suffix
