"""Test suite Tembang Macapat."""

from __future__ import annotations

import pytest

from aksara_jawa import check_metrum, encode, format_macapat
from aksara_jawa.macapat import PUPUH, count_syllables, last_vowel

POCUNG = [
    "aku nulis tembang pocung iki mau",
    "kanggo para kanca",
    "muga bisa dadi becik",
    "muga tansah pinaringan kanugrahan",
]


def test_sebelas_pupuh_terdaftar() -> None:
    assert len(PUPUH) == 11


@pytest.mark.parametrize(
    "pupuh,gatra",
    [
        ("pocung", 4),
        ("maskumambang", 4),
        ("megatruh", 5),
        ("gambuh", 5),
        ("mijil", 6),
        ("kinanthi", 6),
        ("asmarandana", 7),
        ("durma", 7),
        ("pangkur", 7),
        ("sinom", 9),
        ("dhandhanggula", 10),
    ],
)
def test_guru_gatra_tabel(pupuh: str, gatra: int) -> None:
    assert len(PUPUH[pupuh]) == gatra


@pytest.mark.parametrize(
    "line,expected",
    [
        ("aku", 2),
        ("sastra", 2),
        ("kembang", 2),
        ("kanugrahan", 4),
        ("", 0),
    ],
)
def test_count_syllables(line: str, expected: int) -> None:
    assert count_syllables(line) == expected


@pytest.mark.parametrize(
    "line,expected",
    [
        ("aku", "u"),
        ("loro", "o"),
        ("béda", "a"),
        ("kaké", "e"),
        ("kakê", "e"),
        ("bocah", "a"),
        ("", ""),
    ],
)
def test_last_vowel(line: str, expected: str) -> None:
    assert last_vowel(line) == expected


def test_pocung_valid() -> None:
    report = check_metrum(POCUNG, "pocung")
    assert report["metrum_valid"] is True
    assert report["pupuh"] == "pocung"
    assert report["errors"] == []
    assert len(report["metrum_report"]) == 4
    for entry in report["metrum_report"]:
        assert entry["ok_wilangan"] is True
        assert entry["ok_lagu"] is True


def test_guru_wilangan_salah() -> None:
    lines = list(POCUNG)
    lines[1] = "kanggo kanca"
    report = check_metrum(lines, "pocung")
    assert report["metrum_valid"] is False
    assert any("guru wilangan" in error for error in report["errors"])
    assert report["metrum_report"][1]["ok_wilangan"] is False


def test_guru_lagu_salah() -> None:
    lines = list(POCUNG)
    lines[1] = "kanggo para kancu"
    report = check_metrum(lines, "pocung")
    assert report["metrum_valid"] is False
    assert any("guru lagu" in error for error in report["errors"])
    assert report["metrum_report"][1]["ok_lagu"] is False


def test_guru_gatra_salah() -> None:
    report = check_metrum(POCUNG[:3], "pocung")
    assert report["metrum_valid"] is False
    assert any("guru gatra" in error for error in report["errors"])


def test_alias_dhandhanggula() -> None:
    result = check_metrum([], "dhandanggula")
    assert result["pupuh"] == "dhandhanggula"


def test_pupuh_tidak_dikenal() -> None:
    with pytest.raises(ValueError):
        check_metrum(POCUNG, "ngawur")


def test_format_full() -> None:
    body = "꧈".join(encode(line).text for line in POCUNG)
    assert format_macapat(POCUNG, "pocung") == "꧋꧆꧋" + body + "꧉꧆꧉"


def test_format_purwa() -> None:
    body = "꧈".join(encode(line).text for line in POCUNG)
    assert format_macapat(POCUNG, "pocung", position="purwa") == "꧋꧆꧋" + body + "꧉"


def test_format_wasana() -> None:
    body = "꧈".join(encode(line).text for line in POCUNG)
    assert format_macapat(POCUNG, "pocung", position="wasana") == "꧋꧆꧋" + body + "꧉꧆꧉"


def test_format_none() -> None:
    body = "꧈".join(encode(line).text for line in POCUNG)
    assert format_macapat(POCUNG, "pocung", position="none") == body + "꧉"


def test_format_pemisah_gatra() -> None:
    result = format_macapat(POCUNG, "pocung")
    assert result.count("꧈") == len(POCUNG) - 1
    assert result.startswith("꧋꧆꧋")
    assert result.endswith("꧉꧆꧉")


def test_format_position_tidak_valid() -> None:
    with pytest.raises(ValueError):
        format_macapat(POCUNG, "pocung", position="tengah")
