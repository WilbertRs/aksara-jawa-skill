"""Test suite disambiguator fonetik (kamus pepet/taling dan dh/th)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from aksara_jawa import disambiguate, encode, validate
from aksara_jawa.disambiguate import tokenize

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "seed_lexicon.tsv"
BUILD = ROOT / "scripts" / "build_lexicon.py"


def run(text: str, db: Path) -> dict:
    return disambiguate(text, db_path=db)


# ---------------------------------------------------------------------------
# Lookup exact
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "surface,phonetic",
    [
        ("sega", "sêga"),
        ("sate", "saté"),
        ("tempe", "témpé"),
        ("gedhe", "gêdhé"),
        ("dhewe", "dhéwé"),
        ("dhahar", "dhahar"),
        ("bathik", "bathik"),
    ],
)
def test_lookup_unik(surface: str, phonetic: str, lexicon_db: Path) -> None:
    result = run(surface, lexicon_db)
    assert result["resolved_text"] == phonetic
    assert result["ready_to_encode"] is True
    if phonetic != surface:
        assert result["auto_resolved"] == [
            {"surface": surface, "phonetic": phonetic, "confidence": "exact"}
        ]
    else:
        assert result["auto_resolved"] == []


def test_kata_identik_tidak_masuk_auto_resolved(lexicon_db: Path) -> None:
    result = run("aku lan", lexicon_db)
    assert result["resolved_text"] == "aku lan"
    assert result["auto_resolved"] == []
    assert result["ready_to_encode"] is True


# ---------------------------------------------------------------------------
# Homograf
# ---------------------------------------------------------------------------
HOMOGRAFS = [
    ("lempeng", ["lêmpêng", "lèmpèng"]),
    ("perang", ["pêrang", "pérang"]),
    ("kesel", ["kêsêl", "kèsèl"]),
    ("bebek", ["bèbèk", "bêbêk"]),
    ("keri", ["kèri", "kêri"]),
    ("seri", ["sêri", "séri"]),
]


@pytest.mark.parametrize("surface,phonetics", HOMOGRAFS)
def test_homograf_ambiguous(
    surface: str, phonetics: list[str], lexicon_db: Path
) -> None:
    result = run(surface, lexicon_db)
    assert result["ready_to_encode"] is False
    assert result["resolved_text"] == "[AMBIG:%s]" % surface
    assert len(result["ambiguous"]) == 1
    entry = result["ambiguous"][0]
    assert entry["token"] == surface
    assert [item["phonetic"] for item in entry["candidates"]] == phonetics
    assert all(item["gloss"] for item in entry["candidates"])


def test_urutan_kandidat_lempeng(lexicon_db: Path) -> None:
    result = run("lempeng", lexicon_db)
    assert result["ambiguous"][0]["candidates"][0] == {
        "phonetic": "lêmpêng",
        "gloss": "lurus",
    }


# ---------------------------------------------------------------------------
# Tag dan kapitalisasi
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tag", ["[M:Malioboro]", "[S:Agustus]", "[R:fitnah]"]
)
def test_tag_dipertahankan(tag: str, lexicon_db: Path) -> None:
    result = run(tag, lexicon_db)
    assert result["resolved_text"] == tag
    assert result["ready_to_encode"] is True
    assert result["needs_agent"] == []


def test_tag_dengan_tanda_baca(lexicon_db: Path) -> None:
    result = run("[M:Malioboro].", lexicon_db)
    assert result["resolved_text"] == "[M:Malioboro]."


def test_kapitalisasi_awal(lexicon_db: Path) -> None:
    assert run("Sega", lexicon_db)["resolved_text"] == "Sêga"


def test_kapitalisasi_semua(lexicon_db: Path) -> None:
    assert run("SEGA", lexicon_db)["resolved_text"] == "SÊGA"


# ---------------------------------------------------------------------------
# Imbuhan
# ---------------------------------------------------------------------------
def test_sufiks_ne(lexicon_db: Path) -> None:
    result = run("segane", lexicon_db)
    assert result["resolved_text"] == "sêgané"
    assert result["auto_resolved"][0]["confidence"] == "affix"


def test_sufiks_e(lexicon_db: Path) -> None:
    assert run("omahe", lexicon_db)["resolved_text"] == "omahé"


def test_prefiks_ke(lexicon_db: Path) -> None:
    result = run("ketemu", lexicon_db)
    assert result["resolved_text"] == "kêtêmu"
    assert result["auto_resolved"][0]["confidence"] == "affix"


def test_prefiks_dan_sufiks(lexicon_db: Path) -> None:
    result = run("disegane", lexicon_db)
    assert result["resolved_text"] == "disêgané"
    assert result["auto_resolved"][0]["confidence"] == "affix"


def test_imbuhan_tidak_dipakai_bila_basis_ambigu(lexicon_db: Path) -> None:
    result = run("perangan", lexicon_db)
    assert result["auto_resolved"] == []
    assert result["resolved_text"] == "pêrangan"
    assert result["needs_agent"][0]["token"] == "perangan"


# ---------------------------------------------------------------------------
# OOV
# ---------------------------------------------------------------------------
def test_oov_dengan_e(lexicon_db: Path) -> None:
    result = run("pecel", lexicon_db)
    assert result["resolved_text"] == "pêcêl"
    assert result["ready_to_encode"] is False
    assert result["needs_agent"] == [
        {"token": "pecel", "reason": "contains_unmarked_e"}
    ]


def test_oov_tanpa_e(lexicon_db: Path) -> None:
    result = run("tuku", lexicon_db)
    assert result["resolved_text"] == "tuku"
    assert result["needs_agent"] == []
    assert result["ready_to_encode"] is True


def test_ready_true_setelah_semua_jelas(lexicon_db: Path) -> None:
    result = run("Aku tuku sega sate.", lexicon_db)
    assert result["ready_to_encode"] is True
    assert result["resolved_text"] == "Aku tuku sêga saté."


# ---------------------------------------------------------------------------
# Contoh acuan dari spesifikasi
# ---------------------------------------------------------------------------
def test_contoh_lengkap(lexicon_db: Path) -> None:
    text = "Bapak dhahar sega pecel lan sate lempeng ing [M:Malioboro]."
    result = run(text, lexicon_db)

    assert result["input"] == text
    assert result["resolved_text"] == (
        "Bapak dhahar sêga pêcêl lan saté [AMBIG:lempeng] ing [M:Malioboro]."
    )
    assert result["ready_to_encode"] is False
    assert result["auto_resolved"] == [
        {"surface": "sega", "phonetic": "sêga", "confidence": "exact"},
        {"surface": "sate", "phonetic": "saté", "confidence": "exact"},
    ]
    assert [entry["token"] for entry in result["ambiguous"]] == ["lempeng"]
    assert result["needs_agent"] == [
        {"token": "pecel", "reason": "contains_unmarked_e"}
    ]


def test_contoh_kedua(lexicon_db: Path) -> None:
    result = run("Aku tuku sega sate lan lempeng", lexicon_db)
    assert result["resolved_text"] == "Aku tuku sêga saté lan [AMBIG:lempeng]"
    assert result["ready_to_encode"] is False
    assert [item["surface"] for item in result["auto_resolved"]] == ["sega", "sate"]


# ---------------------------------------------------------------------------
# Kontrak & utilitas
# ---------------------------------------------------------------------------
def test_kunci_hasil(lexicon_db: Path) -> None:
    result = run("sega", lexicon_db)
    assert set(result) == {
        "input",
        "resolved_text",
        "ready_to_encode",
        "auto_resolved",
        "ambiguous",
        "needs_agent",
    }


def test_angka_dan_tanda_baca(lexicon_db: Path) -> None:
    text = "aku nomer 17, jam 10.30"
    assert run(text, lexicon_db)["resolved_text"] == text


def test_tokenize_menutupi_seluruh_teks() -> None:
    text = "Bapak, [M:Malioboro]! 17"
    assert "".join(token for _, token in tokenize(text)) == text


def test_dedupe_kata_berulang(lexicon_db: Path) -> None:
    result = run("sega sega", lexicon_db)
    assert len(result["auto_resolved"]) == 1
    assert result["resolved_text"] == "sêga sêga"


def test_db_tidak_ada(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        disambiguate("sega", db_path=tmp_path / "tidak-ada.sqlite")


# ---------------------------------------------------------------------------
# Kualitas data & build
# ---------------------------------------------------------------------------
def test_katalog_minimal_500(lexicon_db: Path) -> None:
    connection = sqlite3.connect(str(lexicon_db))
    try:
        count = connection.execute("SELECT COUNT(*) FROM lexicon").fetchone()[0]
    finally:
        connection.close()
    assert count >= 500


def test_homograf_minimal_enam(lexicon_db: Path) -> None:
    connection = sqlite3.connect(str(lexicon_db))
    try:
        count = connection.execute(
            "SELECT COUNT(*) FROM (SELECT surface FROM lexicon "
            "GROUP BY surface HAVING COUNT(DISTINCT phonetic) > 1)"
        ).fetchone()[0]
    finally:
        connection.close()
    assert count >= 6


def test_semua_phonetic_dapat_di_encode() -> None:
    rows = [
        line.split("\t")
        for line in SEED.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(rows) >= 500
    for cells in rows:
        phonetic = cells[1]
        encoded = encode(phonetic)
        assert encoded.text, phonetic
        assert validate(encoded.text).valid, (phonetic, encoded.text)


def test_build_idempoten(tmp_path: Path) -> None:
    db_path = tmp_path / "lexicon.sqlite"
    command = [sys.executable, str(BUILD), "--db", str(db_path)]

    first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert json.loads(first.stdout)["entries"] == json.loads(second.stdout)["entries"]
