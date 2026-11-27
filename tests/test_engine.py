"""Test suite mesin transliterasi dua arah."""

from __future__ import annotations

import pytest

from aksara_jawa import decode, encode
from aksara_jawa.constants import CARAKAN
from aksara_jawa.engine import DecodeResult, EncodeResult


# ---------------------------------------------------------------------------
# Carakan dasar
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("latin,expected", sorted(CARAKAN.items()))
def test_carakan_dasar(latin: str, expected: str) -> None:
    assert encode(latin).text == expected


@pytest.mark.parametrize(
    "latin,expected",
    [
        ("aku", "ꦲꦏꦸ"),
        ("ora", "ꦲꦺꦴꦫ"),
        ("ing", "ꦲꦶꦁ"),
        ("ang", "ꦲꦁ"),
        ("bocah", "ꦧꦺꦴꦕꦃ"),
        ("bangsa", "ꦧꦁꦱ"),
        ("tulis", "ꦠꦸꦭꦶꦱ꧀"),
        ("pasar", "ꦥꦱꦂ"),
        ("tata", "ꦠꦠ"),
        ("dhadha", "ꦝꦝ"),
        ("kathok", "ꦏꦛꦺꦴꦏ꧀"),
    ],
)
def test_encode_kata_dasar(latin: str, expected: str) -> None:
    assert encode(latin).text == expected


def test_vokal_e_ambigu_memakai_pepet() -> None:
    result = encode("teks")
    assert "ꦼ" in result.text
    assert any("AMBIGUOUS_E" in warning for warning in result.warnings)


def test_taling_dan_pepet_dibedakan() -> None:
    assert encode("béda").text == "ꦧꦺꦢ"
    assert encode("bêda").text == "ꦧꦼꦢ"


def test_scriptio_continua_default() -> None:
    assert encode("aku loro").text == "ꦲꦏꦸꦭꦺꦴꦫꦺꦴ"


def test_spaced_mode_mempertahankan_spasi() -> None:
    assert encode("aku loro", spaced=True).text == "ꦲꦏꦸ ꦭꦺꦴꦫꦺꦴ"


def test_pasangan_lintas_kata() -> None:
    assert encode("mangan sêga").text == "ꦩꦔꦤ꧀ꦱꦼꦒ"
    assert encode("bapak lunga").text == "ꦧꦥꦏ꧀ꦭꦸꦔ"


def test_pangkon_sebelum_angka() -> None:
    assert encode("tulis 17").text == "ꦠꦸꦭꦶꦱ꧀꧇꧑꧗꧇"


def test_baris_baru_dipertahankan() -> None:
    assert encode("aku\nloro").text == "ꦲꦏꦸ\nꦭꦺꦴꦫꦺꦴ"


# ---------------------------------------------------------------------------
# Pasangan, gugus konsonan, wyanjana
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "latin,expected",
    [
        ("sastra", "ꦱꦱ꧀ꦠꦿ"),
        ("karya", "ꦏꦂꦪ"),
        ("sri", "ꦱꦿꦶ"),
        ("krama", "ꦏꦿꦩ"),
        ("kru", "ꦏꦿꦸ"),
        ("putra", "ꦥꦸꦠꦿ"),
        ("surya", "ꦱꦸꦂꦪ"),
    ],
)
def test_gugus_konsonan(latin: str, expected: str) -> None:
    assert encode(latin).text == expected


@pytest.mark.parametrize(
    "latin,expected",
    [
        ("krêta", "ꦏꦽꦠ"),
        ("prêntah", "ꦥꦽꦤ꧀ꦠꦃ"),
    ],
)
def test_cakra_keret(latin: str, expected: str) -> None:
    assert encode(latin).text == expected


@pytest.mark.parametrize(
    "latin,expected",
    [
        ("kyai", "ꦏꦾꦲꦶ"),
        ("yogyakarta", "ꦪꦺꦴꦒꦾꦏꦂꦠ"),
    ],
)
def test_pengkal(latin: str, expected: str) -> None:
    assert encode(latin).text == expected


@pytest.mark.parametrize(
    "latin,expected",
    [
        ("rêga", "ꦉꦒ"),
        ("sêrêp", "ꦱꦼꦉꦥ꧀"),
        ("rê", "ꦉ"),
    ],
)
def test_pa_cerek(latin: str, expected: str) -> None:
    assert encode(latin).text == expected
    assert "ꦫꦼ" not in encode(latin).text


@pytest.mark.parametrize(
    "latin,expected",
    [
        ("lêmu", "ꦊꦩꦸ"),
        ("lêmpêng", "ꦊꦩ꧀ꦥꦼꦁ"),
        ("lê", "ꦊ"),
    ],
)
def test_nga_lelet(latin: str, expected: str) -> None:
    assert encode(latin).text == expected
    assert "ꦭꦼ" not in encode(latin).text


@pytest.mark.parametrize(
    "latin,panjangan",
    [("bocah", "ꦃ"), ("pasar", "ꦂ"), ("bangsa", "ꦁ")],
)
def test_panyigeg(latin: str, panjangan: str) -> None:
    assert panjangan in encode(latin).text


def test_pangkon_di_akhir_kata() -> None:
    assert encode("tulis").text.endswith("꧀")


# ---------------------------------------------------------------------------
# Murda
# ---------------------------------------------------------------------------
def test_murda_strict_hanya_satu() -> None:
    assert encode("[M:Yogyakarta]", murda="strict").text == "ꦪꦺꦴꦓꦾꦏꦂꦠ"


def test_murda_all_semua() -> None:
    assert encode("[M:Yogyakarta]", murda="all").text == "ꦪꦺꦴꦓꦾꦑꦂꦡ"


def test_murda_off_mengabaikan_tag() -> None:
    result = encode("[M:Yogyakarta]", murda="off")
    assert result.text == "ꦪꦺꦴꦒꦾꦏꦂꦠ"
    assert any("MURDA_IGNORED" in warning for warning in result.warnings)


def test_murda_strict_malioboro() -> None:
    assert encode("[M:Malioboro]").text == "ꦩꦭꦶꦲꦺꦴꦨꦺꦴꦫꦺꦴ"


def test_murda_tanpa_bentuk_murda_tidak_berubah() -> None:
    assert encode("[M:kata]").text == "ꦑꦠ"
    assert encode("[M:loro]").text == "ꦭꦺꦴꦫꦺꦴ"


def test_murda_pasangan_kbj_vs_sriwedari() -> None:
    # 'b' pada "ambal" berada di posisi pasangan (didahului ꦩ꧀).
    assert encode("[M:ambal]", standard="kbj").text == "ꦲꦩ꧀ꦨꦭ꧀"
    assert encode("[M:ambal]", standard="sriwedari").text == "ꦲꦩ꧀ꦧꦭ꧀"


# ---------------------------------------------------------------------------
# Swara
# ---------------------------------------------------------------------------
def test_swara_pada_kata_vokal_awal() -> None:
    assert encode("[S:Agustus]").text == "ꦄꦒꦸꦱ꧀ꦠꦸꦱ꧀"


def test_swara_nonaktif() -> None:
    result = encode("[S:Agustus]", swara=False)
    assert result.text == "ꦲꦒꦸꦱ꧀ꦠꦸꦱ꧀"
    assert any("SWARA_DISABLED" in warning for warning in result.warnings)


def test_swara_tidak_berlaku_kata_konsonan_awal() -> None:
    assert encode("[S:kata]").text == "ꦏꦠ"


def test_swara_semua_vokal() -> None:
    assert encode("[S:Ana]").text == "ꦄꦤ"
    assert encode("[S:Iki]").text == "ꦆꦏꦶ"
    assert encode("[S:Ula]").text == "ꦈꦭ"
    assert encode("[S:Éman]").text == "ꦌꦩꦤ꧀"
    assert encode("[S:Ora]").text == "ꦎꦫ"


# ---------------------------------------------------------------------------
# Rekan
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "latin,expected",
    [
        ("fitnah", "ꦥ꦳ꦶꦠ꧀ꦤꦃ"),
        ("zakat", "ꦗ꦳ꦏꦠ꧀"),
        ("khabar", "ꦏ꦳ꦧꦂ"),
        ("ghaib", "ꦒ꦳ꦲꦶꦧ꧀"),
        ("dzikir", "ꦢ꦳ꦶꦏꦶꦂ"),
    ],
)
def test_rekan_otomatis(latin: str, expected: str) -> None:
    assert encode(latin).text == expected


def test_rekan_nonaktif() -> None:
    result = encode("fitnah", rekan=False)
    assert result.text == "ꦥꦶꦠ꧀ꦤꦃ"
    assert any("REKAN_DISABLED" in warning for warning in result.warnings)


def test_tag_rekan_nonaktif_memberi_warning() -> None:
    result = encode("[R:fitnah]", rekan=False)
    assert any("REKAN_DISABLED" in warning for warning in result.warnings)


# ---------------------------------------------------------------------------
# Angka & tanda baca
# ---------------------------------------------------------------------------
def test_angka_diapit_pada_pangkat() -> None:
    assert encode("2026").text == "꧇꧒꧐꧒꧖꧇"


def test_angka_sebelum_titik() -> None:
    assert encode("1945.").text == "꧇꧑꧙꧔꧕꧉"


def test_angka_sebelum_koma() -> None:
    assert encode("1945, 17").text == "꧇꧑꧙꧔꧕꧈꧇꧑꧗꧇"


def test_kalimat_lengkap_angka_swara() -> None:
    assert encode("17 [S:Agustus] 1945.").text == "꧇꧑꧗꧇ꦄꦒꦸꦱ꧀ꦠꦸꦱ꧀꧇꧑꧙꧔꧕꧉"


def test_pangkon_lalu_koma_dihilangkan() -> None:
    assert encode("tulis,").text == "ꦠꦸꦭꦶꦱ꧀"


def test_pangkon_lalu_titik_menjadi_lingsa() -> None:
    assert encode("tulis.").text == "ꦠꦸꦭꦶꦱ꧀꧈"


def test_koma_biasa_menjadi_lingsa() -> None:
    assert encode("aku, loro").text == "ꦲꦏꦸ꧈ꦭꦺꦴꦫꦺꦴ"


def test_titik_biasa_menjadi_lungsi() -> None:
    assert encode("aku.").text == "ꦲꦏꦸ꧉"


def test_paragraph_memakai_adeg_adeg() -> None:
    assert encode("aku", paragraph=True).text == "꧋ꦲꦏꦸ"


# ---------------------------------------------------------------------------
# Tag & error handling
# ---------------------------------------------------------------------------
def test_tag_tanpa_kata_memberi_warning() -> None:
    result = encode("[M:]")
    assert result.text == ""
    assert any("TAG_WITHOUT_WORD" in warning for warning in result.warnings)


def test_tag_tidak_dikenal_diabaikan() -> None:
    result = encode("[X:kata]")
    assert result.text == "ꦏꦠ"
    assert any("UNKNOWN_TAG" in warning for warning in result.warnings)


def test_karakter_tak_dikenal() -> None:
    result = encode("aku@")
    assert any("UNSUPPORTED_CHAR" in warning for warning in result.warnings)


def test_standard_tidak_dikenal() -> None:
    with pytest.raises(ValueError):
        encode("aku", standard="ngawur")


def test_murda_tidak_dikenal() -> None:
    with pytest.raises(ValueError):
        encode("aku", murda="kadang")


def test_meta_hasil_encode() -> None:
    result = encode("aku")
    assert result.meta["standard"] == "kbj"
    assert result.meta["murda"] == "strict"
    assert result.meta["words"] == 1
    assert result.meta["length"] == len(result.text)


# ---------------------------------------------------------------------------
# Hasil & decode
# ---------------------------------------------------------------------------
def test_encode_result_berperilaku_seperti_string() -> None:
    result = encode("aku")
    assert isinstance(result, EncodeResult)
    assert result == "ꦲꦏꦸ"
    assert str(result) == "ꦲꦏꦸ"
    assert result.to_dict()["unicode"] == "ꦲꦏꦸ"


@pytest.mark.parametrize(
    "aksara,latin",
    [
        ("ꦲꦏꦸ", "aku"),
        ("ꦱꦱ꧀ꦠꦿ", "sastra"),
        ("ꦏꦂꦪ", "karya"),
        ("ꦏꦽꦠ", "krêta"),
        ("ꦉꦒ", "rêga"),
        ("ꦊꦩꦸ", "lêmu"),
        ("ꦧꦺꦴꦕꦃ", "bocah"),
        ("ꦥ꦳ꦶꦠ꧀ꦤꦃ", "fitnah"),
        ("ꦲꦺꦴꦫ", "ora"),
        ("ꦲꦶꦁ", "ing"),
    ],
)
def test_decode(aksara: str, latin: str) -> None:
    assert decode(aksara).text == latin


def test_decode_angka() -> None:
    assert decode("꧇꧑꧗꧇").text == "17"
    assert decode("꧇꧑꧗꧇ ꦄꦒꦸꦱ꧀ꦠꦸꦱ꧀ ꧇꧑꧙꧔꧕꧉").text == "17 agustus 1945."


def test_decode_tanda_baca() -> None:
    assert decode("ꦲꦏꦸ꧈ ꦭꦺꦴꦫꦺꦴ꧉").text == "aku, loro."


def test_decode_huruf_murda() -> None:
    assert decode("ꦟꦑꦡꦯꦦꦘꦓꦨ").text == "nakatasapanyagaba"


def test_decode_result_berperilaku_seperti_string() -> None:
    result = decode("ꦲꦏꦸ")
    assert isinstance(result, DecodeResult)
    assert result == "aku"
    assert result.latin == "aku"
    assert result.to_dict() == {"latin": "aku", "warnings": []}


def test_decode_karakter_tak_dikenal() -> None:
    result = decode("ꦲꦏꦸ?")
    assert "aku" in result.text
    assert any("UNKNOWN_CHAR" in warning for warning in result.warnings)


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------
ROUND_TRIP = [
    "aku",
    "sastra",
    "karya",
    "sri",
    "krama",
    "krêta",
    "kyai",
    "rêga",
    "sêrêp",
    "lêmu",
    "lêmpêng",
    "bangsa",
    "bocah",
    "tulis",
    "fitnah",
    "zakat",
    "khabar",
    "agustus",
    "ora",
    "ing",
]


@pytest.mark.parametrize("latin", ROUND_TRIP)
def test_round_trip(latin: str) -> None:
    assert decode(encode(latin).text).text == latin


@pytest.mark.parametrize("latin", ["aku", "sastra", "Yogyakarta", "bangsa"])
def test_round_trip_lowercase(latin: str) -> None:
    assert decode(encode(latin).text).text == latin.lower()
