"""Test suite validator Unicode Aksara Jawa."""

from __future__ import annotations

import pytest

from aksara_jawa import encode, validate


VALID_STRINGS = [
    "ꦲꦏꦸ",
    "ꦱꦱ꧀ꦠꦿ",
    "ꦏꦿꦩ",
    "ꦧꦁꦱ",
    "ꦠꦸꦭꦶꦱ꧀",
    "ꦥ꦳ꦶꦠ꧀ꦤꦃ",
    "ꦗ꦳ꦏꦠ꧀",
    "꧇꧑꧗꧇",
    "ꦩꦭꦶꦲꦺꦴꦨꦺꦴꦫꦺꦴ",
    "ꦊꦩ꧀ꦥꦼꦁ",
    "ꦏ꧀",
]


@pytest.mark.parametrize("text", VALID_STRINGS)
def test_string_valid(text: str) -> None:
    report = validate(text)
    assert report.valid is True
    assert report.errors == []


def test_report_struktur() -> None:
    report = validate("ꦲꦏꦸ")
    payload = report.to_dict()
    assert set(payload) == {"valid", "errors", "warnings"}
    assert payload["valid"] is True
    assert payload["errors"] == []


@pytest.mark.parametrize(
    "text,code",
    [
        ("ꦫꦼ", "W001"),
        ("ꦭꦼ", "W002"),
        ("ꦤ꦳", "W004"),
        ("꧉", "W005"),
    ],
)
def test_warning_codes(text: str, code: str) -> None:
    report = validate(text)
    assert code in [item["code"] for item in report.warnings]
    assert report.valid is True  # warning tidak membatalkan validitas


def test_w001_pa_cerek_disarankan() -> None:
    report = validate("ꦫꦼ")
    warning = report.warnings[0]
    assert warning["code"] == "W001"
    assert "ꦉ" in warning["message"]
    assert warning["position"] == 0


def test_w002_nga_lelet_disarankan() -> None:
    report = validate("ꦭꦼ")
    assert report.warnings[0]["code"] == "W002"


def test_w003_angka_tanpa_pangkat() -> None:
    report = validate("꧑꧒")
    codes = [item["code"] for item in report.warnings]
    assert codes.count("W003") == 2


def test_w004_cecak_telu_non_rekan() -> None:
    report = validate("ꦤ꦳")
    assert "W004" in [item["code"] for item in report.warnings]


def test_w005_lungsi_tanpa_aksara() -> None:
    report = validate("꧉")
    assert "W005" in [item["code"] for item in report.warnings]


@pytest.mark.parametrize(
    "text,code",
    [
        ("ꦲꦏꦸx", "E001"),
        ("꧀ꦏ", "E002"),
        ("ꦏ꧀꧀", "E002"),
        ("ꦏ꧀ꦶ", "E003"),
        ("ꦏꦶꦿ", "E004"),
        ("ꦏꦶꦶ", "E005"),
        ("ꦏꦁꦶ", "E006"),
        ("ꦏꦁ꧀", "E007"),
        ("꧇꧑꧒", "E008"),
    ],
)
def test_error_codes(text: str, code: str) -> None:
    report = validate(text)
    assert report.valid is False
    assert code in [item["code"] for item in report.errors]


def test_error_urut_wyanjana_setelah_vokal() -> None:
    report = validate("ꦏꦶꦿ")
    error = report.errors[0]
    assert error["code"] == "E004"
    assert error["position"] == 2
    assert error["char"] == "ꦿ"


def test_error_pasangan_ganda() -> None:
    report = validate("ꦏ꧀꧀")
    assert report.errors[0]["code"] == "E002"


def test_error_pangkat_tidak_berpasangan() -> None:
    report = validate("꧇꧑꧒")
    assert report.errors[0]["code"] == "E008"


def test_error_char_dan_position_bertipe_benar() -> None:
    report = validate("ꦏꦶꦿ")
    for item in report.errors:
        assert isinstance(item["position"], int)
        assert isinstance(item["char"], str)
        assert isinstance(item["message"], str)


def test_karakter_non_jawa() -> None:
    report = validate("ꦲꦏꦸ!")
    assert "E001" in [item["code"] for item in report.errors]


@pytest.mark.parametrize(
    "text",
    [
        "aku",
        "sastra",
        "krama",
        "bangsa",
        "fitnah",
        "zakat",
        "khabar",
        "tulis",
        "bocah",
        "[S:Agustus]",
        "[M:Yogyakarta]",
        "17 [S:Agustus] 1945.",
        "tulis.",
    ],
)
def test_keluaran_encoder_selalu_valid(text: str) -> None:
    report = validate(encode(text).text)
    assert report.valid is True, report.to_dict()
