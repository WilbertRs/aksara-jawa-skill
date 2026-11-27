"""Validator urutan dan kelengkapan Unicode Aksara Jawa."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import constants as C

__all__ = ["ValidationReport", "validate", "ERROR_CODES", "WARNING_CODES"]

ERROR_CODES: dict[str, str] = {
    "E001": "karakter non-Jawa / tidak didukung",
    "E002": "pangkon pada posisi tidak valid (awal teks atau ganda)",
    "E003": "sandhangan atau wyanjana setelah pangkon",
    "E004": "urutan sandhangan salah atau sandhangan tanpa aksara",
    "E005": "dua sandhangan swara pada satu aksara",
    "E006": "panyigeg bukan pada akhir suku kata",
    "E007": "pangkon setelah panyigeg",
    "E008": "pada pangkat (꧇) tidak berpasangan",
}

WARNING_CODES: dict[str, str] = {
    "W001": "ꦫꦼ sebaiknya ditulis ꦉ (pa cerek)",
    "W002": "ꦭꦼ sebaiknya ditulis ꦊ (nga lelet)",
    "W003": "angka tidak diapit pada pangkat (꧇)",
    "W004": "cecak telu pada aksara yang tidak memiliki bentuk rekan",
    "W005": "pada lungsi tanpa aksara sebelumnya",
}


@dataclass
class ValidationReport:
    """Hasil validasi; ``valid`` bernilai True bila tidak ada error."""

    valid: bool = True
    errors: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _diag(code: str, message: str, position: int, char: str = "") -> dict:
    return {
        "code": code,
        "message": message,
        "position": position,
        "char": char,
    }


def _check_cluster(
    text: str,
    i: int,
    errors: list[dict],
    warnings: list[dict],
) -> int:
    """Validasi satu klaster mulai dari aksara dasar ``text[i]``.

    Mengembalikan indeks karakter berikut yang belum diproses.
    """
    n = len(text)
    base = text[i]
    j = i + 1

    # cecak telu (rekan)
    if j < n and text[j] == C.CECAK_TELU:
        if base not in C.REKAN_BASES.values():
            warnings.append(
                _diag("W004", WARNING_CODES["W004"], j, text[j])
            )
        j += 1

    # wyanjana
    if j < n and text[j] in C.WYANJANA_SIGNS:
        j += 1

    # sandhangan swara
    if j < n and text[j] == C.TALING:
        if j + 1 < n and text[j + 1] == C.TARUNG:
            j += 2
        else:
            j += 1
        if j < n and text[j] in C.SWARA_SIGNS:
            errors.append(_diag("E005", ERROR_CODES["E005"], j, text[j]))
            j += 1
    elif j < n and text[j] in C.SWARA_SIGNS:
        j += 1
        if j < n and text[j] in C.SWARA_SIGNS:
            errors.append(_diag("E005", ERROR_CODES["E005"], j, text[j]))
            j += 1

    # ꦫꦼ / ꦭꦼ -> pa cerek / nga lelet
    if j > i + 1 and text[i + 1] == C.PEPET:
        if base == C.RA:
            warnings.append(_diag("W001", WARNING_CODES["W001"], i, base))
        elif base == C.LA:
            warnings.append(_diag("W002", WARNING_CODES["W002"], i, base))

    # panyigeg
    if j < n and text[j] in C.PANYIGEG_SIGNS:
        j += 1
        if j < n and (text[j] in C.SWARA_SIGNS or text[j] in C.WYANJANA_SIGNS):
            errors.append(_diag("E006", ERROR_CODES["E006"], j, text[j]))
            j += 1

    # pangkon
    if j < n and text[j] == C.PANGKON:
        if text[j - 1] in C.PANYIGEG_SIGNS:
            errors.append(_diag("E007", ERROR_CODES["E007"], j, text[j]))
        j += 1
        if j < n and (
            text[j] in C.SWARA_SIGNS
            or text[j] in C.WYANJANA_SIGNS
            or text[j] == C.CECAK_TELU
        ):
            errors.append(_diag("E003", ERROR_CODES["E003"], j, text[j]))
            j += 1

    return j


def validate(text: str) -> ValidationReport:
    """Validasi string Aksara Jawa dan kembalikan laporan terstruktur."""
    errors: list[dict] = []
    warnings: list[dict] = []
    n = len(text)
    i = 0
    number_open = False
    seen_letter = False

    while i < n:
        ch = text[i]

        if ch.isspace():
            i += 1
            continue

        if ch in C.PUNCT_DECODE:
            if ch == C.PADA_LUNGSI and not seen_letter:
                warnings.append(_diag("W005", WARNING_CODES["W005"], i, ch))
            number_open = False
            i += 1
            continue

        if ch == C.PADA_PANGKAT:
            number_open = not number_open
            i += 1
            continue

        if ch in C.DIGIT_DECODE:
            if not number_open:
                warnings.append(_diag("W003", WARNING_CODES["W003"], i, ch))
            i += 1
            continue

        if ch in (C.PADA_ADEG_ADEG, C.PADA_WINDU):
            i += 1
            continue

        if ch in C.BASE_CHARS:
            seen_letter = True
            i = _check_cluster(text, i, errors, warnings)
            continue

        # Tanda yatim tanpa aksara dasar.
        if ch in C.WYANJANA_SIGNS or ch == C.CECAK_TELU or ch in C.SWARA_SIGNS:
            errors.append(_diag("E004", ERROR_CODES["E004"], i, ch))
        elif ch == C.PANGKON:
            errors.append(_diag("E002", ERROR_CODES["E002"], i, ch))
        elif ch in C.PANYIGEG_SIGNS:
            errors.append(_diag("E006", ERROR_CODES["E006"], i, ch))
        else:
            errors.append(_diag("E001", ERROR_CODES["E001"], i, ch))
        i += 1

    if number_open:
        errors.append(_diag("E008", ERROR_CODES["E008"], max(n - 1, 0), C.PADA_PANGKAT))

    return ValidationReport(valid=not errors, errors=errors, warnings=warnings)
