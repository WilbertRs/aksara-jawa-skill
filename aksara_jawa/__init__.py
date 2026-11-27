"""aksara-jawa-skill: transliterasi, validasi, dan Macapat untuk AI Agent."""

from __future__ import annotations

from .constants import DEFAULT_STANDARD, STANDARDS
from .disambiguate import disambiguate
from .engine import DecodeResult, EncodeResult, decode, encode
from .macapat import PUPUH, check_metrum, count_syllables, format_macapat, last_vowel
from .validator import ERROR_CODES, WARNING_CODES, ValidationReport, validate

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_STANDARD",
    "STANDARDS",
    "DecodeResult",
    "EncodeResult",
    "PUPUH",
    "ValidationReport",
    "ERROR_CODES",
    "WARNING_CODES",
    "decode",
    "encode",
    "disambiguate",
    "validate",
    "check_metrum",
    "format_macapat",
    "count_syllables",
    "last_vowel",
    "__version__",
]
