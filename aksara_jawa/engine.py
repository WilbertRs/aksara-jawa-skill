"""Mesin transliterasi Latin fonetik <-> Aksara Jawa (Fase 1).

Alur encode:  tokenize -> phonemes -> syllabify -> render -> murda -> punctuation.
Alur decode:  parse klaster Unicode -> Latin fonetik presisi (ê / é / dh / th).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import constants as C

__all__ = ["EncodeResult", "DecodeResult", "encode", "decode"]

_TAG_RE = re.compile(r"\[([A-Za-z]):([^\]]*)\]")
_PANGKON_TAIL = C.PANGKON


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class EncodeResult:
    """Hasil transliterasi Latin -> Aksara Jawa."""

    text: str
    warnings: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return self.text

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.text == other
        if isinstance(other, EncodeResult):
            return self.text == other.text
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.text)

    def to_dict(self) -> dict:
        return {
            "unicode": self.text,
            "warnings": list(self.warnings),
            "meta": dict(self.meta),
        }


@dataclass(eq=False)
class DecodeResult:
    """Hasil transliterasi Aksara Jawa -> Latin fonetik."""

    text: str
    warnings: list[str] = field(default_factory=list)

    @property
    def latin(self) -> str:
        return self.text

    def __str__(self) -> str:
        return self.text

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.text == other
        if isinstance(other, DecodeResult):
            return self.text == other.text
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.text)

    def to_dict(self) -> dict:
        return {"latin": self.text, "warnings": list(self.warnings)}


# ---------------------------------------------------------------------------
# Internal model
# ---------------------------------------------------------------------------
@dataclass
class _Options:
    standard: str = C.DEFAULT_STANDARD
    murda: str = "strict"
    swara: bool = True
    rekan: bool = True
    paragraph: bool = False
    murda_pasangan: bool = True
    pa_cerek: bool = True
    nga_lelet: bool = True
    pada_pangkat: bool = True


@dataclass
class _Syllable:
    onset: list[str]
    vowel: str
    coda: list[str] = field(default_factory=list)


@dataclass
class _Piece:
    ch: str
    is_base: bool = False
    latin: str = ""


# ---------------------------------------------------------------------------
# Encode: fonetis -> syllable
# ---------------------------------------------------------------------------
def _phonemes(word: str, rekan: bool, warnings: list[str]) -> list[tuple[str, str]]:
    """Ubah satu kata Latin menjadi unit ("C", konsonan) / ("V", vokal)."""
    s = word.lower()
    units: list[tuple[str, str]] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        two = s[i : i + 2]
        if two in ("dh", "th", "ng", "ny"):
            units.append(("C", two))
            i += 2
            continue
        if rekan and two in ("kh", "gh", "dz"):
            units.append(("C", two))
            i += 2
            continue
        if ch in ("a", "i", "u", "o"):
            units.append(("V", ch))
            i += 1
            continue
        if ch in ("é", "è"):
            units.append(("V", "é"))
            i += 1
            continue
        if ch in ("ê", "x"):
            units.append(("V", "ê"))
            i += 1
            continue
        if ch == "e":
            warnings.append(
                "AMBIGUOUS_E: huruf 'e' pada '%s' dibaca pepet (ꦼ); "
                "gunakan 'é' untuk taling" % word
            )
            units.append(("V", "ê"))
            i += 1
            continue
        if rekan and ch in ("f", "v", "z"):
            units.append(("C", ch))
            i += 1
            continue
        if ch in ("f", "v"):
            warnings.append(
                "REKAN_DISABLED: '%s' pada '%s' ditulis dengan ꦥ" % (ch, word)
            )
            units.append(("C", "p"))
            i += 1
            continue
        if ch == "z":
            warnings.append("REKAN_DISABLED: 'z' pada '%s' ditulis dengan ꦗ" % word)
            units.append(("C", "j"))
            i += 1
            continue
        if ch == "q":
            warnings.append("UNSUPPORTED_LETTER: 'q' pada '%s' ditulis ꦏ" % word)
            units.append(("C", "k"))
            i += 1
            continue
        if ch in C.CARAKAN:
            units.append(("C", ch))
            i += 1
            continue
        warnings.append("UNSUPPORTED_CHAR: %r pada '%s' diabaikan" % (ch, word))
        i += 1
    return units


def _split_cluster(cluster: list[str]) -> tuple[list[str], list[str]]:
    """Bagi gugus konsonan antarvokal menjadi (coda suku sebelumnya, onset berikut).

    - satu konsonan: seluruhnya onset;
    - berakhir r/y: konsonan sebelumnya ikut onset sebagai cakra/pengkal;
    - khusus r+y: r tetap coda (layar) dan y menjadi onset, sehingga "karya"
      -> ꦏꦂꦪ (dua wyanjana pada satu aksara tidak valid).
    """
    if not cluster:
        return [], []
    if len(cluster) == 1:
        return [], list(cluster)
    last = cluster[-1]
    if last == "y":
        if cluster[-2] == "r":
            return cluster[:-1], ["y"]
        return cluster[:-2], cluster[-2:]
    if last == "r":
        return cluster[:-2], cluster[-2:]
    return cluster[:-1], cluster[-1:]


def _syllabify(units: list[tuple[str, str]]) -> list[_Syllable]:
    syllables: list[_Syllable] = []
    pending: list[str] = []
    for kind, value in units:
        if kind == "C":
            pending.append(value)
            continue
        if syllables:
            coda_prev, onset = _split_cluster(pending)
            syllables[-1].coda.extend(coda_prev)
        else:
            onset = list(pending)
        syllables.append(_Syllable(list(onset), value))
        pending = []
    if pending:
        if syllables:
            syllables[-1].coda.extend(pending)
        else:
            syllables.append(_Syllable(list(pending), "a"))
    return syllables


# ---------------------------------------------------------------------------
# Encode: render
# ---------------------------------------------------------------------------
def _emit_base(key: str, pieces: list[_Piece]) -> None:
    if key in C.REKAN_BASES:
        pieces.append(_Piece(C.REKAN_BASES[key], is_base=True, latin=key))
        pieces.append(_Piece(C.CECAK_TELU))
    else:
        pieces.append(_Piece(C.CARAKAN[key], is_base=True, latin=key))


def _emit_vowel(vowel: str, pieces: list[_Piece]) -> None:
    for ch in C.VOWEL_SIGNS[vowel]:
        pieces.append(_Piece(ch))


def _emit_coda(coda: list[str], pieces: list[_Piece]) -> None:
    for key in coda:
        if key == "h":
            pieces.append(_Piece(C.WIGNYAN))
        elif key == "r":
            pieces.append(_Piece(C.LAYAR))
        elif key == "ng":
            pieces.append(_Piece(C.CECAK))
        else:
            _emit_base(key, pieces)
            pieces.append(_Piece(C.PANGKON))


def _render_syllable(
    syl: _Syllable,
    *,
    first: bool,
    tags: set[str],
    opts: _Options,
    warnings: list[str],
    pieces: list[_Piece],
) -> None:
    vowel = syl.vowel
    onset = syl.onset

    if not onset:
        if first and opts.swara and "S" in tags:
            swara = C.SWARA.get(vowel)
            if swara is None and vowel == "é":
                swara = C.SWARA["e"]
            if swara is not None:
                pieces.append(_Piece(swara, is_base=True, latin="swara"))
            else:
                warnings.append(
                    "SWARA_UNSUPPORTED: vokal '%s' tidak punya aksara swara; "
                    "memakai ꦲ" % vowel
                )
                pieces.append(_Piece(C.HA, is_base=True, latin="h"))
                _emit_vowel(vowel, pieces)
        else:
            if first and "S" in tags and not opts.swara:
                warnings.append("SWARA_DISABLED: tag [S:] diabaikan karena swara=False")
            pieces.append(_Piece(C.HA, is_base=True, latin="h"))
            _emit_vowel(vowel, pieces)
        _emit_coda(syl.coda, pieces)
        return

    if len(onset) == 1 and onset[0] == "r" and vowel == "ê" and opts.pa_cerek:
        pieces.append(_Piece(C.PA_CEREK, is_base=True, latin="r"))
        _emit_coda(syl.coda, pieces)
        return
    if len(onset) == 1 and onset[0] == "l" and vowel == "ê" and opts.nga_lelet:
        pieces.append(_Piece(C.NGA_LELET, is_base=True, latin="l"))
        _emit_coda(syl.coda, pieces)
        return

    wy: str | None = None
    base_key = onset[-1]
    prefix = onset[:-1]
    if len(onset) >= 2 and onset[-1] in ("r", "y"):
        wy = C.CAKRA if onset[-1] == "r" else C.PENGKAL
        base_key = onset[-2]
        prefix = onset[:-2]
        if onset[-1] == "r" and vowel == "ê":
            wy = C.KERET

    for key in prefix:
        _emit_base(key, pieces)
        pieces.append(_Piece(C.PANGKON))

    _emit_base(base_key, pieces)
    if wy is not None:
        pieces.append(_Piece(wy))
    if wy != C.KERET:
        _emit_vowel(vowel, pieces)
    _emit_coda(syl.coda, pieces)


def _apply_murda(pieces: list[_Piece], opts: _Options) -> None:
    candidates: list[_Piece] = []
    for idx, piece in enumerate(pieces):
        if not piece.is_base or piece.latin not in C.MURDA:
            continue
        is_pasangan = idx > 0 and pieces[idx - 1].ch == C.PANGKON
        if is_pasangan and not opts.murda_pasangan:
            continue
        candidates.append(piece)
    if not candidates:
        return
    if opts.murda == "all":
        for piece in candidates:
            piece.ch = C.MURDA[piece.latin]
    else:
        candidates[0].ch = C.MURDA[candidates[0].latin]


def _encode_word(
    word: str, tags: set[str], opts: _Options, warnings: list[str]
) -> str:
    units = _phonemes(word, opts.rekan, warnings)
    if not units:
        return ""
    syllables = _syllabify(units)
    pieces: list[_Piece] = []
    for idx, syl in enumerate(syllables):
        _render_syllable(
            syl,
            first=(idx == 0),
            tags=tags,
            opts=opts,
            warnings=warnings,
            pieces=pieces,
        )
    if "M" in tags:
        if opts.murda == "off":
            warnings.append("MURDA_IGNORED: tag [M:] diabaikan karena murda=off")
        else:
            _apply_murda(pieces, opts)
    if "R" in tags and not opts.rekan:
        warnings.append("REKAN_DISABLED: tag [R:] diabaikan karena rekan=False")
    return "".join(piece.ch for piece in pieces)


# ---------------------------------------------------------------------------
# Encode: public
# ---------------------------------------------------------------------------
def encode(
    text: str,
    standard: str = C.DEFAULT_STANDARD,
    murda: str = "strict",
    swara: bool = True,
    rekan: bool = True,
    paragraph: bool = False,
    spaced: bool = False,
) -> EncodeResult:
    """Transliterasi teks Latin fonetik menjadi Aksara Jawa.

    Parameter
    ---------
    standard:
        ``"kbj"`` (default) atau ``"sriwedari"``.
    murda:
        ``"off"`` | ``"strict"`` (default) | ``"all"``.
    swara, rekan:
        aktifkan aksara swara / rekan.
    paragraph:
        awali keluaran dengan pada adeg-adeg (꧋).
    spaced:
        ``False`` (default) menghasilkan *scriptio continua*: spasi antarkata
        dibuang sehingga pasangan menyambung lintas kata. ``True`` menulis
        spasi untuk mode edukasi. Baris baru selalu dipertahankan.
    """
    if standard not in C.STANDARDS:
        raise ValueError(
            "standard tidak dikenal: %r (pilih %s)"
            % (standard, ", ".join(sorted(C.STANDARDS)))
        )
    if murda not in ("off", "strict", "all"):
        raise ValueError("murda harus 'off', 'strict', atau 'all'")

    profile = C.STANDARDS[standard]
    opts = _Options(
        standard=standard,
        murda=murda,
        swara=swara,
        rekan=rekan,
        paragraph=paragraph,
        murda_pasangan=bool(profile["murda_pasangan"]),
        pa_cerek=bool(profile["pa_cerek"]),
        nga_lelet=bool(profile["nga_lelet"]),
        pada_pangkat=bool(profile["pada_pangkat"]),
    )

    warnings: list[str] = []
    out: list[str] = []
    if paragraph:
        out.append(C.PADA_ADEG_ADEG)

    pending_tags: set[str] = set()
    word_count = 0
    i, n = 0, len(text)
    while i < n:
        ch = text[i]

        if ch.isspace():
            if spaced or ch in "\n\r":
                out.append(ch)
            i += 1
            continue

        if ch == "[":
            match = _TAG_RE.match(text, i)
            if match:
                tag = match.group(1).upper()
                content = match.group(2).strip()
                if tag not in ("M", "S", "R"):
                    warnings.append("UNKNOWN_TAG: [%s:] diabaikan" % tag)
                    if content:
                        parts = content.split()
                        out.append(
                            " ".join(
                                _encode_word(part, set(), opts, warnings)
                                for part in parts
                            )
                        )
                        word_count += len(parts)
                    i = match.end()
                    continue
                if content:
                    parts = content.split()
                    out.append(
                        " ".join(
                            _encode_word(part, {tag}, opts, warnings)
                            for part in parts
                        )
                    )
                    word_count += len(parts)
                else:
                    pending_tags.add(tag)
                i = match.end()
                continue
            warnings.append("MALFORMED_TAG: '[' diabaikan")
            out.append(ch)
            i += 1
            continue

        if ch in "0123456789":
            j = i
            while j < n and text[j] in "0123456789":
                j += 1
            digits = "".join(C.DIGITS[int(d)] for d in text[i:j])
            if opts.pada_pangkat:
                # Bila langsung diikuti koma/titik, tanda baca menggantikan ꧇ penutup.
                closing = "" if (j < n and text[j] in ",.") else C.PADA_PANGKAT
                out.append(C.PADA_PANGKAT + digits + closing)
            else:
                out.append(digits)
            i = j
            continue

        if ch in C.PUNCT_ENCODE:
            last = ""
            for chunk in reversed(out):
                if chunk:
                    last = chunk[-1]
                    break
            if ch == ",":
                if last != _PANGKON_TAIL:
                    out.append(C.PADA_LINGSA)
            else:
                out.append(C.PADA_LINGSA if last == _PANGKON_TAIL else C.PADA_LUNGSI)
            i += 1
            continue

        j = i
        while (
            j < n
            and not text[j].isspace()
            and text[j] not in ",.["
            and text[j] not in "0123456789"
        ):
            j += 1
        word = text[i:j]
        out.append(_encode_word(word, pending_tags, opts, warnings))
        pending_tags = set()
        word_count += 1
        i = j

    if pending_tags:
        warnings.append(
            "TAG_WITHOUT_WORD: tag %s tidak diikuti kata"
            % ", ".join("[%s:]" % t for t in sorted(pending_tags))
        )

    result = "".join(out)
    meta = {
        "standard": standard,
        "murda": murda,
        "swara": swara,
        "rekan": rekan,
        "paragraph": paragraph,
        "spaced": spaced,
        "words": word_count,
        "length": len(result),
    }
    return EncodeResult(result, warnings, meta)


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------
_BASE_DECODE: dict[str, str] = {ch: key for key, ch in C.CARAKAN.items()}
_MURDA_DECODE: dict[str, str] = {ch: key for key, ch in C.MURDA.items()}
_SWARA_DECODE: dict[str, str] = {ch: vowel for vowel, ch in C.SWARA.items()}
_PANYIGEG_DECODE: dict[str, str] = {
    C.WIGNYAN: "h",
    C.LAYAR: "r",
    C.CECAK: "ng",
}
_PUNCT_CHARS = frozenset({C.PADA_LINGSA, C.PADA_LUNGSI})


def _next_is_base(text: str, index: int) -> bool:
    return index < len(text) and text[index] in C.BASE_CHARS


def _decode_cluster(
    text: str,
    i: int,
    *,
    word_start: bool,
    prev_char: str,
    warnings: list[str],
) -> tuple[str, int]:
    n = len(text)
    ch = text[i]
    j = i + 1

    rekan_key: str | None = None
    if j < n and text[j] == C.CECAK_TELU:
        rekan_key = C.REKAN_DECODE.get(ch)
        if rekan_key is None:
            warnings.append("UNKNOWN_CECAK_TELU: ꦳ pada aksara tanpa bentuk rekan")
        j += 1

    wy: str | None = None
    if j < n and text[j] in C.WYANJANA_SIGNS:
        wy = text[j]
        j += 1

    vowel = "a"
    has_vowel_sign = False
    if wy == C.KERET:
        vowel = "ê"
        has_vowel_sign = True
    elif j < n and text[j] == C.TALING:
        if j + 1 < n and text[j + 1] == C.TARUNG:
            vowel = "o"
            j += 2
        else:
            vowel = "é"
            j += 1
        has_vowel_sign = True
    elif j < n and text[j] == C.PEPET:
        vowel = "ê"
        j += 1
        has_vowel_sign = True
    elif j < n and text[j] == C.WULU:
        vowel = "i"
        j += 1
        has_vowel_sign = True
    elif j < n and text[j] == C.SUKU:
        vowel = "u"
        j += 1
        has_vowel_sign = True
    elif j < n and text[j] == C.TARUNG:
        warnings.append("LONG_VOWEL: ꦴ dibaca 'a'")
        has_vowel_sign = True
        j += 1

    coda = ""
    if j < n and text[j] in C.PANYIGEG_SIGNS:
        coda = _PANYIGEG_DECODE[text[j]]
        j += 1

    has_pangkon = False
    if j < n and text[j] == C.PANGKON:
        has_pangkon = True
        j += 1

    # --- susun Latin -------------------------------------------------------
    if ch == C.HA:
        standalone = (
            (j >= n or text[j].isspace() or text[j] in _PUNCT_CHARS)
            and not has_vowel_sign
            and not coda
            and not has_pangkon
        )
        carrier = (word_start and not standalone) or (
            (not word_start)
            and prev_char in C.VOWELS
            and (has_vowel_sign or _next_is_base(text, j))
        )
        if carrier:
            latin = "" if has_pangkon else vowel
        else:
            latin = "h" if has_pangkon else "h" + vowel
        return latin + coda, j

    if ch == C.PA_CEREK:
        return ("r" if has_pangkon else "rê") + coda, j
    if ch == C.NGA_LELET:
        return ("l" if has_pangkon else "lê") + coda, j

    if ch in _SWARA_DECODE:
        base_vowel = _SWARA_DECODE[ch]
        return ("" if has_pangkon else base_vowel) + coda, j

    key = rekan_key or _MURDA_DECODE.get(ch) or _BASE_DECODE.get(ch)
    if key is None:  # pragma: no cover - dijaga oleh pemanggil
        warnings.append("UNKNOWN_CHAR: %r tidak dikenali" % ch)
        return "", j

    cons = key
    if wy in (C.CAKRA, C.KERET):
        cons += "r"
    elif wy == C.PENGKAL:
        cons += "y"

    if has_pangkon:
        latin = cons
    else:
        latin = cons + vowel
    return latin + coda, j


def decode(text: str) -> DecodeResult:
    """Transliterasi Aksara Jawa menjadi Latin fonetik presisi."""
    warnings: list[str] = []
    out: list[str] = []
    i, n = 0, len(text)
    word_start = True
    prev_char = ""
    number_open = False

    while i < n:
        ch = text[i]
        if ch.isspace():
            out.append(ch)
            prev_char = ""
            word_start = True
            i += 1
            continue
        if ch == C.PADA_LINGSA:
            out.append(",")
            prev_char = ","
            word_start = True
            number_open = False
            i += 1
            continue
        if ch == C.PADA_LUNGSI:
            out.append(".")
            prev_char = "."
            word_start = True
            number_open = False
            i += 1
            continue
        if ch == C.PADA_PANGKAT:
            number_open = not number_open
            i += 1
            continue
        if ch in C.DIGIT_DECODE:
            digit = C.DIGIT_DECODE[ch]
            out.append(digit)
            prev_char = digit
            word_start = False
            i += 1
            continue
        if ch in (C.PADA_ADEG_ADEG, C.PADA_WINDU):
            i += 1
            continue
        if ch in C.BASE_CHARS:
            latin, j = _decode_cluster(
                text,
                i,
                word_start=word_start,
                prev_char=prev_char,
                warnings=warnings,
            )
            out.append(latin)
            if latin:
                prev_char = latin[-1]
            word_start = False
            i = j
            continue
        warnings.append("UNKNOWN_CHAR: %r diabaikan" % ch)
        i += 1

    if number_open:
        warnings.append("UNCLOSED_PANGKAT: ꧇ pembuka tanpa penutup")
    return DecodeResult("".join(out), warnings)
