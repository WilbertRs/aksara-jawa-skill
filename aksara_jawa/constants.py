"""Tabel pemetaan Unicode Aksara Jawa (blok U+A980..U+A9DF).

Semua konstanta di sini adalah string literal yang sudah diverifikasi terhadap
``unicodedata`` (Python 3.12). Tidak ada perhitungan offset supaya aman dibaca
dan diaudit.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Tanda / sandhangan
# ---------------------------------------------------------------------------
PANGKON = "꧀"          # ꧀
CECAK_TELU = "꦳"       # ꦳
CAKRA = "ꦿ"            # ꦿ  (ra wyanjana)
KERET = "ꦽ"            # ꦽ  (ra + pepet wyanjana)
PENGKAL = "ꦾ"          # ꦾ  (ya wyanjana)

WIGNYAN = "ꦃ"          # ꦃ  (panyigeg -h)
LAYAR = "ꦂ"            # ꦂ  (panyigeg -r)
CECAK = "ꦁ"            # ꦁ  (panyigeg -ng)

WULU = "ꦶ"             # ꦶ
SUKU = "ꦸ"             # ꦸ
TALING = "ꦺ"           # ꦺ
PEPET = "ꦼ"            # ꦼ
TARUNG = "ꦴ"           # ꦴ

PADA_LINGSA = "꧈"      # ꧈
PADA_LUNGSI = "꧉"      # ꧉
PADA_PANGKAT = "꧇"     # ꧇
PADA_ADEG_ADEG = "꧋"   # ꧋
PADA_WINDU = "꧆"       # ꧆

PA_CEREK = "ꦉ"         # ꦉ
NGA_LELET = "ꦊ"        # ꦊ
RA = "ꦫ"               # ꦫ
LA = "ꦭ"               # ꦭ
HA = "ꦲ"               # ꦲ

# ---------------------------------------------------------------------------
# Carakan (20 aksara dasar)
# ---------------------------------------------------------------------------
CARAKAN: dict[str, str] = {
    "h": "ꦲ",   # ꦲ
    "n": "ꦤ",   # ꦤ
    "c": "ꦕ",   # ꦕ
    "r": "ꦫ",   # ꦫ
    "k": "ꦏ",   # ꦏ
    "d": "ꦢ",   # ꦢ
    "t": "ꦠ",   # ꦠ
    "s": "ꦱ",   # ꦱ
    "w": "ꦮ",   # ꦮ
    "l": "ꦭ",   # ꦭ
    "p": "ꦥ",   # ꦥ
    "dh": "ꦝ",  # ꦝ
    "j": "ꦗ",   # ꦗ
    "y": "ꦪ",   # ꦪ
    "ny": "ꦚ",  # ꦚ
    "m": "ꦩ",   # ꦩ
    "g": "ꦒ",   # ꦒ
    "b": "ꦧ",   # ꦧ
    "th": "ꦛ",  # ꦛ
    "ng": "ꦔ",  # ꦔ
}

#: huruf Latin konsonan tunggal yang dikenali tokenizer
SINGLE_CONSONANTS = set("bcdfghjklmnpqrstw") | {"y"}

# ---------------------------------------------------------------------------
# Aksara Murda (8 bentuk yang dipakai paket ini)
# ---------------------------------------------------------------------------
MURDA: dict[str, str] = {
    "n": "ꦟ",   # ꦟ
    "k": "ꦑ",   # ꦑ
    "t": "ꦡ",   # ꦡ
    "s": "ꦯ",   # ꦯ
    "p": "ꦦ",   # ꦦ
    "ny": "ꦘ",  # ꦘ
    "g": "ꦓ",   # ꦓ
    "b": "ꦨ",   # ꦨ
}

# ---------------------------------------------------------------------------
# Aksara Swara
# ---------------------------------------------------------------------------
SWARA: dict[str, str] = {
    "a": "ꦄ",   # ꦄ
    "i": "ꦆ",   # ꦆ
    "u": "ꦈ",   # ꦈ
    "e": "ꦌ",   # ꦌ
    "o": "ꦎ",   # ꦎ
}

# ---------------------------------------------------------------------------
# Aksara Rekan
# ---------------------------------------------------------------------------
#: key fonetis -> aksara dasar yang mendapat cecak telu
REKAN_BASES: dict[str, str] = {
    "kh": "ꦏ",  # ꦏ꦳
    "gh": "ꦒ",  # ꦒ꦳
    "dz": "ꦢ",  # ꦢ꦳
    "f": "ꦥ",   # ꦥ꦳
    "v": "ꦥ",   # ꦥ꦳ (v dipetakan ke f)
    "z": "ꦗ",   # ꦗ꦳
}

#: aksara dasar + cecak telu -> key fonetis (untuk decode)
REKAN_DECODE: dict[str, str] = {
    "ꦏ": "kh",
    "ꦒ": "gh",
    "ꦢ": "dz",
    "ꦥ": "f",
    "ꦗ": "z",
}

# ---------------------------------------------------------------------------
# Sandhangan swara
# ---------------------------------------------------------------------------
#: vokal ternormalisasi -> sandhangan (string kosong berarti inheren 'a')
VOWEL_SIGNS: dict[str, str] = {
    "a": "",
    "i": WULU,
    "u": SUKU,
    "é": TALING,
    "ê": PEPET,
    "o": TALING + TARUNG,
}

#: alias input -> vokal kanonik
VOWEL_ALIASES: dict[str, str] = {
    "a": "a",
    "i": "i",
    "u": "u",
    "o": "o",
    "e": "ê",   # default pepet, dicatat sebagai warning
    "é": "é",
    "è": "é",
    "ê": "ê",
    "x": "ê",
}

VOWELS = frozenset({"a", "i", "u", "é", "ê", "o"})

# ---------------------------------------------------------------------------
# Angka
# ---------------------------------------------------------------------------
DIGITS = "꧐꧑꧒꧓꧔꧕꧖꧗꧘꧙"  # U+A9D0..U+A9D9
DIGIT_DECODE: dict[str, str] = {ch: str(i) for i, ch in enumerate(DIGITS)}

# ---------------------------------------------------------------------------
# Tanda baca
# ---------------------------------------------------------------------------
PUNCT_ENCODE: dict[str, str] = {",": PADA_LINGSA, ".": PADA_LUNGSI}
PUNCT_DECODE: dict[str, str] = {PADA_LINGSA: ",", PADA_LUNGSI: "."}

# ---------------------------------------------------------------------------
# Tanda pembuka / penutup pupuh Macapat
# ---------------------------------------------------------------------------
PURWA_PADA = "꧋꧆꧋"   # ꧋꧆꧋
MADYA_PADA = "꧋꧆꧋"   # ꧋꧆꧋
WASANA_PADA = "꧉꧆꧉"  # ꧉꧆꧉

# ---------------------------------------------------------------------------
# Konfigurasi standar penulisan
# ---------------------------------------------------------------------------
#: Setiap profil adalah kumpulan flag yang dibaca engine. Perbedaan KBJ vs
#: Sriwedari sengaja diisolasi di sini supaya mudah ditambah tanpa mengubah
#: algoritma.
#:
#: - ``murda_pasangan``: apakah murda boleh muncul di posisi pasangan
#:   (aksara yang didahului pangkon). KBJ: boleh. Sriwedari: hanya aksara dasar.
#: - ``murda_default``: mode murda bawaan.
#: - ``ha_hiatus``: menyisipkan ꦲ di antara dua vokal yang berurutan.
#: - ``pa_cerek`` / ``nga_lelet``: memakai ꦉ/ꦊ untuk "rê"/"lê".
#: - ``pada_pangkat``: mengapit deret angka dengan ꧇.
STANDARDS: dict[str, dict[str, object]] = {
    "kbj": {
        "murda_pasangan": True,
        "murda_default": "strict",
        "ha_hiatus": True,
        "pa_cerek": True,
        "nga_lelet": True,
        "pada_pangkat": True,
    },
    "sriwedari": {
        "murda_pasangan": False,
        "murda_default": "strict",
        "ha_hiatus": True,
        "pa_cerek": True,
        "nga_lelet": True,
        "pada_pangkat": True,
    },
}

DEFAULT_STANDARD = "kbj"

# ---------------------------------------------------------------------------
# Kategori untuk validator
# ---------------------------------------------------------------------------
BASE_CHARS = (
    set(CARAKAN.values())
    | set(MURDA.values())
    | set(SWARA.values())
    | {PA_CEREK, NGA_LELET}
)
WYANJANA_SIGNS = frozenset({CAKRA, KERET, PENGKAL})
SWARA_SIGNS = frozenset({WULU, SUKU, TALING, PEPET, TARUNG})
PANYIGEG_SIGNS = frozenset({WIGNYAN, LAYAR, CECAK})
SIGN_CHARS = frozenset({CECAK_TELU, PANGKON}) | WYANJANA_SIGNS | SWARA_SIGNS | PANYIGEG_SIGNS

#: Rank urutan kanonik dalam satu klaster (semakin besar semakin akhir).
SIGN_RANK: dict[str, int] = {
    CECAK_TELU: 1,
    PANGKON: 2,
    CAKRA: 3,
    KERET: 3,
    PENGKAL: 3,
    WULU: 4,
    SUKU: 4,
    TALING: 4,
    PEPET: 4,
    TARUNG: 4,
    WIGNYAN: 5,
    LAYAR: 5,
    CECAK: 5,
}
