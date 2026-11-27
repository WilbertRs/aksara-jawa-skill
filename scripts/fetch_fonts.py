#!/usr/bin/env python3
"""Unduh dan validasi font Unicode Aksara Jawa (OFL) secara idempoten.

Setiap kandidat diunduh ke file sementara, divalidasi ketat (cmap blok Jawa,
shaping HarfBuzz, dan render bertinta), lalu baru dipindahkan ke folder font.
Font non-Unicode/rusak otomatis dibuang.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FONT_DIR = ROOT / "assets" / "fonts"

TTF_MAGIC = (b"\x00\x01\x00\x00", b"true", b"OTTO", b"ttcf")
MIN_BYTES = 20_000

#: Rentang wajib: carakan/murda/swara/special (A984-A9B2) dan sandhangan
#: (A9B4-A9C0). Semua harus punya glyph (bukan .notdef).
REQUIRED_RANGES = ((0xA984, 0xA9B2), (0xA9B4, 0xA9C0))
TEST_TEXT = "ꦱꦱ꧀ꦠꦿꦪꦺꦴꦓꦾꦏꦂꦠ"
MIN_INK_PIXELS = 50

_BASE_SOURCES = [
    "https://notofonts.github.io/javanese/fonts/NotoSansJavanese/hinted/ttf/%s",
    "https://cdn.jsdelivr.net/gh/notofonts/notofonts.github.io/fonts/NotoSansJavanese/hinted/ttf/%s",
    "https://github.com/notofonts/notofonts.github.io/raw/main/fonts/NotoSansJavanese/hinted/ttf/%s",
]

FONTS: dict[str, list[str]] = {
    "NotoSansJavanese-Regular.ttf": [
        pattern % "NotoSansJavanese-Regular.ttf" for pattern in _BASE_SOURCES
    ]
    + [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansjavanese/NotoSansJavanese%5Bwght%5D.ttf"
    ],
    "NotoSansJavanese-Bold.ttf": [
        pattern % "NotoSansJavanese-Bold.ttf" for pattern in _BASE_SOURCES
    ],
    "NotoSansJavanese-SemiBold.ttf": [
        "https://raw.githubusercontent.com/Open-Typography-Foundation/"
        "Javanese-AksaraJawa-Fonts-Archive/main/NotoSansJavanese-600.ttf",
        "https://cdn.jsdelivr.net/gh/Open-Typography-Foundation/"
        "Javanese-AksaraJawa-Fonts-Archive@main/NotoSansJavanese-600.ttf",
    ],
    "TuladhaJejeg-Regular.ttf": [
        "https://raw.githubusercontent.com/akufadhl/Tuladha-Jejeg-OT/main/"
        "fonts/ttf/TuladhaJejegOT-Regular.ttf",
        "https://cdn.jsdelivr.net/gh/akufadhl/Tuladha-Jejeg-OT@main/"
        "fonts/ttf/TuladhaJejegOT-Regular.ttf",
    ],
}


# ---------------------------------------------------------------------------
# Validasi ketat
# ---------------------------------------------------------------------------
def validate_javanese_font(ttf_path: str | Path) -> dict:
    """Validasi font Unicode Aksara Jawa: cmap, shaping HarfBuzz, dan render.

    Mengembalikan dict dengan ``valid``, ``family``, ``glyphs``,
    ``missing_codepoints``, ``notdef_glyphs``, ``ink_pixels``, dan ``reason``.
    """
    path = Path(ttf_path)
    result: dict = {
        "font": str(path),
        "valid": False,
        "family": None,
        "glyphs": 0,
        "missing_codepoints": [],
        "notdef_glyphs": 0,
        "ink_pixels": 0,
        "reason": None,
    }

    if not path.exists():
        result["reason"] = "font tidak ditemukan"
        return result
    try:
        with path.open("rb") as handle:
            if handle.read(4) not in TTF_MAGIC:
                result["reason"] = "bukan berkas TTF/OTF yang valid"
                return result
    except OSError as exc:
        result["reason"] = "gagal membaca font: %s" % exc
        return result

    # 1) cmap harus memetakan seluruh codepoint wajib ke glyph nyata.
    try:
        import freetype

        face = freetype.Face(str(path))
        family = face.family_name
        result["family"] = (
            family.decode("utf-8", "replace") if isinstance(family, bytes) else str(family)
        )
        result["glyphs"] = face.num_glyphs
        missing = [
            codepoint
            for low, high in REQUIRED_RANGES
            for codepoint in range(low, high + 1)
            if face.get_char_index(codepoint) == 0
        ]
        result["missing_codepoints"] = ["U+%04X" % cp for cp in missing]
        if missing:
            result["reason"] = (
                "%d codepoint Aksara Jawa tidak punya glyph (font non-Unicode?)"
                % len(missing)
            )
            return result
    except Exception as exc:  # noqa: BLE001 - font korup bisa melempar apa saja
        result["reason"] = "freetype: %s" % exc
        return result

    # 2) HarfBuzz: string uji tidak boleh menjadi .notdef.
    try:
        import uharfbuzz as hb

        blob = hb.Blob.from_file_path(str(path))
        hb_font = hb.Font(hb.Face(blob))
        buffer = hb.Buffer()
        buffer.add_str(TEST_TEXT)
        buffer.guess_segment_properties()
        hb.shape(hb_font, buffer)
        glyph_ids = [info.codepoint for info in buffer.glyph_infos]
        notdef = sum(1 for glyph in glyph_ids if glyph == 0)
        result["notdef_glyphs"] = notdef
        if not glyph_ids or notdef:
            result["reason"] = "shaping menghasilkan glyph .notdef"
            return result
    except Exception as exc:  # noqa: BLE001
        result["reason"] = "uharfbuzz: %s" % exc
        return result

    # 3) Render nyata harus menghasilkan tinta.
    try:
        import numpy as np

        from aksara_jawa.render import render_image

        image = render_image(TEST_TEXT, font_size=48, font=path)
        ink = int((np.array(image.convert("L")) < 250).sum())
        result["ink_pixels"] = ink
        if ink < MIN_INK_PIXELS:
            result["reason"] = "render tidak menghasilkan tinta"
            return result
    except Exception as exc:  # noqa: BLE001
        result["reason"] = "render: %s" % exc
        return result
    finally:
        # Lepaskan handle FreeType/HarfBuzz; di drvfs/Windows handle terbuka
        # dapat menunda rename file sementara.
        try:
            from aksara_jawa.render import _font_bundle

            _font_bundle.cache_clear()
        except Exception:  # noqa: BLE001
            pass

    result["valid"] = True
    return result


# ---------------------------------------------------------------------------
# Unduh
# ---------------------------------------------------------------------------
def _download_to_temp(url: str, directory: Path) -> Path:
    request = urllib.request.Request(
        url, headers={"User-Agent": "aksara-jawa-skill/0.1 font fetcher"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = response.read()
    if len(payload) < MIN_BYTES:
        raise ValueError("berkas terlalu kecil (%d byte)" % len(payload))
    fd, name = tempfile.mkstemp(prefix=".font-", suffix=".ttf", dir=directory)
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
    return Path(name)


def _commit_font(source: Path, destination: Path) -> None:
    """Salin ke file staging tanpa handle terbuka, lalu replace atomik."""
    fd, name = tempfile.mkstemp(
        prefix=".font-final-", suffix=".ttf", dir=destination.parent
    )
    os.close(fd)
    staging = Path(name)
    try:
        shutil.copyfile(source, staging)
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)
        try:
            source.unlink()
        except OSError:
            pass


def fetch_one(name: str, destination: Path, force: bool) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not force and destination.exists():
        cached = validate_javanese_font(destination)
        if cached["valid"]:
            return {
                "font": str(destination),
                "source": "cached",
                "bytes": destination.stat().st_size,
                "ok": True,
                "validation": cached,
            }
        destination.unlink(missing_ok=True)  # font rusak/non-Unicode dibuang

    errors: list[str] = []
    for url in FONTS[name]:
        temporary: Path | None = None
        try:
            temporary = _download_to_temp(url, destination.parent)
            validation = validate_javanese_font(temporary)
            if not validation["valid"]:
                errors.append("%s: %s" % (url, validation["reason"]))
                temporary.unlink(missing_ok=True)
                continue
            _commit_font(temporary, destination)
            validation = dict(validation, font=str(destination))
            return {
                "font": str(destination),
                "source": url,
                "bytes": destination.stat().st_size,
                "ok": True,
                "validation": validation,
            }
        except Exception as exc:  # noqa: BLE001 - lanjut ke mirror berikutnya
            errors.append("%s: %s" % (url, exc))
            if temporary is not None:
                try:
                    temporary.unlink()
                except OSError:
                    pass

    return {
        "font": str(destination),
        "source": None,
        "bytes": 0,
        "ok": False,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unduh dan validasi font Unicode Aksara Jawa (OFL)."
    )
    parser.add_argument("--force", action="store_true", help="unduh ulang meski ada")
    parser.add_argument(
        "--fonts-dir",
        default=str(FONT_DIR),
        help="folder tujuan semua font (default assets/fonts)",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help="(legacy) unduh hanya NotoSansJavanese-Regular.ttf ke path ini",
    )
    args = parser.parse_args(argv)

    if args.dest:
        targets = [("NotoSansJavanese-Regular.ttf", Path(args.dest))]
    else:
        folder = Path(args.fonts_dir)
        targets = [(name, folder / name) for name in FONTS]

    results = [fetch_one(name, path, args.force) for name, path in targets]
    valid_count = sum(1 for item in results if item["ok"])
    print(
        json.dumps(
            {"fonts": results, "valid_count": valid_count},
            ensure_ascii=False,
        )
    )
    if valid_count != len(results):
        print(
            "Sebagian font gagal divalidasi/diunduh. Font non-Unicode otomatis "
            "dibuang; unduh manual dari sumber resmi bila perlu.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
