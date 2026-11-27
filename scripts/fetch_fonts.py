#!/usr/bin/env python3
"""Unduh font Aksara Jawa open-source (OFL) secara idempoten.

Noto Serif Javanese tidak tersedia di mirror resmi; yang tersedia adalah
Noto Sans Javanese Regular dan Bold. Font pihak ketiga (Tuladha Jejeg, dll.)
bisa ditaruh manual di folder fonts dan akan dipakai oleh generator dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = ROOT / "assets" / "fonts"

_BASE_SOURCES = [
    "https://notofonts.github.io/javanese/fonts/NotoSansJavanese/hinted/ttf/%s",
    "https://cdn.jsdelivr.net/gh/notofonts/notofonts.github.io/fonts/NotoSansJavanese/hinted/ttf/%s",
    "https://github.com/notofonts/notofonts.github.io/raw/main/fonts/NotoSansJavanese/hinted/ttf/%s",
]

FONTS: dict[str, list[str]] = {
    "NotoSansJavanese-Regular.ttf": [pattern % "NotoSansJavanese-Regular.ttf" for pattern in _BASE_SOURCES]
    + [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansjavanese/NotoSansJavanese%5Bwght%5D.ttf"
    ],
    "NotoSansJavanese-Bold.ttf": [pattern % "NotoSansJavanese-Bold.ttf" for pattern in _BASE_SOURCES],
}

TTF_MAGIC = (b"\x00\x01\x00\x00", b"true", b"OTTO", b"ttcf")
MIN_BYTES = 20_000


def _valid_font(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < MIN_BYTES:
        return False
    with path.open("rb") as handle:
        return handle.read(4) in TTF_MAGIC


def _download(url: str, destination: Path) -> int:
    request = urllib.request.Request(
        url, headers={"User-Agent": "aksara-jawa-skill/0.1 font fetcher"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    if len(payload) < MIN_BYTES or payload[:4] not in TTF_MAGIC:
        raise ValueError("isi bukan file TTF yang valid (%d byte)" % len(payload))

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".font-", suffix=".ttf", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_name, destination)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return len(payload)


def fetch_one(name: str, destination: Path, force: bool) -> dict:
    if not force and _valid_font(destination):
        return {
            "font": str(destination),
            "source": "cached",
            "bytes": destination.stat().st_size,
            "ok": True,
        }
    errors: list[str] = []
    for url in FONTS[name]:
        try:
            size = _download(url, destination)
        except Exception as exc:  # noqa: BLE001 - kumpulkan semua kegagalan
            errors.append("%s: %s" % (url, exc))
            continue
        return {"font": str(destination), "source": url, "bytes": size, "ok": True}
    return {
        "font": str(destination),
        "source": None,
        "bytes": 0,
        "ok": False,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unduh font Aksara Jawa (OFL).")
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
    print(json.dumps({"fonts": results}, ensure_ascii=False, indent=None))
    if all(item["ok"] for item in results):
        return 0
    print(
        "Sebagian font gagal diunduh. Unduh manual dari "
        "https://notofonts.github.io/javanese/ lalu simpan di folder fonts.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
