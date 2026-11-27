"""Test suite renderer PNG (HarfBuzz shaping)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aksara_jawa.render import (
    DEFAULT_FONT,
    check_shaping_support,
    render_diff,
    render_text,
    split_aksara_clusters,
)

CORPUS = [
    "ꦲꦏꦸ",
    "ꦱꦱ꧀ꦠꦿ",
    "ꦩꦔꦤ꧀ꦱꦼꦒ",
    "ꦏꦿꦺꦃ",
    "ꦲꦏꦸ ꦭꦺꦴꦫꦺꦴ꧉",
    "꧇꧑꧔꧕꧇",
    "ꦲꦏꦸ\nꦭꦺꦴꦫꦺꦴ",
]


def test_font_asset_tersedia() -> None:
    assert DEFAULT_FONT.exists()
    assert DEFAULT_FONT.stat().st_size > 20_000
    assert DEFAULT_FONT.read_bytes()[:4] in (
        b"\x00\x01\x00\x00",
        b"true",
        b"OTTO",
        b"ttcf",
    )


def test_check_shaping_support() -> None:
    support = check_shaping_support()
    assert support["ok"] is True
    assert support["engine"] in ("raqm", "uharfbuzz")
    assert support["harfbuzz"] is True
    assert support["font_exists"] is True


@pytest.mark.parametrize("text", CORPUS)
def test_cluster_join_invarian(text: str) -> None:
    assert "".join(split_aksara_clusters(text)) == text


def test_pasangan_tidak_terpisah() -> None:
    units = split_aksara_clusters("ꦱꦱ꧀ꦠꦿ")
    assert units == ["ꦱ", "ꦱ꧀ꦠꦿ"]
    for unit in units:
        assert not unit.startswith("꧀")


def test_pasangan_lintas_suku_kata() -> None:
    assert split_aksara_clusters("ꦩꦔꦤ꧀ꦱꦼꦒ") == ["ꦩ", "ꦔ", "ꦤ꧀ꦱꦼ", "ꦒ"]


def test_sandhangan_menempel_pada_base() -> None:
    assert split_aksara_clusters("ꦏꦿꦺꦃ") == ["ꦏꦿꦺꦃ"]


def test_spasi_dan_newline_unit_sendiri() -> None:
    units = split_aksara_clusters("ꦲꦏꦸ ꦭꦺꦴ\nꦫꦺꦴ")
    assert " " in units
    assert "\n" in units


def test_deret_angka_utuh() -> None:
    assert split_aksara_clusters("꧇꧑꧔꧕꧇") == ["꧇꧑꧔꧕꧇"]


def test_render_text_basic(tmp_path: Path) -> None:
    meta = render_text("ꦱꦱ꧀ꦠꦿ", tmp_path / "sastra.png")
    image = Image.open(meta["path"])
    assert image.format == "PNG"
    assert meta["width"] == image.width
    assert meta["height"] == image.height
    assert meta["lines"] == 1
    assert meta["shaping"] == "uharfbuzz"
    ink = np.array(image.convert("L"))
    assert int((ink < 250).sum()) > 0


def test_render_text_angka(tmp_path: Path) -> None:
    meta = render_text("꧇꧑꧙꧔꧕꧇", tmp_path / "angka.png")
    ink = np.array(Image.open(meta["path"]).convert("L"))
    assert int((ink < 250).sum()) > 0


def test_render_text_multibaris(tmp_path: Path) -> None:
    meta = render_text("ꦲꦏꦸ\nꦭꦺꦴꦫꦺꦴ", tmp_path / "dua.png")
    assert meta["lines"] == 2
    assert meta["height"] > meta["width"] * 0.4


def test_render_text_wrap_max_width(tmp_path: Path) -> None:
    text = "ꦱꦱ꧀ꦠꦿ ꦩꦔꦤ꧀ꦱꦼꦒ ꦭꦤ꧀ ꦱꦠꦺ ꦧꦁꦱ ꦏꦿꦩ ꦏꦽꦠ ꦏꦾꦲꦶ"
    meta = render_text(text, tmp_path / "wrap.png", font_size=40, max_width=300)
    assert meta["lines"] >= 2
    assert meta["width"] <= 300 + 60


def test_render_text_kosong(tmp_path: Path) -> None:
    meta = render_text("", tmp_path / "kosong.png")
    assert meta["width"] > 0
    assert meta["height"] > 0
    assert (tmp_path / "kosong.png").exists()


def test_render_text_warna_kustom(tmp_path: Path) -> None:
    meta = render_text(
        "ꦲꦏꦸ",
        tmp_path / "warna.png",
        bg_color="#000000",
        fg_color="#FFFFFF",
    )
    image = np.array(Image.open(meta["path"]).convert("RGB"))
    assert tuple(image[0, 0]) == (0, 0, 0)
    assert int((image > 200).sum()) > 0


def test_render_text_font_hilang(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AKSARA_FONT", str(tmp_path / "tidak-ada.ttf"))
    with pytest.raises(FileNotFoundError):
        render_text("ꦲꦏꦸ", tmp_path / "x.png")


def test_render_text_font_size_tidak_valid(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        render_text("ꦲꦏꦸ", tmp_path / "x.png", font_size=0)


def test_render_diff(tmp_path: Path) -> None:
    original = render_text("ꦱꦱ꧀ꦠꦿ", tmp_path / "asli.png")
    meta = render_diff(
        original["path"],
        "ꦱꦱ꧀ꦠꦿ",
        tmp_path / "diff.png",
        candidate_latin="sastra",
    )
    assert Path(meta["path"]).exists()
    image = Image.open(meta["path"])
    assert image.width == 900
    assert meta["height"] == image.height
    assert meta["height"] > meta["original"]["height"] + meta["candidate"]["height"]
    assert meta["candidate"]["latin"] == "sastra"
    ink = np.array(image.convert("L"))
    assert int((ink < 250).sum()) > 0


def test_render_diff_tanpa_label(tmp_path: Path) -> None:
    original = render_text("ꦲꦏꦸ", tmp_path / "asli2.png")
    meta = render_diff(original["path"], "ꦲꦏꦸ", tmp_path / "diff2.png")
    assert meta["candidate"]["latin"] == ""


def test_render_diff_gambar_hilang(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        render_diff(tmp_path / "nope.png", "ꦲꦏꦸ", tmp_path / "diff.png")
