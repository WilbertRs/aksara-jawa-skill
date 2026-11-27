"""Test suite pipeline OCR modular."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aksara_jawa.engine import encode
from aksara_jawa.ocr import (
    _ctc_decode,
    _load_vocab,
    prepare_ocr_image,
    repair_ocr_candidate,
    run_ocr,
    run_onnx_lines,
)
from aksara_jawa.render import render_text


def _render(text: str, path: Path, font_size: int = 48, padding: int = 8) -> Path:
    render_text(text, path, font_size=font_size, padding=padding)
    return path


def _stack_lines(tmp_path: Path, texts: list[str], gap: int = 50) -> Path:
    images = [
        Image.open(_render(text, tmp_path / ("l%d.png" % i))).convert("RGB")
        for i, text in enumerate(texts)
    ]
    width = max(image.width for image in images)
    height = sum(image.height for image in images) + gap * (len(images) - 1)
    canvas = Image.new("RGB", (width, height), "white")
    y = 0
    for image in images:
        canvas.paste(image, (0, y))
        y += image.height + gap
    out = tmp_path / "stacked.png"
    canvas.save(out)
    return out


# ---------------------------------------------------------------------------
# Pre-processing & segmentasi
# ---------------------------------------------------------------------------
def test_prepare_dua_baris(tmp_path: Path) -> None:
    image = _stack_lines(tmp_path, ["ꦱꦱ꧀ꦠꦿ", "ꦲꦏꦸ"])
    prepared = prepare_ocr_image(image, out_dir=tmp_path / "ocr")
    assert prepared["line_count"] == 2
    assert prepared["lines"][0]["bbox"][3] > 50  # pasangan ikut baris pertama


def test_prepare_satu_baris_pasangan(tmp_path: Path) -> None:
    image = _render("ꦱꦱ꧀ꦠꦿ", tmp_path / "satu.png")
    prepared = prepare_ocr_image(image, out_dir=tmp_path / "ocr")
    assert prepared["line_count"] == 1


def test_prepare_menyimpan_berkas(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "satu.png")
    prepared = prepare_ocr_image(image, out_dir=tmp_path / "ocr")
    assert Path(prepared["cleaned_image"]).exists()
    for line in prepared["lines"]:
        assert Path(line["path"]).exists()


def test_prepare_bbox_valid(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "satu.png")
    prepared = prepare_ocr_image(image, out_dir=tmp_path / "ocr")
    width, height = prepared["image_size"]
    for line in prepared["lines"]:
        x, y, w, h = line["bbox"]
        assert w > 0 and h > 0
        assert 0 <= x and 0 <= y
        assert x + w <= width and y + h <= height


def test_prepare_upscale_gambar_kecil(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "kecil.png", font_size=12, padding=2)
    prepared = prepare_ocr_image(image, out_dir=tmp_path / "ocr")
    assert prepared["image_size"][1] >= 64
    assert prepared["scale"] > 1


def test_prepare_deskew(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ ꦭꦺꦴꦫꦺꦴ", tmp_path / "miring.png")
    rotated = Image.open(image).convert("RGB").rotate(
        4, expand=True, fillcolor="white"
    )
    rotated_path = tmp_path / "rotated.png"
    rotated.save(rotated_path)
    prepared = prepare_ocr_image(rotated_path, out_dir=tmp_path / "ocr")
    assert abs(prepared["angle"]) <= 10
    assert prepared["line_count"] >= 1


def test_prepare_gambar_hilang(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_ocr_image(tmp_path / "tidak-ada.png")


def test_prepare_teks_terang_di_latar_gelap(tmp_path: Path) -> None:
    from PIL import ImageOps

    image = _render("ꦲꦏꦸ ꦭꦺꦴꦫꦺꦴ", tmp_path / "terang.png")
    inverted = ImageOps.invert(Image.open(image).convert("L"))
    inverted.save(image)
    prepared = prepare_ocr_image(image, out_dir=tmp_path / "ocr")
    assert prepared["line_count"] >= 1


# ---------------------------------------------------------------------------
# Repair linguistik
# ---------------------------------------------------------------------------
def test_repair_latin(lexicon_db: Path) -> None:
    repaired = repair_ocr_candidate("sega pecel", db_path=lexicon_db)
    assert repaired["source"] == "latin"
    assert "ꦱꦼꦒ" in repaired["candidate_unicode"]
    assert repaired["valid"] is True
    assert repaired["needs_agent"][0]["token"] == "pecel"


def test_repair_latin_tag(lexicon_db: Path) -> None:
    repaired = repair_ocr_candidate("[M:Yogyakarta]", db_path=lexicon_db)
    assert repaired["candidate_latin"] == "[M:Yogyakarta]"
    assert "ꦓ" in repaired["candidate_unicode"]


def test_repair_taling_terbalik() -> None:
    repaired = repair_ocr_candidate("ꦺꦏ")
    assert repaired["candidate_unicode"] == "ꦏꦺ"
    assert repaired["candidate_latin"] == "ké"
    assert repaired["valid"] is True
    assert repaired["errors_before"]


def test_repair_unicode_valid() -> None:
    repaired = repair_ocr_candidate("ꦱꦱ꧀ꦠꦿ")
    assert repaired["candidate_unicode"] == "ꦱꦱ꧀ꦠꦿ"
    assert repaired["candidate_latin"] == "sastra"
    assert repaired["valid"] is True
    assert repaired["errors_before"] == []


def test_repair_urutan_wyanjana() -> None:
    repaired = repair_ocr_candidate("ꦏꦶꦿ")
    assert repaired["candidate_unicode"] == "ꦏꦿꦶ"
    assert repaired["valid"] is True


def test_repair_hints_ha_la(lexicon_db: Path) -> None:
    repaired = repair_ocr_candidate("ꦭꦶꦭ", db_path=lexicon_db)
    assert repaired["candidate_latin"] == "lila"
    hint = repaired["homoglyph_hints"][0]
    assert hint["reason"] == "ha/la"
    assert "hila" in hint["alternatives"]


def test_repair_hints_pa_ya(lexicon_db: Path) -> None:
    repaired = repair_ocr_candidate("ꦥꦥ", db_path=lexicon_db)
    hint = repaired["homoglyph_hints"][0]
    assert hint["reason"] == "pa/ya"
    assert "yapa" in hint["alternatives"]


def test_repair_hints_ba_nya(lexicon_db: Path) -> None:
    repaired = repair_ocr_candidate("ꦧꦧ", db_path=lexicon_db)
    hint = repaired["homoglyph_hints"][0]
    assert hint["reason"] == "ba/nya"
    assert "nyaba" in hint["alternatives"]


def test_repair_kata_dikenal_tanpa_hint(lexicon_db: Path) -> None:
    repaired = repair_ocr_candidate("ꦭꦫ", db_path=lexicon_db)
    assert repaired["candidate_latin"] == "lara"
    assert repaired["homoglyph_hints"] == []


def test_repair_struktur_latin(lexicon_db: Path) -> None:
    repaired = repair_ocr_candidate("sega", db_path=lexicon_db)
    assert set(repaired) >= {
        "source",
        "candidate_unicode",
        "candidate_latin",
        "valid",
        "warnings",
        "homoglyph_hints",
    }


def test_repair_struktur_unicode() -> None:
    repaired = repair_ocr_candidate("ꦲꦏꦸ")
    assert set(repaired) >= {
        "source",
        "candidate_unicode",
        "candidate_latin",
        "valid",
        "errors_before",
        "errors_after",
        "homoglyph_hints",
    }


def test_repair_source_tidak_valid() -> None:
    with pytest.raises(ValueError):
        repair_ocr_candidate("aku", source="ngawur")


# ---------------------------------------------------------------------------
# ONNX slot
# ---------------------------------------------------------------------------
class FakeSession:
    def __init__(self, logits: np.ndarray) -> None:
        self.logits = np.asarray(logits, dtype=np.float32)
        self.feed = None

    def get_inputs(self):
        class Input:
            name = "input"

        return [Input()]

    def run(self, output_names, feed):
        self.feed = feed
        return [self.logits]


def _dummy_model(tmp_path: Path, vocab: list[str] | None = None) -> Path:
    model = tmp_path / "dummy.onnx"
    model.write_bytes(b"not-a-real-model")
    (tmp_path / "vocab.json").write_text(
        json.dumps(vocab or ["<blank>", "ꦲ", "ꦏ"]), encoding="utf-8"
    )
    return model


def _logits(indices: list[int], size: int = 3) -> np.ndarray:
    logits = np.zeros((1, len(indices), size), dtype=np.float32)
    for step, index in enumerate(indices):
        logits[0, step, index] = 1.0
    return logits


def test_ctc_decode_collapse_dan_blank() -> None:
    vocab = {0: "<blank>", 1: "ꦲ", 2: "ꦏ"}
    assert _ctc_decode(_logits([0, 1, 1, 2, 2, 0])[0], vocab) == "ꦲꦏ"
    assert _ctc_decode(_logits([0, 1, 0, 1])[0], vocab) == "ꦲꦲ"


def test_load_vocab_list(tmp_path: Path) -> None:
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(["<blank>", "ꦲ"]), encoding="utf-8")
    assert _load_vocab(path) == {0: "<blank>", 1: "ꦲ"}


def test_load_vocab_dict(tmp_path: Path) -> None:
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"0": "<blank>", "1": "ꦏ"}), encoding="utf-8")
    assert _load_vocab(path) == {0: "<blank>", 1: "ꦏ"}


def test_run_onnx_lines_dengan_session_palsu(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "baris.png")
    model = _dummy_model(tmp_path)
    session = FakeSession(_logits([0, 1, 1, 2]))
    texts = run_onnx_lines(
        [image], model, session_factory=lambda _path: session
    )
    assert texts == ["ꦲꦏ"]
    tensor = session.feed["input"]
    assert tensor.shape[0] == 1 and tensor.shape[1] == 1
    assert tensor.shape[2] == 64


def test_run_ocr_onnx_end_to_end(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "baris.png")
    model = _dummy_model(tmp_path)
    result = run_ocr(
        image,
        engine="onnx",
        model_path=model,
        out_dir=tmp_path / "ocr",
        session_factory=lambda _path: FakeSession(_logits([0, 1, 1, 2])),
    )
    assert result["mode"] == "onnx"
    assert result["text"] == "ꦲꦏ"
    assert result["line_count"] == 1
    assert result["onnx_available"] is True


def test_run_ocr_onnx_tanpa_model(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "baris.png")
    with pytest.raises(FileNotFoundError):
        run_ocr(
            image,
            engine="onnx",
            model_path=tmp_path / "hilang.onnx",
            out_dir=tmp_path / "ocr",
        )


def test_run_ocr_auto_tanpa_onnx(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "baris.png")
    result = run_ocr(
        image,
        engine="auto",
        model_path=tmp_path / "hilang.onnx",
        out_dir=tmp_path / "ocr",
    )
    assert result["mode"] == "vlm_guided"
    assert result["onnx_available"] is False
    assert result["line_images"]
    assert "verify" in result["verify_command"]


def test_run_ocr_vlm_payload(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "baris.png")
    result = run_ocr(image, engine="vlm", out_dir=tmp_path / "ocr")
    assert result["mode"] == "vlm_guided"
    assert result["line_count"] == 1
    assert result["instructions"]
    assert set(result["lines"][0]) >= {"index", "path", "bbox"}


def test_run_ocr_engine_tidak_valid(tmp_path: Path) -> None:
    image = _render("ꦲꦏꦸ", tmp_path / "baris.png")
    with pytest.raises(ValueError):
        run_ocr(image, engine="ngawur")
