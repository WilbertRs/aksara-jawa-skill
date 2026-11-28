"""Test packaging skill, generator dataset, notebook, dan installer model."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from aksara_jawa.engine import decode, encode
from aksara_jawa.ocr import install_model
from aksara_jawa.validator import validate

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "SKILL.md"
NOTEBOOK = ROOT / "training" / "train_aksara_ocr_colab.ipynb"
SYNTH = ROOT / "scripts" / "synth_gen.py"
TRAIN = ROOT / "scripts" / "train_ocr.py"

_FETCH_SPEC = importlib.util.spec_from_file_location(
    "fetch_fonts_script", ROOT / "scripts" / "fetch_fonts.py"
)
fetch_fonts = importlib.util.module_from_spec(_FETCH_SPEC)
assert _FETCH_SPEC.loader is not None
_FETCH_SPEC.loader.exec_module(fetch_fonts)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# SKILL.md
# ---------------------------------------------------------------------------
def test_skill_md_ada() -> None:
    assert SKILL.exists()
    assert SKILL.stat().st_size > 1000


def test_skill_frontmatter_valid() -> None:
    text = SKILL.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    end = text.index("\n---\n", 4)
    frontmatter = text[4:end]
    assert "name: aksara-jawa" in frontmatter
    assert "description:" in frontmatter


@pytest.mark.parametrize(
    "needle",
    [
        "aksara encode",
        "aksara decode",
        "aksara validate",
        "aksara disambiguate",
        "aksara render",
        "aksara macapat",
        "ocr prep",
        "ocr read",
        "ocr verify",
        "install-model",
    ],
)
def test_skill_menyebut_subcommand(needle: str) -> None:
    assert needle in SKILL.read_text(encoding="utf-8")


def test_skill_golden_rules() -> None:
    text = SKILL.read_text(encoding="utf-8")
    assert "JANGAN PERNAH" in text
    assert "U+A980" in text
    assert "[M:" in text
    assert "ready_to_encode" in text
    assert "ocr verify" in text


# ---------------------------------------------------------------------------
# Validasi font multi-family
# ---------------------------------------------------------------------------
def test_fetch_fonts_daftar_font() -> None:
    assert "TuladhaJejeg-Regular.ttf" in fetch_fonts.FONTS
    assert "NotoSansJavanese-SemiBold.ttf" in fetch_fonts.FONTS
    assert "NotoSansJavanese-Regular.ttf" in fetch_fonts.FONTS


def test_validate_font_valid() -> None:
    result = fetch_fonts.validate_javanese_font(
        ROOT / "assets" / "fonts" / "TuladhaJejeg-Regular.ttf"
    )
    assert result["valid"] is True
    assert result["missing_codepoints"] == []
    assert result["notdef_glyphs"] == 0
    assert result["ink_pixels"] > 0


def test_semua_font_aset_valid() -> None:
    fonts = sorted((ROOT / "assets" / "fonts").glob("*.ttf"))
    assert len(fonts) >= 3
    for font in fonts:
        result = fetch_fonts.validate_javanese_font(font)
        assert result["valid"] is True, (font.name, result["reason"])
        assert result["missing_codepoints"] == []
        assert result["ink_pixels"] >= fetch_fonts.MIN_INK_PIXELS


def test_validate_menolak_non_font(tmp_path: Path) -> None:
    bad = tmp_path / "bukan-font.ttf"
    bad.write_bytes(b"bukan font" * 3000)
    result = fetch_fonts.validate_javanese_font(bad)
    assert result["valid"] is False
    assert result["reason"]


def test_notebook_mengarah_ke_repo() -> None:
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert "https://github.com/WilbertRs/aksara-jawa-skill.git" in text
    assert "scripts/fetch_fonts.py" in text


# ---------------------------------------------------------------------------
# Generator dataset
# ---------------------------------------------------------------------------
def test_synth_menghasilkan_dataset(tmp_path: Path) -> None:
    out = tmp_path / "synth"
    proc = _run(
        "scripts/synth_gen.py",
        "--samples",
        "8",
        "--out-dir",
        str(out),
        "--seed",
        "7",
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["samples"] == 8
    assert (out / "images").is_dir()
    assert (out / "labels.tsv").exists()
    assert (out / "vocab.json").exists()


def test_synth_gambar_64px_grayscale(tmp_path: Path) -> None:
    out = tmp_path / "synth"
    assert _run(
        "scripts/synth_gen.py", "--samples", "5", "--out-dir", str(out)
    ).returncode == 0
    images = sorted((out / "images").glob("*.png"))
    assert len(images) == 5
    for path in images:
        image = Image.open(path)
        assert image.height == 64
        assert image.mode in ("L", "P")


def test_synth_gambar_tidak_kosong(tmp_path: Path) -> None:
    out = tmp_path / "synth"
    _run("scripts/synth_gen.py", "--samples", "4", "--out-dir", str(out))
    for path in (out / "images").glob("*.png"):
        assert path.stat().st_size > 100


def test_synth_labels_konsisten(tmp_path: Path) -> None:
    out = tmp_path / "synth"
    _run("scripts/synth_gen.py", "--samples", "6", "--out-dir", str(out))
    rows = [
        line.split("\t")
        for line in (out / "labels.tsv").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(rows) == 6
    for filename, aksara, latin in rows:
        assert (out / "images" / filename).exists()
        assert aksara
        assert latin
        assert validate(aksara).valid
        assert decode(aksara).text


def test_synth_vocab_blank_di_index_nol(tmp_path: Path) -> None:
    out = tmp_path / "synth"
    _run("scripts/synth_gen.py", "--samples", "4", "--out-dir", str(out))
    vocab = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
    assert vocab[0] == "<blank>"
    chars = set()
    for line in (out / "labels.tsv").read_text(encoding="utf-8").splitlines():
        if line:
            chars.update(line.split("\t")[1])
    assert chars.issubset(set(vocab))
    assert "<blank>" not in chars


def test_synth_deterministik(tmp_path: Path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    _run("scripts/synth_gen.py", "--samples", "5", "--out-dir", str(first), "--seed", "123")
    _run("scripts/synth_gen.py", "--samples", "5", "--out-dir", str(second), "--seed", "123")
    assert (first / "labels.tsv").read_text(encoding="utf-8") == (
        second / "labels.tsv"
    ).read_text(encoding="utf-8")


def test_synth_preset_sign(tmp_path: Path) -> None:
    out = tmp_path / "sign"
    proc = _run(
        "scripts/synth_gen.py",
        "--samples",
        "3",
        "--out-dir",
        str(out),
        "--preset",
        "sign",
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["presets"]["sign"] == 3
    for path in (out / "images").glob("*.png"):
        image = Image.open(path)
        assert image.height == 64


def test_synth_corpus_kustom(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("aku loro\nsastra\n", encoding="utf-8")
    out = tmp_path / "corpus_out"
    proc = _run(
        "scripts/synth_gen.py",
        "--corpus",
        str(corpus),
        "--samples",
        "4",
        "--out-dir",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    labels = (out / "labels.tsv").read_text(encoding="utf-8")
    assert "aku loro" in labels or "sastra" in labels


# ---------------------------------------------------------------------------
# Notebook Colab
# ---------------------------------------------------------------------------
def test_notebook_json_valid() -> None:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert payload["cells"]


def test_notebook_minimal_enam_code_cell() -> None:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [c for c in payload["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6


def test_notebook_semua_cell_python_valid() -> None:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in payload["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        ast.parse(source)


def test_notebook_memuat_komponen_kunci() -> None:
    text = NOTEBOOK.read_text(encoding="utf-8")
    for needle in (
        "CTCLoss",
        "quantize_dynamic",
        "run_onnx_lines",
        "dynamic_axes",
        "BiLSTM",
        "64",
    ):
        assert needle in text


# ---------------------------------------------------------------------------
# Skrip training lokal
# ---------------------------------------------------------------------------
def test_train_ocr_skrip_valid_sintaks() -> None:
    source = TRAIN.read_text(encoding="utf-8")
    ast.parse(source)
    assert "def main(" in source
    assert 'if __name__ == "__main__":' in source
    assert "persistent_workers" in source


def test_train_ocr_impor_atas_hanya_stdlib() -> None:
    allowed = {
        "__future__",
        "argparse",
        "contextlib",
        "json",
        "os",
        "random",
        "shutil",
        "sys",
        "time",
        "zipfile",
        "pathlib",
    }
    tree = ast.parse(TRAIN.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            module = (node.module or "").split(".")[0]
            assert module in allowed, node.module


def test_train_ocr_help_tanpa_torch() -> None:
    proc = _run("scripts/train_ocr.py", "--help")
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--train-dir",
        "--val-dir",
        "--epochs",
        "--batch-size",
        "--lr",
        "--out-zip",
    ):
        assert flag in proc.stdout
    assert "Traceback" not in proc.stderr


# ---------------------------------------------------------------------------
# install-model
# ---------------------------------------------------------------------------
def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    source.mkdir()
    model = source / "model.onnx"
    model.write_bytes(b"dummy-onnx-bytes")
    (source / "vocab.json").write_text(
        json.dumps(["<blank>", "ꦲ", "ꦏ"]), encoding="utf-8"
    )
    return source, model


def test_install_model_dari_onnx(tmp_path: Path) -> None:
    source, model = _fixture(tmp_path)
    target = tmp_path / "cache"
    result = install_model(from_file=model, dest=target)
    assert Path(result["model"]).exists()
    assert Path(result["vocab"]).exists()
    assert result["model"].endswith("aksara_ocr_int8.onnx")
    assert result["vocab_size"] == 3


def test_install_model_dari_zip(tmp_path: Path) -> None:
    source, model = _fixture(tmp_path)
    bundle = tmp_path / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.write(model, "nested/anything.onnx")
        archive.write(source / "vocab.json", "nested/vocab.json")
    result = install_model(from_file=bundle, dest=tmp_path / "cache_zip")
    assert Path(result["model"]).exists()
    assert Path(result["vocab"]).exists()


def test_install_model_tanpa_vocab(tmp_path: Path) -> None:
    model = tmp_path / "alone.onnx"
    model.write_bytes(b"dummy")
    with pytest.raises(FileNotFoundError):
        install_model(from_file=model, dest=tmp_path / "cache")


def test_install_model_cli(tmp_path: Path) -> None:
    source, model = _fixture(tmp_path)
    proc = _run(
        "-m",
        "aksara_jawa.cli",
        "ocr",
        "install-model",
        "--from-file",
        str(model),
        "--dest",
        str(tmp_path / "cli_cache"),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert Path(payload["model"]).exists()


def test_install_model_argumen_ganda(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        install_model(url="https://example.com/x.zip", from_file="x", dest=tmp_path)


# ---------------------------------------------------------------------------
# LICENSE & README
# ---------------------------------------------------------------------------
def test_license_mit() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "2026" in text


def test_readme_menyebut_integrasi_agen() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for needle in ("SKILL.md", "Hermes", "Claude Code", "install-model"):
        assert needle in text
