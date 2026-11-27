"""Test kontrak JSON CLI (dijalankan sebagai subprocess)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "aksara_jawa.cli", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_encode_json() -> None:
    proc = run("encode", "sastra")
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["unicode"] == "ꦱꦱ꧀ꦠꦿ"
    assert payload["warnings"] == []
    assert payload["valid"] is True
    assert payload["meta"]["standard"] == "kbj"


def test_encode_tidak_meng_escape_aksara() -> None:
    proc = run("encode", "aku")
    assert "ꦲꦏꦸ" in proc.stdout
    assert "\\u" not in proc.stdout


def test_encode_opsi_murda_all() -> None:
    proc = run("encode", "[M:Yogyakarta]", "--murda", "all", "--pretty")
    payload = json.loads(proc.stdout)
    assert payload["unicode"] == "ꦪꦺꦴꦓꦾꦑꦂꦡ"
    assert "\n" in proc.stdout  # pretty


def test_encode_scriptio_continua() -> None:
    proc = run("encode", "mangan sêga")
    assert json.loads(proc.stdout)["unicode"] == "ꦩꦔꦤ꧀ꦱꦼꦒ"


def test_encode_spaced() -> None:
    proc = run("encode", "mangan sêga", "--spaced")
    payload = json.loads(proc.stdout)
    assert payload["unicode"] == "ꦩꦔꦤ꧀ ꦱꦼꦒ"
    assert payload["meta"]["spaced"] is True


def test_decode_json() -> None:
    proc = run("decode", "ꦏꦂꦪ")
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["latin"] == "karya"
    assert payload["warnings"] == []


def test_validate_json_warning() -> None:
    proc = run("validate", "ꦫꦼ")
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["valid"] is True
    assert payload["warnings"][0]["code"] == "W001"


def test_validate_invalid_tetap_exit_nol() -> None:
    proc = run("validate", "ꦏꦶꦿ")
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["valid"] is False
    assert payload["errors"][0]["code"] == "E004"


def test_macapat_json_newline_asli() -> None:
    text = "\n".join(
        [
            "aku nulis tembang pocung iki mau",
            "kanggo para kanca",
            "muga bisa dadi becik",
            "muga tansah pinaringan kanugrahan",
        ]
    )
    proc = run("macapat", "--pupuh", "pocung", "--text", text)
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["metrum_valid"] is True
    assert len(payload["metrum_report"]) == 4
    assert payload["unicode"].startswith("꧋꧆꧋")
    assert payload["unicode"].endswith("꧉꧆꧉")


def test_macapat_json_escape_newline() -> None:
    proc = run(
        "macapat",
        "--pupuh",
        "pocung",
        "--text",
        "aku nulis tembang pocung iki mau\\nkanggo para kanca\\n"
        "muga bisa dadi becik\\nmuga tansah pinaringan kanugrahan",
        "--position",
        "none",
    )
    payload = json.loads(proc.stdout)
    assert payload["metrum_valid"] is True
    assert payload["unicode"].endswith("꧉")


def test_pupuh_tidak_dikenal_exit_dua() -> None:
    proc = run("macapat", "--pupuh", "ngawur", "--text", "x")
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "ngawur" in proc.stderr


def test_tanpa_subcommand_exit_dua() -> None:
    proc = run()
    assert proc.returncode == 2


def test_disambiguate_json(lexicon_db: Path) -> None:
    proc = run(
        "disambiguate",
        "Aku tuku sega sate lan lempeng",
        "--db",
        str(lexicon_db),
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["resolved_text"] == "Aku tuku sêga saté lan [AMBIG:lempeng]"
    assert payload["ready_to_encode"] is False
    assert payload["ambiguous"][0]["token"] == "lempeng"


def test_disambiguate_db_hilang(tmp_path: Path) -> None:
    proc = run("disambiguate", "sega", "--db", str(tmp_path / "hilang.sqlite"))
    assert proc.returncode == 2
    payload = json.loads(proc.stdout)
    assert "error" in payload
    assert "build_lexicon" in payload["error"]


def test_encode_dengan_render(tmp_path: Path) -> None:
    out = tmp_path / "encode.png"
    proc = run(
        "encode",
        "Sugêng rawuh ing [M:Yogyakarta].",
        "--render",
        str(out),
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["render"]["path"] == str(out)
    assert payload["render"]["lines"] == 1
    assert out.exists()


def test_render_subcommand(tmp_path: Path) -> None:
    out = tmp_path / "render.png"
    proc = run("render", "ꦱꦱ꧀ꦠꦿ ꧑꧙꧔꧕", "--out", str(out))
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["lines"] >= 1
    assert out.exists()


def test_ocr_prep(tmp_path: Path) -> None:
    image = tmp_path / "sumber.png"
    run("render", "ꦲꦏꦸ", "--out", str(image))
    proc = run("ocr", "prep", str(image), "--out-dir", str(tmp_path / "ocr"))
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["line_count"] >= 1
    assert "onnx_available" in payload
    assert Path(payload["cleaned_image"]).exists()


def test_ocr_verify(tmp_path: Path, lexicon_db: Path) -> None:
    image = tmp_path / "sumber.png"
    out = tmp_path / "diff.png"
    run("render", "ꦲꦏꦸ", "--out", str(image))
    proc = run(
        "ocr",
        "verify",
        str(image),
        "--candidate",
        "aku",
        "--out",
        str(out),
        "--db",
        str(lexicon_db),
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["diff_image"] == str(out)
    assert payload["candidate_latin"] == "aku"
    assert payload["valid"] is True
    assert out.exists()


def test_ocr_read_vlm(tmp_path: Path) -> None:
    image = tmp_path / "sumber.png"
    run("render", "ꦲꦏꦸ", "--out", str(image))
    proc = run(
        "ocr",
        "read",
        str(image),
        "--engine",
        "vlm",
        "--out-dir",
        str(tmp_path / "ocr"),
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "vlm_guided"
    assert payload["line_images"]
