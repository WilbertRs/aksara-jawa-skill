"""Pipeline OCR Aksara Jawa modular (CPU-friendly).

Tiga tahap: pre-processing + line slicing (OpenCV), perbaikan linguistik
pasca-OCR, lalu inferensi modular (``vlm`` untuk agent vision, ``onnx`` untuk
model line-OCR Fase 4).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import sqlite3
import tempfile
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

from . import constants as C
from .disambiguate import DEFAULT_DB, disambiguate
from .engine import decode, encode
from .validator import validate

__all__ = [
    "prepare_ocr_image",
    "segment_lines",
    "repair_ocr_candidate",
    "run_ocr",
    "run_onnx_lines",
    "onnx_available",
    "install_model",
]

DEFAULT_MODEL = Path.home() / ".cache" / "aksara-jawa" / "aksara_ocr_int8.onnx"
MODEL_FILENAME = "aksara_ocr_int8.onnx"
VOCAB_FILENAME = "vocab.json"


# ---------------------------------------------------------------------------
# Utilitas gambar
# ---------------------------------------------------------------------------
def _cv():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - bergantung lingkungan
        raise ImportError(
            "OCR membutuhkan opencv-python-headless dan numpy; "
            "jalankan `pip install -e .`"
        ) from exc
    return cv2, np


def _imread(path: Path, grayscale: bool = False):
    cv2, np = _cv()
    if not path.exists():
        raise FileNotFoundError("gambar tidak ditemukan: %s" % path)
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError("file gambar kosong: %s" % path)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imdecode(data, flag)
    if image is None:
        raise ValueError("gambar tidak dapat dibaca: %s" % path)
    return image


def _imwrite(path: Path, image) -> None:
    cv2, _ = _cv()
    suffix = path.suffix or ".png"
    ok, buffer = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError("gagal meng-encode gambar: %s" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(str(path))


def _estimate_skew(gray) -> float:
    cv2, _ = _cv()
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    coordinates = cv2.findNonZero(binary)
    if coordinates is None:
        return 0.0
    angle = cv2.minAreaRect(coordinates)[-1]
    if angle > 45:
        angle -= 90
    if abs(angle) > 10:
        return 0.0
    return float(angle)


def _rotate(gray, angle: float):
    cv2, _ = _cv()
    height, width = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


# ---------------------------------------------------------------------------
# Line segmentation
# ---------------------------------------------------------------------------
def segment_lines(gray, out_dir: Path, prefix: str = "line") -> list[dict]:
    """Deteksi baris via horizontal projection; pasangan tetap satu baris."""
    cv2, np = _cv()
    height, width = gray.shape[:2]
    binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    if float(binary.mean()) > 127:
        # Teks terang di latar gelap (mis. papan nama): jadikan tinta = putih.
        binary = 255 - binary

    kernel_h = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(15, width // 40), 1)
    )
    joined = cv2.dilate(binary, kernel_h, iterations=1)
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    joined = cv2.dilate(joined, kernel_v, iterations=1)

    projection = joined.sum(axis=1) / 255.0
    threshold = max(1.0, width * 0.005)

    runs: list[tuple[int, int]] = []
    start = None
    for y, value in enumerate(projection):
        if value >= threshold and start is None:
            start = y
        elif value < threshold and start is not None:
            runs.append((start, y))
            start = None
    if start is not None:
        runs.append((start, height))

    merged: list[tuple[int, int]] = []
    for band_start, band_end in runs:
        if merged and band_start - merged[-1][1] < 4:
            merged[-1] = (merged[-1][0], band_end)
        else:
            merged.append((band_start, band_end))

    results: list[dict] = []
    for band_start, band_end in merged:
        if band_end - band_start < 4:
            continue
        y0 = max(0, band_start - 3)
        y1 = min(height, band_end + 3)
        columns = np.where(joined[y0:y1].sum(axis=0) > 0)[0]
        if columns.size:
            x0 = max(0, int(columns[0]) - 3)
            x1 = min(width, int(columns[-1]) + 4)
        else:
            x0, x1 = 0, width
        crop = gray[y0:y1, x0:x1]
        index = len(results) + 1
        path = out_dir / ("%s_%03d.png" % (prefix, index))
        _imwrite(path, crop)
        results.append(
            {
                "index": index,
                "path": str(path),
                "bbox": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
            }
        )
    return results


def prepare_ocr_image(
    image_path: str | Path,
    out_dir: str | Path | None = None,
) -> dict:
    """Bersihkan gambar dan potong menjadi baris-baris."""
    cv2, _ = _cv()
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError("gambar tidak ditemukan: %s" % path)

    output = Path(out_dir) if out_dir else Path(
        tempfile.mkdtemp(prefix="aksara-ocr-")
    )
    output.mkdir(parents=True, exist_ok=True)

    image = _imread(path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    scale = 1.0
    height, width = gray.shape[:2]
    if height < 64:
        scale = 64.0 / max(1, height)
        gray = cv2.resize(
            gray,
            (max(1, int(round(width * scale))), 64),
            interpolation=cv2.INTER_CUBIC,
        )

    angle = _estimate_skew(gray)
    if abs(angle) >= 0.5:
        gray = _rotate(gray, angle)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, 5, 50, 50)

    cleaned_path = output / "cleaned.png"
    _imwrite(cleaned_path, gray)
    lines = segment_lines(gray, output)

    return {
        "cleaned_image": str(cleaned_path),
        "line_count": len(lines),
        "lines": lines,
        "image_size": [int(gray.shape[1]), int(gray.shape[0])],
        "angle": round(angle, 2),
        "scale": round(scale, 3),
    }


# ---------------------------------------------------------------------------
# Perbaikan linguistik
# ---------------------------------------------------------------------------
_REPAIR_RANK = {
    C.CECAK_TELU: 1,
    C.CAKRA: 2,
    C.KERET: 2,
    C.PENGKAL: 2,
    C.TALING: 3.0,
    C.WULU: 3.1,
    C.SUKU: 3.1,
    C.PEPET: 3.1,
    C.TARUNG: 3.2,
    C.PANGKON: 4,
    C.WIGNYAN: 5,
    C.LAYAR: 5,
    C.CECAK: 5,
}


def _fix_sign_order(text: str) -> str:
    """Pindahkan sandhangan yang mendahului base dan urutkan ulang tanda."""
    out: list[str] = []
    held: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in C.SIGN_CHARS:
            held.append(ch)
            i += 1
            continue
        if ch in C.BASE_CHARS:
            out.append(ch)
            signs = held
            held = []
            j = i + 1
            while j < n and text[j] in C.SIGN_CHARS:
                signs.append(text[j])
                j += 1
            signs.sort(key=lambda sign: _REPAIR_RANK.get(sign, 9))
            out.extend(signs)
            i = j
            continue
        if held:
            out.extend(held)
            held = []
        out.append(ch)
        i += 1
    if held:
        out.extend(held)
    return "".join(out)


_CONFUSABLES = (
    ("ha/la", (("h", "l"), ("l", "h"))),
    ("pa/ya", (("p", "y"), ("y", "p"))),
    ("ba/nya", (("b", "ny"), ("ny", "b"))),
)

_AMBIG_RE = re.compile(r"\[AMBIG:([^\]]+)\]")
_TAG_RE = re.compile(r"\[[MSR]:[^\]]*\]")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _fold(word: str) -> str:
    return (
        word.lower()
        .replace("é", "e")
        .replace("è", "e")
        .replace("ê", "e")
    )


def _resolve_db(db_path: str | os.PathLike[str] | None) -> Path:
    if db_path is not None:
        return Path(db_path)
    if os.environ.get("AKSARA_LEXICON_DB"):
        return Path(os.environ["AKSARA_LEXICON_DB"])
    return DEFAULT_DB


@lru_cache(maxsize=4)
def _known_surfaces(db_string: str) -> frozenset[str]:
    connection = sqlite3.connect(
        Path(db_string).resolve().as_uri() + "?mode=ro", uri=True
    )
    try:
        rows = connection.execute("SELECT DISTINCT surface FROM lexicon").fetchall()
    finally:
        connection.close()
    return frozenset(row[0] for row in rows)


def _latin_words(text: str) -> list[str]:
    text = _AMBIG_RE.sub(r"\1", text)
    text = _TAG_RE.sub(" ", text)
    return _WORD_RE.findall(text)


def _homoglyph_hints(words: list[str], db_path) -> list[dict]:
    path = _resolve_db(db_path)
    if not path.exists():
        return []
    known = _known_surfaces(str(path))
    hints: list[dict] = []
    seen: set[str] = set()
    for word in words:
        if word[:1].isupper():
            continue  # nama diri/proper noun: hindari saran yang bising
        folded = _fold(word)
        if len(folded) < 3 or folded in known or folded in seen:
            continue
        for reason, table in _CONFUSABLES:
            alternatives: set[str] = set()
            for key, replacement in table:
                start = 0
                while True:
                    index = folded.find(key, start)
                    if index < 0:
                        break
                    alternatives.add(
                        folded[:index] + replacement + folded[index + len(key) :]
                    )
                    start = index + 1
            alternatives.discard(folded)
            if alternatives:
                seen.add(folded)
                hints.append(
                    {
                        "token": word,
                        "reason": reason,
                        "alternatives": sorted(alternatives)[:3],
                    }
                )
                break
    return hints


def _has_javanese(text: str) -> bool:
    return any("ꦀ" <= ch <= "꧟" for ch in text)


def repair_ocr_candidate(
    candidate: str,
    source: str = "auto",
    db_path: str | os.PathLike[str] | None = None,
) -> dict:
    """Perbaiki kandidat OCR (Latin fonetik atau Unicode Aksara Jawa)."""
    if source not in ("auto", "latin", "unicode"):
        raise ValueError("source harus 'auto', 'latin', atau 'unicode'")
    mode = source
    if mode == "auto":
        mode = "unicode" if _has_javanese(candidate) else "latin"

    if mode == "unicode":
        before = validate(candidate)
        fixed = _fix_sign_order(candidate)
        after = validate(fixed)
        latin_result = decode(fixed)
        words = _latin_words(latin_result.text)
        return {
            "source": "unicode",
            "candidate_unicode": fixed,
            "candidate_latin": latin_result.text,
            "valid": after.valid,
            "errors_before": before.errors,
            "errors_after": after.errors,
            "warnings": latin_result.warnings,
            "homoglyph_hints": _homoglyph_hints(words, db_path),
        }

    disambiguated = disambiguate(candidate, db_path=db_path)
    resolved = disambiguated["resolved_text"]
    encodable = _AMBIG_RE.sub(r"\1", resolved)
    encoded = encode(encodable)
    report = validate(encoded.text)
    words = _latin_words(resolved)
    warnings = list(encoded.warnings)
    if disambiguated["ambiguous"]:
        warnings.append(
            "AMBIG_NORMALIZED: penanda [AMBIG:...] di-encode memakai bacaan default"
        )
    return {
        "source": "latin",
        "candidate_unicode": encoded.text,
        "candidate_latin": resolved,
        "valid": report.valid,
        "errors": report.errors,
        "warnings": warnings,
        "ambiguous": disambiguated["ambiguous"],
        "needs_agent": disambiguated["needs_agent"],
        "homoglyph_hints": _homoglyph_hints(words, db_path),
    }


# ---------------------------------------------------------------------------
# ONNX (slot Fase 4)
# ---------------------------------------------------------------------------
def _model_path(model_path: str | os.PathLike[str] | None) -> Path:
    if model_path:
        return Path(model_path)
    env = os.environ.get("AKSARA_OCR_MODEL")
    if env:
        return Path(env)
    return DEFAULT_MODEL


def onnx_available(
    model_path: str | os.PathLike[str] | None = None,
    session_factory=None,
) -> bool:
    """True bila model ONNX ada dan runtime (atau mock session) tersedia."""
    model = _model_path(model_path)
    return model.exists() and (
        session_factory is not None
        or importlib.util.find_spec("onnxruntime") is not None
    )


def _find_vocab(model: Path) -> Path:
    candidates = [
        model.parent / "vocab.json",
        model.with_suffix(".vocab.json"),
        model.with_suffix(".json"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "vocab.json untuk model ONNX tidak ditemukan di %s" % model.parent
    )


def _load_vocab(path: str | Path) -> dict[int, str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return {index: str(token) for index, token in enumerate(payload)}
    if isinstance(payload, dict):
        return {int(key): str(value) for key, value in payload.items()}
    raise ValueError("vocab.json harus berupa list atau dict")


def _ctc_decode(logits, vocab: dict[int, str]) -> str:
    import numpy as np

    array = np.asarray(logits)
    array = array.reshape(-1, array.shape[-1])
    indices = array.argmax(axis=-1)
    output: list[str] = []
    previous = -1
    for raw in indices:
        index = int(raw)
        if index != previous and index != 0:
            token = vocab.get(index)
            if token:
                output.append(token)
        previous = index
    return "".join(output)


def _load_onnx_session(model: Path, session_factory=None):
    if session_factory is not None:
        return session_factory(str(model))
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "onnxruntime belum terpasang; jalankan `pip install '.[onnx]'`"
        ) from exc
    return ort.InferenceSession(
        str(model), providers=["CPUExecutionProvider"]
    )


def _preprocess_line_for_onnx(path: str | Path, target_height: int = 64):
    cv2, np = _cv()
    image = _imread(Path(path), grayscale=True)
    height, width = image.shape[:2]
    new_width = max(1, int(round(width * target_height / max(1, height))))
    interpolation = (
        cv2.INTER_AREA if height > target_height else cv2.INTER_CUBIC
    )
    resized = cv2.resize(
        image, (new_width, target_height), interpolation=interpolation
    )
    tensor = resized.astype(np.float32) / 127.5 - 1.0
    return tensor[None, None, :, :]


def run_onnx_lines(
    line_paths: list[str | Path],
    model_path: str | Path,
    session_factory=None,
    vocab: dict[int, str] | None = None,
) -> list[str]:
    """Jalankan inferensi ONNX per baris dengan antarmuka [1,1,64,W]."""
    import numpy as np

    model = Path(model_path)
    if vocab is None:
        vocab = _load_vocab(_find_vocab(model))
    session = _load_onnx_session(model, session_factory)
    input_name = session.get_inputs()[0].name

    results: list[str] = []
    for line_path in line_paths:
        tensor = _preprocess_line_for_onnx(line_path)
        outputs = session.run(None, {input_name: tensor})
        logits = np.asarray(outputs[0])
        results.append(_ctc_decode(logits, vocab))
    return results


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run_ocr(
    image_path: str | Path,
    engine: str = "auto",
    model_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    session_factory=None,
) -> dict:
    """Jalankan pipeline OCR: ONNX bila tersedia, selain itu paket VLM-guided."""
    if engine not in ("auto", "vlm", "onnx"):
        raise ValueError("engine harus 'auto', 'vlm', atau 'onnx'")

    prepared = prepare_ocr_image(image_path, out_dir=out_dir)
    model = _model_path(model_path)
    onnx_ready = model.exists() and (
        session_factory is not None
        or importlib.util.find_spec("onnxruntime") is not None
    )

    if engine == "onnx" or (engine == "auto" and onnx_ready):
        if session_factory is None and not model.exists():
            raise FileNotFoundError(
                "model ONNX tidak ditemukan di %s; sediakan --model atau "
                "set AKSARA_OCR_MODEL" % model
            )
        if not onnx_ready:
            raise ImportError(
                "onnxruntime belum terpasang; jalankan `pip install '.[onnx]'`"
            )
        line_paths = [line["path"] for line in prepared["lines"]]
        texts = run_onnx_lines(
            line_paths, model, session_factory=session_factory
        )
        lines = [
            dict(line, text=text)
            for line, text in zip(prepared["lines"], texts)
        ]
        return {
            "mode": "onnx",
            "cleaned_image": prepared["cleaned_image"],
            "line_count": prepared["line_count"],
            "lines": lines,
            "line_images": line_paths,
            "text": " ".join(texts).strip(),
            "onnx_available": True,
        }

    image_name = Path(image_path).name
    return {
        "mode": "vlm_guided",
        "cleaned_image": prepared["cleaned_image"],
        "line_count": prepared["line_count"],
        "lines": prepared["lines"],
        "line_images": [line["path"] for line in prepared["lines"]],
        "onnx_available": onnx_ready,
        "instructions": (
            "Baca setiap gambar baris dengan Vision AI, gabungkan menjadi satu "
            "kandidat Latin fonetik (atau Unicode), lalu verifikasi dengan "
            "`aksara ocr verify %s --candidate \"<teks>\" --out diff.png`."
            % image_name
        ),
        "verify_command": (
            "aksara ocr verify %s --candidate \"<teks>\" --out diff.png"
            % image_name
        ),
    }


# ---------------------------------------------------------------------------
# Installer model ONNX
# ---------------------------------------------------------------------------
def _extract_zip(archive: Path, target: Path) -> bool:
    """Ekstrak satu ``.onnx`` + ``vocab.json`` tanpa path traversal."""
    found_model = False
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if name == VOCAB_FILENAME:
                with bundle.open(info) as source, (
                    target / VOCAB_FILENAME
                ).open("wb") as destination:
                    shutil.copyfileobj(source, destination)
            elif name.lower().endswith(".onnx") and not found_model:
                with bundle.open(info) as source, (
                    target / MODEL_FILENAME
                ).open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                found_model = True
    return found_model


def _download_to(url: str, destination: Path, timeout: int = 180) -> int:
    request = urllib.request.Request(
        url, headers={"User-Agent": "aksara-jawa-skill/0.1 model installer"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    return destination.stat().st_size


def install_model(
    url: str | None = None,
    from_file: str | os.PathLike[str] | None = None,
    dest: str | os.PathLike[str] | None = None,
) -> dict:
    """Pasang ``aksara_ocr_int8.onnx`` + ``vocab.json`` ke cache lokal."""
    if (url is None) == (from_file is None):
        raise ValueError("tentukan tepat satu: url atau from_file")

    target = Path(dest) if dest else DEFAULT_MODEL.parent
    target.mkdir(parents=True, exist_ok=True)
    source = ""

    if from_file is not None:
        src = Path(from_file)
        if not src.exists():
            raise FileNotFoundError("file model tidak ditemukan: %s" % src)
        source = str(src)
        if src.suffix.lower() == ".zip":
            if not _extract_zip(src, target):
                raise ValueError("arsip zip tidak memuat file .onnx")
        elif src.suffix.lower() == ".onnx":
            shutil.copyfile(src, target / MODEL_FILENAME)
            sibling = src.with_name(VOCAB_FILENAME)
            if sibling.exists():
                shutil.copyfile(sibling, target / VOCAB_FILENAME)
        else:
            raise ValueError("from_file harus berakhiran .onnx atau .zip")
    else:
        source = str(url)
        suffix = Path(str(url).split("?")[0]).suffix.lower()
        if suffix == ".zip":
            temporary = target / ".download.zip"
            try:
                _download_to(str(url), temporary)
                if not _extract_zip(temporary, target):
                    raise ValueError("arsip zip tidak memuat file .onnx")
            finally:
                temporary.unlink(missing_ok=True)
        elif suffix == ".onnx":
            _download_to(str(url), target / MODEL_FILENAME)
        else:
            raise ValueError("url harus menunjuk ke file .onnx atau .zip")

    model = target / MODEL_FILENAME
    vocab = target / VOCAB_FILENAME
    if not model.exists() or model.stat().st_size == 0:
        raise FileNotFoundError("model ONNX tidak ditemukan di %s" % model)
    if not vocab.exists():
        raise FileNotFoundError(
            "vocab.json tidak ditemukan di %s; sertakan di arsip zip atau "
            "letakkan di samping file .onnx" % vocab
        )
    vocab_map = _load_vocab(vocab)
    if vocab_map.get(0) != "<blank>":
        raise ValueError("vocab.json index 0 harus '<blank>'")

    return {
        "model": str(model),
        "vocab": str(vocab),
        "bytes": model.stat().st_size,
        "source": source,
        "vocab_size": len(vocab_map),
    }
