#!/usr/bin/env python3
"""Generator dataset OCR sintetis untuk Aksara Jawa.

Merender teks dengan engine/renderer proyek sendiri, lalu menerapkan augmentasi
realistis (clean, sign, paper, handwriting_sim) dan menulis dataset siap latih:
images/000001.png (grayscale 64 px), labels.tsv, dan vocab.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from aksara_jawa import constants as C  # noqa: E402
from aksara_jawa.engine import decode, encode  # noqa: E402
from aksara_jawa.render import DEFAULT_FONT, render_image  # noqa: E402

DEFAULT_LEXICON = ROOT / "data" / "seed_lexicon.tsv"
DEFAULT_FONTS_DIR = ROOT / "assets" / "fonts"
PRESETS = ("clean", "sign", "paper", "handwriting_sim")

NAMES = [
    "Yogyakarta",
    "Malioboro",
    "Surakarta",
    "Semarang",
    "Boyolali",
    "Klaten",
    "Magelang",
    "Bantul",
]
SWARA_WORDS = ["Agustus", "Indonesia", "Eropa", "Amerika", "Ubud"]

_ALLOWED = re.compile(r"[^A-Za-z0-9éèê\s.,\[\]:MSR]")


# ---------------------------------------------------------------------------
# Korpus
# ---------------------------------------------------------------------------
def load_phonetic_words(path: Path) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) < 2 or cells[0].lower() == "surface":
            continue
        word = cells[1].strip()
        if word and word not in seen:
            seen.add(word)
            words.append(word)
    return sorted(words)


def sanitize_latin(text: str) -> str:
    if any("ꦀ" <= ch <= "꧟" for ch in text):
        text = decode(text).text
    text = _ALLOWED.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_corpus(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = sanitize_latin(raw)
        if not text:
            continue
        text = " ".join(text.split()[:12])
        if encode(text).text:
            lines.append(text)
    if not lines:
        raise ValueError("korpus tidak menghasilkan baris yang dapat di-encode")
    return lines


def generate_sentence(rng: random.Random, words: list[str]) -> str:
    parts: list[str] = []
    for _ in range(rng.randint(2, 6)):
        roll = rng.random()
        if roll < 0.12:
            parts.append(str(rng.randint(1, 9999)))
        elif roll < 0.22:
            parts.append("[M:%s]" % rng.choice(NAMES))
        elif roll < 0.30:
            parts.append("[S:%s]" % rng.choice(SWARA_WORDS))
        else:
            parts.append(rng.choice(words))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Augmentasi
# ---------------------------------------------------------------------------
def _pad(image, value: int, amount: int | None = None, rng=None):
    if amount is None:
        amount = rng.randint(2, 10) if rng else 6
    return cv2.copyMakeBorder(
        image, amount, amount, amount, amount, cv2.BORDER_CONSTANT, value=value
    )


def _rotate_bound(image, angle: float, border: int = 255):
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(height * sin + width * cos)
    new_h = int(height * cos + width * sin)
    matrix[0, 2] += new_w / 2 - center[0]
    matrix[1, 2] += new_h / 2 - center[1]
    return cv2.warpAffine(
        image, matrix, (new_w, new_h), borderValue=border
    )


def augment_clean(gray, rng: random.Random):
    image = _pad(gray, 255, rng=rng)
    alpha = rng.uniform(0.85, 1.05)
    beta = rng.randint(-8, 8)
    return np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(
        np.uint8
    )


def augment_sign(gray, rng: random.Random):
    np_rng = np.random.default_rng(rng.randrange(1 << 32))
    mask = 255 - gray
    background = rng.choice([45, 60, 80, 100])
    foreground = rng.randint(225, 255)
    image = background + (
        mask.astype(np.float32) / 255.0 * (foreground - background)
    )
    height = image.shape[0]
    gradient = np.linspace(rng.uniform(0.75, 0.9), 1.0, height)[:, None]
    image = image * gradient
    image = np.clip(image + np_rng.normal(0, 3, image.shape), 0, 255).astype(
        np.uint8
    )

    height, width = image.shape[:2]
    delta = rng.uniform(0.02, 0.05)
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    target = source + np.float32(
        [
            [rng.uniform(-delta, delta) * width, rng.uniform(-delta, delta) * height]
            for _ in range(4)
        ]
    )
    matrix = cv2.getPerspectiveTransform(source, target)
    image = cv2.warpPerspective(
        image, matrix, (width, height), borderValue=int(background)
    )
    return _pad(image, int(background), rng=rng)


def augment_paper(gray, rng: random.Random):
    np_rng = np.random.default_rng(rng.randrange(1 << 32))
    height, width = gray.shape[:2]
    base = rng.uniform(238, 252)
    noise = np_rng.normal(0, rng.uniform(3, 6), (height, width))
    low = cv2.GaussianBlur(
        np_rng.normal(0, 1, (height, width)).astype(np.float32),
        (0, 0),
        sigmaX=rng.uniform(8, 15),
    )
    paper = base + noise + low * 8.0
    mask = (255 - gray).astype(np.float32) / 255.0
    ink = rng.uniform(0.65, 0.9)
    image = paper - mask * 255.0 * ink
    image = np.clip(image, 0, 255).astype(np.uint8)

    if rng.random() < 0.8:
        step = rng.randint(24, 40)
        color = rng.randint(190, 225)
        for y in range(step, height, step):
            cv2.line(image, (0, y), (width, y), color, 1)

    image = np.clip(
        255 - (255 - image.astype(np.float32)) * rng.uniform(0.75, 0.95),
        0,
        255,
    ).astype(np.uint8)
    if rng.random() < 0.6:
        image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.4, 1.0))
    return _rotate_bound(image, rng.uniform(-3, 3), border=255)


def augment_handwriting(gray, rng: random.Random):
    np_rng = np.random.default_rng(rng.randrange(1 << 32))
    mask = 255 - gray
    kernel = np.ones((2, 2), np.uint8)
    if rng.random() < 0.5:
        mask = cv2.dilate(mask, kernel, iterations=1)
    else:
        mask = cv2.erode(mask, kernel, iterations=1)

    height, width = mask.shape[:2]
    small_w = max(2, width // 16)
    small_h = max(2, height // 16)
    dx = cv2.resize(
        np_rng.normal(0, 1, (small_h, small_w)).astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    dy = cv2.resize(
        np_rng.normal(0, 1, (small_h, small_w)).astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    sigma = rng.uniform(4, 8)
    dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=sigma) * rng.uniform(2, 5)
    dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=sigma) * rng.uniform(2, 5)

    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    map_x = (grid_x + dx).astype(np.float32)
    map_y = (grid_y + dy).astype(np.float32)
    mask = cv2.remap(
        mask,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    image = 255 - mask

    shear = rng.uniform(-0.2, 0.2)
    matrix = np.float32([[1, shear, 0], [0, 1, 0]])
    image = cv2.warpAffine(image, matrix, (width, height), borderValue=255)
    image = _rotate_bound(image, rng.uniform(-2, 2), border=255)
    image = np.clip(
        image.astype(np.float32) * rng.uniform(0.85, 1.0) + rng.uniform(0, 10),
        0,
        255,
    ).astype(np.uint8)
    return image


AUGMENTORS = {
    "clean": augment_clean,
    "sign": augment_sign,
    "paper": augment_paper,
    "handwriting_sim": augment_handwriting,
}


def augment_line_image(gray, preset: str, rng: random.Random):
    if preset not in AUGMENTORS:
        raise ValueError("preset tidak dikenal: %r" % preset)
    image = AUGMENTORS[preset](gray, rng)
    if int(image.max()) - int(image.min()) < 25:
        image = augment_clean(gray, rng)
    return image


def finalize_line(image, target_height: int = 64):
    height, width = image.shape[:2]
    border = int(np.median(np.concatenate([image[0], image[-1]])))
    image = cv2.copyMakeBorder(
        image, 2, 2, 4, 4, cv2.BORDER_CONSTANT, value=border
    )
    height, width = image.shape[:2]
    scale = target_height / float(max(1, height))
    new_width = max(8, int(round(width * scale)))
    new_width = min(new_width, 2000)
    return cv2.resize(
        image, (new_width, target_height), interpolation=cv2.INTER_AREA
    )


# ---------------------------------------------------------------------------
# Vocab & output
# ---------------------------------------------------------------------------
def base_vocab_chars() -> set[str]:
    chars: set[str] = set()
    for table in (C.CARAKAN, C.MURDA, C.SWARA, C.REKAN_BASES):
        chars.update(table.values())
    chars.update(
        {
            C.PA_CEREK,
            C.NGA_LELET,
            C.CECAK_TELU,
            C.PANGKON,
            C.CAKRA,
            C.KERET,
            C.PENGKAL,
            C.WIGNYAN,
            C.LAYAR,
            C.CECAK,
            C.PADA_LINGSA,
            C.PADA_LUNGSI,
            C.PADA_PANGKAT,
            C.PADA_ADEG_ADEG,
            C.PADA_WINDU,
        }
    )
    for sign in C.VOWEL_SIGNS.values():
        chars.update(sign)
    chars.update(C.DIGITS)
    return chars


def _write_png(path: Path, image) -> None:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("gagal meng-encode PNG: %s" % path)
    buffer.tofile(str(path))


def find_fonts(fonts_dir: Path) -> list[Path]:
    fonts = sorted(fonts_dir.glob("*.ttf")) if fonts_dir.exists() else []
    if not fonts and DEFAULT_FONT.exists():
        fonts = [DEFAULT_FONT]
    if not fonts:
        raise FileNotFoundError(
            "tidak ada font .ttf di %s; jalankan scripts/fetch_fonts.py" % fonts_dir
        )
    return fonts


def generate_dataset(
    out_dir: Path,
    samples: int,
    seed: int,
    *,
    corpus: list[str] | None = None,
    words: list[str] | None = None,
    fonts: list[Path] | None = None,
    preset: str = "mixed",
) -> dict:
    if samples <= 0:
        raise ValueError("samples harus > 0")
    if preset != "mixed" and preset not in PRESETS:
        raise ValueError("preset harus salah satu dari: mixed, " + ", ".join(PRESETS))

    fonts = fonts or find_fonts(DEFAULT_FONTS_DIR)
    words = words or load_phonetic_words(DEFAULT_LEXICON)
    if not words:
        raise ValueError("lexicon tidak menghasilkan kata")

    rng = random.Random(seed)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    vocab_chars = base_vocab_chars()
    rows: list[tuple[str, str, str]] = []
    used_presets: dict[str, int] = {name: 0 for name in PRESETS}

    for index in range(1, samples + 1):
        if corpus:
            text = rng.choice(corpus)
        else:
            text = generate_sentence(rng, words)
        aksara = encode(text).text
        if not aksara:
            continue

        chosen = preset if preset != "mixed" else rng.choice(PRESETS)
        used_presets[chosen] += 1
        font = fonts[rng.randrange(len(fonts))]
        rendered = render_image(
            aksara,
            font_size=rng.randint(40, 72),
            padding=rng.randint(4, 16),
            max_width=4000,
            font=font,
        )
        gray = np.array(rendered.convert("L"))
        augmented = augment_line_image(gray, chosen, rng)
        line = finalize_line(augmented)

        filename = "%06d.png" % index
        _write_png(images_dir / filename, line)
        rows.append((filename, aksara, text))
        vocab_chars.update(aksara)

        if index % 1000 == 0:
            print("generated %d/%d" % (index, samples), file=sys.stderr)

    labels_path = out_dir / "labels.tsv"
    with labels_path.open("w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write("\t".join(row) + "\n")

    vocab = ["<blank>"] + sorted(vocab_chars)
    vocab_path = out_dir / "vocab.json"
    vocab_path.write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "out_dir": str(out_dir),
        "samples": len(rows),
        "images_dir": str(images_dir),
        "labels": str(labels_path),
        "vocab": str(vocab_path),
        "vocab_size": len(vocab),
        "presets": used_presets,
        "fonts": [font.name for font in fonts],
        "seed": seed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Buat dataset OCR Aksara Jawa sintetis."
    )
    parser.add_argument("--corpus", default=None, metavar="PATH")
    parser.add_argument("--out-dir", required=True, metavar="DIR")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fonts-dir", default=str(DEFAULT_FONTS_DIR), metavar="DIR"
    )
    parser.add_argument(
        "--preset",
        choices=["mixed", *PRESETS],
        default="mixed",
    )
    args = parser.parse_args(argv)

    corpus = prepare_corpus(Path(args.corpus)) if args.corpus else None
    fonts = find_fonts(Path(args.fonts_dir))
    summary = generate_dataset(
        Path(args.out_dir),
        args.samples,
        args.seed,
        corpus=corpus,
        fonts=fonts,
        preset=args.preset,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
