"""Renderer PNG Aksara Jawa dengan complex text shaping.

Shaping memakai HarfBuzz (``uharfbuzz``) + FreeType (``freetype-py``), yaitu
mesin yang sama yang dipakai libraqm di balik Pillow. Bila build Pillow di
sistem memiliki Raqm aktif, ``check_shaping_support()["raqm"]`` bernilai True;
renderer tetap memakai jalur HarfBuzz yang deterministik.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

from . import constants as C

__all__ = [
    "DEFAULT_FONT",
    "check_shaping_support",
    "split_aksara_clusters",
    "render_image",
    "render_text",
    "render_diff",
    "font_path",
]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FONT = ROOT / "assets" / "fonts" / "NotoSansJavanese-Regular.ttf"


def font_path() -> Path:
    return Path(os.environ.get("AKSARA_FONT", str(DEFAULT_FONT)))


def _require_shaping() -> None:
    try:
        import freetype  # noqa: F401
        import uharfbuzz  # noqa: F401
    except ImportError as exc:  # pragma: no cover - bergantung lingkungan
        raise ImportError(
            "renderer membutuhkan uharfbuzz dan freetype-py; "
            "jalankan `pip install -e .`"
        ) from exc


def check_shaping_support() -> dict:
    """Laporkan ketersediaan Pillow/Raqm, HarfBuzz, FreeType, dan font."""
    result: dict = {
        "ok": False,
        "engine": None,
        "raqm": False,
        "raqm_version": None,
        "harfbuzz": False,
        "harfbuzz_version": None,
        "freetype": None,
        "pillow": None,
        "font": str(font_path()),
        "font_exists": font_path().exists(),
        "error": None,
    }
    try:
        import PIL
        from PIL import features

        result["pillow"] = PIL.__version__
        result["raqm"] = bool(features.check("raqm"))
        result["raqm_version"] = features.version("raqm")
    except Exception as exc:  # noqa: BLE001
        result["error"] = "Pillow: %s" % exc

    try:
        import uharfbuzz as hb

        result["harfbuzz"] = True
        result["harfbuzz_version"] = hb.version_string()
    except Exception as exc:  # noqa: BLE001
        result["error"] = (result["error"] or "") + " uharfbuzz: %s" % exc

    try:
        import freetype

        result["freetype"] = ".".join(str(part) for part in freetype.version())
    except Exception as exc:  # noqa: BLE001
        result["error"] = (result["error"] or "") + " freetype-py: %s" % exc

    if result["harfbuzz"] and result["freetype"]:
        result["engine"] = "uharfbuzz"
    elif result["raqm"]:
        result["engine"] = "raqm"
    result["ok"] = bool(
        result["font_exists"] and result["engine"] is not None
    )
    return result


# ---------------------------------------------------------------------------
# Klaster
# ---------------------------------------------------------------------------
def split_aksara_clusters(text: str) -> list[str]:
    """Pecah teks menjadi unit klaster yang tidak boleh terpotong saat wrap.

    Unit = aksara dasar + cecak telu/wyanjana/sandhangan/panyigeg, dan seluruh
    rantai ``꧀`` + aksara berikutnya (pasangan) ikut dalam unit yang sama.
    """
    units: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in C.DIGITS or ch == C.PADA_PANGKAT:
            j = i
            while j < n and (text[j] in C.DIGITS or text[j] == C.PADA_PANGKAT):
                j += 1
            units.append(text[i:j])
            i = j
            continue
        if ch in C.BASE_CHARS:
            j = i + 1
            while j < n and text[j] in C.SIGN_CHARS:
                j += 1
            while j < n and text[j - 1] == C.PANGKON and text[j] in C.BASE_CHARS:
                j += 1
                while j < n and text[j] in C.SIGN_CHARS:
                    j += 1
            units.append(text[i:j])
            i = j
            continue
        units.append(ch)
        i += 1
    return units


def _wrap(text: str, max_width: float, measure) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        current = ""
        current_width = 0.0
        for cluster in split_aksara_clusters(paragraph):
            if cluster.isspace():
                if current and not current.endswith(" "):
                    current += cluster
                    current_width += measure(cluster)
                continue
            width = measure(cluster)
            if current.strip() and current_width + width > max_width:
                lines.append(current.rstrip())
                current = ""
                current_width = 0.0
            current += cluster
            current_width += width
        lines.append(current.rstrip())
    return lines or [""]


# ---------------------------------------------------------------------------
# Shaping HarfBuzz + raster FreeType
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _font_bundle(font_file: str, size: int):
    import freetype
    import uharfbuzz as hb

    blob = hb.Blob.from_file_path(font_file)
    face = hb.Face(blob)
    font = hb.Font(face)
    font.scale = (size * 64, size * 64)
    ft_face = freetype.Face(font_file)
    ft_face.set_pixel_sizes(0, size)
    return blob, face, font, ft_face


def _shape_run(text: str, font_file: str, size: int):
    import uharfbuzz as hb

    if not text:
        return []
    _, _, font, _ = _font_bundle(font_file, size)
    buffer = hb.Buffer()
    buffer.add_str(text)
    buffer.guess_segment_properties()
    hb.shape(font, buffer)
    return [
        (info.codepoint, pos.x_offset, pos.y_offset, pos.x_advance)
        for info, pos in zip(buffer.glyph_infos, buffer.glyph_positions)
    ]


def _advance(text: str, font_file: str, size: int) -> float:
    return sum(run[3] for run in _shape_run(text, font_file, size)) / 64.0


def _render_line_mask(text: str, font_file: str, size: int):
    """Render satu baris -> (mask uint8, bbox relatif baseline, advance px)."""
    import freetype
    import numpy as np

    _, _, _, ft_face = _font_bundle(font_file, size)
    runs = _shape_run(text, font_file, size)

    pen = 0
    placed = []
    min_x = min_y = 1e18
    max_x = max_y = -1e18
    for gid, x_offset, y_offset, x_advance in runs:
        ft_face.load_glyph(
            gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_NORMAL
        )
        slot = ft_face.glyph
        bitmap = slot.bitmap
        x = pen + x_offset + slot.bitmap_left * 64
        y = y_offset - slot.bitmap_top * 64
        if bitmap.rows and bitmap.width:
            pitch = bitmap.pitch
            rows = np.frombuffer(
                bytes(bitmap.buffer), dtype=np.uint8
            ).reshape(bitmap.rows, abs(pitch))[:, : bitmap.width].copy()
            if pitch < 0:
                rows = rows[::-1]
            placed.append((x, y, rows))
            min_x = min(min_x, x)
            max_x = max(max_x, x + bitmap.width * 64)
            min_y = min(min_y, y)
            max_y = max(max_y, y + bitmap.rows * 64)
        pen += x_advance

    advance = pen / 64.0
    if not placed:
        return None, (0.0, 0.0, 0.0, 0.0), advance

    width = int(math.ceil((max_x - min_x) / 64.0)) + 2
    height = int(math.ceil((max_y - min_y) / 64.0)) + 2
    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, rows in placed:
        px = int(round((x - min_x) / 64.0)) + 1
        py = int(round((y - min_y) / 64.0)) + 1
        region = mask[py : py + rows.shape[0], px : px + rows.shape[1]]
        np.maximum(region, rows[: region.shape[0], : region.shape[1]], out=region)

    bbox = (min_x / 64.0, min_y / 64.0, max_x / 64.0, max_y / 64.0)
    return mask, bbox, advance


# ---------------------------------------------------------------------------
# Komposisi
# ---------------------------------------------------------------------------
def _rgb(color: str) -> tuple[int, int, int]:
    from PIL import ImageColor

    return ImageColor.getrgb(color)[:3]


def _render_image(
    aksara_text: str,
    *,
    font_size: int,
    padding: int,
    bg_color: str,
    fg_color: str,
    max_width: int,
    line_spacing: float,
    font_file: str | None = None,
):
    import numpy as np
    from PIL import Image

    font_file = font_file or str(font_path())
    available = max(1.0, max_width - 2 * padding)
    lines = _wrap(
        aksara_text, available, lambda chunk: _advance(chunk, font_file, font_size)
    )

    masks = []
    bboxes = []
    for line in lines:
        mask, bbox, _ = _render_line_mask(line, font_file, font_size)
        masks.append(mask)
        bboxes.append(bbox)

    tops = [bbox[1] for bbox in bboxes if bbox[2] > bbox[0]]
    bottoms = [bbox[3] for bbox in bboxes if bbox[2] > bbox[0]]
    min_top = min(tops) if tops else 0.0
    span = max(1.0, (max(bottoms) - min_top) if bottoms else float(font_size))
    line_height = max(
        int(round(font_size * line_spacing)), int(math.ceil(span)) + 4
    )

    widths = [m.shape[1] for m in masks if m is not None]
    max_line_width = max(widths) if widths else 0
    width = max(2 * padding + max_line_width, 1)
    height = max(
        int(round(2 * padding + (len(masks) - 1) * line_height + span)), 1
    )

    bg = np.array(_rgb(bg_color), dtype=np.float32)
    fg = np.array(_rgb(fg_color), dtype=np.float32)
    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:, :] = bg

    for index, (mask, bbox) in enumerate(zip(masks, bboxes)):
        if mask is None:
            continue
        baseline = padding - min_top + index * line_height
        top = int(round(baseline + bbox[1])) - 1
        left = padding - 1
        y0 = max(0, top)
        y1 = min(height, top + mask.shape[0])
        x0 = max(0, left)
        x1 = min(width, left + mask.shape[1])
        if y1 <= y0 or x1 <= x0:
            continue
        alpha = (
            mask[y0 - top : y1 - top, x0 - left : x1 - left].astype(np.float32)
            / 255.0
        )
        alpha = alpha[..., None]
        region = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = region * (1.0 - alpha) + fg * alpha

    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    return image, len(lines)


def render_image(
    aksara_text: str,
    *,
    font_size: int = 48,
    padding: int = 24,
    bg_color: str = "#FFFFFF",
    fg_color: str = "#111111",
    max_width: int = 1200,
    line_spacing: float = 1.45,
    font: str | Path | None = None,
):
    """Render teks menjadi ``PIL.Image`` tanpa menulis file (untuk dataset)."""
    font_file = Path(font) if font else font_path()
    if not font_file.exists():
        raise FileNotFoundError(
            "font tidak ditemukan di %s; jalankan `python scripts/fetch_fonts.py`"
            % font_file
        )
    _require_shaping()
    if font_size <= 0:
        raise ValueError("font_size harus > 0")
    image, _ = _render_image(
        aksara_text,
        font_size=font_size,
        padding=padding,
        bg_color=bg_color,
        fg_color=fg_color,
        max_width=max_width,
        line_spacing=line_spacing,
        font_file=str(font_file),
    )
    return image


def render_text(
    aksara_text: str,
    output_path: str | Path,
    font_size: int = 48,
    padding: int = 24,
    bg_color: str = "#FFFFFF",
    fg_color: str = "#111111",
    max_width: int = 1200,
    line_spacing: float = 1.45,
    font: str | Path | None = None,
) -> dict:
    """Render teks Aksara Jawa ke PNG dengan shaping HarfBuzz."""
    font_file = Path(font) if font else font_path()
    if not font_file.exists():
        raise FileNotFoundError(
            "font tidak ditemukan di %s; jalankan `python scripts/fetch_fonts.py`"
            % font_file
        )
    _require_shaping()
    if font_size <= 0:
        raise ValueError("font_size harus > 0")

    image, line_count = _render_image(
        aksara_text,
        font_size=font_size,
        padding=padding,
        bg_color=bg_color,
        fg_color=fg_color,
        max_width=max_width,
        line_spacing=line_spacing,
        font_file=str(font_file),
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, format="PNG")
    return {
        "path": str(out),
        "width": image.width,
        "height": image.height,
        "lines": line_count,
        "font": str(font_file),
        "font_size": font_size,
        "shaping": "uharfbuzz",
    }


def _label_font(size: int = 16):
    from PIL import ImageFont

    for candidate in (
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def render_diff(
    original_image: str | Path,
    candidate_aksara: str,
    output_path: str | Path,
    candidate_latin: str = "",
    canvas_width: int = 900,
) -> dict:
    """Buat gambar perbandingan vertikal: asli di atas, tebakan di bawah."""
    from PIL import Image, ImageDraw

    origin = Path(original_image)
    if not origin.exists():
        raise FileNotFoundError("gambar asli tidak ditemukan: %s" % origin)
    if canvas_width < 100:
        raise ValueError("canvas_width minimal 100")

    original = Image.open(origin).convert("RGB")
    ratio = canvas_width / original.width
    resized = original.resize(
        (canvas_width, max(1, int(round(original.height * ratio)))),
        Image.LANCZOS,
    )

    font_size = max(24, min(96, resized.height // 3))
    margin = 12
    candidate_image, candidate_lines = _render_image(
        candidate_aksara,
        font_size=font_size,
        padding=16,
        bg_color="#FFFFFF",
        fg_color="#111111",
        max_width=canvas_width - 2 * margin,
        line_spacing=1.45,
    )

    header = 34
    separator = 4
    candidate_panel_height = max(resized.height, candidate_image.height, 120)
    total_height = (
        margin
        + header
        + resized.height
        + separator
        + header
        + candidate_panel_height
        + margin
    )

    canvas = Image.new("RGB", (canvas_width, total_height), "white")
    draw = ImageDraw.Draw(canvas)
    label_font = _label_font()

    y = margin
    draw.rectangle([0, y, canvas_width, y + header], fill="#E8E8E8")
    draw.text((10, y + 9), "[ASLI / INPUT]", font=label_font, fill="#111111")
    y += header
    canvas.paste(resized, (0, y))
    y += resized.height

    draw.rectangle([0, y, canvas_width, y + 2], fill="#D32F2F")
    draw.rectangle([0, y + 2, canvas_width, y + separator], fill="#1565C0")
    y += separator

    draw.rectangle([0, y, canvas_width, y + header], fill="#E8E8E8")
    label = "[TEBAKAN AGENT]"
    if candidate_latin:
        label = "[TEBAKAN AGENT: %s]" % candidate_latin
    draw.text((10, y + 9), label[:120], font=label_font, fill="#111111")
    y += header

    canvas.paste(
        candidate_image,
        (margin, y + max(0, (candidate_panel_height - candidate_image.height) // 2)),
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")
    return {
        "path": str(out),
        "width": canvas.width,
        "height": canvas.height,
        "original": {
            "path": str(origin),
            "width": resized.width,
            "height": resized.height,
        },
        "candidate": {
            "latin": candidate_latin,
            "width": candidate_image.width,
            "height": candidate_image.height,
            "lines": candidate_lines,
        },
    }
