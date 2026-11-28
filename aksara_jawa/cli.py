"""CLI ``aksara``: semua subcommand mengeluarkan JSON valid ke stdout."""

from __future__ import annotations

import argparse
import json
import sys

from . import constants as C
from .disambiguate import disambiguate
from .engine import decode, encode
from .macapat import PUPUH, check_metrum, format_macapat
from .validator import validate as validate_text

__all__ = ["main", "build_parser"]

VERSION = "0.2.0"


def _dump(payload: dict, pretty: bool = False) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None))


def _split_lines(raw: str) -> list[str]:
    """Terima newline asli maupun escape ``\\n`` dari shell/agent."""
    if "\n" in raw:
        text = raw.rstrip("\n")
        return text.split("\n")
    if "\\n" in raw:
        return raw.split("\\n")
    return [raw]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aksara",
        description="Transliterasi Latin <-> Aksara Jawa, validator, dan Macapat.",
    )
    parser.add_argument("--version", action="version", version="aksara-jawa-skill " + VERSION)
    sub = parser.add_subparsers(dest="command", required=True)

    enc = sub.add_parser("encode", help="Latin fonetik -> Aksara Jawa")
    enc.add_argument("text")
    enc.add_argument(
        "--standard", choices=sorted(C.STANDARDS), default=C.DEFAULT_STANDARD
    )
    enc.add_argument("--murda", choices=["off", "strict", "all"], default="strict")
    enc.add_argument("--no-swara", action="store_true")
    enc.add_argument("--no-rekan", action="store_true")
    enc.add_argument("--paragraph", action="store_true")
    enc.add_argument(
        "--spaced",
        action="store_true",
        help="pertahankan spasi antarkata (default: scriptio continua)",
    )
    enc.add_argument("--render", default=None, metavar="PATH")
    enc.add_argument("--font-size", type=int, default=48)
    enc.add_argument("--pretty", action="store_true")

    dec = sub.add_parser("decode", help="Aksara Jawa -> Latin fonetik")
    dec.add_argument("text")
    dec.add_argument("--pretty", action="store_true")

    val = sub.add_parser("validate", help="Validasi urutan Unicode Aksara Jawa")
    val.add_argument("text")
    val.add_argument("--pretty", action="store_true")

    dis = sub.add_parser(
        "disambiguate",
        help="Tentukan bacaan ê/é dan dh/th sebelum encode",
    )
    dis.add_argument("text")
    dis.add_argument("--db", default=None, metavar="PATH")
    dis.add_argument("--pretty", action="store_true")

    ren = sub.add_parser("render", help="Render Aksara Jawa ke PNG (HarfBuzz)")
    ren.add_argument("text")
    ren.add_argument("--out", required=True, metavar="PATH")
    ren.add_argument("--font-size", type=int, default=48)
    ren.add_argument("--max-width", type=int, default=1200)
    ren.add_argument("--padding", type=int, default=24)
    ren.add_argument("--line-spacing", type=float, default=1.45)
    ren.add_argument("--pretty", action="store_true")

    ocr = sub.add_parser("ocr", help="Pipeline OCR modular (VLM/ONNX)")
    ocr_sub = ocr.add_subparsers(dest="ocr_command", required=True)

    ocr_prep = ocr_sub.add_parser("prep", help="Pre-processing + line slicing")
    ocr_prep.add_argument("image")
    ocr_prep.add_argument("--out-dir", default=None)
    ocr_prep.add_argument("--pretty", action="store_true")

    ocr_verify = ocr_sub.add_parser(
        "verify", help="Perbaiki kandidat dan buat diff-render"
    )
    ocr_verify.add_argument("image")
    ocr_verify.add_argument("--candidate", required=True)
    ocr_verify.add_argument("--out", required=True, metavar="PATH")
    ocr_verify.add_argument("--db", default=None)
    ocr_verify.add_argument("--pretty", action="store_true")

    ocr_read = ocr_sub.add_parser("read", help="Jalankan pipeline OCR lengkap")
    ocr_read.add_argument("image")
    ocr_read.add_argument(
        "--engine", choices=["auto", "vlm", "onnx"], default="auto"
    )
    ocr_read.add_argument("--model", default=None)
    ocr_read.add_argument("--out-dir", default=None)
    ocr_read.add_argument("--pretty", action="store_true")

    ocr_install = ocr_sub.add_parser(
        "install-model", help="Pasang model ONNX + vocab ke cache lokal"
    )
    ocr_install.add_argument("--url", default=None)
    ocr_install.add_argument("--from-file", dest="from_file", default=None)
    ocr_install.add_argument("--dest", default=None, metavar="DIR")
    ocr_install.add_argument("--pretty", action="store_true")

    mac = sub.add_parser("macapat", help="Cek metrum dan format Tembang Macapat")
    mac.add_argument("--pupuh", required=True, choices=sorted(PUPUH))
    mac.add_argument(
        "--text",
        required=True,
        help="Gatra dipisah newline (escape \\n juga diterima)",
    )
    mac.add_argument(
        "--position",
        choices=["full", "purwa", "madya", "wasana", "none"],
        default="full",
    )
    mac.add_argument(
        "--standard", choices=sorted(C.STANDARDS), default=C.DEFAULT_STANDARD
    )
    mac.add_argument("--murda", choices=["off", "strict", "all"], default="strict")
    mac.add_argument("--pretty", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "encode":
            result = encode(
                args.text,
                standard=args.standard,
                murda=args.murda,
                swara=not args.no_swara,
                rekan=not args.no_rekan,
                paragraph=args.paragraph,
                spaced=args.spaced,
            )
            report = validate_text(result.text)
            payload = {
                "unicode": result.text,
                "warnings": result.warnings,
                "valid": report.valid,
                "errors": report.errors,
                "meta": result.meta,
            }
            if args.render:
                from .render import render_text

                payload["render"] = render_text(
                    result.text,
                    args.render,
                    font_size=args.font_size,
                )
            _dump(payload, args.pretty)
            return 0

        if args.command == "decode":
            result = decode(args.text)
            _dump(
                {"latin": result.text, "warnings": result.warnings},
                args.pretty,
            )
            return 0

        if args.command == "validate":
            report = validate_text(args.text)
            _dump(report.to_dict(), args.pretty)
            return 0

        if args.command == "disambiguate":
            _dump(disambiguate(args.text, db_path=args.db), args.pretty)
            return 0

        if args.command == "render":
            from .render import render_text

            _dump(
                render_text(
                    args.text,
                    args.out,
                    font_size=args.font_size,
                    max_width=args.max_width,
                    padding=args.padding,
                    line_spacing=args.line_spacing,
                ),
                args.pretty,
            )
            return 0

        if args.command == "ocr":
            from .ocr import (
                install_model,
                onnx_available,
                prepare_ocr_image,
                repair_ocr_candidate,
                run_ocr,
            )
            from .render import render_diff

            if args.ocr_command == "install-model":
                _dump(
                    install_model(
                        url=args.url,
                        from_file=args.from_file,
                        dest=args.dest,
                    ),
                    args.pretty,
                )
                return 0

            if args.ocr_command == "prep":
                payload = prepare_ocr_image(args.image, out_dir=args.out_dir)
                payload["onnx_available"] = onnx_available()
                _dump(payload, args.pretty)
                return 0

            if args.ocr_command == "verify":
                repaired = repair_ocr_candidate(
                    args.candidate, db_path=args.db
                )
                diff = render_diff(
                    args.image,
                    repaired["candidate_unicode"],
                    args.out,
                    candidate_latin=repaired["candidate_latin"],
                )
                _dump(
                    {
                        "diff_image": diff["path"],
                        "candidate_latin": repaired["candidate_latin"],
                        "candidate_unicode": repaired["candidate_unicode"],
                        "valid": repaired["valid"],
                        "homoglyph_hints": repaired["homoglyph_hints"],
                        "warnings": repaired.get("warnings", []),
                    },
                    args.pretty,
                )
                return 0

            if args.ocr_command == "read":
                _dump(
                    run_ocr(
                        args.image,
                        engine=args.engine,
                        model_path=args.model,
                        out_dir=args.out_dir,
                    ),
                    args.pretty,
                )
                return 0

        if args.command == "macapat":
            lines = _split_lines(args.text)
            metrum = check_metrum(lines, args.pupuh)
            unicode_text = format_macapat(
                lines,
                args.pupuh,
                position=args.position,
                standard=args.standard,
                murda=args.murda,
            )
            _dump(
                {
                    "metrum_valid": metrum["metrum_valid"],
                    "metrum_report": metrum["metrum_report"],
                    "unicode": unicode_text,
                    "pupuh": metrum["pupuh"],
                    "errors": metrum["errors"],
                },
                args.pretty,
            )
            return 0
    except (ValueError, FileNotFoundError, ImportError) as exc:
        _dump({"error": str(exc)}, getattr(args, "pretty", False))
        return 2

    parser.error("subcommand tidak dikenal")  # pragma: no cover
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
