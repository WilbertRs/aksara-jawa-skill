#!/usr/bin/env python3
"""Latih model OCR CRNN+CTC Aksara Jawa di GPU lokal dan ekspor ONNX INT8.

Arsitektur, normalisasi input ``[B, 1, 64, W]``, CTC blank, dan format data
100% mengikuti ``training/train_aksara_ocr_colab.ipynb``. Skrip ini menambah
mixed precision (AMP FP16), DataLoader paralel, argumen CLI, serta ekspor
ONNX + kuantisasi INT8 + uji ``run_onnx_lines`` + kemas ZIP secara otomatis.

Contoh:
    python scripts/train_ocr.py --train-dir data/train --val-dir data/val \\
        --epochs 20 --batch-size 64 --lr 1e-3 \\
        --out-zip aksara_ocr_model_v2.zip

Data yang dibutuhkan (hasil ``scripts/synth_gen.py``)::

    <dir>/images/*.png          grayscale, tinggi 64 px
    <dir>/labels.tsv            filename<TAB>aksara<TAB>latin
    <dir>/vocab.json            ["<blank>", ...] (vocab train dipakai untuk val)

Semua import berat (torch, numpy, PIL, onnx, onnxruntime) dimuat malas agar
``--help`` tetap jalan tanpa dependensi tersebut (mis. lingkungan CI).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BLANK = 0
HEIGHT = 64
POOL_DOWNSCALE = 8  # tiga MaxPool2d(2, 2) pada sumbu waktu
GRAD_CLIP = 5.0


# ---------------------------------------------------------------------------
# Argumen CLI (hanya stdlib)
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Latih CRNN+CTC OCR Aksara Jawa di GPU lokal, lalu ekspor "
            "aksara_ocr_int8.onnx + vocab.json ke dalam ZIP."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--train-dir", default="data/train", metavar="DIR",
        help="folder dataset latih (images/, labels.tsv, vocab.json)",
    )
    parser.add_argument(
        "--val-dir", default="data/val", metavar="DIR",
        help="folder dataset validasi (images/, labels.tsv)",
    )
    parser.add_argument("--epochs", type=int, default=20, metavar="N")
    parser.add_argument("--batch-size", type=int, default=64, metavar="N")
    parser.add_argument("--lr", type=float, default=1e-3, metavar="LR")
    parser.add_argument(
        "--out-zip", default="aksara_ocr_model_v2.zip", metavar="PATH",
        help="bundel akhir berisi aksara_ocr_int8.onnx + vocab.json",
    )
    parser.add_argument(
        "--out-dir", default="runs/ocr_v2", metavar="DIR",
        help="folder artefak (best_crnn.pt, fp32/int8 onnx, vocab.json)",
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, metavar="N",
        help="worker DataLoader; 0 mematikan multiprocessing",
    )
    parser.add_argument("--seed", type=int, default=42, metavar="N")
    parser.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto",
        help="perangkat training",
    )
    parser.add_argument(
        "--no-amp", action="store_true",
        help="matikan autocast FP16 + GradScaler meski CUDA tersedia",
    )
    return parser


# ---------------------------------------------------------------------------
# Utilitas data (stdlib, dipakai sebelum torch dimuat)
# ---------------------------------------------------------------------------
def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def load_vocab(path: str | Path) -> list[str]:
    """Muat vocab.json (list atau dict) dan pastikan blank ada di index 0."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        vocab = [str(token) for token in payload]
    elif isinstance(payload, dict):
        mapping = {int(key): str(value) for key, value in payload.items()}
        if sorted(mapping) != list(range(len(mapping))):
            raise ValueError("vocab.json dict harus memakai index 0..N-1")
        vocab = [mapping[index] for index in range(len(mapping))]
    else:
        raise ValueError("vocab.json harus berupa list atau dict")

    if not vocab:
        raise ValueError("vocab.json kosong: %s" % path)
    if vocab[0] != "<blank>":
        raise ValueError("vocab.json index 0 harus '<blank>' (ditemukan %r)" % vocab[0])
    if len(set(vocab)) != len(vocab):
        raise ValueError("vocab.json memuat token duplikat: %s" % path)
    return vocab


def read_labels(root: str | Path) -> list[tuple[str, str]]:
    """Baca labels.tsv (filename<TAB>aksara<TAB>latin) tanpa header wajib."""
    root = Path(root)
    labels_path = root / "labels.tsv"
    if not labels_path.exists():
        raise FileNotFoundError(
            "labels.tsv tidak ditemukan di %s; jalankan scripts/synth_gen.py "
            "dengan --out-dir %s" % (root, root)
        )
    images_dir = root / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(
            "folder images/ tidak ditemukan di %s; jalankan scripts/synth_gen.py "
            "dengan --out-dir %s" % (root, root)
        )

    rows: list[tuple[str, str]] = []
    text = labels_path.read_text(encoding="utf-8")
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        cells = line.split("\t")
        if len(cells) < 2:
            raise ValueError(
                "%s:%d: baris harus 'filename<TAB>aksara', ditemukan %r"
                % (labels_path, line_number, line[:80])
            )
        filename, aksara = cells[0].strip(), cells[1]
        if filename.lower() in ("filename", "file", "image") and aksara.lower() in (
            "aksara", "label", "text"
        ):
            continue
        if not filename:
            raise ValueError(
                "%s:%d: kolom filename kosong" % (labels_path, line_number)
            )
        rows.append((filename, aksara))

    if not rows:
        raise ValueError(
            "labels.tsv kosong di %s; jalankan scripts/synth_gen.py "
            "dengan --out-dir %s" % (root, root)
        )
    return rows


def _validate_data_dirs(args: argparse.Namespace) -> None:
    """Validasi struktur data sebelum import torch."""
    train_dir = Path(args.train_dir).expanduser()
    val_dir = Path(args.val_dir).expanduser()
    vocab_path = train_dir / "vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(
            "vocab.json tidak ditemukan di %s; jalankan scripts/synth_gen.py "
            "dengan --out-dir %s" % (train_dir, train_dir)
        )
    vocab = load_vocab(vocab_path)

    train_rows = read_labels(train_dir)
    val_rows = read_labels(val_dir)
    _log("dataset: train=%d val=%d vocab=%d" % (len(train_rows), len(val_rows), len(vocab)))

    val_vocab = val_dir / "vocab.json"
    if val_vocab.exists():
        try:
            other = load_vocab(val_vocab)
        except (ValueError, OSError):
            other = None
        if other is not None and other != vocab:
            _log(
                "peringatan: vocab.json val berbeda dari train; memakai vocab "
                "train sebagai satu-satunya sumber kelas"
            )


# ---------------------------------------------------------------------------
# Dataset & collate (level modul agar picklable di Windows spawn)
# ---------------------------------------------------------------------------
class LineDataset:
    """Dataset baris teks; import numpy/PIL dilakukan di dalam __getitem__."""

    def __init__(self, root: str | Path, char_to_index: dict[str, int]) -> None:
        self.root = Path(root)
        self.rows: list[tuple[str, list[int]]] = []
        self.unknown_chars: dict[str, int] = {}
        self.skipped_empty = 0
        self._warned_height = False

        for filename, aksara in read_labels(self.root):
            target: list[int] = []
            for char in aksara:
                index = char_to_index.get(char)
                if index is None:
                    self.unknown_chars[char] = self.unknown_chars.get(char, 0) + 1
                else:
                    target.append(index)
            if not target:
                self.skipped_empty += 1
                continue
            self.rows.append((filename, target))

        if not self.rows:
            raise ValueError(
                "tidak ada label yang bisa dipakai di %s (semua karakter di luar "
                "vocab atau target kosong)" % self.root
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import numpy as np
        from PIL import Image

        filename, target = self.rows[index]
        path = self.root / "images" / filename
        if not path.exists():
            raise FileNotFoundError(
                "gambar tidak ditemukan: %s (baris label %r)" % (path, filename)
            )
        with Image.open(path) as raw:
            image = raw.convert("L")
            if image.height != HEIGHT:
                width = max(1, int(round(image.width * HEIGHT / max(1, image.height))))
                image = image.resize((width, HEIGHT), Image.BILINEAR)
                if not self._warned_height:
                    _log(
                        "peringatan: tinggi gambar bukan %d px (%s); "
                        "di-resize otomatis" % (HEIGHT, path.name)
                    )
                    self._warned_height = True
            array = np.asarray(image, dtype=np.float32)

        array = array / 127.5 - 1.0
        return array[None, :, :], np.asarray(target, dtype=np.int64)


def collate(batch):
    """Pad lebar ke maksimum batch dengan -1.0, persis seperti notebook."""
    import torch

    images, targets = zip(*batch)
    max_width = max(image.shape[-1] for image in images)
    padded = torch.full((len(images), 1, HEIGHT, max_width), -1.0)
    for index, image in enumerate(images):
        padded[index, :, :, : image.shape[-1]] = torch.from_numpy(image)
    target_lengths = torch.tensor([len(target) for target in targets], dtype=torch.long)
    flat_targets = torch.cat([torch.from_numpy(target) for target in targets])
    return padded, flat_targets, target_lengths


# ---------------------------------------------------------------------------
# Model, decode, metrik
# ---------------------------------------------------------------------------
def build_model(vocab_size: int):
    """CRNN+CTC identik dengan notebook (5 blok conv, BiLSTM 2x128)."""
    import torch
    import torch.nn as nn

    class CRNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()

            def block(channels_in: int, channels_out: int, pool) -> nn.Sequential:
                return nn.Sequential(
                    nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
                    nn.BatchNorm2d(channels_out),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
                    nn.BatchNorm2d(channels_out),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(pool),
                )

            self.features = nn.Sequential(
                block(1, 32, (2, 2)),
                block(32, 64, (2, 2)),
                block(64, 128, (2, 2)),
                block(128, 256, (2, 1)),
                block(256, 256, (2, 1)),
            )
            self.rnn = nn.LSTM(
                256, 128, num_layers=2, bidirectional=True, batch_first=False
            )
            self.classifier = nn.Linear(256, vocab_size)

        def forward(self, inputs):
            features = self.features(inputs)
            features = features.mean(dim=2)
            sequence = features.permute(2, 0, 1)
            output, _ = self.rnn(sequence)
            return torch.log_softmax(self.classifier(output), dim=-1)

    return CRNN()


def decode_indices(indices, vocab: list[str]) -> str:
    """Greedy CTC decode: gabungkan pengulangan, lewati blank."""
    output: list[str] = []
    previous = -1
    for index in indices.tolist():
        if index != previous and index != BLANK:
            output.append(vocab[index])
        previous = index
    return "".join(output)


def levenshtein(first: str, second: str) -> int:
    if len(first) < len(second):
        return levenshtein(second, first)
    previous = list(range(len(second) + 1))
    for i, char_a in enumerate(first, 1):
        current = [i]
        for j, char_b in enumerate(second, 1):
            current.append(
                min(
                    current[j - 1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


# ---------------------------------------------------------------------------
# AMP & device
# ---------------------------------------------------------------------------
def _select_device(torch, choice: str):
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("--device cuda diminta tetapi CUDA tidak tersedia")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp_context(torch, use_amp: bool):
    if not use_amp:
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=True)


class _NullScaler:
    """Pengganti GradScaler saat AMP nonaktif (mis. training CPU)."""

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer) -> None:
        return None

    def step(self, optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        return None


def _grad_scaler(torch, use_amp: bool):
    if not use_amp:
        return _NullScaler()
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _build_loaders(args, train_ds, val_ds, pin: bool):
    from torch.utils.data import DataLoader

    workers = max(0, args.num_workers)
    kwargs = {
        "num_workers": workers,
        "pin_memory": pin,
        "collate_fn": collate,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2

    try:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, **kwargs
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False, **kwargs
        )
    except (RuntimeError, ValueError) as exc:
        _log(
            "peringatan: DataLoader num_workers=%d gagal (%s); fallback ke 0"
            % (workers, exc)
        )
        kwargs.pop("persistent_workers", None)
        kwargs.pop("prefetch_factor", None)
        kwargs["num_workers"] = 0
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, **kwargs
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False, **kwargs
        )
    return train_loader, val_loader


def _evaluate(model, loader, vocab, torch, device, use_amp: bool, pin: bool) -> float:
    model.eval()
    errors = 0
    total = 0
    with torch.inference_mode():
        for images, targets, target_lengths in loader:
            images = images.to(device, non_blocking=pin)
            with _amp_context(torch, use_amp):
                log_probs = model(images)
            predictions = log_probs.argmax(dim=-1).cpu()
            offset = 0
            for index, length in enumerate(target_lengths.tolist()):
                target = targets[offset : offset + length].tolist()
                offset += length
                expected = "".join(vocab[item] for item in target)
                predicted = decode_indices(predictions[:, index], vocab)
                errors += levenshtein(predicted, expected)
                total += max(1, len(expected))
    return errors / max(1, total)


def run_training(args: argparse.Namespace) -> tuple[dict, list[str]]:
    """Latih model, simpan best_crnn.pt; kembalikan (metrik, vocab)."""
    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _select_device(torch, args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    pin = device.type == "cuda"

    vocab = load_vocab(Path(args.train_dir) / "vocab.json")
    char_to_index = {token: index for index, token in enumerate(vocab)}

    train_ds = LineDataset(args.train_dir, char_to_index)
    val_ds = LineDataset(args.val_dir, char_to_index)
    _log(
        "sampel: train=%d val=%d; karakter di luar vocab: train=%d val=%d; "
        "baris target kosong: train=%d val=%d"
        % (
            len(train_ds),
            len(val_ds),
            sum(train_ds.unknown_chars.values()),
            sum(val_ds.unknown_chars.values()),
            train_ds.skipped_empty,
            val_ds.skipped_empty,
        )
    )

    train_loader, val_loader = _build_loaders(args, train_ds, val_ds, pin)

    model = build_model(len(vocab)).to(device)
    criterion = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    scaler = _grad_scaler(torch, use_amp)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_crnn.pt"
    metrics_path = out_dir / "best_metrics.json"
    # Jangan pernah mengekspor checkpoint lama bila run ini belum menyimpan.
    best_path.unlink(missing_ok=True)

    _log(
        "device=%s amp=%s workers=%d batch=%d lr=%g epochs=%d"
        % (
            device.type,
            use_amp,
            train_loader.num_workers,
            args.batch_size,
            args.lr,
            args.epochs,
        )
    )

    best_cer = float("inf")
    best_epoch = 0
    skipped_batches = 0
    started = time.time()

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            batches = 0

            for images, targets, target_lengths in train_loader:
                # Tiga MaxPool2d(2, 2) mengecilkan sumbu waktu 8x: T = W // 8.
                time_steps = max(1, images.shape[-1] // POOL_DOWNSCALE)
                if time_steps < int(target_lengths.max()):
                    skipped_batches += 1
                    continue

                images = images.to(device, non_blocking=pin)
                targets = targets.to(device, non_blocking=pin)
                # target_lengths dibiarkan di CPU, sama seperti notebook.
                optimizer.zero_grad(set_to_none=True)
                with _amp_context(torch, use_amp):
                    log_probs = model(images)
                # CTCLoss tidak andal untuk fp16 -> paksa fp32.
                log_probs = log_probs.float()
                input_lengths = torch.full(
                    (log_probs.shape[1],),
                    log_probs.shape[0],
                    dtype=torch.long,
                    device=device,
                )
                loss = criterion(log_probs, targets, input_lengths, target_lengths)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()

                total_loss += float(loss.item())
                batches += 1
                if batches % 50 == 0:
                    _log(
                        "epoch %d/%d batch %d loss=%.4f"
                        % (epoch, args.epochs, batches, total_loss / batches)
                    )

            scheduler.step()
            cer = _evaluate(model, val_loader, vocab, torch, device, use_amp, pin)
            average_loss = total_loss / max(1, batches)
            improved = cer < best_cer
            if improved:
                best_cer = cer
                best_epoch = epoch
                torch.save(
                    {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    best_path,
                )
                metrics_path.write_text(
                    json.dumps(
                        {
                            "best_cer": best_cer,
                            "epoch": epoch,
                            "vocab_size": len(vocab),
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "lr": args.lr,
                            "device": device.type,
                            "amp": use_amp,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            _log(
                "epoch %d/%d loss=%.4f cer=%.4f best=%.4f%s lr=%.6g%s"
                % (
                    epoch,
                    args.epochs,
                    average_loss,
                    cer,
                    best_cer,
                    " (simpan)" if improved else "",
                    scheduler.get_last_lr()[0],
                    " lewati=%d" % skipped_batches if skipped_batches else "",
                )
            )
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(
            "GPU kehabisan memori; turunkan --batch-size (mis. 32 atau 16) "
            "lalu jalankan ulang"
        ) from exc

    elapsed = time.time() - started
    metrics = {
        "best_cer": best_cer,
        "best_epoch": best_epoch,
        "epochs": args.epochs,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "vocab_size": len(vocab),
        "device": device.type,
        "amp": use_amp,
        "seconds": round(elapsed, 1),
        "skipped_batches": skipped_batches,
        "checkpoint": str(best_path),
    }
    return metrics, vocab


# ---------------------------------------------------------------------------
# Ekspor ONNX, kuantisasi, smoke test, ZIP
# ---------------------------------------------------------------------------
def export_bundle(args: argparse.Namespace, vocab: list[str]) -> dict:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir = Path(args.out_dir)
    best_path = out_dir / "best_crnn.pt"
    if not best_path.exists():
        raise FileNotFoundError("checkpoint tidak ditemukan: %s" % best_path)

    model = build_model(len(vocab))
    try:
        state = torch.load(best_path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0
        state = torch.load(best_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model = model.cpu().eval()

    fp32_path = out_dir / "aksara_ocr_fp32.onnx"
    int8_path = out_dir / "aksara_ocr_int8.onnx"
    common = {
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {
            "input": {0: "batch", 3: "width"},
            "output": {0: "time", 1: "batch"},
        },
        "opset_version": 17,
    }
    dummy = torch.zeros(1, 1, HEIGHT, 320)
    with torch.no_grad():
        try:
            torch.onnx.export(model, dummy, str(fp32_path), dynamo=False, **common)
        except TypeError:
            _log("peringatan: torch.export tanpa dukungan 'dynamo'; memakai exporter lama")
            torch.onnx.export(model, dummy, str(fp32_path), **common)

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    _log("onnx: fp32=%d bytes int8=%d bytes" % (fp32_path.stat().st_size, int8_path.stat().st_size))

    # vocab harus berada di samping onnx agar _find_vocab() menemukannya.
    vocab_path = out_dir / "vocab.json"
    shutil.copyfile(Path(args.train_dir) / "vocab.json", vocab_path)

    sample_paths = sorted((Path(args.val_dir) / "images").glob("*.png"))[:5]
    if not sample_paths:
        raise FileNotFoundError(
            "tidak ada gambar validasi di %s" % (Path(args.val_dir) / "images")
        )
    from aksara_jawa.ocr import run_onnx_lines

    texts = run_onnx_lines([str(path) for path in sample_paths], str(int8_path))
    if len(texts) != len(sample_paths):
        raise RuntimeError("run_onnx_lines mengembalikan jumlah teks yang salah")
    for path, text in zip(sample_paths, texts):
        _log("uji %s -> %r" % (path.name, text))

    out_zip = Path(args.out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(int8_path, arcname="aksara_ocr_int8.onnx")
        archive.write(vocab_path, arcname="vocab.json")

    return {
        "fp32": str(fp32_path),
        "int8": str(int8_path),
        "vocab": str(vocab_path),
        "zip": str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "smoke": [
            {"image": path.name, "text": text}
            for path, text in zip(sample_paths, texts)
        ],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.epochs < 1:
        print("error: --epochs harus >= 1", file=sys.stderr)
        return 2
    if args.batch_size < 1:
        print("error: --batch-size harus >= 1", file=sys.stderr)
        return 2
    if args.lr <= 0:
        print("error: --lr harus > 0", file=sys.stderr)
        return 2

    try:
        _validate_data_dirs(args)
        metrics, vocab = run_training(args)
        export = export_bundle(args, vocab)
    except ImportError as exc:
        print(
            "error: dependensi training tidak lengkap: %s\n"
            'pasang dengan: pip install -e ".[train]"' % exc,
            file=sys.stderr,
        )
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    summary = dict(metrics)
    summary.update(export)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
