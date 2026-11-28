# aksara-jawa-skill

Paket Python (Python 3.10+) untuk **transliterasi dua arah Latin ↔ Aksara Jawa**, **validasi Unicode**, **formatter Tembang Macapat**, **disambiguasi fonetik** (pepet/taling, d/dh, t/th), **renderer PNG ber-shaping HarfBuzz**, dan **pipeline OCR modular** (VLM/ONNX). Dirancang untuk dipakai AI Agent (Hermes, Claude Code, dll.) lewat CLI ber-output JSON, sekaligus nyaman dipakai sebagai library.

Fase 1–3: text pipeline, kamus fonetik SQLite, renderer PNG, dan OCR CPU-friendly.

## Instalasi

```bash
pip install -e .
python scripts/fetch_fonts.py    # NotoSansJavanese-Regular.ttf (OFL)
python scripts/build_lexicon.py  # data/jv_lexicon.sqlite

# slot model ONNX Fase 4 (opsional):
pip install -e ".[onnx]"
```

## Pakai sebagai Agent Skill

`SKILL.md` di root adalah instruksi siap pakai untuk agen:

- **Claude Code**: simpan repo di `.claude/skills/aksara-jawa/` (atau tunjukkan `SKILL.md`), lalu minta agent memakai skill `aksara-jawa`.
- **Hermes Agent / OpenClaw**: daftarkan `SKILL.md` sebagai dokumen skill dan pastikan binary `aksara` tersedia di `PATH`.
- **Agen lain**: muat `SKILL.md` sebagai system/developer instruction; semua alur memakai JSON CLI.

Aturan inti: jangan menulis Unicode aksara dari memori, selalu mulai dari `aksara disambiguate`, dan selalu jalankan `aksara ocr verify` pada mode VLM.

Contoh prompt:

> "Tulis 'Sugeng rawuh ing Yogyakarta' dalam aksara Jawa dan tampilkan render PNG-nya."

## Model OCR ONNX (opsional)

Model OCR terbaru tersedia sebagai aset GitHub Release **v0.2.0** — CRNN + CTC
INT8 ONNX (`aksara_ocr_int8.onnx` + `vocab.json`), dilatih dengan 4 font Unicode
Aksara Jawa. Formatnya sama dengan v0.1.0, jadi bisa dipasang sebagai pengganti
langsung. Pasang tanpa melatih ulang:

```bash
aksara ocr install-model --url https://github.com/WilbertRs/aksara-jawa-skill/releases/download/v0.2.0/aksara_ocr_model.zip
aksara ocr read foto.jpg --engine onnx
```

Model v1 (CER 4,61%) tetap tersedia di release **v0.1.0**.

Ingin melatih sendiri? Ada dua jalur.

**Lokal dengan GPU NVIDIA (disarankan untuk RTX 5060 / GTX 1660 Super):**

```bash
pip install -e ".[train]"
python scripts/synth_gen.py --samples 50000 --out-dir data/train --seed 42
python scripts/synth_gen.py --samples 5000 --out-dir data/val --seed 43
python scripts/train_ocr.py --train-dir data/train --val-dir data/val \
    --epochs 20 --batch-size 64 --lr 1e-3 \
    --out-zip aksara_ocr_model_v2.zip
aksara ocr install-model --from-file aksara_ocr_model_v2.zip
```

Skrip ini memakai arsitektur CRNN+CTC yang sama dengan notebook, ditambah
mixed precision FP16 (`torch.amp.autocast` + `GradScaler`), DataLoader paralel
(`--num-workers 4`), dan ekspor ONNX FP32 → INT8 serta uji inferensi otomatis.
Artefak tersimpan di `runs/ocr_v2/`. Pada kartu 6 GB (GTX 1660 Super) turunkan
`--batch-size` ke 32/16 bila kehabisan memori. RTX 50-series (Blackwell,
sm_120) membutuhkan wheel PyTorch CUDA 12.8+.

**Google Colab (GPU T4):**

1. Buka `training/train_aksara_ocr_colab.ipynb`, isi `REPO_URL` bila perlu, lalu **Run all**.
2. Notebook menghasilkan `aksara_ocr_int8_bundle.zip` (model + `vocab.json`).
3. Pasang di mesin lokal:

```bash
aksara ocr install-model --from-file aksara_ocr_int8_bundle.zip
aksara ocr read foto.jpg --engine onnx
```

Tanpa model, `ocr read --engine auto` otomatis memakai mode `vlm_guided` (tanpa unduhan).

## CLI

Semua subcommand menulis JSON valid ke stdout dengan `ensure_ascii=False`.

```bash
aksara encode "17 [S:Agustus] 1945."
# {"unicode": "꧇꧑꧗꧇ꦄꦒꦸꦱ꧀ꦠꦸꦱ꧀꧇꧑꧙꧔꧕꧉", "warnings": [], "valid": true, ...}

aksara encode "mangan sêga"          # scriptio continua (default)
aksara encode "mangan sêga" --spaced # mode edukasi
aksara encode "[M:Yogyakarta]" --murda all --standard kbj
aksara decode "ꦱꦱ꧀ꦠꦿ"
aksara validate "ꦫꦼ"
aksara disambiguate "Aku tuku sega sate lan lempeng"
aksara encode "Sugêng rawuh ing [M:Yogyakarta]." --render /tmp/jogja.png
aksara render "ꦱꦱ꧀ꦠꦿ ꧑꧙꧔꧕" --out /tmp/sastra.png --font-size 64
aksara ocr prep foto.jpg --out-dir /tmp/ocr
aksara ocr verify foto.jpg --candidate "sega sate" --out /tmp/diff.png
aksara ocr read foto.jpg --engine vlm
aksara macapat --pupuh pocung --text $'baris1\nbaris2'
```

Opsi `encode`: `--standard kbj|sriwedari`, `--murda off|strict|all`, `--no-swara`, `--no-rekan`, `--paragraph`, `--spaced`, `--pretty`.

Exit code `0` berarti perintah berhasil — termasuk saat hasil validasi `valid: false`. Exit code `2` berarti kesalahan pemakaian (argparse) atau database kamus tidak ditemukan.

## Library

```python
from aksara_jawa import decode, disambiguate, encode, validate

result = encode("sastra")
result.text          # 'ꦱꦱ꧀ꦠꦿ'
result.warnings      # []
result.meta          # {'standard': 'kbj', ...}
str(result) == "ꦱꦱ꧀ꦠꦿ"   # True
result == "ꦱꦱ꧀ꦠꦿ"         # True

decode("ꦏꦂꦪ").text   # 'karya'
validate("ꦫꦼ").warnings  # [{'code': 'W001', ...}]
disambiguate("sega")["resolved_text"]  # 'sêga'
```

## Kontrak notasi fonetik

| Input | Output | Catatan |
|---|---|---|
| `a i u o` | inheren / `ꦶ` `ꦸ` `ꦺꦴ` | `o` = taling + tarung |
| `ê` atau `x` | `ꦼ` pepet | |
| `é` atau `è` | `ꦺ` taling | |
| `e` polos | `ꦼ` + warning `AMBIGUOUS_E` | default pepet |
| `d` / `dh` | `ꦢ` / `ꦝ` | retrofleks dibedakan |
| `t` / `th` | `ꦠ` / `ꦛ` | |
| `ng` | `ꦔ` (onset) / `ꦁ` (coda) | |
| `ny` | `ꦚ` | |
| `rê` / `lê` | `ꦉ` / `ꦊ` | pa cerek / nga lelet, bukan `ꦫꦼ`/`ꦭꦼ` |
| `C + ra` | cakra `ꦿ` | `krama` → `ꦏꦿꦩ` |
| `C + rê` | cakra keret `ꦽ` | `krêta` → `ꦏꦽꦠ` |
| `C + ya` | pengkal `ꦾ` | `kyai` → `ꦏꦾꦲꦶ` |
| `-h -r -ng` | `ꦃ` `ꦂ` `ꦁ` | panyigeg wanda |
| vokal awal kata | `ꦲ` + sandhangan | `aku` → `ꦲꦏꦸ` |

Tag markup: `[M:Kata]` murda, `[S:Kata]` swara (kata berawal vokal), `[R:Kata]` rekan.

### Scriptio continua

Secara default `encode()` tidak menulis spasi antarkata: `mangan sêga` → `ꦩꦔꦤ꧀ꦱꦼꦒ`, sehingga pasangan menyambung lintas kata (`bapak lunga` → `ꦧꦥꦏ꧀ꦭꦸꦔ`). Baris baru tetap dipertahankan. Gunakan `spaced=True` atau `--spaced` untuk mode edukasi yang memisahkan kata.

### Murda

| Mode | Perilaku |
|---|---|
| `off` | tag `[M:]` diabaikan (+ warning) |
| `strict` (default) | hanya aksara **pertama** yang punya bentuk murda |
| `all` | semua aksara yang punya bentuk murda |

Contoh: `[M:Yogyakarta]` → `ꦪꦺꦴꦓꦾꦏꦂꦠ` (strict), `ꦪꦺꦴꦓꦾꦑꦂꦡ` (all).

Profil `kbj` mengizinkan murda di posisi pasangan; `sriwedari` tidak.

### Angka & tanda baca

- Deret angka diapit `꧇`: `2026` → `꧇꧒꧐꧒꧖꧇`.
- Angka langsung diikuti `.`/`,` membuang `꧇` penutup: `1945.` → `꧇꧑꧙꧔꧕꧉`.
- `,` → `꧈`, `.` → `꧉`.
- Jika didahului pangkon `꧀`: koma dihilangkan, titik menjadi `꧈`.
- `paragraph=True` → awalan `꧋` (pada adeg-adeg).

## Macapat

11 pupuh standar: Pocung, Maskumambang, Megatruh, Gambuh, Mijil, Kinanthi, Asmarandana, Durma, Pangkur, Sinom, Dhandhanggula.

```python
from aksara_jawa import check_metrum, format_macapat

report = check_metrum(["...", "..."], "pocung")
# {'metrum_valid': bool, 'metrum_report': [...], 'pupuh': 'pocung', 'errors': [...]}

format_macapat(lines, "pocung", position="full")
# ꧋꧆꧋ ... ꧈ ... ꧈ ... ꧉꧆꧉
```

`position`: `full` | `purwa` | `madya` | `wasana` | `none`.

## Kamus fonetik & disambiguasi

`data/seed_lexicon.tsv` (±674 entri, termasuk 6 homograf) dikompilasi menjadi `data/jv_lexicon.sqlite`:

```bash
python scripts/build_lexicon.py
# {"db": ".../data/jv_lexicon.sqlite", "entries": 674, "homographs": 6}
```

`disambiguate(text, db_path=None)` bekerja tiga lapis:
1. **Exact lookup** (case-insensitive). Homograf → `[AMBIG:kata]` di `resolved_text` beserta kandidat + gloss.
2. **Fallback imbuhan** `di-/ke-/pe-/tak-/kok-` dan `-ake/-an/-ne/-ku/-mu/-i/-e`, hanya bila bentuk dasar unik (`confidence: "affix"`).
3. **OOV**: kata dengan `e` polos → `needs_agent` (default pepet diterapkan), kata tanpa `e` lolos tanpa flag.

`ready_to_encode` bernilai `true` bila `ambiguous` dan `needs_agent` kosong, sehingga agent bisa langsung mengirim `resolved_text` ke `aksara encode`.

```json
{
  "input": "Bapak dhahar sega pecel lan sate lempeng ing [M:Malioboro].",
  "resolved_text": "Bapak dhahar sêga pêcêl lan saté [AMBIG:lempeng] ing [M:Malioboro].",
  "ready_to_encode": false,
  "auto_resolved": [{"surface": "sega", "phonetic": "sêga", "confidence": "exact"}],
  "ambiguous": [{"token": "lempeng", "candidates": [{"phonetic": "lêmpêng", "gloss": "lurus"}]}],
  "needs_agent": [{"token": "pecel", "reason": "contains_unmarked_e"}]
}
```

Korpus tambahan bisa diberikan lewat `--extra file.tsv` atau `--extra file.jsonl` saat build.

## Renderer PNG

`aksara_jawa/render.py` melakukan complex text shaping dengan **HarfBuzz**
(`uharfbuzz`) + FreeType (`freetype-py`) — mesin yang sama di balik libraqm —
lalu mengomposisikan glyph ke PNG.

```python
from aksara_jawa.render import check_shaping_support, render_text, render_diff

check_shaping_support()
# {'ok': True, 'engine': 'uharfbuzz', 'raqm': False, 'harfbuzz': True,
#  'freetype': '2.13.2', 'font_exists': True, ...}

render_text("ꦱꦱ꧀ꦠꦿ ꧑꧙꧔꧕", "sastra.png", font_size=48, max_width=1200)
# {'path': 'sastra.png', 'width': ..., 'height': ..., 'lines': 1, ...}

render_diff("foto.jpg", "ꦱꦱ꧀ꦠꦿ", "diff.png", candidate_latin="sastra")
```

- `split_aksara_clusters()` memecah teks menjadi klaster; word-wrap tidak pernah
  memotong base dari pasangan/sandhangan.
- Kanvas diberi ruang ekstra agar wulu/cecak di atas dan pasangan di bawah tidak
  terpotong.
- `render_diff()` menumpuk panel **asli** (header `[ASLI / INPUT]`), garis
  pemisah merah/biru, dan panel **tebakan** (header `[TEBAKAN AGENT: ...]`).

Catatan: wheel Pillow yang tersedia di banyak lingkungan tidak membawa libraqm
(`PIL.features.check("raqm") == False`). Renderer tetap benar karena memakai
HarfBuzz langsung; `check_shaping_support()["engine"]` bernilai `raqm` bila
Pillow sistem mendukungnya.

## OCR

```bash
aksara ocr prep foto.jpg --out-dir /tmp/ocr
aksara ocr read foto.jpg --engine auto|vlm|onnx [--model model.onnx]
aksara ocr verify foto.jpg --candidate "sega sate" --out diff.png
```

1. **Pre-processing** (`prepare_ocr_image`): grayscale, upscale bila tinggi < 64 px,
   deskew `minAreaRect` (±10°), CLAHE + bilateral filter, lalu line slicing via
   horizontal projection dengan dilasi horizontal + vertikal kecil sehingga
   pasangan/sandhangan tetap satu baris.
2. **Repair** (`repair_ocr_candidate`): kandidat Latin → `disambiguate()` + `encode()`;
   kandidat Unicode → perbaikan urutan tanda (mis. `ꦺꦏ` → `ꦏꦺ`) + `decode()`.
   Kata OOV yang memuat pasangan rancu `h/l`, `p/y`, atau `b/ny` diberi
   `homoglyph_hints`.
3. **Inferensi** (`run_ocr`): `vlm` mengembalikan `line_images` + instruksi agar
   agent membaca tiap baris lalu memanggil `ocr verify`; `onnx` memakai model
   `~/.cache/aksara-jawa/aksara_ocr_int8.onnx` (env `AKSARA_OCR_MODEL`) dengan
   input `[1, 1, 64, W]` grayscale `[-1, 1]`, CTC decoder, dan `vocab.json`.
   Model ONNX terbaru dapat dipasang dari GitHub Release v0.2.0 (model v1
   tetap tersedia di v0.1.0; lihat bagian Model OCR ONNX).

## Kode validator

Error (membatalkan `valid`): `E001` karakter non-Jawa, `E002` pangkon tidak valid, `E003` sandhangan setelah pangkon, `E004` urutan sandhangan salah, `E005` dua sandhangan swara, `E006` panyigeg bukan di akhir suku, `E007` pangkon setelah panyigeg, `E008` pada pangkat tidak berpasangan.

Warning: `W001` `ꦫꦼ` → `ꦉ`, `W002` `ꦭꦼ` → `ꦊ`, `W003` angka tanpa `꧇`, `W004` cecak telu non-rekan, `W005` pada lungsi tanpa aksara.

## Batasan yang diketahui (Fase 1–4)

- Aksara Jawa tidak membedakan `ha` di awal kata dari pembawa vokal: `ꦲꦏꦸ` selalu dibaca `aku`. Kata berawalan `h` seperti `hawa` juga menghasilkan `ꦲꦮ`, yang dibaca `awa` saat decode.
- `v` dan `f` sama-sama ditulis `ꦥ꦳`; decode mengembalikan `f`.
- Hiatus antarvokal disisipi `ꦲ` (kaidah KBJ), sehingga `Malioboro` → `ꦩꦭꦶꦲꦺꦴꦧꦺꦴꦫꦺꦴ`.
- Kata yang berakhir dengan pangkon (konsonan mati) lalu titik: titik ditulis `꧈` sesuai aturan pangkon + titik.
- Teks aksara tidak menyimpan batas kata, sehingga `decode()` atas scriptio continua menghasilkan Latin tanpa spasi.
- Leksikon adalah korpus seed yang dapat diperluas (`--extra`), bukan kamus otoritatif.
- Pillow wheel di lingkungan ini tidak membawa libraqm; shaping memakai `uharfbuzz` langsung (hasil shaping setara). `scripts/fetch_fonts.py` mengunduh **dan memvalidasi** 4 font (Noto Sans Regular/Bold/SemiBold + Tuladha Jejeg); font non-Unicode otomatis ditolak, font pihak ketiga bisa lewat `--fonts-dir`. Noto Serif Javanese tidak tersedia di mirror resmi.
- Model ONNX tidak dibundel di paket pip; pasang `aksara_ocr_model.zip` dari GitHub Release v0.2.0 dengan `aksara ocr install-model --url ...`, atau latih sendiri lewat notebook Colab. Jalur ONNX diuji dengan mock session dan smoke test lokal.

## Test

```bash
pytest -v
```

365 test mencakup carakan, pasangan, gugus konsonan, pa cerek/nga lelet, wyanjana, murda, swara, rekan, angka, tanda baca, scriptio continua, round-trip, validator, Macapat, disambiguasi/kamus, renderer HarfBuzz, validasi multi-font, line slicing OCR, repair Unicode, homoglyph hints, slot ONNX, generator dataset sintetis, validitas notebook Colab, `install-model`, SKILL.md, dan kontrak JSON CLI.
