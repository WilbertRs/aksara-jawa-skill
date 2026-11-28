---
name: aksara-jawa
description: Transliterasi Latin-Aksara Jawa, Macapat, render PNG, dan OCR modular lewat CLI JSON deterministik. Gunakan skill ini setiap kali pengguna meminta aksara Jawa, tembang macapat, atau membaca gambar aksara.
---

# Aksara Jawa Skill

Skill ini membungkus CLI `aksara` (paket `aksara-jawa-skill`). Semua perintah
menulis **JSON valid ke stdout** dan tidak memerlukan GUI.

## Golden rules (anti-halusinasi)

1. **JANGAN PERNAH** menulis, menyalin, atau mengarang Unicode Aksara Jawa
   (rentang `U+A980`–`U+A9DF`) dari memori LLM. Selalu hasilkan lewat CLI.
2. **JANGAN** mengubah string Unicode hasil `aksara encode` secara manual.
   Jika perlu koreksi, ubah teks Latin fonetik lalu encode ulang.
3. **SELALU** mulai dari notasi fonetik Latin:
   - `ê` = pepet (ꦼ), `é`/`è` = taling (ꦺ), `e` polos dianggap pepet + warning.
   - `dh` = ꦝ dan `th` = ꦛ; `d`/`t` tetap dental.
   - Tag: `[M:Kata]` murda, `[S:Kata]` swara, `[R:Kata]` rekan.
4. **JANGAN** mengklaim berhasil sebelum membaca JSON (`valid`, `warnings`,
   `ready_to_encode`, `metrum_valid`).
5. Jika CLI tidak tersedia, minta pengguna menjalankan
   `pip install -e .` lalu `python scripts/fetch_fonts.py`.

## Alur 1 — Latin menjadi Aksara Jawa (WAJIB berurutan)

### Langkah 1: disambiguasi

```bash
aksara disambiguate "Bapak dhahar sega pecel lan sate lempeng"
```

Periksa JSON:

- `ready_to_encode == true` → lanjut ke Langkah 3 dengan `resolved_text`.
- `ambiguous` → pilih satu kandidat berdasarkan konteks kalimat.
- `needs_agent` → tentukan sendiri `ê` vs `é`/`è` (dan `d/dh`, `t/th`).

### Langkah 2: selesaikan token yang belum pasti

Hanya ubah token yang muncul di `ambiguous`/`needs_agent`; jangan mengubah
token lain. Contoh keputusan:

- `lempeng` pada konteks jalan → `lêmpêng` (lurus).
- `lempeng` pada konteks pelat → `lèmpèng` (pipih).
- `pecel` → `pêcêl` (pepet).
- Nama diri/tempat → tambahkan `[M:Nama]`.
- Kata serapan yang diawali vokal → `[S:Agustus]`.

### Langkah 3: encode + render

```bash
aksara encode "<teks_fonetik_final>" --standard kbj --murda strict \
  --render /tmp/aksara_out.png
```

Flag opsional sesuai permintaan pengguna:

| Flag | Kapan dipakai |
|---|---|
| `--standard sriwedari` | pengguna minta pedoman Sriwedari |
| `--murda off\|strict\|all` | kontrol aksara murda |
| `--no-swara` / `--no-rekan` | menonaktifkan swara/rekan |
| `--paragraph` | awali dengan pada adeg-adeg (꧋) |
| `--spaced` | mode edukasi (spasi antarkata dipertahankan) |
| `--font-size 64` | ukuran render |

Default keluaran adalah **scriptio continua** (tanpa spasi), sesuai pakem.
Angka otomatis diapit pada pangkat (꧇).

### Langkah 4: laporkan

Tampilkan `unicode` dari JSON. Jika platform mendukung lampiran gambar,
lampirkan PNG dari `render.path`. Sebutkan `warnings` bila ada (mis. `e`
ambigu, `REKAN_DISABLED`, `MURDA_IGNORED`). Jangan menerjemahkan `warnings`
menjadi klaim yang tidak ada di JSON.

## Alur 2 — Tembang Macapat

```bash
aksara macapat --pupuh pocung --text $'gatra 1\ngatra 2\ngatra 3\ngatra 4'
```

- `--pupuh`: `pocung`, `maskumambang`, `megatruh`, `gambuh`, `mijil`,
  `kinanthi`, `asmarandana`, `durma`, `pangkur`, `sinom`, `dhandhanggula`.
- Jika `metrum_valid == false`, laporkan setiap pelanggaran `guru gatra`,
  `guru wilangan`, atau `guru lagu` dari `errors`, lalu tawarkan perbaikan
  sebelum render final.
- `unicode` sudah berisi tanda pupuh dan pemisah gatra.

## Alur 3 — Membaca gambar / OCR

### Langkah 1: jalankan pipeline

```bash
aksara ocr read "<image_path>" --engine auto --out-dir /tmp/aksara_ocr
```

### Langkah 2a: mode ONNX

Jika `mode == "onnx"` dan `text` terisi:

- Bila ada `homoglyph_hints` atau hasil tampak janggal, jalankan verifikasi.
- Presentasikan hasil bacaan beserta penjelasan/terjemahan.

### Langkah 2b: mode VLM-guided

Jika `mode == "vlm_guided"`:

1. Buka setiap path di `line_images` (sudah dipotong rapi per baris).
2. Baca setiap baris dengan teliti; tulis kandidat Latin fonetik.
3. **WAJIB** verifikasi setiap baris:

```bash
aksara ocr verify /tmp/aksara_ocr/line_001.png \
  --candidate "<tebakan_latin>" --out /tmp/diff_line_001.png
```

4. Buka `/tmp/diff_line_001.png`. Bandingkan panel `[ASLI / INPUT]` (atas)
   dengan `[TEBAKAN AGENT]` (bawah). Periksa khusus:
   - pasangan yang turun di bawah base,
   - wulu/suku/taling/pepet,
   - cecak/layar/wignyan di akhir suku,
   - huruf mirip: `ha/la`, `pa/ya`, `ba/nya`.
5. Jika belum cocok, perbaiki kandidat dan ulangi maksimal **2 kali**.
6. Baru setelah cocok, gabungkan baris dan sajikan hasil akhir.

Jangan pernah melewati langkah `ocr verify` pada mode VLM-guided.

## Alur 4 — Validasi dan decode

```bash
aksara validate "<unicode>"    # errors + warnings
aksara decode "<unicode>"      # latin fonetik presisi
```

Gunakan `validate` sebelum menampilkan Unicode yang berasal dari sumber luar.
`decode` mengembalikan `ê`/`é` dan `dh`/`th` secara eksplisit.

## Quick reference

### Notasi fonetik

| Simbol | Arti |
|---|---|
| `a i u o` | vokal biasa (`o` = taling+tarung) |
| `ê` / `x` | pepet (ꦼ) |
| `é` / `è` | taling (ꦺ) |
| `e` polos | pepet + warning (hindari) |
| `dh` / `th` | retrofleks (ꦝ / ꦛ) |
| `ng` / `ny` | ꦔ/ꦁ dan ꦚ |
| `rê` / `lê` | pa cerek ꦉ / nga lelet ꦊ |

### Tag

| Tag | Fungsi |
|---|---|
| `[M:Kata]` | aksara murda (strict: satu aksara pertama) |
| `[S:Kata]` | aksara swara untuk kata berawal vokal |
| `[R:Kata]` | paksa aksara rekan |

### Murda (8), Swara (5), Rekan (5)

- Murda: `Na Ka Ta Sa Pa Nya Ga Ba`.
- Swara: `A I U E O`.
- Rekan: `kh gh dz f/v z`.

### Tanda baca utama

| Latin | Aksara |
|---|---|
| `,` | ꧈ pada lingsa |
| `.` | ꧉ pada lungsi |
| angka | ꧇…꧇ pada pangkat |
| paragraf | ꧋ pada adeg-adeg |

### Perintah lain

```bash
aksara render "<unicode>" --out hasil.png [--font-size 64]
aksara ocr prep "<image>" --out-dir /tmp/ocr
aksara ocr install-model --from-file model.zip
# atau unduh model rilis v0.2.0
aksara ocr install-model --url https://github.com/WilbertRs/aksara-jawa-skill/releases/download/v0.2.0/aksara_ocr_model.zip
aksara --version
```

## Larangan

- Jangan menulis Unicode aksara dari memori atau menebak codepoint.
- Jangan mengubah hasil `encode` dengan find/replace Unicode.
- Jangan melewati `disambiguate` untuk teks Latin yang mengandung `e`.
- Jangan melewati `ocr verify` pada mode VLM-guided.
- Jangan menyebut `valid: true` bila JSON mengatakan sebaliknya.
