# Font assets

Semua berkas di folder ini divalidasi oleh `scripts/fetch_fonts.py` melalui
`validate_javanese_font()`:

1. cmap memetakan seluruh codepoint wajib `U+A984–U+A9B2` dan `U+A9B4–U+A9C0`
   ke glyph nyata (bukan `.notdef`),
2. HarfBuzz men-shape string uji `ꦱꦱ꧀ꦠꦿꦪꦺꦴꦓꦾꦏꦂꦠ` tanpa glyph `.notdef`,
3. render PNG menghasilkan tinta.

Font non-Unicode/rusak otomatis ditolak dan tidak disimpan.

| Berkas | Gaya | Sumber | Lisensi |
|---|---|---|---|
| `NotoSansJavanese-Regular.ttf` | Sans modern | notofonts.github.io | OFL 1.1 |
| `NotoSansJavanese-Bold.ttf` | Sans bold | notofonts.github.io | OFL 1.1 |
| `NotoSansJavanese-SemiBold.ttf` | Sans semibold | Open Typography Foundation archive (`NotoSansJavanese-600.ttf`) | OFL 1.1 |
| `TuladhaJejeg-Regular.ttf` | Tradisional/cetak klasik | `akufadhl/Tuladha-Jejeg-OT` (R.S. Wihananto, konversi OpenType) | OFL 1.1 |

Catatan: **Noto Serif Javanese** tidak tersedia di mirror resmi (Google Fonts
maupun notofonts.github.io mengembalikan 404), sehingga tidak disertakan.
Font pihak ketiga lain (mis. Tuladha Jejeg Graphite asli) dapat diletakkan
manual di folder ini lalu dipakai lewat `--fonts-dir`.
