# DESIGN.md · Two-Stage Retrieval

Arah visual: **kertas oksida**. Kertas hangat, tinta coklat tua, satu aksen
merah bata. Pemilik project menolak slate gelap dan hijau neon karena terbaca
sebagai palet AI generik, lalu memilih family editorial ini. Hanya tema terang
yang dikirim, tanpa switcher.

Dial: **ENERGY 2 / RHYTHM 1 / MOTION 2**. ENERGY 2 berasal dari detail data dan
umpan balik, bukan dekorasi. MOTION 2 dipakai karena ada transisi 0,15 s dan
indikator progres saat memuat, tanpa scroll-reveal atau parallax.

## Override yang dicatat

Arah "lab riset gelap" sebelumnya dipilih pemilik project, lalu ditolak karena
warnanya dianggap ngeslop. Alasan penolakannya dicatat supaya keputusan tidak
berulang: near-black slate dipasangkan hijau neon `#4ade80`, dan hijau itu
dipakai di hampir setiap status sehingga berhenti menjadi aksen. Arah baru
memakai kertas hangat dan satu merah bata yang tidak seterang neon.

## Keputusan dan alasan

- **Kertas hangat, tanpa gradien.** Latar memberi kesan halaman berita, bukan
  dashboard gelap. Kontras tinta tetap tinggi untuk pembacaan panjang.
- **Satu aksen merah bata.** Hanya untuk tombol Cari, fokus, halaman aktif,
  tanda peringkat naik, batang latensi terakhir, dan status grade 2. Tautan,
  nilai slider, dan angka telemetri sengaja dikembalikan ke tinta supaya aksen
  tidak tersebar.
- **Serif untuk judul dan isi berita.** Judul halaman dan potongan artikel
  terbaca seperti kolom koran, sesuai isi korpus.
- **Hero simetris seperti mesin pencari.** Judul, kolom cari, angka korpus, dan
  contoh kueri berada di sumbu tengah halaman, karena tugas tunggal layar awal
  adalah meminta kueri. Setelah hasil pertama muncul, hero menyusut jadi bilah
  cari ringkas: subjudul dan contoh kueri hilang, judul mengecil, kolom cari
  tetap di tengah. Hasil dan telemetri tetap rata kiri supaya nomor peringkat
  dan potongan berita mudah dipindai.
- **Sans untuk kontrol.** Label, tombol, dan opsi pencarian terasa seperti
  alat, bukan artikel.
- **Mono hanya untuk angka dan metadata.** Skor, K, α, garis waktu latensi,
  dan tabel sejajar. Monospace tidak dipakai untuk judul besar atau seluruh
  antarmuka.
- **Tanpa bayangan dekoratif.** Pemisah memakai garis rambut. Bayangan hanya
  untuk dialog, karena dialog berada di atas halaman.
- **Grafik 12 latensi terakhir.** Batang memakai `total_ms` asli dari respons
  API. Grafik menjawab apakah pencarian terakhir lebih lambat dari sebelumnya.
- **Tepi kiri merah pada baris yang naik peringkat.** Menandai `rank_delta > 0`,
  status nyata hasil perbandingan dua peringkat. Baris lain memakai batas
  transparan supaya kolom tetap sejajar.
- **Chip delta dan transisi hover.** Chip memberi bentuk pada arah peringkat.
  Transisi 0,15 s memberi umpan balik saat kontrol disentuh, dan dimatikan
  bila pengguna meminta pengurangan gerak.
- **Status error memakai merah lebih gelap.** Satu warna fungsional di luar
  palet inti, supaya pesan gagal tidak tertukar dengan aksen utama.

## Palet

| Token | Nilai | Alasan |
|---|---|---|
| `--bg` | `#f4f0e6` | Kertas hangat, latar halaman. |
| `--surface` | `#fbf8f1` | Satu tingkat lebih terang untuk header, panel, tabel, dialog. |
| `--surface-2` | `#ece6d8` | Latar hover dan kepala tabel. |
| `--ink` | `#1d1b18` | Tinta coklat tua, 15:1 di kertas. |
| `--ink-soft` | `#38342d` | Isi dokumen dan teks pendukung, 10:1. |
| `--muted` | `#6b6255` | Label dan metadata, 5:1 di kertas. |
| `--rule` / `--rule-strong` | `#d8d0c0` / `#8d8170` | Garis pemisah / batas kontrol, 3,3:1 untuk batas kontrol. |
| `--accent` | `#a84322` | Merah bata, 5,3:1 di kertas. Teks terang di atasnya 5,8:1. |
| `--accent-strong` | `#8e361c` | Versi lebih gelap untuk teks kecil di atas wash, 5,7:1. |
| `--accent-wash` | `#efdcd2` | Latar sorotan kata kunci dan chip delta. |
| `--error` | `#8a2b1f` | Status gagal saja. |

## Tipografi

- **Serif** (`Iowan Old Style` → `Palatino Linotype` → `Palatino` → `Georgia`):
  judul hero, judul halaman, judul dokumen, isi berita. Font tersedia lokal,
  tanpa unduh.
- **Sans** (`Segoe UI` → `system-ui`): label, tombol, opsi, metadata umum.
- **Mono** (`Cascadia Mono` → `Consolas` → `Liberation Mono`): skor, angka
  telemetri, peringkat, dan tabel. Angka sejajar tanpa mendominasi halaman.
- Tanpa monospace untuk judul besar dan tanpa label uppercase ber-tracking
  lebar.

## Bentuk dan gerak

- Radius 4px untuk kontrol, panel, dan dialog. Tidak ada bentuk pil.
- Garis rambut 1px memisahkan baris; garis 2px hanya di kepala hasil.
- Bayangan hanya pada dialog. Tidak ada glow atau cahaya di latar.
- Gerak hanya hover/focus, indikator progres saat memuat, dan transisi warna
  0,15 s. Grafik latensi memakai batang statis.

## Alur pencarian

- Halaman pencarian dibuka dengan hero simetris di tengah: judul, kolom cari,
  satu baris angka korpus, contoh kueri, lalu tombol "Opsi pencarian". Setelah
  pencarian pertama, hero menjadi bilah cari ringkas dan hasil rata kiri di
  bawahnya.
- Filter (mode, K, jumlah hasil, α, stemming) langsung menjalankan ulang
  pencarian setelah jeda 300 ms. Tombol Cari tetap ada untuk kueri baru.
- Telemetri dan hasil muncul di bawah opsi, panel opsi tetap terbuka saat
  filter diubah.
- Halaman Nilai relevansi memakai dua panel: daftar kueri di kiri, kandidat di
  kanan. Di layar sempit panel menumpuk.
- Halaman Benchmark memakai satu blok parameter dan tabel hasil yang bisa
  digulir mendatar di layar sempit.

## Motif identitas

Indeks bernomor di margin kiri, tepi kiri merah untuk kenaikan peringkat, dan
garis rambut pemisah baris. Muncul di daftar hasil (01, 02, 03 dengan penanda
peringkat) dan di daftar kueri qrels (hitungan `0/20`). Serif pada judul dan
merah bata yang jarang mengikat ketiga halaman.

## Aturan isi

- Tidak ada angka karangan: jumlah dokumen dari `/api/health`, jumlah kueri dari
  `/api/qrels/coverage`, latensi dan RAM dari respons `/api/search`, metrik dari
  `/api/benchmark`.
- Contoh kueri di hero adalah kueri asli dari `data/queries.jsonl`.
- Tidak ada logo, avatar, atau ilustrasi buatan. Merek ditulis sebagai teks.
- Hanya tema terang yang dikirim. Jika tema gelap dibuat nanti, kedua mode
  harus diuji ulang (R-34).
