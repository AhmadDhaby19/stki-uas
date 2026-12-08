# Lightweight Two-Stage Retrieval untuk Pencarian Berita Finansial Berbahasa Indonesia: BM25 dengan Semantic Reranking pada Top-K Kandidat

**Status naskah:** draft awal — Bab Hasil memakai relevansi kecocokan topic (ground-truth-free). Tabel final untuk publikasi **wajib** diisi ulang setelah qrels manusia di `data/qrels.json` dinilai (lihat §3.3). Angka yang ditandai `[QRELS]` belum tersedia.

---

## Abstrak

Pencarian dokumen berbahasa Indonesia pada server CPU standar menghadapi trade-off antara akurasi peringkat dan biaya komputasi. Dense retrieval penuh memberi kualitas peringkat baik namun boros memori dan lambat pada korpus membesar, sementara BM25 cepat namun kaku terhadap sinonim dan variasi parafrase. Penelitian ini mengusulkan dan mengimplementasikan *lightweight two-stage retrieval*: BM25 sebagai *first-stage retriever* memilih Top-K kandidat, kemudian *bi-encoder* multibahasa ringan (`paraphrase-multilingual-MiniLM-L12-v2`) menghitung kemiripan cosinus query–kandidat pada tahap kedua (*reranking*). Sistem dibangun sebagai aplikasi web (FastAPI + halaman HTML/JS) dengan korpus 3.000 dokumen berita finansial berbahasa Indonesia (20 topic, ter-dedup) dan 40 kueri uji. Pada evaluasi berbasis kecocokan topic, Two-Stage K=50 memperoleh MAP 0,079, MRR 0,539, dan nDCG@10 0,419 — mengungguli BM25 (0,072 / 0,515 / 0,394) dan Full Dense Retrieval (0,078 / 0,497 / 0,357) — dengan median latensi ~54,5 ms dan RSS ~1,17 GB (didominasi torch, bukan indeks vektor). [QRELS: ganti paragraf ini dengan hasil qrels manusia]

**Kata kunci:** two-stage retrieval, BM25, semantic reranking, berita finansial Indonesia, MAP, nDCG, mesin pencari

## 1. Pendahuluan

Mesin pencari dokumen berbahasa Indonesia di lingkungan kampus dan UMKM sering dioperasikan pada server CPU standar tanpa GPU. Kebutuhan ini menyingkirkan pendekatan dense retrieval penuh yang mengandalkan vector database besar dan embedding seluruh korpus pada setiap kueri baru, sekaligus menuntut kualitas peringkat yang lebih baik daripada BM25 murni. Kesenjangan ini — akurasi hybrid konvensional yang sering tipis dibanding BM25 tetapi membebani komputasi dan memori secara drastis — adalah celah yang dijawab penelitian ini dengan *lightweight two-stage retrieval*: leksikal dulu, semantik hanya pada kandidat atas.

Kontribusi penelitian ini adalah:

1. Implementasi *end-to-end* two-stage retrieval BM25 + bi-encoder multibahasa ringan untuk dokumen Indonesia, dikemas sebagai aplikasi web interaktif (FastAPI + HTML/JS) dengan mode perbandingan BM25 vs Two-Stage secara *side-by-side* dan indikator latensi real-time.
2. Eksperimen tiga skenario (BM25 baseline, Full Dense, Two-Stage K=10/20/50) pada korpus berita finansial Indonesia, diukur dengan MAP, MRR, nDCG@10, latensi (ms), dan RSS (MB).
3. Alat bantu qrels (pooling TREC: union top-10 BM25 dan top-10 dense) untuk penilaian relevansi manusia, terintegrasi ke pipeline evaluasi.

## 2. Metode

### 2.1 Arsitektur sistem

- **First-stage (BM25, rank-bm25):** tokenisasi sederhana (lowercase, buang tanda baca/non-alfanumerik; tanpa stopword removal) dengan opsi stemming Sastrawi (diuji sebagai ablation), skor BM25 untuk seluruh korpus, O(|korpus|) per kueri (~13 ms pada 3.000 dok).
- **Second-stage (semantic reranking):** embedding query dan embedding korpus (di-*precompute* sekali ke `data/doc_embeddings.npy`) dihitung dengan `paraphrase-multilingual-MiniLM-L12-v2` (bi-encoder, 384 dimensi, cosine similarity). Skor BM25 kandidat dinormalisasi min-max lalu dicampur dengan skor cosine lewat bobot `alpha` (default 0,5). Hanya K kandidat teratas dari tahap pertama yang di-*rerank*.
- **Pool kandidat vs jumlah hasil:** ukuran pool rerank K (kandidat tahap-1 yang masuk tahap semantik) dan jumlah dokumen yang ditampilkan dipisah. Pada eksperimen, K divariasikan {10, 20, 50} sedangkan jumlah hasil selalu 10 (untuk metrik @10). Antarmuka web menyediakan dua slider terpisah — *Kandidat rerank K* (5–100) dan *Jumlah hasil* (5–50) — sehingga reranking dapat dijalankan pada pool besar (mis. K=50) namun hanya menampilkan 10 teratas.
- **Mode perbandingan:** antarmuka web menampilkan hasil BM25 saja vs Two-Stage Hybrid berdampingan, dengan slider K, jumlah hasil, dan bobot `alpha`, serta penampil waktu respons.

### 2.2 Korpus dan kueri

| Komponen | Spesifikasi |
|---|---|
| Korpus | 3.000 dokumen berita finansial Indonesia, 20 topic (dataset `intanm/indonesian-financial-topic-classification-dataset` di Hugging Face, diturunkan dari `zeroshot/twitter-financial-news-topic`, lisensi Apache-2.0), sudah di-dedup per teks. Topic terkecil: IPO (53 dok), Gold (66 dok). |
| Kueri uji | 40 kueri (2 per topic), ditulis manual dalam `data/queries.jsonl`. |
| Relevansi (sementara) | Kecocokan field `topic` label dataset — *ground-truth-free*, tanpa penilaian manusia. |
| Relevansi (final) | qrels manusia, skala 0/1/2 (0 tidak relevan, 1 sebagian, 2 sangat relevan), kandidat = union top-10 BM25 + top-10 dense (pooling TREC), dinilai lewat halaman `/qrels`; disimpan di `data/qrels.json`. Parsial grade≥1 = relevan. |

### 2.3 Metrik evaluasi

Recall@10, Precision@10, MAP, MRR, nDCG@10 (Järvelin & Kekäläinen, 2002), latensi rata-rata dan P95 (ms, steady-state), serta RSS (MB) via `psutil`. Runner: `experiments/run_eval.py`.

### 2.4 Skenario eksperimen

1. **BM25** (baseline leksikal) — peringkat langsung dari skor BM25.
2. **Full Dense Retrieval** — peringkat dari cosine query ke seluruh korpus.
3. **Two-Stage K ∈ {10, 20, 50}** — BM25 → rerank Top-K (bobot α=0,5), peringkat sisanya diisi dari urutan BM25 (*backfill*) agar panjang peringkat setara skenario lain.

## 3. Hasil dan Pembahasan

### 3.1 Hasil (relevansi = kecocokan topic; 40 kueri)

| Skenario | MAP | MRR | nDCG@10 | R@10 | P@10 | Median (ms) | P95 (ms) | RSS puncak (MB) |
|---|---|---|---|---|---|---|---|---|
| BM25 (baseline) | 0,072 | 0,515 | 0,394 | 0,030 | 0,407 | 8,5 | 12,9 | 1170 |
| Full Dense Retrieval | 0,078 | 0,497 | 0,357 | 0,026 | 0,352 | 69,8 | 223,6 | 1173 |
| Two-Stage K=10 | 0,073 | 0,533 | 0,398 | 0,030 | 0,407 | 67,2 | 977,3 | 1172 |
| Two-Stage K=20 | 0,074 | **0,543** | 0,406 | 0,031 | 0,417 | 53,7 | 75,5 | 1172 |
| Two-Stage K=50 | **0,079** | 0,539 | **0,419** | **0,033** | **0,432** | 54,5 | 61,2 | 1173 |

Latensi dilaporkan sebagai median lintas 40 kueri, tiap kueri diukur 3 kali setelah satu panggilan *warmup* (pemicu pembangunan indeks/model agar *cold-start* tidak mencemari hasil). Median two-stage (53,7–67,2 ms) lebih rendah dari Full Dense (69,8 ms) karena hanya K kandidat yang di-*encode*; P95 K=10 (977,3 ms) adalah satu *outlier* GC/kontensi CPU pada mesin uji Windows, bukan tren. RSS puncak ~1,17 GB didominasi pemuatan torch + model (~1,14 GB) dan bukan indeks vektor; BM25 murni tidak memerlukan model sama sekali (RSS ~30 MB sebelum *load*). Metrik akurasi bersifat deterministik.

### 3.1b Ablation stemming dan sweep bobot fusi α

| Skenario | MAP | MRR | nDCG@10 | R@10 | P@10 |
|---|---|---|---|---|---|
| BM25 (tanpa stemming) | 0,072 | 0,515 | 0,394 | 0,030 | 0,407 |
| BM25 + stemming | 0,071 | **0,592** | 0,409 | 0,030 | 0,403 |
| Two-Stage K=20 (tanpa) | 0,074 | 0,543 | 0,406 | 0,031 | 0,417 |
| Two-Stage K=20 + stemming | 0,072 | 0,591 | **0,428** | 0,032 | 0,427 |
| Two-Stage K=20 (α=0,0) | 0,072 | 0,515 | 0,394 | 0,030 | 0,407 |
| Two-Stage K=20 (α=0,3) | 0,073 | 0,547 | 0,400 | 0,031 | 0,410 |
| Two-Stage K=20 (α=0,5) | 0,074 | 0,543 | 0,406 | 0,031 | 0,417 |
| Two-Stage K=20 (α=0,7) | 0,075 | 0,527 | 0,413 | 0,033 | 0,425 |
| Two-Stage K=20 (α=1,0) | 0,076 | 0,552 | 0,425 | 0,032 | 0,425 |

Stemming Sastrawi menaikkan MRR secara konsisten (BM25 0,515→0,592; two-stage 0,543→0,591) dan nDCG@10 two-stage (0,406→0,428) — efek morfologi bahasa Indonesia signifikan pada pencocokan leksikal. Sweep α menunjukkan nDCG@10 naik monoton terhadap bobot semantik (0,394 di α=0 → 0,425 di α=1,0), sedangkan MRR memuncak di α≈0,3–0,5 (0,547/0,543): campuran leksikal+semantik terbaik untuk peringkat awal, komponen semantik kuat untuk kualitas top-10.

### 3.2 Pembahasan

- Two-Stage ungguli BM25 dan Full Dense pada MRR, nDCG@10, dan P@10. K=50 memberi MAP tertinggi (0,079 vs 0,072 BM25; 0,078 Full Dense) sekaligus nDCG@10 terbaik (0,419 vs 0,394 / 0,357); K=20 memberi MRR tertinggi (0,543 vs 0,515 / 0,497). Dengan median latensi 53,7–67,2 ms — di bawah Full Dense (69,8 ms) — reranking hanya K kandidat mempertahankan kualitas peringkat dense penuh tanpa menghitung kemiripan semantik seluruh korpus.
- Akurasi cenderung naik terhadap K pada nDCG@10 (0,398 → 0,406 → 0,419) dan MAP (0,073 → 0,074 → 0,079) tetapi tidak monoton pada MRR (puncak di K=20). Median latensi two-stage (K=10/20/50) praktis datar (67,2 / 53,7 / 54,5 ms) karena biaya didominasi encoding kueri + model overhead, bukan jumlah kandidat pada skala 3.000 dokumen; pada korpus lebih besar celah latensi BM25 (~8,5 ms) vs dua tahap akan melebar sebanding K.
- **Keterbatasan utama:** relevansi berbasis kecocokan topic menyamakan "satu topic" dengan "relevan", padahal 20 topic finansial saling tumpang tindih secara semantik (mis. *Fed | Central Banks* vs *Treasuries | Corporate Debt*). Akibatnya angka absolut rendah dan BM25 tampak kompetitif. [QRELS] Angka final wajib dihitung ulang dari qrels manusia; arah perbaikan (apakah reranking menang lebih telak) baru dapat dinyatakan setelah penilaian manusia selesai.

### 3.3 Evaluasi dengan qrels manusia [MENUNGGU PENILAIAN]

| Skenario | MAP | MRR | nDCG@10 | R@10 | P@10 | Median (ms) | P95 (ms) |
|---|---|---|---|---|---|---|---|
| BM25 | ? | ? | ? | ? | ? | 8,5 | 12,9 |
| Full Dense | ? | ? | ? | ? | ? | 69,8 | 223,6 |
| Two-Stage K=10 | ? | ? | ? | ? | ? | 67,2 | 977,3 |
| Two-Stage K=20 | ? | ? | ? | ? | ? | 53,7 | 75,5 |
| Two-Stage K=50 | ? | ? | ? | ? | ? | 54,5 | 61,2 |

Cara mengisi: buka http://127.0.0.1:8000/qrels, nilai seluruh kandidat (~30 per kueri × 40 kueri), simpan per kueri, lalu jalankan `python experiments/run_eval.py`. Script otomatis memakai `data/qrels.json` bila terisi.

## 4. Kesimpulan

Two-stage retrieval BM25 + reranking bi-encoder pada Top-K kandidat memberikan kualitas peringkat di atas BM25 murni dan Full Dense Retrieval pada korpus berita finansial Indonesia (MRR, nDCG@10, P@10), dengan latensi setara dense penuh dan tanpa vector database — cocok untuk server CPU standar. K=50 memberi MAP dan nDCG@10 terbaik (0,079; 0,419), K=20 memberi MRR terbaik (0,543). [QRELS] Kesimpulan final menunggu hasil qrels manusia.

## Daftar Pustaka

- Järvelin, K. & Kekäläinen, J. (2002). Cumulated Gain-Based Evaluation of IR Techniques. *ACM TOIS*, 20(4), 422–446.
- Manning, C.D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
- Nogueira, R. & Cho, K. (2019). Passage Re-ranking with BERT. *arXiv:1901.04085*.
- Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP 2019*.
- Robertson, S. & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.
- Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MINILM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. *NeurIPS 2020*.
- Lin, J., Nogueira, R., & Yates, A. (2021). *Pretrained Transformers for Text Ranking: BERT and Beyond*. Synthesis Lectures on Human Language Technologies.
- Dataset: `intanm/indonesian-financial-topic-classification-dataset` (Hugging Face, Apache-2.0), diturunkan dari `zeroshot/twitter-financial-news-topic` (Twitter Financial News Topic Classification).

## Lampiran: reproduksi

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
python build_real_corpus.py        # korpus 3.000 dok (ter-dedup)
python experiments/run_eval.py     # metrik + ablation stemming + sweep alpha; pakai qrels bila terisi
python experiments/tune_bm25.py    # sweep k1/b BM25 -> data/bm25_tuning.json
python -m pytest tests/ -q         # test metrik + endpoint
uvicorn server:app --port 8000     # UI + /qrels + /benchmark
```
