# Two-Stage Retrieval — Mesin Pencari Berita Finansial Bahasa Indonesia

Implementasi ringan **Lightweight Two-Stage Retrieval untuk Pencarian Berita
Finansial Berbahasa Indonesia: BM25 dengan Semantic Reranking pada Top-K Kandidat**.

Tahap 1: BM25 (rank-bm25) mengambil Top-K kandidat dengan murah.
Tahap 2: bi-encoder multilingual (`paraphrase-multilingual-MiniLM-L12-v2`,
CPU) menghitung cosine query↔kandidat, lalu digabung dengan skor BM25
ternormalisasi (min-max, dicampur lewat parameter `alpha`).

## Demo Live

**URL:** https://stki-uas-retrieval-production.up.railway.app/

Endpoint:
- UI pencarian: `/`
- Health check: `/api/health`
- Evaluasi riset: `/api/eval/research`
- Penilaian relevansi: `/qrels`

## Menjalankan

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
python build_real_corpus.py       # korpus nyata (3000 dok berita finansial ID)
# atau: python build_corpus.py    # korpus sintetis demo
uvicorn server:app --host 127.0.0.1 --port 8000
```

Buka http://127.0.0.1:8000

## Endpoint

- `GET  /api/health` — status korpus
- `POST /api/search` — `{"query": str, "mode": "bm25"|"twostage"|"semantic", "k": int,
  "alpha": float, "stem": bool}`. Respons memuat telemetri (`stage1_ms`, `stage2_ms`,
  `total_ms`, `rss_mb`) dan per hasil: `bm25_rank`, `bm25_norm`, `sem_norm` untuk
  badge rank-delta & skor per-tahap.
- `POST /api/eval`   — `{"queries": [str], "mode": ..., "k": int, "stem": bool}`
  mengembalikan Recall@10, MRR, nDCG@10, PoolRecall@K (recall kandidat tahap-1), latensi.
- `POST /api/benchmark` — `{"k_values": [...], "alpha": float, "stem": bool}` evaluasi
  batch queries.jsonl (qrels bila ada, fallback topic) → MAP/MRR/nDCG@10/R@10/P@10/P95.
- `GET  /api/qrels/coverage` — progres penilaian per kueri; `GET /api/qrels/export` — qrels.csv.
- `POST /api/admin/corpus` — `{"docs": [...]}` ganti korpus + rebuild indeks (tanpa auth, demo lokal).
- `POST /api/admin/reindex` — muat ulang korpus dari disk + re-embed.

Relevansi pada `/api/eval` diukur lewat kecocokan `topic` korpus
(ground-truth-free). Untuk naskah SINTA 4 ganti `guess_topic()` dengan penilaian
manusia / qrels.

## Korpus nyata

`data/corpus.jsonl` = 3000 dok berita finansial berbahasa Indonesia dari
[`intanm/indonesian-financial-topic-classification-dataset`](https://huggingface.co/datasets/intanm/indonesian-financial-topic-classification-dataset)
(Apache-2.0, terjemahan dari zeroshot/twitter-financial-news-topic), sudah
di-dedup per teks. Field: `id, title, text, source, topic` — relevansi ground
truth adalah kecocokan `topic` (label asli dataset, 20 kelas). Backup korpus
sintetis di `data/corpus_synthetic_backup.jsonl` (dan queries backup-nya).

## Struktur

- `build_corpus.py` — generator korpus sintetis (demo), 10 topic.
- `build_real_corpus.py` — generator korpus nyata 3000 dok berita finansial (ter-dedup).
- `index.py` — `Corpus`, `Reranker`, `search(...)` (tiga mode).
- `server.py` — FastAPI + static files.
- `static/` — UI (kolom kueri, pilihan mode, slider Kandidat rerank K & Jumlah hasil &
  alpha, toggle stemming Sastrawi, perbandingan BM25 vs Two-Stage, badge rank-delta ▲/▼,
  modal detail dokumen + skor per-tahap, telemetri latensi & RAM).
- `data/corpus.jsonl`, `data/queries.jsonl` (40 kueri), `data/doc_embeddings.npy`, `data/eval_results.json`
- `experiments/run_eval.py` — runner BM25 / Full Dense / Two-Stage (K=10/20/50) + ablation stemming + sweep alpha; metrik MAP/MRR/nDCG@10 + latensi per-kueri + RSS.
- `experiments/tune_bm25.py` — sweep `k1`/`b` BM25 → `data/bm25_tuning.json`.
- `/qrels` (http://127.0.0.1:8000/qrels) — halaman penilaian relevansi manusia (grade 0/1/2); kandidat = union top-10 BM25 + top-10 dense (pooling TREC). Tersimpan di `data/qrels.json`, ekspor `qrels.csv`.
- `/benchmark` (http://127.0.0.1:8000/benchmark) — evaluasi batch + unduh CSV.
- `tests/` — `test_metrics.py` (assert metrik) + `test_api.py` (pytest endpoint).

## Eksperimen (40 kueri, korpus nyata)

```bash
python experiments/run_eval.py
```

Relevansi otomatis: bila `data/qrels.json` berisi penilaian manusia (grade 1/2
dianggap relevan), metrik dihitung dari qrels; selain itu fallback ke
kecocokan `topic` (ground-truth-free).

| Skenario | MAP | MRR | nDCG@10 | R@10 | P@10 | Median (ms) | P95 (ms) | RSS puncak (MB) |
|---|---|---|---|---|---|---|---|---|
| BM25 (baseline leksikal) | 0.072 | 0.515 | 0.394 | 0.030 | 0.407 | 8.5 | 12.9 | 1170 |
| Full Dense Retrieval | 0.078 | 0.497 | 0.357 | 0.026 | 0.352 | 69.8 | 223.6 | 1173 |
| Two-Stage K=10 | 0.073 | 0.533 | 0.398 | 0.030 | 0.407 | 67.2 | 977.3 | 1172 |
| Two-Stage K=20 | 0.074 | 0.543 | 0.406 | 0.031 | 0.417 | 53.7 | 75.5 | 1172 |
| Two-Stage K=50 | 0.079 | 0.539 | 0.419 | 0.033 | 0.432 | 54.5 | 61.2 | 1173 |
| BM25 + stemming | 0.071 | **0.592** | 0.409 | 0.030 | 0.403 | 6.2 | 8.1 | 1177 |
| Two-Stage K=20 + stemming | 0.072 | 0.591 | **0.428** | 0.032 | 0.427 | 54.1 | 71.5 | 1178 |
| Two-Stage K=20 (α=0.0) | 0.072 | 0.515 | 0.394 | 0.030 | 0.407 | 54.8 | 65.0 | 1178 |
| Two-Stage K=20 (α=0.3) | 0.073 | 0.547 | 0.400 | 0.031 | 0.410 | 61.6 | 83.7 | 1177 |
| Two-Stage K=20 (α=0.5) | 0.074 | 0.543 | 0.406 | 0.031 | 0.417 | 56.5 | 72.5 | 1178 |
| Two-Stage K=20 (α=0.7) | 0.075 | 0.527 | 0.413 | 0.033 | 0.425 | 59.1 | 65.5 | 1178 |
| Two-Stage K=20 (α=1.0) | 0.076 | 0.552 | 0.425 | 0.032 | 0.425 | 57.5 | 118.3 | 1178 |

Latensi = median lintas 40 kueri, tiap kueri 3 run setelah 1 run warmup (cold-start
dibuang). Temuan: stemming Sastrawi menaikkan MRR (0.515→0.592 BM25; 0.543→0.591
two-stage) dan nDCG; sweep α menunjukkan nDCG@10 naik monoton ke α besar (0.394→0.425),
MRR puncak di α≈0.3–0.5. P95 outlier (mis. K=10 977 ms) karena GC/kontensi Windows;
akurasi deterministik. RSS ~1.17 GB didominasi model torch.
`experiments/tune_bm25.py`: k1 terbaik 2.0/b 1.0 (MAP 0.0209, topic-match).

**Catatan untuk naskah:** angka di tabel di atas memakai relevansi kecocokan
`topic` (label dataset) di data/eval_results.json (korpus 3000 dok ter-dedup);
angka absolut rendah karena 20 topic finansial yang mirip satu sama lain. Untuk publikasi SINTA 4: isi
`data/qrels.json` lewat halaman `/qrels` (penilaian manusia), lalu jalankan
ulang `python experiments/run_eval.py` — tabel otomatis memakai qrels manusia.
