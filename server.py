"""FastAPI server for the two-stage retrieval search engine.

Endpoints:
  GET  /                  -> static/index.html (the search UI)
  GET  /api/health        -> corpus size + loader status
  GET  /api/doc/{id}      -> one document
  POST /api/search        -> query {query, mode, k, alpha}
  POST /api/eval          -> offline evaluation (Recall@k, MRR, nDCG@10, avg latency)
  GET  /qrels             -> halaman penilaian relevansi manusia
  GET  /api/qrels/pool    -> pool kandidat per kueri (pooling TREC)
  POST /api/qrels         -> simpan penilaian relevansi
  GET  /api/eval/research -> evaluasi penuh 40 kueri riset (MAP/MRR/nDCG@10/RSS); pakai qrels bila ada

Run:  .venv/Scripts/python -m uvicorn server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import psutil
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import index as ix

BASE = Path(__file__).parent
DATA = BASE / "data"
_PROC = psutil.Process(os.getpid())

app = FastAPI(title="Two-Stage Retrieval Bahasa Indonesia", version="1.0.0")


@app.middleware("http")
async def no_cache_frontend(request: Request, call_next):
    """Halaman dan aset frontend selalu divalidasi ulang supaya edit CSS/JS
    langsung terpakai setelah refresh, bukan tersangkut cache browser."""
    response = await call_next(request)
    path = request.url.path
    if path in ("/", "/qrels", "/benchmark") or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _rss_mb() -> float:
    return round(_PROC.memory_info().rss / (1024 * 1024), 1)


class SearchRequest(BaseModel):
    query: str
    mode: str = "twostage"  # bm25 | semantic | twostage
    k: int = 20          # ukuran pool kandidat yang di-rerank
    top_n: int | None = None  # jumlah hasil tampil; default = k
    alpha: float = 0.5
    stem: bool = False


class EvalRequest(BaseModel):
    queries: list[str]
    mode: str = "twostage"
    k: int = 20
    alpha: float = 0.5
    stem: bool = False


@app.get("/")
def home():
    p = BASE / "static" / "index.html"
    if not p.exists():
        return JSONResponse({"detail": "frontend missing"}, status_code=503)
    return FileResponse(p)


@app.get("/api/health")
def health():
    return {"status": "korpus", "docs": len(STATE.docs)}


@app.get("/api/doc/{doc_id}")
def get_doc(doc_id: int):
    i = STATE.id_to_idx.get(doc_id)
    return STATE.docs[i] if i is not None else JSONResponse({"detail": "not found"}, status_code=404)


@app.post("/api/search")
def search(req: SearchRequest):
    top_n = req.top_n if req.top_n is not None else req.k
    rows, timings = ix.search(
        STATE, RERANKER, req.query, req.mode,
        min(req.k, ix.MAX_K), req.alpha, req.stem, min(top_n, ix.MAX_K),
    )
    timings["rss_mb"] = _rss_mb()
    return {
        "query": req.query,
        "mode": req.mode,
        "k": req.k,
        "top_n": top_n,
        "alpha": req.alpha,
        "stem": req.stem,
        "timings": timings,
        "count": len(rows),
        "results": [
            {
                "id": STATE.docs[r["idx"]]["id"],
                "title": STATE.docs[r["idx"]]["title"],
                "text": STATE.docs[r["idx"]]["text"],
                "source": STATE.docs[r["idx"]]["source"],
                "topic": STATE.docs[r["idx"]].get("topic"),
                "score": round(r["score"], 4),
                "rank": n + 1,
                "bm25_rank": r["bm25_rank"],
                "bm25_norm": None if r["bm25_norm"] is None else round(r["bm25_norm"], 4),
                "sem_norm": None if r["sem_norm"] is None else round(r["sem_norm"], 4),
            }
            for n, r in enumerate(rows)
        ],
    }


@app.post("/api/eval")
def eval_endpoint(req: EvalRequest):
    """Offline evaluation. Relevance = result topic matches query topic."""
    res = []
    for q in req.queries:
        topic = guess_topic(q)
        if topic is None:
            continue
        relevant = {i for i, d in enumerate(STATE.docs) if d.get("topic") == topic}
        rows, timings = ix.search(STATE, RERANKER, q, req.mode, min(req.k, ix.MAX_K), req.alpha, req.stem)
        ranked_ids = [r["idx"] for r in rows]
        # Stage-1 candidate pool recall@K: how many relevant docs BM25
        # surfaced into the top-K pool that stage 2 reranks.
        pool = set(np_top(STATE, STATE.bm25_for(req.stem).get_scores(ix.tokenize(q, stem=req.stem)), min(req.k, ix.MAX_K)))
        pool_recall = len(pool & relevant) / len(relevant) if relevant else 0.0
        recalled = [i for i in ranked_ids[:10] if i in relevant]
        recall10 = len(recalled) / len(relevant) if relevant else 0.0
        rr = 0.0
        for pos, i in enumerate(ranked_ids, 1):
            if i in relevant:
                rr = 1 / pos
                break
        dcg = sum(1 / math.log2(r + 2) for r, i in enumerate(ranked_ids[:10]) if i in relevant)
        ideal = sum(1 / math.log2(r + 2) for r in range(min(len(relevant), 10)))
        ndcg = dcg / ideal if ideal else 0.0
        res.append({
            "query": q,
            "topic": topic,
            "n_relevant": len(relevant),
            "recall10": round(recall10, 4),
            "mrr": round(rr, 4),
            "ndcg10": round(ndcg, 4),
            "latency_ms": round(timings["total_ms"], 2),
            "pool_recall_at_k": round(pool_recall, 4),
        })
    if not res:
        return {"results": [], "summary": None}
    agg = {
        "n": len(res),
        "recall10": round(sum(r["recall10"] for r in res) / len(res), 4),
        "mrr": round(sum(r["mrr"] for r in res) / len(res), 4),
        "ndcg10": round(sum(r["ndcg10"] for r in res) / len(res), 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in res) / len(res), 2),
        "pool_recall_at_k": round(sum(r["pool_recall_at_k"] for r in res) / len(res), 4),
    }
    return {"results": res, "summary": agg}


def np_top(corpus, scores, n):
    return [int(i) for i in np.argsort(-np.asarray(scores))[:n]]


@app.get("/api/eval/research")
def eval_research():
    """Hasil eksperimen penuh 40 kueri (diekspor oleh experiments/run_eval.py).

    Baca ulang file ekspor agar angka identik dengan naskah; tidak menghitung
    ulang di server. Menambahkan status qrels + deteksi hasil basi (stale).
    """
    res_path = DATA / "eval_results.json"
    if not res_path.exists():
        return JSONResponse({"detail": "data/eval_results.json belum ada. Jalankan experiments/run_eval.py"}, status_code=503)
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception:
        return JSONResponse({"detail": "data/eval_results.json rusak. Jalankan ulang experiments/run_eval.py"}, status_code=503)
    qrels = _load_qrels()
    qrels_path = DATA / "qrels.json"
    meta_path = DATA / "qrels_meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    judged = sum(1 for v in qrels.values() if v)
    stale = qrels_path.exists() and res_path.exists() and qrels_path.stat().st_mtime > res_path.stat().st_mtime
    return {
        "corpus_docs": data.get("corpus_docs"),
        "queries": data.get("queries"),
        "relevance": data.get("relevance"),
        "qrels_source": meta.get("source", "human" if judged else "none (fallback topic match)"),
        "qrels_judged_queries": judged,
        "stale": bool(stale),
        "rss_baseline_mb": data.get("rss_baseline_mb"),
        "rss_after_model_load_mb": data.get("rss_after_model_load_mb"),
        "rss_final_mb": data.get("rss_final_mb"),
        "results": data.get("results", []),
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(res_path.stat().st_mtime)),
    }


QRELS = DATA / "qrels.json"
QUERIES = DATA / "queries.jsonl"


def _load_qrels():
    if not QRELS.exists():
        return {}
    try:
        return json.loads(QRELS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_queries():
    if not QUERIES.exists():
        return []
    return [json.loads(l) for l in QUERIES.read_text(encoding="utf-8").splitlines() if l.strip()]


@app.get("/qrels")
def qrels_page():
    p = BASE / "static" / "qrels.html"
    if not p.exists():
        return JSONResponse({"detail": "qrels page missing"}, status_code=503)
    return FileResponse(p)


@app.get("/benchmark")
def benchmark_page():
    p = BASE / "static" / "benchmark.html"
    if not p.exists():
        return JSONResponse({"detail": "benchmark page missing"}, status_code=503)
    return FileResponse(p)


@app.get("/api/qrels/pool")
def qrels_pool():
    """Daftar kueri + kandidat untuk dinilai manusia.

    Kandidat = union top-10 BM25 dan top-10 Full Dense (aturan pooling TREC).
    Judging default dari file qrels.json bila sudah ada.
    """
    queries = _load_queries()
    if not queries:
        return JSONResponse({"detail": "data/queries.jsonl belum ada/kosong"}, status_code=503)
    qrels = _load_qrels()
    out = []
    for q in queries:
        text = q["query"]
        bm25_idx = np_top(STATE, STATE.bm25.get_scores(ix.tokenize(text)), 10)
        dense = ix.search(STATE, RERANKER, text, "semantic", 10)[0]
        dense_idx = [r["idx"] for r in dense]
        cand_ids, seen = [], set()
        for i in list(bm25_idx) + list(dense_idx):
            if i not in seen:
                seen.add(i)
                cand_ids.append(i)
        judged = qrels.get(q["id"], {})
        out.append({
            "id": q["id"],
            "query": text,
            "topic": q.get("topic"),
            "candidates": [
                {
                    "id": STATE.docs[i]["id"],
                    "title": STATE.docs[i]["title"],
                    "text": STATE.docs[i]["text"],
                    "source": STATE.docs[i]["source"],
                    "topic": STATE.docs[i].get("topic"),
                    "rel": int(judged.get(str(STATE.docs[i]["id"]), -1)),
                }
                for i in cand_ids
            ],
        })
    return {"queries": out, "judged_queries": sum(1 for v in qrels.values() if v)}


class QrelsSave(BaseModel):
    query_id: str
    judgments: dict[str, int]  # doc_id -> 0/1/2


@app.post("/api/qrels")
def qrels_save(req: QrelsSave):
    qrels = _load_qrels()
    cur = qrels.get(req.query_id, {})
    for doc_id, rel in req.judgments.items():
        if int(rel) < 0:
            cur.pop(str(doc_id), None)
        else:
            cur[str(doc_id)] = int(rel)
    if cur:
        qrels[req.query_id] = cur
    else:
        qrels.pop(req.query_id, None)
    QRELS.write_text(json.dumps(qrels, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"ok": True, "query_id": req.query_id, "judged_docs": len(cur), "total_queries_judged": len(qrels)}


@app.get("/api/qrels/coverage")
def qrels_coverage():
    """Progres penilaian qrels per kueri (dasar validasi sebelum ekspor)."""
    queries = _load_queries()
    qrels = _load_qrels()
    per = []
    for q in queries:
        judged = qrels.get(q["id"], {})
        per.append({"id": q["id"], "query": q["query"], "judged": len(judged)})
    total = sum(1 for p in per if p["judged"] > 0)
    return {"total_queries": len(queries), "judged_queries": total, "per_query": per}


@app.get("/api/qrels/export")
def qrels_export():
    """Ekspor qrels ke CSV (query_id,doc_id,relevance) untuk lampiran naskah."""
    queries = _load_queries()
    qrels = _load_qrels()
    order = {q["id"]: n for n, q in enumerate(queries)}
    lines = ["query_id,doc_id,relevance"]
    for qid in sorted(qrels, key=lambda k: order.get(k, 1 << 30)):
        for doc_id, rel in sorted(qrels[qid].items(), key=lambda kv: int(kv[0])):
            lines.append(f"{qid},{doc_id},{int(rel)}")
    body = "\ufeff" + "\r\n".join(lines)
    return JSONResponse({"csv": body, "rows": len(lines) - 1, "queries": len(qrels)})


class BenchmarkRequest(BaseModel):
    k_values: list[int] = [10, 20, 50]
    alpha: float = 0.5
    stem: bool = False
    use_qrels: bool = True


@app.post("/api/benchmark")
def benchmark(req: BenchmarkRequest):
    """Evaluasi batch bervariasi K memakai queries.jsonl + qrels.json.

    Metrik: MAP, MRR, nDCG@10, Recall@10, P@10, latensi (+P95). Bila qrels
    kosong, fallback ke kecocokan topic (ground-truth-free).
    """
    queries = _load_queries()
    if not queries:
        return JSONResponse({"detail": "data/queries.jsonl belum ada"}, status_code=503)
    qrels = _load_qrels() if req.use_qrels else {}
    id_to_idx = STATE.id_to_idx
    if qrels:
        relevant_by_query = {
            q["id"]: {id_to_idx[int(d)] for d, g in qrels.get(q["id"], {}).items()
                      if int(g) >= 1 and int(d) in id_to_idx}
            for q in queries
        }
        relevance = "human qrels (grade>=1)"
    else:
        relevant_by_query = {q["id"]: {i for i, d in enumerate(STATE.docs) if d.get("topic") == q["topic"]}
                             for q in queries}
        relevance = "topic match (ground-truth-free)"

    scenario_list = [("BM25 (baseline)", "bm25", 50)] + [
        (f"Two-Stage K={k}", "twostage", k) for k in req.k_values
    ]
    summary = []
    for name, mode, k in scenario_list:
        aps, rrs, ndcgs, recs, precs, lats = [], [], [], [], [], []
        for q in queries:
            t0 = time.perf_counter()
            rows, _ = ix.search(STATE, RERANKER, q["query"], mode, k, req.alpha, req.stem)
            lats.append((time.perf_counter() - t0) * 1000)
            ranked = [r["idx"] for r in rows]
            rel = relevant_by_query.get(q["id"], set())
            if not rel:
                continue
            top = [d for d in ranked[:10] if d in rel]
            recs.append(len(top) / len(rel))
            precs.append(len(top) / 10)
            rr = next((1 / p for p, d in enumerate(ranked, 1) if d in rel), 0.0)
            rrs.append(rr)
            hits, ps = 0, 0.0
            for p, d in enumerate(ranked, 1):
                if d in rel:
                    hits += 1
                    ps += hits / p
            aps.append(ps / len(rel))
            dcg = sum(1 / math.log2(p + 1) for p, d in enumerate(ranked[:10], 1) if d in rel)
            idcg = sum(1 / math.log2(p + 1) for p in range(1, min(len(rel), 10) + 1))
            ndcgs.append(dcg / idcg if idcg else 0.0)
        m = lambda xs: round(float(np.mean(xs)), 4) if xs else 0.0
        summary.append({
            "method": name, "n": len(aps),
            "map": m(aps), "mrr": m(rrs), "ndcg10": m(ndcgs),
            "recall10": m(recs), "precision10": m(precs),
            "avg_latency_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
        })
    return {"relevance": relevance, "alpha": req.alpha, "stem": req.stem, "summary": summary}


class AdminCorpus(BaseModel):
    docs: list[dict]
    replace: bool = True


@app.post("/api/admin/corpus")
def admin_corpus(req: AdminCorpus):
    """Ganti/tambah korpus lalu rebuild indeks + embeddings.

    ponytail: tanpa auth — untuk demo lokal. Tambahkan token auth sebelum deploy publik.
    """
    global STATE, RERANKER
    if not req.docs:
        return JSONResponse({"detail": "docs kosong"}, status_code=400)
    for d in req.docs:
        if not all(k in d for k in ("id", "title", "text")):
            return JSONResponse({"detail": "tiap dok butuh id/title/text"}, status_code=400)
    path = DATA / "corpus.jsonl"
    if req.replace:
        lines = req.docs
    else:
        lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] + req.docs
    path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in lines), encoding="utf-8")
    cache = DATA / "doc_embeddings.npy"
    if cache.exists():
        cache.unlink()  # paksa re-encode; signature juga akan invalidate
    STATE, RERANKER = _startup()
    return {"ok": True, "docs": len(STATE.docs)}


@app.post("/api/admin/reindex")
def admin_reindex():
    """Muat ulang korpus dari disk + re-embed (mis. setelah build_real_corpus.py)."""
    global STATE, RERANKER
    STATE, RERANKER = _startup()
    return {"ok": True, "docs": len(STATE.docs)}


# Topic keywords untuk eval ground-truth-free berbasis korpus finansial nyata.
TOPIC_KEYWORDS = {
    "Analyst Update": ["analis", "rekomendasi", "target harga", "sekuritas"],
    "Fed | Central Banks": ["the fed", "bank sentral", "fomc", "suku bunga"],
    "Company | Product News": ["produk", "emiten", "peluncuran", "perusahaan"],
    "Treasuries | Corporate Debt": ["obligasi", "surat utang", "treasuries", "yield"],
    "Dividend": ["dividen"],
    "Earnings": ["laba", "pendapatan", "kuartalan", "laporan keuangan", "earnings"],
    "Energy | Oil": ["minyak", "energi", "opec", "crude"],
    "Financials": ["bank", "perbankan", "lembaga keuangan"],
    "Currencies": ["rupiah", "dolar", "kurs", "nilai tukar", "currency"],
    "General News | Opinion": ["berita umum", "opini"],
    "Gold | Metals | Materials": ["emas", "logam", "tembaga", "nikel"],
    "IPO": ["ipo", "penawaran saham perdana", "go public", "listing"],
    "Legal | Regulation": ["regulasi", "aturan", "undang-undang", "sanksi"],
    "M&A | Investments": ["akuisisi", "merger", "investasi"],
    "Macro": ["makro", "inflasi", "pdb", "pertumbuhan ekonomi"],
    "Markets": ["ihsg", "indeks", "pasar saham", "market"],
    "Politics": ["politik", "pemilu", "pemerintah", "kebijakan publik"],
    "Personnel Change": ["direksi", "ceo", "manajemen", "pergantian", "pengangkatan"],
    "Stock Commentary": ["ulasan", "analisis saham", "rekomendasi beli"],
    "Stock Movement": ["saham aktif", "lonjakan", "penurunan harga", "pergerakan saham"],
}


def guess_topic(query: str):
    q = query.lower()
    best, best_hits = None, 0
    for topic, kws in TOPIC_KEYWORDS.items():
        hits = sum(1 for k in kws if k in q)
        if hits > best_hits:
            best, best_hits = topic, hits
    return best


# --- Startup: load corpus, warm the reranker lazily -------------------------
def _startup():
    corpus_path = DATA / "corpus.jsonl"
    if not corpus_path.exists():
        raise RuntimeError(f"korpus tidak ditemukan: {corpus_path}. Jalankan build_corpus.py dulu.")
    STATE = ix.Corpus(str(corpus_path))
    RERANKER = ix.Reranker()
    # Precompute doc embeddings once at boot so first search is fast.
    try:
        ix.embed_corpus(STATE, RERANKER)
        RERANKER.load()  # warm model even when embeddings came from cache
        print("[startup] doc embeddings + model ready OK")
    except Exception as e:
        import traceback
        traceback.print_exc()  # visible in server log; lazy-load still works
    return STATE, RERANKER


app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")

STATE, RERANKER = _startup()
