"""Skenario eksperimen untuk naskah SINTA 4.

Membandingkan 3 skenario pada korpus demo:
  1. Baseline BM25
  2. Full Dense Retrieval (semantic penuh)
  3. Lightweight Two-Stage Retrieval (K=10, 20, 50)

Metrik per kueri: Recall@10, Precision@10, MRR, AP, nDCG@10, latensi (ms).
Agregat: MAP, MRR, nDCG@10, median/mean/P95 latensi, puncak RSS (RAM).
Latensi = median dari REPEATS run per kueri (1 run warmup dibuang).

Relevansi: bila data/qrels.json berisi penilaian manusia (grade 1/2 = relevan),
relevansi diambil dari qrels; selain itu fallback ke kecocokan `topic` (GT-free).
Jalankan dari root proyek:  python experiments/run_eval.py
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import psutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import index as ix  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
TOP_N = 10
ALPHAS = [0.0, 0.3, 0.5, 0.7, 1.0]  # sweep bobot fusi semantik (alpha=1 -> cosine murni)
REPEATS = 3  # jumlah pengulangan per kueri untuk latensi median (akurasi hanya sekali)


def average_precision(ranked: list[int], relevant: set[int]) -> float:
    if not relevant:
        return 0.0
    hits, prec_sum = 0, 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            hits += 1
            prec_sum += hits / rank
    return prec_sum / len(relevant)


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int = TOP_N) -> float:
    dcg = sum(1.0 / math.log2(r + 1) for r, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def metrics_for(ranked: list[int], relevant: set[int]) -> dict:
    rec = [d for d in ranked[:TOP_N] if d in relevant]
    mrr = 0.0
    for r, d in enumerate(ranked, start=1):
        if d in relevant:
            mrr = 1.0 / r
            break
    return {
        "recall10": len(rec) / len(relevant) if relevant else 0.0,
        "precision10": len(rec) / TOP_N,
        "mrr": mrr,
        "ap": average_precision(ranked, relevant),
        "ndcg10": ndcg_at_k(ranked, relevant),
    }


def run_scenario(name: str, search_fn, queries, relevant_by_query, proc):
    # Warmup: picu lazy index/model build (mis. BM25 stemmed + Sastrawi) supaya
    # tidak mencemari pengukuran latensi kueri nyata (hindari cold-start).
    if queries:
        search_fn(queries[0]["query"])

    per_query, latencies = [], []
    rss_peak = proc.memory_info().rss
    for q in queries:
        runs = []
        ranked = None
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            ranked = search_fn(q["query"])
            runs.append((time.perf_counter() - t0) * 1000)
            rss_peak = max(rss_peak, proc.memory_info().rss)
        lat = float(np.median(runs))
        latencies.append(lat)
        m = metrics_for(ranked, relevant_by_query[q["id"]])
        m["query_id"] = q["id"]
        m["latency_ms"] = round(lat, 2)
        per_query.append(m)
    agg = {
        "scenario": name,
        "n": len(per_query),
        "recall10": round(float(np.mean([m["recall10"] for m in per_query])), 4),
        "precision10": round(float(np.mean([m["precision10"] for m in per_query])), 4),
        "map": round(float(np.mean([m["ap"] for m in per_query])), 4),
        "mrr": round(float(np.mean([m["mrr"] for m in per_query])), 4),
        "ndcg10": round(float(np.mean([m["ndcg10"] for m in per_query])), 4),
        "median_latency_ms": round(float(np.median(latencies)), 2),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "rss_peak_mb": round(rss_peak / 1e6, 1),
    }
    return agg, per_query


def main():
    proc = psutil.Process()
    rss_baseline = proc.memory_info().rss / 1e6

    corpus = ix.Corpus(str(DATA / "corpus.jsonl"))
    reranker = ix.Reranker()
    vecs = ix.embed_corpus(corpus, reranker)  # cache / encode once
    reranker.load()  # ensure model in memory even if embeddings came from cache
    rss_after_model = proc.memory_info().rss / 1e6

    queries = [json.loads(l) for l in (DATA / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    qrels_path = DATA / "qrels.json"
    qrels = {}
    if qrels_path.exists():
        try:
            qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        except Exception:
            qrels = {}
    id_to_idx = {d["id"]: i for i, d in enumerate(corpus.docs)}

    if qrels:
        relevant_by_query = {}
        for q in queries:
            rels = qrels.get(q["id"], {})
            relevant_by_query[q["id"]] = {
                id_to_idx[int(doc_id)]
                for doc_id, grade in rels.items()
                if int(grade) >= 1 and int(doc_id) in id_to_idx
            }
        relevance_desc = "human qrels (grade>=1) dari data/qrels.json"
    else:
        relevant_by_query = {
            q["id"]: {i for i, d in enumerate(corpus.docs) if d["topic"] == q["topic"]}
            for q in queries
        }
        relevance_desc = "topic match (ground-truth-free)"

    def bm25_search_factory(stem):
        def fn(q):
            sc = corpus.bm25_for(stem).get_scores(ix.tokenize(q, stem=stem))
            return [int(i) for i in np.argsort(-sc)[:50]]
        return fn

    def dense_search(q):
        qv = reranker._model.encode([q], convert_to_numpy=True, show_progress_bar=False)
        qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
        sims = vecs @ qv[0]
        return [int(i) for i in np.argsort(-sims)[:50]]

    def twostage_search_factory(k, alpha=0.5, stem=False):
        def fn(q):
            bm25_scores = corpus.bm25_for(stem).get_scores(ix.tokenize(q, stem=stem))
            order = np.argsort(-bm25_scores)
            cand = order[:k]
            qv = reranker._model.encode([q], convert_to_numpy=True, show_progress_bar=False)
            qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
            sem = vecs[cand] @ qv[0]
            bm = np.asarray(bm25_scores[cand], dtype=float)
            lo, hi = float(bm.min()), float(bm.max())
            bm_norm = (bm - lo) / (hi - lo) if hi > lo else np.zeros_like(bm)
            fused = sem * alpha + bm_norm * (1 - alpha)
            reranked = [int(cand[i]) for i in np.argsort(-fused)]
            # Backfill from BM25 order so every scenario is scored on 50 docs.
            rest = [int(i) for i in order[k:50]]
            return reranked + rest
        return fn

    scenarios = [
        ("BM25 (baseline leksikal)", bm25_search_factory(False)),
        ("Full Dense Retrieval", dense_search),
        ("Two-Stage K=10", twostage_search_factory(10)),
        ("Two-Stage K=20", twostage_search_factory(20)),
        ("Two-Stage K=50", twostage_search_factory(50)),
        # Ablation: stemming Sastrawi pada tahap leksikal.
        ("BM25 + stemming", bm25_search_factory(True)),
        ("Two-Stage K=20 + stemming", twostage_search_factory(20, stem=True)),
    ]
    # Sweep bobot fusi alpha (Two-Stage K=20, tanpa stemming).
    for a in ALPHAS:
        scenarios.append((f"Two-Stage K=20 (alpha={a})", twostage_search_factory(20, alpha=a)))

    results, detail = [], {}
    for name, fn in scenarios:
        agg, per_query = run_scenario(name, fn, queries, relevant_by_query, proc)
        agg["rss_mb"] = agg["rss_peak_mb"]  # alias kompatibel untuk web/README
        results.append(agg)
        detail[name] = per_query
        print(f"[done] {name}")

    rss_final = proc.memory_info().rss / 1e6
    summary = {
        "corpus_docs": len(corpus.docs),
        "queries": len(queries),
        "relevance": relevance_desc,
        "rss_baseline_mb": round(rss_baseline, 1),
        "rss_after_model_load_mb": round(rss_after_model, 1),
        "rss_final_mb": round(rss_final, 1),
        "results": results,
    }
    (DATA / "eval_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (DATA / "eval_results_detail.json").open("w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=2)

    print("\n| Skenario | MAP | MRR | nDCG@10 | R@10 | P@10 | Median (ms) | P95 (ms) | RSS peak (MB) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['scenario']} | {r['map']:.3f} | {r['mrr']:.3f} | {r['ndcg10']:.3f} | {r['recall10']:.3f} | {r['precision10']:.3f} | {r['median_latency_ms']:.1f} | {r['p95_latency_ms']:.1f} | {r['rss_peak_mb']:.0f} |")
    print(f"\nTersimpan: data/eval_results.json (ringkasan), data/eval_results_detail.json (per kueri)")
    print(f"RSS baseline={rss_baseline:.0f}MB, setelah model+embeddings={rss_after_model:.0f}MB, final={rss_final:.0f}MB")


if __name__ == "__main__":
    main()
