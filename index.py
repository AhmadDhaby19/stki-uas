"""Two-stage retrieval engine: BM25 first stage + MiniLM semantic reranking.

Stage 1: rank_bm25 BM25Okapi over the whole corpus (lexical, cheap).
Stage 2: paraphrase-multilingual-MiniLM-L12-v2 bi-encoder (symmetric encode,
cosine similarity) over the Top-K candidates only (semantic, expensive, few docs).
Fusion: min-max-normalized BM25 scores blended with cosine via `alpha`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

BASE = Path(__file__).parent
MAX_K = 200
BI_ENCODER_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def corpus_signature(texts: list[str]) -> str:
    """Stable hash over document texts; invalidates stale embedding caches."""
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()

_STEMMER = None


def _stemmer():
    """Lazy-load Sastrawi stemmer (heavy import + factory)."""
    global _STEMMER
    if _STEMMER is None:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

        _STEMMER = StemmerFactory().create_stemmer()
    return _STEMMER


def tokenize(text: str, stem: bool = False) -> list[str]:
    """Lowercase alphanumeric tokenizer; optional Sastrawi stemming (BM25 ablation)."""
    toks = [t for t in "".join(c if c.isalnum() else " " for c in text.lower()).split() if t]
    if stem:
        s = _stemmer()
        toks = [s.stem(t) for t in toks]
    return [t for t in toks if t]


class Corpus:
    def __init__(self, path: str):
        self.docs: list[dict] = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        self.ids = [d["id"] for d in self.docs]
        self.id_to_idx = {d["id"]: i for i, d in enumerate(self.docs)}
        self.titles = [d["title"] for d in self.docs]
        self.texts = [d["text"] for d in self.docs]
        self.tokenized = [tokenize(t) for t in self.texts]
        self.bm25 = BM25Okapi(self.tokenized)
        self.embeddings: np.ndarray | None = None  # (N, D) L2-normalized
        self._bm25_stem: BM25Okapi | None = None
        self._tokenized_stem: list[list[str]] | None = None

    def bm25_for(self, stem: bool) -> BM25Okapi:
        """Return BM25 index for the chosen tokenization (stemmed built lazily)."""
        if not stem:
            return self.bm25
        if self._bm25_stem is None:
            self._tokenized_stem = [tokenize(t, stem=True) for t in self.texts]
            self._bm25_stem = BM25Okapi(self._tokenized_stem)
        return self._bm25_stem


class Reranker:
    """Wraps sentence-transformers; loads lazily so the server boots fast."""

    def __init__(self, model_name: str = BI_ENCODER_MODEL):
        self.model_name = model_name
        self._model = None

    def load(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self._model.encode(["warmup"], convert_to_numpy=True)

    @property
    def dim(self) -> int:
        self.load()
        return int(self._model.get_sentence_embedding_dimension())


def embed_corpus(corpus: Corpus, reranker: Reranker) -> np.ndarray:
    """Encode all documents once; cached to data/doc_embeddings.npy.

    Sidecar data/doc_embeddings.meta.json stores corpus signature + model name
    so a changed corpus or model invalidates the cache instead of silently
    reusing stale vectors.
    """
    cache = BASE / "data" / "doc_embeddings.npy"
    meta_path = BASE / "data" / "doc_embeddings.meta.json"
    if corpus.embeddings is not None:
        return corpus.embeddings
    sig = corpus_signature(corpus.texts)
    if cache.exists():
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        arr = np.load(cache)
        fresh = (
            arr.shape[0] == len(corpus.docs)
            and meta.get("signature") == sig
            and meta.get("model") == reranker.model_name
        )
        if fresh:
            corpus.embeddings = arr
            return arr
    reranker.load()
    vecs = reranker._model.encode(corpus.texts, convert_to_numpy=True, show_progress_bar=False)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    np.save(cache, vecs)
    meta_path.write_text(
        json.dumps({"signature": sig, "model": reranker.model_name, "n": len(corpus.docs)}),
        encoding="utf-8",
    )
    corpus.embeddings = vecs
    return vecs


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def search(corpus: Corpus, reranker: Reranker, query: str, mode: str, k: int,
           alpha: float = 0.5, stem: bool = False, top_n: int | None = None):
    """Return (rows, timings). rows = list of dict(idx, score, ...).

    mode: bm25 | semantic | twostage.
    k     = ukuran pool kandidat tahap-1 yang di-rerank (twostage).
    top_n = jumlah hasil yang dikembalikan (default = k, jaga kompatibilitas).
    For twostage each row also carries bm25_rank, bm25_norm, sem_norm for
    rank-delta visualisation and per-stage score transparency.
    """
    if top_n is None:
        top_n = k
    t0 = time.perf_counter()
    bm25 = corpus.bm25_for(stem)
    q_tokens = tokenize(query, stem=stem)

    if mode == "bm25":
        scores = bm25.get_scores(q_tokens)
        order = np.argsort(-scores)[:top_n]
        rows = [{"idx": int(i), "score": float(scores[i]), "bm25_rank": r + 1,
                 "bm25_norm": None, "sem_norm": None} for r, i in enumerate(order)]
        ms = (time.perf_counter() - t0) * 1000
        return rows, {"total_ms": ms, "stage1_ms": ms, "stage2_ms": 0.0, "candidates": len(rows)}

    if mode == "semantic":
        vecs = embed_corpus(corpus, reranker)
        reranker.load()
        qv = reranker._model.encode([query], convert_to_numpy=True, show_progress_bar=False)
        qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
        sims = vecs @ qv[0]
        order = np.argsort(-sims)[:top_n]
        rows = [{"idx": int(i), "score": float(sims[i]), "bm25_rank": None,
                 "bm25_norm": None, "sem_norm": float(sims[i])} for i in order]
        ms = (time.perf_counter() - t0) * 1000
        return rows, {"total_ms": ms, "stage1_ms": 0.0, "stage2_ms": ms, "candidates": len(rows)}

    # two-stage: BM25 retrieves top-K, bi-encoder reranks those few.
    t1 = time.perf_counter()
    bm25_scores = bm25.get_scores(q_tokens)
    full_order = np.argsort(-bm25_scores)
    global_rank = np.empty(len(full_order), dtype=int)
    global_rank[full_order] = np.arange(1, len(full_order) + 1)  # doc_idx -> BM25 rank
    cand = full_order[:k]
    stage1_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    vecs = embed_corpus(corpus, reranker)
    reranker.load()
    qv = reranker._model.encode([query], convert_to_numpy=True, show_progress_bar=False)
    qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
    sem = vecs[cand] @ qv[0]
    bm = np.asarray(bm25_scores[cand], dtype=float)
    # Min-max normalisasi skor BM25 ke [0,1] agar sebanding dengan cosine.
    bm_norm = _minmax(bm)
    fused = sem * alpha + bm_norm * (1 - alpha)
    order = np.argsort(-fused)
    rows = []
    for pos in order[:top_n]:
        idx = int(cand[pos])
        rows.append({
            "idx": idx,
            "score": float(fused[pos]),
            "bm25_rank": int(global_rank[idx]),
            "bm25_norm": float(bm_norm[pos]),
            "sem_norm": float(sem[pos]),
        })
    stage2_ms = (time.perf_counter() - t2) * 1000

    return rows, {
        "total_ms": (time.perf_counter() - t0) * 1000,
        "stage1_ms": stage1_ms,
        "stage2_ms": stage2_ms,
        "candidates": int(k),
    }
