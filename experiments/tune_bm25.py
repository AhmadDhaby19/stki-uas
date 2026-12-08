"""Sweep parameter BM25 (k1, b) dan pilih kombinasi MAP terbaik.

Metrik: MAP atas queries.jsonl + qrels.json (fallback topic bila qrels kosong).
Jalankan dari root: python experiments/tune_bm25.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import index as ix  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
K1_VALUES = [1.2, 1.5, 2.0]
B_VALUES = [0.5, 0.75, 1.0]
TOP_N = 10


def average_precision(ranked, relevant):
    if not relevant:
        return 0.0
    hits, s = 0, 0.0
    for r, d in enumerate(ranked, 1):
        if d in relevant:
            hits += 1
            s += hits / r
    return s / len(relevant)


def main():
    corpus = ix.Corpus(str(DATA / "corpus.jsonl"))
    queries = [json.loads(l) for l in (DATA / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    qrels = {}
    if (DATA / "qrels.json").exists():
        try:
            qrels = json.loads((DATA / "qrels.json").read_text(encoding="utf-8"))
        except Exception:
            qrels = {}
    id_to_idx = corpus.id_to_idx
    if qrels:
        relevant_by_query = {
            q["id"]: {id_to_idx[int(d)] for d, g in qrels.get(q["id"], {}).items()
                      if int(g) >= 1 and int(d) in id_to_idx}
            for q in queries
        }
        rel_desc = "human qrels (grade>=1)"
    else:
        relevant_by_query = {q["id"]: {i for i, d in enumerate(corpus.docs) if d["topic"] == q["topic"]}
                             for q in queries}
        rel_desc = "topic match"

    print(f"relevansi: {rel_desc}\n")
    print("| k1 | b | MAP | MRR@10 |")
    print("|---|---|---|---|")
    best = None
    for k1, b in itertools.product(K1_VALUES, B_VALUES):
        bm25 = BM25Okapi(corpus.tokenized, k1=k1, b=b)
        aps, rrs = [], []
        for q in queries:
            scores = bm25.get_scores(ix.tokenize(q["query"]))
            ranked = [int(i) for i in np.argsort(-scores)[:TOP_N]]
            rel = relevant_by_query.get(q["id"], set())
            aps.append(average_precision(ranked, rel))
            rrs.append(next((1 / p for p, d in enumerate(ranked, 1) if d in rel), 0.0))
        map_v = float(np.mean(aps))
        mrr_v = float(np.mean(rrs))
        print(f"| {k1} | {b} | {map_v:.4f} | {mrr_v:.4f} |")
        if best is None or map_v > best[0]:
            best = (map_v, k1, b)
    print(f"\nTerbaik: k1={best[1]}, b={best[2]} (MAP={best[0]:.4f})")
    out = {"relevance": rel_desc, "best": {"k1": best[1], "b": best[2], "map": best[0]},
           "grid": {"k1": K1_VALUES, "b": B_VALUES}}
    (DATA / "bm25_tuning.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Tersimpan: data/bm25_tuning.json")


if __name__ == "__main__":
    main()
