"""Self-check metrik evaluasi (assert-based, tanpa framework wajib).

Jalankan: python tests/test_metrics.py   atau   pytest tests/test_metrics.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from run_eval import average_precision, metrics_for, ndcg_at_k  # noqa: E402
import index as ix  # noqa: E402
import numpy as np  # noqa: E402


def test_average_precision():
    # ranked: relevant di posisi 1 dan 3 -> AP = (1/1 + 2/3) / 2
    ap = average_precision([10, 99, 20, 77], {10, 20})
    assert abs(ap - (1.0 + 2.0 / 3.0) / 2.0) < 1e-9, ap
    # tidak relevan -> 0
    assert average_precision([1, 2, 3], set()) == 0.0
    # semua relevan di depan -> 1.0
    assert average_precision([5, 6], {5, 6}) == 1.0


def test_ndcg():
    # satu dokumen relevan di rank 1 -> nDCG = 1.0
    assert ndcg_at_k([1, 2, 3], {1}, k=10) == 1.0
    # ideal sama, ranking sempurna
    assert ndcg_at_k([1, 2], {1, 2}, k=10) == 1.0
    # tidak ada relevan -> 0
    assert ndcg_at_k([1, 2], set(), k=10) == 0.0


def test_metrics_for():
    ranked = list(range(100, 110))
    rel = {100, 105}
    m = metrics_for(ranked, rel)
    assert m["recall10"] == 2 / 2
    assert m["precision10"] == 2 / 10
    assert abs(m["mrr"] - 1.0) < 1e-9
    assert 0.0 < m["ndcg10"] <= 1.0


def test_minmax():
    x = np.array([2.0, 4.0, 6.0])
    out = ix._minmax(x)
    assert np.allclose(out, [0.0, 0.5, 1.0])
    # konstanta -> semua nol (hindari div-by-zero)
    assert np.allclose(ix._minmax(np.array([3.0, 3.0])), [0.0, 0.0])


def test_tokenize():
    assert ix.tokenize("Halo, Dunia! 2024") == ["halo", "dunia", "2024"]
    # stemming mengurangi bentuk berimbuhan ke dasar
    stemmed = ix.tokenize("pembelajaran", stem=True)
    assert stemmed == ["ajar"], stemmed


def test_corpus_signature_stable():
    a = ix.corpus_signature(["halo dunia", "kedua"])
    b = ix.corpus_signature(["halo dunia", "kedua"])
    c = ix.corpus_signature(["halo dunia", "berbeda"])
    assert a == b
    assert a != c


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[ok] {name}")
    print("semua test metrik lulus")
