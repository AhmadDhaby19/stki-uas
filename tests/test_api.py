"""Smoke test endpoint FastAPI. Butuh data/corpus.jsonl + model.

Jalankan: python -m pytest tests/test_api.py -q
(awal boot memuat model, ~beberapa detik)
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["docs"] > 0


def test_pages(client):
    assert client.get("/").status_code == 200
    assert client.get("/qrels").status_code == 200
    assert client.get("/benchmark").status_code == 200


def test_search_modes_respect_k(client):
    for mode in ("bm25", "semantic", "twostage"):
        r = client.post("/api/search", json={"query": "suku bunga the fed", "mode": mode, "k": 7})
        assert r.status_code == 200
        d = r.json()
        assert d["count"] == 7, (mode, d["count"])
        assert "rss_mb" in d["timings"]
        first = d["results"][0]
        for key in ("id", "title", "topic", "score", "bm25_rank"):
            assert key in first


def test_search_top_n_vs_pool_k(client):
    d = client.post("/api/search", json={
        "query": "suku bunga the fed", "mode": "twostage", "k": 50, "top_n": 10,
    }).json()
    assert d["count"] == 10
    assert d["k"] == 50 and d["top_n"] == 10
    assert d["timings"]["candidates"] == 50


def test_search_twostage_has_stage_scores(client):
    d = client.post("/api/search", json={"query": "dividen emiten", "mode": "twostage", "k": 10}).json()
    assert d["results"][0]["bm25_norm"] is not None
    assert d["results"][0]["sem_norm"] is not None


def test_search_stemming_runs(client):
    d = client.post("/api/search", json={"query": "pembelajaran mesin", "mode": "bm25", "k": 5, "stem": True}).json()
    assert d["count"] == 5
    assert d["stem"] is True


def test_doc_lookup(client):
    first_id = server.STATE.docs[0]["id"]
    assert client.get(f"/api/doc/{first_id}").status_code == 200
    assert client.get("/api/doc/999999999").status_code == 404


def test_qrels_coverage(client):
    r = client.get("/api/qrels/coverage")
    assert r.status_code == 200
    d = r.json()
    assert d["total_queries"] == 40


def test_benchmark(client):
    r = client.post("/api/benchmark", json={"k_values": [10, 20], "alpha": 0.5})
    assert r.status_code == 200
    d = r.json()
    assert len(d["summary"]) == 3  # BM25 + 2 two-stage
    assert 0.0 <= d["summary"][0]["map"] <= 1.0
