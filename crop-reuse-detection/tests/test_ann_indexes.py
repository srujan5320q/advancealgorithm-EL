"""Tests 5-7: Exact, Custom LSH, Custom HNSW, FAISS HNSW, and FAISS IVF-PQ."""

import numpy as np

from algorithms.hnsw.custom_hnsw import CustomHNSWIndex
from algorithms.hnsw.faiss_indexes import FaissHNSWIndex, FaissIVFPQIndex
from algorithms.index_interface import ExactSearchIndex
from algorithms.lsh.random_hyperplane_lsh import RandomHyperplaneLSH


def _make_clustered_vectors(n: int = 300, dim: int = 64, seed: int = 42):
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [f"v_{i:04d}" for i in range(n)]
    # Plant a near-duplicate query of v_0005
    q = vecs[5] + 0.04 * rng.standard_normal(dim).astype(np.float32)
    q /= np.linalg.norm(q)
    return vecs, ids, q


def test_lsh_against_exact_search():
    vecs, ids, q = _make_clustered_vectors(n=300, dim=64)
    exact = ExactSearchIndex(dim=64)
    exact.build(vecs, ids)

    lsh = RandomHyperplaneLSH(dim=64, num_tables=12, num_bits=6, seed=42)
    lsh.build(vecs, ids)

    ex_hits = [x[0] for x in exact.search(q, top_k=5)]
    lsh_hits = [x[0] for x in lsh.search(q, top_k=5)]
    assert ex_hits[0] == "v_0005"
    assert "v_0005" in lsh_hits
    assert lsh.memory_bytes() > 0


def test_custom_and_faiss_hnsw_retrieval():
    vecs, ids, q = _make_clustered_vectors(n=250, dim=64)
    exact = ExactSearchIndex(dim=64)
    exact.build(vecs, ids)
    ex_top = {x[0] for x in exact.search(q, top_k=5)}

    c_hnsw = CustomHNSWIndex(dim=64, m=12, ef_construction=48, ef_search=32, seed=42)
    c_hnsw.build(vecs, ids)
    c_top = [x[0] for x in c_hnsw.search(q, top_k=5)]

    f_hnsw = FaissHNSWIndex(dim=64, m=16, ef_construction=64, ef_search=48)
    f_hnsw.build(vecs, ids)
    f_top = [x[0] for x in f_hnsw.search(q, top_k=5)]

    assert "v_0005" in c_top
    assert "v_0005" in f_top
    assert len(set(c_top) & ex_top) >= 3
    assert len(set(f_top) & ex_top) >= 4


def test_ivfpq_retrieval_and_compression():
    vecs, ids, q = _make_clustered_vectors(n=400, dim=64)
    exact = ExactSearchIndex(dim=64)
    exact.build(vecs, ids)

    ivfpq = FaissIVFPQIndex(dim=64, nlist=16, nprobe=8, m=8, nbits=6)
    ivfpq.build(vecs, ids)
    hits = [x[0] for x in ivfpq.search(q, top_k=10)]

    assert "v_0005" in hits
    assert ivfpq.size == 400
    assert ivfpq.memory_bytes() > 0
