"""Factory for constructing unified ANN search indexes."""

from typing import Any

import config
from algorithms.hnsw.custom_hnsw import CustomHNSWIndex
from algorithms.hnsw.faiss_indexes import FaissHNSWIndex, FaissIVFPQIndex
from algorithms.index_interface import BaseVectorIndex, ExactSearchIndex
from algorithms.lsh.random_hyperplane_lsh import RandomHyperplaneLSH


def build_ann_index(backend: str, dim: int = config.EMBEDDING_DIM, **kwargs: Any) -> BaseVectorIndex:
    key = (backend or config.DEFAULT_ANN_BACKEND).strip().lower()
    if key == "exact":
        return ExactSearchIndex(dim=dim)
    if key == "lsh":
        return RandomHyperplaneLSH(
            dim=dim,
            num_tables=kwargs.get("num_tables", config.LSH_NUM_TABLES),
            num_bits=kwargs.get("num_bits", config.LSH_NUM_BITS),
            seed=kwargs.get("seed", config.RANDOM_SEED),
        )
    if key == "custom_hnsw":
        return CustomHNSWIndex(
            dim=dim,
            m=kwargs.get("m", config.HNSW_M),
            ef_construction=kwargs.get("ef_construction", config.HNSW_EF_CONSTRUCTION),
            ef_search=kwargs.get("ef_search", config.HNSW_EF_SEARCH),
            seed=kwargs.get("seed", config.RANDOM_SEED),
        )
    if key == "hnsw":
        return FaissHNSWIndex(
            dim=dim,
            m=kwargs.get("m", config.HNSW_M),
            ef_construction=kwargs.get("ef_construction", config.HNSW_EF_CONSTRUCTION),
            ef_search=kwargs.get("ef_search", config.HNSW_EF_SEARCH),
        )
    if key == "ivfpq":
        return FaissIVFPQIndex(
            dim=dim,
            nlist=kwargs.get("nlist", config.IVFPQ_NLIST),
            nprobe=kwargs.get("nprobe", config.IVFPQ_NPROBE),
            m=kwargs.get("m", config.IVFPQ_M),
            nbits=kwargs.get("nbits", config.IVFPQ_NBITS),
        )
    raise ValueError(f"Unsupported ANN backend: '{backend}'. Choose from exact, lsh, custom_hnsw, hnsw, ivfpq.")
