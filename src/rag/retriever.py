from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional, Sequence

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None

from ..cache.query_cache import QueryCache
from ..clients.embedding_client import EmbeddingClient
from ..clients.reranker_client import RerankerClient, RerankResult
from .vector_store_qdrant import QdrantVectorStore


@dataclass
class RetrievedDocument:
    text: str
    score: float
    metadata: Dict[str, Any]


class HybridRetriever:
    def __init__(
        self,
        embed_client: EmbeddingClient,
        vector_store: QdrantVectorStore,
        reranker: RerankerClient,
        cache: Optional[QueryCache] = None,
        initial_candidates: int = 80,
        rerank_top_k: int = 40,
    ) -> None:
        self.embed_client = embed_client
        self.vector_store = vector_store
        self.reranker = reranker
        self.cache = cache or QueryCache()
        self.initial_candidates = initial_candidates
        self.rerank_top_k = rerank_top_k

    def retrieve(
        self,
        query: str,
        top_k: int = 15,
        filters: Optional[Dict[str, Any]] = None,
        use_cache: bool = True,
        concept_terms: Optional[List[str]] = None,
    ) -> List[RetrievedDocument]:
        cache_key = self._cache_key(query, top_k, filters)
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached:
                return [RetrievedDocument(**item) for item in cached]

        embedding = self.embed_client.embed_documents([query]).embeddings[0]
        raw_results = self.vector_store.hybrid_search(
            embedding,
            query_text=query,
            limit=max(self.initial_candidates, top_k),
            filters=filters,
        )

        # Apply lexical scoring using BM25 to enrich signals
        lexical_scores = self._bm25_scores(query, [r["text"] for r in raw_results])
        combined_candidates = []
        concept_set = set((concept_terms or []))
        # Read weights
        w_dense = float(os.getenv("DENSE_WEIGHT", "0.6"))
        w_bm25 = float(os.getenv("BM25_WEIGHT", "0.25"))
        w_concept = float(os.getenv("CONCEPT_WEIGHT", "0.15"))
        for result, bm25_score in zip(raw_results, lexical_scores):
            dense_score = result.get("score", 0.0)
            meta = {**result.get("payload", {})}
            doc_concepts = set(meta.get("concepts", []) if isinstance(meta.get("concepts", []), list) else [])
            overlap = 0.0
            if concept_set:
                overlap = len(doc_concepts & concept_set) / max(1.0, len(concept_set))
            combined_score = w_dense * dense_score + w_bm25 * bm25_score + w_concept * overlap
            combined_candidates.append(
                (
                    result["text"],
                    {
                        **meta,
                        "vector_score": dense_score,
                        "bm25_score": bm25_score,
                        "combined_score": combined_score,
                        "concept_overlap": overlap,
                    },
                )
            )

        reranked: List[RerankResult] = self.reranker.rerank(
            query,
            combined_candidates,
            top_k=min(self.rerank_top_k, len(combined_candidates)),
        )
        final_docs = [
            RetrievedDocument(
                text=item.text,
                score=item.score,
                metadata=item.metadata,
            )
            for item in reranked[:top_k]
        ]

        if use_cache:
            self.cache.set(cache_key, [doc.__dict__ for doc in final_docs])
        return final_docs

    # ------------------------------------------------------------------ #
    def retrieve_multi(
        self,
        queries: Sequence[str],
        top_k: int = 15,
        filters: Optional[Dict[str, Any]] = None,
        use_cache: bool = True,
        concept_terms: Optional[List[str]] = None,
    ) -> List[RetrievedDocument]:
        if not queries:
            return []
        joined = " || ".join(q.strip() for q in queries if q and q.strip())
        cache_key = self._cache_key(joined, top_k, filters)
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached:
                return [RetrievedDocument(**item) for item in cached]

        embeddings = self.embed_client.embed_documents(list(queries)).embeddings
        # Distribute candidate budget per query, but keep at least top_k overall
        per_query = max(
            top_k,
            min(self.initial_candidates // max(1, len(queries)), self.initial_candidates),
        )
        raw: List[Dict[str, Any]] = []
        rrf_scores: Dict[str, float] = {}
        fusion_mode = (os.getenv("FUSION_MODE", "rrf") or "rrf").lower()
        rrf_k = float(os.getenv("RRF_K", "60"))
        for q, emb in zip(queries, embeddings):
            per_list = self.vector_store.hybrid_search(
                query_embedding=emb,
                query_text=q,
                limit=per_query,
                filters=filters,
            )
            # Accumulate for later processing
            raw.extend(per_list)
            if fusion_mode == "rrf":
                for rank, r in enumerate(per_list, start=1):
                    pid = str(r.get("id"))
                    rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        # Dedupe by point id, keep the best dense score for duplicate ids
        by_id: Dict[str, Dict[str, Any]] = {}
        for r in raw:
            pid = str(r.get("id"))
            curr = by_id.get(pid)
            if curr is None or float(r.get("score", 0.0)) > float(curr.get("score", 0.0)):
                by_id[pid] = r
        deduped = list(by_id.values())

        texts = [r["text"] for r in deduped]
        lexical_scores = self._bm25_scores(joined, texts)
        concept_set = set(concept_terms or [])
        w_dense = float(os.getenv("DENSE_WEIGHT", "0.6"))
        w_bm25 = float(os.getenv("BM25_WEIGHT", "0.25"))
        w_concept = float(os.getenv("CONCEPT_WEIGHT", "0.15"))
        w_rrf = float(os.getenv("RRF_WEIGHT", "0.15"))
        combined_candidates = []
        for r, bm25 in zip(deduped, lexical_scores):
            dense = float(r.get("score", 0.0))
            meta = {**r.get("payload", {})}
            doc_concepts = set(meta.get("concepts", []) if isinstance(meta.get("concepts", []), list) else [])
            overlap = len(doc_concepts & concept_set) / max(1.0, len(concept_set)) if concept_set else 0.0
            if fusion_mode == "rrf":
                rrf = rrf_scores.get(str(r.get("id")), 0.0)
                # Normalize rough RRF into 0..1 range by dividing by sum of top ranks cap
                combined = (w_dense * dense) + (w_bm25 * bm25) + (w_concept * overlap) + (w_rrf * rrf)
            else:
                combined = (w_dense * dense) + (w_bm25 * bm25) + (w_concept * overlap)
            combined_candidates.append(
                (
                    r["text"],
                    {
                        **meta,
                        "vector_score": dense,
                        "bm25_score": bm25,
                        "concept_overlap": overlap,
                        "combined_score": combined,
                    },
                )
            )

        reranked: List[RerankResult] = self.reranker.rerank(
            joined, combined_candidates, top_k=min(self.rerank_top_k, len(combined_candidates))
        )
        final_docs = [
            RetrievedDocument(text=item.text, score=item.score, metadata=item.metadata)
            for item in reranked[:top_k]
        ]
        if use_cache:
            self.cache.set(cache_key, [doc.__dict__ for doc in final_docs])
        return final_docs

    # ------------------------------------------------------------------ #
    def _cache_key(self, query: str, top_k: int, filters: Optional[Dict[str, Any]]) -> str:
        payload = {
            "q": query,
            "k": top_k,
            "filters": filters or {},
        }
        digest = hashlib.md5(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return f"retrieval:{digest}"

    def _bm25_scores(self, query: str, documents: Sequence[str]) -> List[float]:
        if not documents:
            return []
        if BM25Okapi is None:
            return [0.0 for _ in documents]
        tokenized_corpus = [doc.split() for doc in documents]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query.split())
        max_score = max(scores) if scores.any() else 1.0
        # normalize to 0..1
        return [float(score / max_score) if max_score else 0.0 for score in scores]


__all__ = ["HybridRetriever", "RetrievedDocument"]

