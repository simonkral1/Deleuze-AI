from __future__ import annotations

from typing import Iterable, List, Sequence, Set
import math


def recall_at_k(relevant: Set[str], retrieved: Sequence[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return hits / float(len(relevant))


def ndcg_at_k(relevant: Set[str], retrieved: Sequence[str], k: int) -> float:
    """
    Compute nDCG@k with binary relevance.
    DCG = sum_{i=1..k} (rel_i / log2(i+1)), rel_i ∈ {0,1}
    nDCG = DCG / IDCG where IDCG is ideal DCG for |relevant| items up to k.
    """
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k], start=1):
        rel = 1.0 if doc_id in relevant else 0.0
        if rel > 0:
            dcg += rel / math.log2(i + 1)
    # Ideal DCG
    max_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, max_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


__all__ = ["recall_at_k", "ndcg_at_k"]


