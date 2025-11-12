from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import httpx
try:
    from sentence_transformers import CrossEncoder
except ImportError:  # pragma: no cover
    CrossEncoder = None  # type: ignore

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-large"


@dataclass
class RerankResult:
    text: str
    score: float
    metadata: dict


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class RerankerClient:
    """Cross-encoder reranker with optional hosted inference endpoint and graceful fallbacks."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        endpoint_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.model_name = model_name
        self.endpoint_url = endpoint_url or os.getenv("HF_RERANKER_ENDPOINT")
        self.api_key = api_key or os.getenv("HF_API_KEY")
        self.timeout = timeout
        self._local_model: CrossEncoder | None = None
        self._local_enabled = bool(CrossEncoder) and _to_bool(os.getenv("ENABLE_LOCAL_RERANKER"))

    def rerank(
        self,
        query: str,
        documents: Sequence[Tuple[str, dict]],
        top_k: int = 50,
    ) -> List[RerankResult]:
        if not documents:
            return []
        if self.endpoint_url:
            try:
                scores = self._rerank_via_http(query, documents)
            except Exception:
                # network/back-end failure – fall back gracefully
                return self._fallback_rerank(documents, top_k)
        elif self._local_enabled:
            try:
                scores = self._rerank_locally(query, documents)
            except Exception:
                return self._fallback_rerank(documents, top_k)
        else:
            return self._fallback_rerank(documents, top_k)
        ranked = sorted(
            [
                RerankResult(text=text, score=score, metadata=meta)
                for (text, meta), score in zip(documents, scores)
            ],
            key=lambda r: r.score,
            reverse=True,
        )
        return ranked[:top_k]

    # ------------------------------------------------------------------ #
    def _rerank_via_http(
        self,
        query: str,
        documents: Sequence[Tuple[str, dict]],
    ) -> List[float]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "query": query,
            "documents": [text for text, _ in documents],
            "top_n": len(documents),
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self.endpoint_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict) and "scores" in data:
                return data["scores"]
            return data

    def _rerank_locally(self, query: str, documents: Sequence[Tuple[str, dict]]) -> List[float]:
        if not self._local_enabled or CrossEncoder is None:
            raise RuntimeError("Local reranker disabled or unavailable.")
        if self._local_model is None:
            self._local_model = CrossEncoder(self.model_name)
        pairs = [(query, text) for text, _ in documents]
        scores = self._local_model.predict(pairs, convert_to_tensor=False, show_progress_bar=False)
        return scores.tolist() if hasattr(scores, "tolist") else list(scores)

    def _fallback_rerank(
        self,
        documents: Sequence[Tuple[str, dict]],
        top_k: int,
    ) -> List[RerankResult]:
        ranked = sorted(
            [
                RerankResult(
                    text=text,
                    score=float(meta.get("combined_score", meta.get("vector_score", 0.0))),
                    metadata=meta,
                )
                for text, meta in documents
            ],
            key=lambda item: item.score,
            reverse=True,
        )
        return ranked[:top_k]


__all__ = ["RerankerClient", "RerankResult", "DEFAULT_RERANKER_MODEL"]

