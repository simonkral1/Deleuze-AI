from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import httpx
try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None  # type: ignore

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_DIMENSION = 1024
DEFAULT_TIMEOUT = 60.0


@dataclass
class EmbeddingResponse:
    embeddings: List[List[float]]
    model: str
    dimension: int
    latency_ms: float


class EmbeddingClient:
    """Gateway for generating BGE embeddings via hosted or local backends."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
        use_batching: bool = True,
        batch_size: int = 32,
        request_timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.model_name = model_name
        self.endpoint_url = endpoint_url or os.getenv("HF_EMBEDDING_ENDPOINT")
        self.api_key = api_key or os.getenv("HF_API_KEY")
        self.use_batching = use_batching
        self.batch_size = batch_size
        self.request_timeout = request_timeout
        self._local_model: Optional[SentenceTransformer] = None
        self.http_retries = int(os.getenv("EMBED_HTTP_RETRIES", "3"))
        self.retry_backoff = float(os.getenv("EMBED_RETRY_BACKOFF", "5.0"))

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResponse:
        start = time.perf_counter()
        if self.endpoint_url:
            embeddings = self._embed_via_http(texts)
            latency = (time.perf_counter() - start) * 1000
            return EmbeddingResponse(
                embeddings=embeddings,
                model=self.model_name,
                dimension=len(embeddings[0]) if embeddings else DEFAULT_DIMENSION,
                latency_ms=latency,
            )
        embeddings = self._embed_locally(texts)
        latency = (time.perf_counter() - start) * 1000
        return EmbeddingResponse(
            embeddings=embeddings,
            model=self.model_name,
            dimension=len(embeddings[0]) if embeddings else DEFAULT_DIMENSION,
            latency_ms=latency,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _embed_via_http(self, texts: Sequence[str]) -> List[List[float]]:
        headers = {"Content-Type": "application/json", "X-Wait-For-Model": "true"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        client_args = {"timeout": self.request_timeout}
        embeddings: List[List[float]] = []
        with httpx.Client(**client_args) as client:
            for batch in _iter_batches(texts, self.batch_size if self.use_batching else len(texts)):
                payload = {"inputs": list(batch)}
                for attempt in range(self.http_retries + 1):
                    try:
                        response = client.post(self.endpoint_url, json=payload, headers=headers)
                        response.raise_for_status()
                        data = response.json()
                        if isinstance(data, dict) and "embeddings" in data:
                            batch_embeddings = data["embeddings"]
                        else:
                            batch_embeddings = data
                        embeddings.extend(batch_embeddings)
                        break
                    except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                        if attempt >= self.http_retries:
                            raise
                        time.sleep(self.retry_backoff * (attempt + 1))
        return embeddings

    def _embed_locally(self, texts: Sequence[str]) -> List[List[float]]:
        if SentenceTransformer is None:
            raise RuntimeError(
                "sentence-transformers is not installed; configure HF_EMBEDDING_ENDPOINT "
                "or install the package for local embedding."
            )
        if self._local_model is None:
            device = None
            if torch is not None:
                if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    device = "mps"
                elif torch.cuda.is_available():
                    device = "cuda"
            self._local_model = SentenceTransformer(self.model_name, device=device)
        embeddings = self._local_model.encode(
            list(texts),
            convert_to_numpy=False,
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [embedding.tolist() for embedding in embeddings]


def _iter_batches(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


__all__ = ["EmbeddingClient", "EmbeddingResponse", "DEFAULT_MODEL", "DEFAULT_DIMENSION"]

