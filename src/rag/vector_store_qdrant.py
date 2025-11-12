from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "deleuze_corpus")
LOCAL_PERSIST_DIR = Path("data/qdrant")


@dataclass
class VectorDocument:
    doc_id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any]


class QdrantVectorStore:
    """Wrapper around Qdrant that handles collection setup and upserts."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        vector_size: int = 1024,
        distance: rest.Distance = rest.Distance.COSINE,
        recreate_collection: bool = False,
    ) -> None:
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        if url:
            self.client = QdrantClient(url=url, api_key=api_key, timeout=30.0)
        else:
            LOCAL_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(LOCAL_PERSIST_DIR))
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.distance = distance
        self._ensure_collection(recreate=recreate_collection)

    def _ensure_collection(self, recreate: bool = False) -> None:
        existing = self.client.get_collections().collections
        names = {col.name for col in existing}
        if self.collection_name in names and not recreate:
            return
        if self.collection_name in names and recreate:
            self.client.delete_collection(self.collection_name)
        self.client.create_collection(
            self.collection_name,
            vectors_config=rest.VectorParams(
                size=self.vector_size,
                distance=self.distance,
            ),
            optimizers_config=rest.OptimizersConfigDiff(
                default_segment_number=2,
            ),
        )

    def upsert(self, batch: Sequence[VectorDocument]) -> None:
        if not batch:
            return
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                rest.PointStruct(
                    id=_stable_uuid(doc.doc_id),
                    vector=doc.embedding,
                    payload=doc.metadata | {"text": doc.text},
                )
                for doc in batch
            ],
        )

    def hybrid_search(
        self,
        query_embedding: Sequence[float],
        query_text: str,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        alpha: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Perform dense search (optionally combining with lexical signals later)."""
        query_filter = self._build_filter(filters) if filters else None
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=list(query_embedding),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            {
                "id": point.id,
                "score": point.score,
                "payload": point.payload,
                "text": point.payload.get("text"),
            }
            for point in results
        ]

    def create_payload_index(self, field_name: str) -> None:
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name=field_name,
            field_schema="keyword",
        )

    def count(self) -> int:
        return self.client.count(self.collection_name).count


    def _build_filter(self, filters: Optional[Dict[str, Any]]) -> Optional[rest.Filter]:
        if not filters:
            return None
        must: List[rest.FieldCondition] = []
        for field, value in filters.items():
            if isinstance(value, dict):
                if "$in" in value:
                    must.append(
                        rest.FieldCondition(
                            key=field,
                            match=rest.MatchAny(any=list(value["$in"])),
                        )
                    )
                elif "$nin" in value:
                    must.append(
                        rest.FieldCondition(
                            key=field,
                            match=rest.MatchExcept(except_=list(value["$nin"])),
                        )
                    )
                elif "$eq" in value:
                    must.append(
                        rest.FieldCondition(
                            key=field,
                            match=rest.MatchValue(value=value["$eq"]),
                        )
                    )
                else:
                    continue
            elif isinstance(value, (list, tuple, set)):
                must.append(
                    rest.FieldCondition(
                        key=field,
                        match=rest.MatchAny(any=list(value)),
                    )
                )
            else:
                must.append(rest.FieldCondition(key=field, match=rest.MatchValue(value=value)))
        if not must:
            return None
        return rest.Filter(must=must)


def _stable_uuid(value: str) -> str:
    namespace = uuid.UUID("12345678-1234-5678-1234-567812345678")
    return str(uuid.uuid5(namespace, value))


__all__ = ["QdrantVectorStore", "VectorDocument"]

