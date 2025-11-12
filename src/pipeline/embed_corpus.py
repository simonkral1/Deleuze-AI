from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import typer
from tqdm import tqdm

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.clients.embedding_client import (  # type: ignore
        DEFAULT_DIMENSION,
        EmbeddingClient,
        EmbeddingResponse,
    )
    from src.rag.vector_store_qdrant import QdrantVectorStore, VectorDocument  # type: ignore
else:
    from ..clients.embedding_client import DEFAULT_DIMENSION, EmbeddingClient, EmbeddingResponse
    from ..rag.vector_store_qdrant import QdrantVectorStore, VectorDocument


SNAPSHOT_GLOB = "deleuze_corpus_*.jsonl"
MANIFEST_PATH = Path("data/processed/index_manifest.json")


@dataclass
class SnapshotRecord:
    chunk_id: str
    text: str
    metadata: Dict[str, object]


def load_snapshot(snapshot_path: Path) -> List[SnapshotRecord]:
    records: List[SnapshotRecord] = []
    with snapshot_path.open("r", encoding="utf-8") as f:
        for line in f:
            payload = json.loads(line)
            metadata = payload.get("metadata", {})
            records.append(
                SnapshotRecord(
                    chunk_id=payload["chunk_id"],
                    text=payload["text"],
                    metadata={
                        **metadata,
                        "book_id": payload.get("book_id"),
                        "book_title": payload.get("book_title"),
                        "page_start": payload.get("page_start"),
                        "page_end": payload.get("page_end"),
                        "section_heading": payload.get("section_heading"),
                        "heading_confidence": payload.get("heading_confidence"),
                    },
                )
            )
    return records


def latest_snapshot(processed_dir: Path) -> Optional[Path]:
    matches = sorted(processed_dir.glob(SNAPSHOT_GLOB))
    return matches[-1] if matches else None


def embed_and_upsert(
    records: Sequence[SnapshotRecord],
    embed_client: EmbeddingClient,
    store: QdrantVectorStore,
    batch_size: int = 64,
) -> Tuple[int, float]:
    total = 0
    total_latency = 0.0
    progress = tqdm(total=len(records), desc="Embedding", unit="chunk")
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        texts = [r.text for r in batch]
        response: EmbeddingResponse = embed_client.embed_documents(texts)
        total_latency += response.latency_ms
        to_upsert = [
            VectorDocument(
                doc_id=record.chunk_id,
                text=record.text,
                embedding=embedding,
                metadata=record.metadata,
            )
            for record, embedding in zip(batch, response.embeddings)
        ]
        store.upsert(to_upsert)
        total += len(batch)
        progress.update(len(batch))
        progress.set_postfix(latency=f"{response.latency_ms:.0f} ms")
    progress.close()
    return total, total_latency


def update_manifest(snapshot_path: Path, model_name: str, embedded_chunks: int) -> None:
    manifest = []
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8") or "[]")
    digest = _file_digest(snapshot_path)
    manifest.append(
        {
            "snapshot": snapshot_path.name,
            "path": str(snapshot_path),
            "chunks": embedded_chunks,
            "embedded_at": datetime.utcnow().isoformat() + "Z",
            "embedding_model": model_name,
            "digest": digest,
        }
    )
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _file_digest(path: Path) -> str:
    blake = hashlib.blake2b(digest_size=20)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            blake.update(chunk)
    return blake.hexdigest()


def main(
    snapshot: Optional[Path] = typer.Option(
        None, "--snapshot", "-s", help="Path to JSONL snapshot export."
    ),
    processed_dir: Path = typer.Option(
        Path("data/processed"),
        "--processed-dir",
        help="Directory containing snapshot exports.",
    ),
    recreate_collection: bool = typer.Option(
        False,
        "--recreate",
        help="Recreate the Qdrant collection before ingesting.",
    ),
    batch_size: int = typer.Option(64, "--batch-size", help="Embedding batch size."),
    max_records: Optional[int] = typer.Option(
        None,
        "--max-records",
        help="Limit number of records to embed (useful for smoke tests).",
    ),
) -> None:
    if snapshot is None:
        snapshot = latest_snapshot(processed_dir)
        if snapshot is None:
            raise typer.Exit("No snapshot found; run extract_corpus first.")
    if not snapshot.exists():
        raise typer.Exit(f"Snapshot path not found: {snapshot}")

    print(f"Loading snapshot {snapshot}...")
    records = load_snapshot(snapshot)
    if max_records is not None:
        records = records[:max_records]
    print(f"Loaded {len(records)} records")

    client = EmbeddingClient(
        model_name=os.getenv("EMBED_MODEL_NAME", "BAAI/bge-large-en-v1.5"),
        endpoint_url=os.getenv("HF_EMBEDDING_ENDPOINT"),
        api_key=os.getenv("HF_API_KEY"),
    )
    vector_size = int(os.getenv("EMBED_DIM", str(DEFAULT_DIMENSION)))
    store = QdrantVectorStore(
        collection_name=os.getenv("QDRANT_COLLECTION", "deleuze_corpus"),
        vector_size=vector_size,
        recreate_collection=recreate_collection,
    )
    embedded, total_latency = embed_and_upsert(records, client, store, batch_size=batch_size)
    avg_latency = total_latency / max(embedded, 1)
    print(f"✅ Embedded {embedded} chunks (avg latency {avg_latency:.1f} ms)")
    update_manifest(snapshot, client.model_name, embedded)


if __name__ == "__main__":
    typer.run(main)

