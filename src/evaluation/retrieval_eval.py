from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

from typing import TYPE_CHECKING

from ..observability import log_span

if TYPE_CHECKING:  # pragma: no cover
    from ..rag.deleuze_rag import DeleuzeRAG


@dataclass
class RetrievalSample:
    query: str
    expected_book_ids: List[str]
    top_k: int = 10


class RetrievalEvaluator:
    def __init__(self, rag: Optional["DeleuzeRAG"] = None) -> None:
        if rag is None:
            from ..rag.deleuze_rag import DeleuzeRAG

            rag = DeleuzeRAG()
        self.rag = rag

    def evaluate(self, dataset_path: str) -> Dict[str, float]:
        samples = self._load_dataset(dataset_path)
        reciprocal_ranks: List[float] = []
        hits = 0

        for sample in samples:
            with log_span("eval.retrieve", query=sample.query):
                docs = self.rag.retriever.retrieve(sample.query, top_k=sample.top_k, filters=None)
            book_ids = [
                doc.metadata.get("book_metadata", {}).get("book_id") for doc in docs
            ]
            hit_rank = self._find_hit_rank(book_ids, sample.expected_book_ids)
            if hit_rank is not None:
                hits += 1
                reciprocal_ranks.append(1.0 / (hit_rank + 1))

        total = len(samples)
        return {
            "queries": total,
            "hit_rate": hits / total if total else 0.0,
            "mrr": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        }

    # ------------------------------------------------------------------ #
    def _load_dataset(self, dataset_path: str) -> List[RetrievalSample]:
        records: List[RetrievalSample] = []
        path = Path(dataset_path)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                payload = json.loads(line)
                records.append(
                    RetrievalSample(
                        query=payload["query"],
                        expected_book_ids=payload["expected_book_ids"],
                        top_k=payload.get("top_k", 10),
                    )
                )
        return records

    def _find_hit_rank(self, retrieved_ids: List[str], expected_ids: List[str]) -> Optional[int]:
        expected = set(expected_ids)
        for idx, book_id in enumerate(retrieved_ids):
            if book_id in expected:
                return idx
        return None


if __name__ == "__main__":
    evaluator = RetrievalEvaluator()
    metrics = evaluator.evaluate("eval/dataset.jsonl")
    print(json.dumps(metrics, indent=2))

