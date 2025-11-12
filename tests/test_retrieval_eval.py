import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.evaluation import RetrievalEvaluator


class RetrievedDocument:
    def __init__(self, text: str, score: float, metadata: dict) -> None:
        self.text = text
        self.score = score
        self.metadata = metadata


class DummyRetriever:
    def retrieve(self, query: str, top_k: int, filters=None):
        if "difference" in query.lower():
            book_id = "difference_repetition_1968"
        else:
            book_id = "anti_oedipus_1972"
        metadata = {"book_metadata": {"book_id": book_id}}
        return [RetrievedDocument(text="dummy", score=1.0, metadata=metadata)]


class DummyRAG:
    def __init__(self) -> None:
        self.retriever = DummyRetriever()


def test_retrieval_evaluator_runs():
    evaluator = RetrievalEvaluator(rag=DummyRAG())
    metrics = evaluator.evaluate("eval/dataset.jsonl")
    assert {"queries", "hit_rate", "mrr"} <= metrics.keys()

