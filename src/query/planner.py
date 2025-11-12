from __future__ import annotations

from dataclasses import dataclass, field
import os
import logging
from typing import Dict, Iterable, List, Optional, Sequence

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.llm.expansion_client import LLMExpansionClient  # type: ignore
    from src.query.lexicon import ConceptEntry, ConceptLexicon  # type: ignore
else:
    from ..llm.expansion_client import LLMExpansionClient
    from .lexicon import ConceptEntry, ConceptLexicon


@dataclass
class QueryPlan:
    search_terms: List[str]
    book_filters: List[str]
    matched_concepts: List[str]
    seed_terms: List[str] = field(default_factory=list)
    canonical_fr_terms: List[str] = field(default_factory=list)
    trace: Dict[str, object] = field(default_factory=dict)


class QueryPlanner:
    def __init__(
        self,
        lexicon: Optional[ConceptLexicon] = None,
        llm_client: Optional[LLMExpansionClient] = None,
        max_terms: int = 30,
    ) -> None:
        self.lexicon = lexicon or ConceptLexicon()
        self.llm_client = llm_client or LLMExpansionClient()
        self.max_terms = max_terms
        self._logger = logging.getLogger("deleuze_ai")

    def plan(
        self,
        query: str,
        previous_queries: Optional[Sequence[str]] = None,
        extra_seed_terms: Optional[Sequence[str]] = None,
    ) -> QueryPlan:
        use_lexicon = os.getenv("QUERY_PLANNER_USE_LEXICON", "0").lower() in ("1", "true")
        matches = self.lexicon.match_terms(query) if use_lexicon else []
        if self._logger:
            try:
                provider = getattr(self.llm_client, "provider", "unknown")
                model = getattr(self.llm_client, "model", "unknown")
                self._logger.info("QueryPlanner using provider=%s model=%s use_lexicon=%s", provider, model, use_lexicon)
            except Exception:
                pass
        lexicon_terms = self.lexicon.canonical_terms(matches, language="en") if use_lexicon else []
        lexicon_terms_fr = self.lexicon.canonical_terms(matches, language="fr") if use_lexicon else []
        seed_terms = dedupe(
            list(lexicon_terms)
            + keyword_split(query)
            + list(extra_seed_terms or [])
            + list(previous_queries or [])
        )

        expanded_terms = self.llm_client.expand(query, seed_terms, max_terms=self.max_terms)
        search_terms = dedupe(seed_terms + expanded_terms)[: self.max_terms]
        book_filters = dedupe(
            book for entry in matches for book in entry.preferred_books if book
        ) if use_lexicon else []

        trace = {
            "lexicon_matches": [entry.canonical for entry in matches],
            "lexicon_matches_fr": lexicon_terms_fr,
            "seed_terms": seed_terms,
            "expanded_terms": expanded_terms,
        }

        return QueryPlan(
            search_terms=search_terms,
            book_filters=book_filters,
            matched_concepts=[entry.canonical for entry in matches] if use_lexicon else [],
            seed_terms=seed_terms,
            canonical_fr_terms=lexicon_terms_fr,
            trace=trace,
        )


def dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def keyword_split(text: str) -> List[str]:
    return [token for token in text.split() if len(token) > 3]


__all__ = ["QueryPlanner", "QueryPlan"]

