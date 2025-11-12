"""
Query planning utilities for the Deleuze RAG pipeline.

Key components:
    - Concept lexicon (`lexicon.py`) containing curated Deleuzian terminology.
    - Planner (`planner.py`) that combines lexicon matches with optional LLM-based
      expansion to produce a set of semantic search vectors and book filters.
"""

from .lexicon import ConceptLexicon, ConceptEntry  # noqa: F401
from .planner import QueryPlanner, QueryPlan  # noqa: F401

