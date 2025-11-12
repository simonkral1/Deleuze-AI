"""
Corpus preparation utilities for the Deleuze RAG pipeline.

This package contains helpers for:
    - canonical metadata/catalog definitions for Deleuze's works
    - structured PDF extraction and normalization
    - semantic chunking and corpus export (JSONL snapshots)

The entrypoint script `src/pipeline/extract_corpus.py` orchestrates an end-to-end
PDF → structured JSONL pipeline that downstream stages (embeddings, RAG) consume.
"""

from .catalog import BookRecord, load_catalog  # noqa: F401

