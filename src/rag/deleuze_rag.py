from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import logging

from ..cache.query_cache import QueryCache
from ..clients.embedding_client import EmbeddingClient, EmbeddingResponse
from ..clients.reranker_client import RerankerClient
from ..llm.answer_client import AnswerClient
from ..llm.expansion_client import LLMExpansionClient
from ..pipeline.catalog import BookRecord, load_catalog
from ..pipeline.pdf_extractor import Chunk, StructuredPdfExtractor
from ..query.planner import QueryPlan, QueryPlanner
from ..query.lexicon import ConceptLexicon
from .quote_selector import QuoteSelection, QuoteSelector, format_reference
from .retriever import HybridRetriever, RetrievedDocument
from .session_store import SessionData, SessionStore
from .passage_builder import PassageBuilder, Passage
from .vector_store_qdrant import QdrantVectorStore, VectorDocument
from ..observability import log_span

    
class DeleuzeRAG:
    """End-to-end RAG pipeline configured for Deleuze's corpus."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.catalog = load_catalog()
        self.extractor = StructuredPdfExtractor()
        self.lexicon = ConceptLexicon()
        self.embed_client = EmbeddingClient(
            model_name=os.getenv("EMBED_MODEL_NAME", "BAAI/bge-large-en-v1.5"),
            endpoint_url=os.getenv("HF_EMBEDDING_ENDPOINT"),
            api_key=os.getenv("HF_API_KEY"),
        )
        self.vector_store = QdrantVectorStore(
            collection_name=os.getenv("QDRANT_COLLECTION", "deleuze_corpus"),
            vector_size=int(os.getenv("EMBED_DIM", "1024")),
        )
        self.reranker = RerankerClient(
            model_name=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-large"),
            endpoint_url=os.getenv("HF_RERANKER_ENDPOINT"),
            api_key=os.getenv("HF_API_KEY"),
        )
        self.cache = QueryCache(ttl_seconds=int(os.getenv("RETRIEVAL_CACHE_TTL", "900")))
        self.retriever = HybridRetriever(
            embed_client=self.embed_client,
            vector_store=self.vector_store,
            reranker=self.reranker,
            cache=self.cache,
            initial_candidates=int(os.getenv("INITIAL_CANDIDATE_COUNT", "80")),
            rerank_top_k=int(os.getenv("RERANK_TOP_K", "40")),
        )
        self.quote_selector = QuoteSelector()
        planner_provider = os.getenv("QUERY_PLANNER_PROVIDER") or (
            "anthropic" if os.getenv("ANTHROPIC_API_KEY") else None
        )
        self.query_planner = QueryPlanner(llm_client=LLMExpansionClient(provider=planner_provider))
        self.answer_client = AnswerClient()
        self.session_store = SessionStore(base_dir=os.getenv("SESSIONS_DIR", "data/sessions"))
        self.passage_builder = PassageBuilder(
            target_tokens=int(os.getenv("PASSAGE_TOKENS", "1200")),
            max_tokens=int(os.getenv("PASSAGE_MAX_TOKENS", "1600")),
        )
        # Create helpful payload indices
        try:
            self.vector_store.create_payload_index("book_id")
            self.vector_store.create_payload_index("concepts")
            self.vector_store.create_payload_index("section_heading")
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def ingest_pdf(self, pdf_path: str, book_id: Optional[str] = None) -> Tuple[int, int]:
        """Extract, embed, and upsert a single PDF into the vector store."""
        record = self._resolve_book_record(pdf_path, book_id)
        if record is None:
            raise ValueError(f"Unable to resolve book metadata for {pdf_path}")

        with log_span("ingest.extract", book_id=record.book_id):
            chunks: List[Chunk] = self.extractor.extract(record)
        texts = [chunk.text for chunk in chunks]
        with log_span("ingest.embed", book_id=record.book_id, chunk_count=len(chunks)):
            response: EmbeddingResponse = self.embed_client.embed_documents(texts)

        points: List[VectorDocument] = []
        for chunk, embedding in zip(chunks, response.embeddings):
            # Tag concepts using the lexicon
            entries = self.lexicon.match_terms(chunk.text)
            concepts = [entry.canonical for entry in entries]
            metadata = {
                "chunk_id": chunk.chunk_id,
                "book_id": chunk.metadata["book_metadata"]["book_id"],
                "book_title": chunk.book_title,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "section_heading": chunk.section_heading,
                "heading_confidence": chunk.heading_confidence,
                "book_metadata": chunk.metadata["book_metadata"],
                "concepts": concepts,
            }
            points.append(
                VectorDocument(
                    doc_id=chunk.chunk_id,
                    text=chunk.text,
                    embedding=embedding,
                    metadata=metadata,
                )
            )

        self.vector_store.upsert(points)
        return len(points), response.latency_ms

    # ------------------------------------------------------------------ #
    # Question answering
    # ------------------------------------------------------------------ #
    def answer_question(
        self,
        query: str,
        n_results: int = 20,
        target_books: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
    ) -> Tuple[str, List[Dict], Optional[str], List[Dict[str, str]], List[str], List[Dict[str, str]], List[Dict[str, str]]]:
        session = self._append_user_message(conversation_id, query)
        previous_queries = session.retrieval_state.get("queries", []) if session else []

        with log_span("planner.plan"):
            # Avoid feeding prior planned terms back into the planner to prevent drift/repetition
            plan: QueryPlan = self.query_planner.plan(
                query,
                previous_queries=[],
                extra_seed_terms=target_books or [],
            )
        # Console visibility: planned terms
        try:
            self.logger.info("Planner terms (up to 20): %s", plan.search_terms[:20])
        except Exception:
            pass

        filters = {}
        combined_books = target_books or []
        if combined_books:
            filters["book_id"] = {"$in": self._book_ids_for_titles(combined_books)}

        # Use multi-query retrieval seeded by LLM-picked search terms
        max_alt = int(os.getenv("RETRIEVER_MQ_TERMS", "8"))
        alt_queries = [query] + plan.search_terms[: max_alt]
        try:
            self.logger.info("Alt queries (count=%d): %s", len(alt_queries), alt_queries)
        except Exception:
            pass
        with log_span("retriever.retrieve_multi", top_k=n_results, alt_count=len(alt_queries)):
            retrieved_docs: List[RetrievedDocument] = self.retriever.retrieve_multi(
                alt_queries, top_k=n_results, filters=filters or None, concept_terms=None
            )
        try:
            self.logger.info("Initial retrieval: %d candidates", len(retrieved_docs))
        except Exception:
            pass
        # Optional PRF
        if os.getenv("PRF_ENABLE", "1") in ("1", "true", "True"):
            with log_span("prf.expand"):
                prf_top_p = int(os.getenv("PRF_TOP_P", "5"))
                prf_terms_n = int(os.getenv("PRF_TERMS", "6"))
                prf_terms = self._prf_terms(retrieved_docs[:prf_top_p], prf_terms_n)
            try:
                self.logger.info("PRF terms: %s", prf_terms)
            except Exception:
                pass
            with log_span("retriever.retrieve_multi.prf", top_k=n_results, extra_terms=len(prf_terms)):
                prf_queries = alt_queries + prf_terms
                retrieved_docs = self.retriever.retrieve_multi(
                    prf_queries, top_k=n_results, filters=filters or None, concept_terms=None
                )
            try:
                self.logger.info("Post-PRF retrieval: %d candidates", len(retrieved_docs))
            except Exception:
                pass
        if not retrieved_docs:
            return "No relevant evidence found in the indexed corpus.", []

        # Build longer passages and rerank at passage level
        with log_span("passage.build"):
            passages: List[Passage] = self.passage_builder.build(retrieved_docs)
        try:
            self.logger.info("Passages built: %d", len(passages))
        except Exception:
            pass
        # Rerank passages using cross-encoder
        with log_span("passage.rerank"):
            passage_pairs = [(p.text, p.metadata) for p in passages]
            reranked = self.reranker.rerank(query, passage_pairs, top_k=min(len(passage_pairs), n_results))
            top_passages = reranked[: min(len(reranked), n_results)]
            # Convert to RetrievedDocument-like for quote selection
            reranked_docs: List[RetrievedDocument] = [
                RetrievedDocument(text=rp.text, score=rp.score, metadata=rp.metadata) for rp in top_passages
            ]
        try:
            top_passage_refs = [format_reference(p.metadata) for p in top_passages[:5]]
            self.logger.info("Top passages: %s", top_passage_refs)
        except Exception:
            pass
        with log_span("quote.select"):
            quotes: List[QuoteSelection] = self.quote_selector.select(query, reranked_docs)
        if len(quotes) < 2:
            quotes = (quotes + self._fallback_quotes(retrieved_docs, query))[:2]
        try:
            self.logger.info("Selected quotes: %s", [q.reference for q in quotes])
        except Exception:
            pass

        quote_payload = [
            {"quote": q.quote, "reference": q.reference} for q in quotes
        ]
        passage_payload: List[Dict[str, str]] = []
        for p in top_passages[:12]:
            ref = format_reference(p.metadata)
            passage_payload.append({"reference": ref, "text": p.text})
        context_notes = f"{len(retrieved_docs)} passages retrieved."
        with log_span("answer.generate"):
            # Prepare richer context for the prompt
            retrieved_payload: List[Dict[str, str]] = []
            for doc in retrieved_docs[: min(6, len(retrieved_docs))]:
                retrieved_payload.append(
                    {
                        "reference": format_reference(doc.metadata),
                        "text": doc.text[:600].strip(),
                    }
                )
            conversation_summary = session.summary if session else ""
            recent_turns = (
                self.session_store.get_last_turns(conversation_id, n_pairs=2)
                if conversation_id
                else []
            )
            answer_text, analysis_text = self.answer_client.generate(
                query=query,
                quotes=quote_payload,
                matched_concepts=[],
                search_terms=plan.search_terms,
                context_notes=context_notes,
                retrieved_texts=retrieved_payload,
                conversation_summary=conversation_summary,
                recent_turns=recent_turns,
                concept_glossary=None,
                passages=passage_payload,
            )
        try:
            if analysis_text:
                self.logger.info("Thinking (analysis):\n%s", analysis_text)
            else:
                self.logger.info("Thinking (analysis): <none>")
        except Exception:
            pass

        citations = [
            {
                "reference": q.reference,
                "book_title": q.metadata.get("book_metadata", {}).get("title"),
                "page_start": q.metadata.get("page_start"),
                "page_end": q.metadata.get("page_end"),
            }
            for q in quotes
        ]

        if conversation_id:
            self.session_store.append_message(
                conversation_id,
                role="assistant",
                content=answer_text,
                citations=citations,
                extra={"thinking": analysis_text} if analysis_text else None,
            )
            self.session_store.update_retrieval_state(
                conversation_id,
                queries=plan.search_terms,
                target_books=combined_books,
            )
        return answer_text, citations, analysis_text, quote_payload, plan.search_terms, passage_payload

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _resolve_book_record(self, pdf_path: str, book_id: Optional[str]) -> Optional[BookRecord]:
        if book_id and book_id in self.catalog:
            return self.catalog[book_id]
        for record in self.catalog.values():
            if str(record.pdf_path) == pdf_path:
                return record
        normalized = os.path.basename(pdf_path).lower()
        for record in self.catalog.values():
            if record.pdf_path.name.lower() == normalized:
                return record
        return None

    def _prf_terms(self, docs: List[RetrievedDocument], max_terms: int) -> List[str]:
        freq: Dict[str, int] = {}
        for d in docs:
            for token in re.findall(r"\b[a-zA-Z][a-zA-Z\-]{3,}\b", d.text):
                t = token.lower()
                if t in {"with", "that", "this", "from", "into", "their", "which", "where", "have", "been"}:
                    continue
                freq[t] = freq.get(t, 0) + 1
        sorted_terms = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)
        return [t for t, _ in sorted_terms[:max_terms]]

    def _append_user_message(self, conversation_id: Optional[str], content: str) -> Optional[SessionData]:
        if not conversation_id:
            return None
        return self.session_store.append_message(conversation_id, role="user", content=content)

    def _fallback_quotes(self, docs: List[RetrievedDocument], query: str) -> List[QuoteSelection]:
        pseudo = []
        for doc in docs[:2]:
            pseudo.append(
                QuoteSelection(
                    quote=doc.text[:280],
                    reference=doc.metadata.get("book_title", "Unknown"),
                    metadata=doc.metadata,
                    score=doc.score,
                )
            )
        return pseudo

    def _book_ids_for_titles(self, titles: List[str]) -> List[str]:
        ids: List[str] = []
        lower_titles = [t.lower() for t in titles]
        for record in self.catalog.values():
            title = record.title.lower()
            if any(t in title for t in lower_titles):
                ids.append(record.book_id)
        return ids


__all__ = ["DeleuzeRAG"]

