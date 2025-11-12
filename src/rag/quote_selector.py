from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from .retriever import RetrievedDocument


@dataclass
class QuoteSelection:
    quote: str
    reference: str
    metadata: Dict[str, object]
    score: float


class QuoteSelector:
    def __init__(self, max_quote_length: int = 320, min_quotes: int = 2, max_quotes: int = 20) -> None:
        self.max_quote_length = max_quote_length
        self.min_quotes = min_quotes
        self.max_quotes = max_quotes

    def select(
        self,
        query: str,
        documents: Iterable[RetrievedDocument],
    ) -> List[QuoteSelection]:
        scored_sentences: List[QuoteSelection] = []
        for doc in documents:
            sentences = split_sentences(doc.text)
            for idx, sentence in enumerate(sentences):
                cleaned = sentence.strip()
                if not cleaned:
                    continue
                # Optionally consider a two-sentence unit if it stays under a soft cap
                candidate = cleaned
                if idx + 1 < len(sentences):
                    next_s = sentences[idx + 1].strip()
                    if next_s and len(cleaned) + 1 + len(next_s) <= int(self.max_quote_length * 1.5):
                        candidate2 = f"{cleaned} {next_s}"
                        # prefer two-sentence unit if it improves lexical overlap
                        if _lex_overlap_ratio(query, candidate2) >= _lex_overlap_ratio(query, cleaned):
                            candidate = candidate2
                if len(candidate) > int(self.max_quote_length * 1.5):
                    continue
                if _looks_like_toc(candidate):
                    continue
                score = relevance_score(query, candidate, doc.score)
                reference = format_reference(doc.metadata)
                scored_sentences.append(
                    QuoteSelection(
                        quote=candidate,
                        reference=reference,
                        metadata=doc.metadata,
                        score=score,
                    )
                )
        scored_sentences.sort(key=lambda item: item.score, reverse=True)
        selections: List[QuoteSelection] = []
        seen_refs = set()
        per_book: Dict[str, int] = {}
        for cand in scored_sentences:
            book_title = str(cand.metadata.get("book_title", ""))
            if cand.reference in seen_refs:
                continue
            # prefer diversity across books; cap per book to avoid monotony
            if per_book.get(book_title, 0) >= max(3, self.max_quotes // 4):
                continue
            selections.append(cand)
            seen_refs.add(cand.reference)
            per_book[book_title] = per_book.get(book_title, 0) + 1
            if len(selections) >= self.max_quotes:
                break
        return selections[: max(self.min_quotes, len(selections))]


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if len(part.strip()) > 25]


def relevance_score(query: str, sentence: str, base_score: float) -> float:
    query_tokens = set(token.lower() for token in re.findall(r"\w+", query))
    sentence_tokens = set(token.lower() for token in re.findall(r"\w+", sentence))
    overlap = len(query_tokens & sentence_tokens)
    lex_score = overlap / (len(query_tokens) + 1)
    return base_score * 0.6 + lex_score * 0.4

def _lex_overlap_ratio(query: str, text: str) -> float:
    qt = set(token.lower() for token in re.findall(r"\w+", query))
    tt = set(token.lower() for token in re.findall(r"\w+", text))
    return len(qt & tt) / (len(qt) + 1)


def _looks_like_toc(text: str) -> bool:
    if "•" in text or "....." in text:
        return True
    if "\n" in text:
        return True
    words = text.split()
    if len(words) <= 6:
        return True
    uppercase_words = sum(1 for w in words if w.isupper() and len(w) > 2)
    if uppercase_words / max(len(words), 1) > 0.4:
        return True
    toc_keywords = {"preface", "contents", "index", "copyright", "introduction"}
    if any(word.strip(",.:;") in toc_keywords for word in (w.lower() for w in words[:6])):
        return True
    if re.search(r"\b(p|pp)\.\s?\d+(-\d+)?$", text.strip()):
        return True
    return False


def format_reference(metadata: Dict[str, object]) -> str:
    book = metadata.get("book_title") or metadata.get("book_metadata", {}).get("title", "Unknown")
    page_start = metadata.get("page_start") or metadata.get("page_span", [None, None])[0]
    page_end = metadata.get("page_end") or metadata.get("page_span", [None, None])[1]
    abbrev = metadata.get("book_metadata", {}).get("tags", [])
    tag = (
        metadata.get("book_metadata", {}).get("tags", [])[0]
        if metadata.get("book_metadata", {}).get("tags")
        else ""
    )
    short = tag or abbreviate_title(book)
    if page_start and page_end and page_start != page_end:
        page_part = f"pp. {page_start}-{page_end}"
    elif page_start:
        page_part = f"p. {page_start}"
    else:
        page_part = "p. ?"
    return f"[{short or book}, {page_part}]"


def abbreviate_title(title: Optional[str]) -> str:
    if not title:
        return "Unknown"
    mapping = {
        "A Thousand Plateaus": "ATP",
        "Anti-Oedipus: Capitalism and Schizophrenia": "AO",
        "Difference and Repetition": "DR",
        "The Logic of Sense": "LoS",
        "What Is Philosophy?": "WiP",
        "The Fold: Leibniz and the Baroque": "TF",
        "Spinoza: Practical Philosophy": "SPP",
        "Proust and Signs": "PS",
        "Cinema 1: The Movement-Image": "C1",
        "Cinema 2: The Time-Image": "C2",
    }
    for key, abbr in mapping.items():
        if key.lower() in title.lower():
            return abbr
    return "".join(word[0] for word in title.split()[:3]).upper()


__all__ = ["QuoteSelector", "QuoteSelection"]

