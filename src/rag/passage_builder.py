from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .retriever import RetrievedDocument


@dataclass
class Passage:
    text: str
    score: float
    metadata: Dict[str, object]


class PassageBuilder:
    def __init__(self, target_tokens: int = 1200, max_tokens: int = 1600, chars_per_token: int = 4) -> None:
        self.target_chars = target_tokens * chars_per_token
        self.max_chars = max_tokens * chars_per_token

    def build(self, docs: Iterable[RetrievedDocument]) -> List[Passage]:
        grouped: Dict[str, List[RetrievedDocument]] = {}
        for d in docs:
            book_id = str(d.metadata.get("book_id", ""))
            if not book_id:
                book_id = "unknown"
            grouped.setdefault(book_id, []).append(d)
        passages: List[Passage] = []
        for book_id, items in grouped.items():
            items.sort(key=lambda x: (int(x.metadata.get("page_start") or 0), -x.score))
            current_text = ""
            current_pages: List[int] = []
            current_section = None
            current_score = 0.0
            book_title = None
            for d in items:
                page_start = int(d.metadata.get("page_start") or 0)
                page_end = int(d.metadata.get("page_end") or page_start)
                section = d.metadata.get("section_heading")
                book_title = book_title or d.metadata.get("book_title")
                # Break if section changes or big page gap
                if (
                    current_text
                    and (section != current_section or (current_pages and page_start - current_pages[-1] > 2) or len(current_text) >= self.max_chars)
                ):
                    passages.append(self._finalize_passage(current_text, current_score, book_id, book_title, current_pages, current_section))
                    current_text = ""
                    current_pages = []
                    current_section = None
                    current_score = 0.0
                # Append
                if not current_text:
                    current_section = section
                piece = d.text.strip()
                if piece:
                    if current_text:
                        current_text += "\n\n" + piece
                    else:
                        current_text = piece
                    current_pages.extend([p for p in range(page_start, page_end + 1)])
                    current_score = max(current_score, d.score)
                if len(current_text) >= self.target_chars:
                    passages.append(self._finalize_passage(current_text, current_score, book_id, book_title, current_pages, current_section))
                    current_text = ""
                    current_pages = []
                    current_section = None
                    current_score = 0.0
            if current_text:
                passages.append(self._finalize_passage(current_text, current_score, book_id, book_title, current_pages, current_section))
        # Sort passages by score descending
        passages.sort(key=lambda p: p.score, reverse=True)
        return passages

    def _finalize_passage(
        self,
        text: str,
        score: float,
        book_id: str,
        book_title: Optional[str],
        pages: List[int],
        section_heading: Optional[str],
    ) -> Passage:
        pages = sorted(set(pages))
        page_start = pages[0] if pages else None
        page_end = pages[-1] if pages else None
        meta: Dict[str, object] = {
            "book_id": book_id,
            "book_title": book_title,
            "page_start": page_start,
            "page_end": page_end,
            "section_heading": section_heading,
        }
        return Passage(text=text, score=score, metadata=meta)


__all__ = ["PassageBuilder", "Passage"]


