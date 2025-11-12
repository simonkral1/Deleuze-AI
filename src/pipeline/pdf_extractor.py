from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import typer
from pypdf import PdfReader

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.pipeline.catalog import BookRecord, load_catalog  # type: ignore
else:
    from .catalog import BookRecord, load_catalog

CONTEXT_WINDOW_CHARS = 1200
MIN_PARAGRAPH_CHARS = 180
MIN_PARAGRAPH_WORDS = 35

HEADING_MAX_WORDS = 12
HEADING_MAX_CHARS = 80


@dataclass
class Chunk:
    """Normalized text span ready for embedding/indexing."""

    chunk_id: str
    book_id: str
    book_title: str
    text: str
    page_start: int
    page_end: int
    section_heading: Optional[str]
    heading_confidence: float
    metadata: Dict[str, object]

    def to_json(self) -> str:
        payload = asdict(self)
        payload["metadata"] = {
            **payload["metadata"],
            "page_span": [self.page_start, self.page_end],
        }
        return json.dumps(payload, ensure_ascii=False)


class StructuredPdfExtractor:
    """Chunk a PDF into semantically coherent spans with page-level metadata."""

    def __init__(
        self,
        chunk_char_target: int = CONTEXT_WINDOW_CHARS,
        min_paragraph_chars: int = MIN_PARAGRAPH_CHARS,
        min_paragraph_words: int = MIN_PARAGRAPH_WORDS,
    ) -> None:
        self.chunk_char_target = chunk_char_target
        self.min_paragraph_chars = min_paragraph_chars
        self.min_paragraph_words = min_paragraph_words

    def extract(self, record: BookRecord) -> List[Chunk]:
        reader = PdfReader(str(record.pdf_path))
        chunk_seq = 0

        buffer: List[str] = []
        buffer_pages: List[int] = []
        buffer_heading: Optional[str] = None
        heading_confidence = 0.0
        chunks: List[Chunk] = []

        def flush_buffer() -> None:
            nonlocal buffer, buffer_pages, buffer_heading, chunk_seq, heading_confidence
            if not buffer:
                return
            text = "\n\n".join(buffer).strip()
            if not text:
                buffer = []
                buffer_pages = []
                buffer_heading = None
                heading_confidence = 0.0
                return
            chunk_seq += 1
            chunk_id = f"{record.book_id}:{chunk_seq:05d}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    book_id=record.book_id,
                    book_title=record.title,
                    text=text,
                    page_start=min(buffer_pages),
                    page_end=max(buffer_pages),
                    section_heading=buffer_heading,
                    heading_confidence=heading_confidence,
                    metadata={
                        "chunk_index": chunk_seq,
                        "catalog_version": record.to_metadata().get("catalog_version"),
                        "book_metadata": record.to_metadata(),
                    },
                )
            )
            buffer = []
            buffer_pages = []
            buffer_heading = None
            heading_confidence = 0.0

        for pdf_page_index, page in enumerate(reader.pages):
            raw_text = page.extract_text() or ""
            cleaned = _clean_page_text(raw_text)
            if not cleaned:
                continue
            printed_page = _clamp_printed_page(pdf_page_index, record.page_offset)
            paragraphs, headings = _split_into_paragraphs(cleaned)

            for idx, paragraph in enumerate(paragraphs):
                is_short = len(paragraph) < self.min_paragraph_chars
                if is_short or _word_count(paragraph) < self.min_paragraph_words:
                    # Merge shorter paragraphs with neighbours whenever possible
                    buffer.append(paragraph)
                    buffer_pages.append(printed_page)
                    continue

                current_heading = headings[idx]
                if current_heading:
                    buffer_heading = current_heading
                    heading_confidence = 0.9

                buffer.append(paragraph)
                buffer_pages.append(printed_page)

                if sum(len(p) for p in buffer) >= self.chunk_char_target:
                    flush_buffer()

            # If after processing the page we have a long buffer, flush it
            if sum(len(p) for p in buffer) >= self.chunk_char_target * 1.1:
                flush_buffer()

        # Flush remaining text
        flush_buffer()
        return chunks


def _split_into_paragraphs(text: str) -> Tuple[List[str], List[Optional[str]]]:
    """Return paragraphs and detected heading for each paragraph."""
    paragraphs: List[str] = []
    headings: List[Optional[str]] = []
    current_lines: List[str] = []
    last_heading: Optional[str] = None

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if current_lines:
                paragraph = " ".join(current_lines).strip()
                if paragraph:
                    paragraphs.append(paragraph)
                    headings.append(last_heading)
                current_lines = []
            continue

        potential_heading = _detect_heading(stripped)
        if potential_heading:
            last_heading = potential_heading
            continue

        current_lines.append(stripped)

    if current_lines:
        paragraph = " ".join(current_lines).strip()
        if paragraph:
            paragraphs.append(paragraph)
            headings.append(last_heading)

    if not paragraphs:
        return [text], [None]
    if len(headings) < len(paragraphs):
        headings.extend([headings[-1]] * (len(paragraphs) - len(headings)))
    return paragraphs, headings


def _detect_heading(line: str) -> Optional[str]:
    if not line:
        return None
    words = line.split()
    if len(words) > HEADING_MAX_WORDS:
        return None
    if len(line) > HEADING_MAX_CHARS:
        return None
    if line.isupper():
        return line.title()
    if re.match(r"^(Chapter|Plateau|Part)\b", line, re.IGNORECASE):
        return line.strip()
    if re.match(r"^[IVXLC]+\.$", line.strip()):
        return line.strip()
    return None


def _clean_page_text(text: str) -> str:
    text = text.replace("\u00ad", "")  # soft hyphen
    text = re.sub(r"\f", " ", text)
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # remove page numbers floating alone
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    # collapse multiple spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _clamp_printed_page(pdf_page_index: int, page_offset: int) -> int:
    page = pdf_page_index + 1 + page_offset
    return max(1, page)


def export_catalog_snapshot(
    output_path: Path,
    catalog: Dict[str, BookRecord],
    extractor: Optional[StructuredPdfExtractor] = None,
) -> Tuple[int, int]:
    extractor = extractor or StructuredPdfExtractor()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_chunks = 0
    total_books = 0

    with output_path.open("w", encoding="utf-8") as f:
        for book_id, record in catalog.items():
            print(f"⏳ Extracting {record.title} ({book_id})")
            chunks = extractor.extract(record)
            total_chunks += len(chunks)
            total_books += 1
            for chunk in chunks:
                f.write(chunk.to_json() + "\n")
            print(f"✅ {record.title}: {len(chunks)} chunks")

    return total_books, total_chunks


def main(
    base_dir: Path = typer.Option(
        Path("data/raw/pdf_books"),
        "--pdf-dir",
        help="Directory containing source PDF files.",
    ),
    output_dir: Path = typer.Option(
        Path("data/processed"),
        "--output-dir",
        help="Where to write JSONL snapshot(s).",
    ),
    snapshot_name: Optional[str] = typer.Option(
        None,
        "--snapshot-name",
        help="Explicit snapshot filename (defaults to timestamped).",
    ),
) -> None:
    catalog = load_catalog(base_dir)
    if not catalog:
        raise typer.Exit("No PDF resources found; aborting.")

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    output_path = (
        output_dir / snapshot_name
        if snapshot_name
        else output_dir / f"deleuze_corpus_{timestamp}.jsonl"
    )
    extractor = StructuredPdfExtractor()
    books, chunks = export_catalog_snapshot(output_path, catalog, extractor)
    typer.echo(
        f"Snapshot written to {output_path} — {books} books, {chunks} chunks "
        f"(avg {chunks / max(books,1):.1f} per book)"
    )


if __name__ == "__main__":
    typer.run(main)

