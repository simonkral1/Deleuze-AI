from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional


CATALOG_VERSION = "v1"


@dataclass(frozen=True)
class BookRecord:
    """Canonical metadata for a single Deleuze (or Guattari co-authored) work."""

    book_id: str
    title: str
    author: str = "Gilles Deleuze"
    collaborators: List[str] = field(default_factory=list)
    translators: List[str] = field(default_factory=list)
    publisher: str = ""
    publication_year: Optional[int] = None
    edition_notes: str = ""
    language: str = "en"
    pdf_path: Path = Path()
    page_offset: int = 0  # offset between PDF index (1-based) and printed page numbers
    tags: List[str] = field(default_factory=list)

    def to_metadata(self) -> Dict[str, object]:
        """Return serializable metadata for downstream storage (JSON safe)."""
        payload = asdict(self)
        payload["pdf_path"] = str(self.pdf_path)
        payload["catalog_version"] = CATALOG_VERSION
        return payload


def _catalog_entries(base_dir: Path) -> Iterable[BookRecord]:
    """Inline catalogue definition for first set of books.

    If additional translations/editions are added, extend this list.
    `page_offset` aligns PDF page indices to printed numbering.
    """

    def pdf(name: str) -> Path:
        return base_dir / name

    def deep(name: str) -> Path:
        return base_dir / "deep" / name

    return [
        BookRecord(
            book_id="anti_oedipus_1972",
            title="Anti-Oedipus: Capitalism and Schizophrenia",
            collaborators=["Félix Guattari"],
            translators=["Robert Hurley", "Mark Seem", "Helen R. Lane"],
            publisher="Viking Press",
            publication_year=1977,
            edition_notes="English translation, Penguin/Viking 1977",
            pdf_path=pdf("Anti-Oedipus.pdf"),
            page_offset=-4,
            tags=["AO", "Capitalism", "Schizoanalysis"],
        ),
        BookRecord(
            book_id="thousand_plateaus_1980",
            title="A Thousand Plateaus: Capitalism and Schizophrenia",
            collaborators=["Félix Guattari"],
            translators=["Brian Massumi"],
            publisher="University of Minnesota Press",
            publication_year=1987,
            edition_notes="English translation, University of Minnesota Press 1987",
            pdf_path=deep(
                "A Thousand Plateaus Capitalism and Schizophrenia (Gilles Deleuze, Felix Guattari) (Z-Library).pdf"
            ),
            page_offset=-8,
            tags=["ATP", "plateaus", "rhizome"],
        ),
        BookRecord(
            book_id="difference_repetition_1968",
            title="Difference and Repetition",
            translators=["Paul Patton"],
            publisher="Columbia University Press",
            publication_year=1994,
            edition_notes="English translation, Columbia 1994",
            pdf_path=deep(
                "gilles-deleuze-difference-and-repetition-columbia-university-press-1995.pdf"
            ),
            page_offset=-12,
            tags=["DR", "difference", "repetition"],
        ),
        BookRecord(
            book_id="logic_of_sense_1969",
            title="The Logic of Sense",
            translators=["Mark Lester", "Charles Stivale"],
            publisher="Columbia University Press",
            publication_year=1990,
            edition_notes="English translation, Columbia 1990",
            pdf_path=deep("The Logic of Sense (Gilles Deleuze) (Z-Library).pdf"),
            page_offset=-10,
            tags=["LoS", "sense", "event"],
        ),
        BookRecord(
            book_id="what_is_philosophy_1991",
            title="What Is Philosophy?",
            collaborators=["Félix Guattari"],
            translators=["Hugh Tomlinson", "Graham Burchell"],
            publisher="Columbia University Press",
            publication_year=1994,
            edition_notes="English translation, Columbia 1994",
            pdf_path=deep("What Is Philosophy (Gilles Deleuze, Felix Guattari, Hugh Tomlinson etc.) (Z-Library).pdf"),
            page_offset=-6,
            tags=["WiP", "concept", "plane of immanence"],
        ),
        BookRecord(
            book_id="fold_leibniz_1988",
            title="The Fold: Leibniz and the Baroque",
            translators=["Tom Conley"],
            publisher="University of Minnesota Press",
            publication_year=1993,
            edition_notes="English translation, Minnesota 1993",
            pdf_path=deep("Fold Leibniz and the Baroque (Gilles Deleuze) (Z-Library).pdf"),
            page_offset=-6,
            tags=["TF", "fold", "baroque"],
        ),
        BookRecord(
            book_id="spinoza_practical_philosophy_1970",
            title="Spinoza: Practical Philosophy",
            translators=["Robert Hurley"],
            publisher="City Lights",
            publication_year=1988,
            edition_notes="English translation, City Lights 1988",
            pdf_path=pdf("Spinoza Practical Philosophy (Gilles Deleuze) (Z-Library).pdf"),
            page_offset=-10,
            tags=["SPP", "Spinoza", "ethology"],
        ),
        BookRecord(
            book_id="proust_and_signs_1964",
            title="Proust and Signs",
            translators=["Richard Howard"],
            publisher="The George Braziller, Inc.",
            publication_year=1972,
            edition_notes="English translation, Braziller 1972",
            pdf_path=pdf(
                "Proust and Signs The Complete Text (Gilles Deleuze, Richard Howard) (Z-Library).pdf"
            ),
            page_offset=-8,
            tags=["PS", "signs", "Proust"],
        ),
        BookRecord(
            book_id="cinema1_movement_image_1983",
            title="Cinema 1: The Movement-Image",
            translators=["Hugh Tomlinson", "Barbara Habberjam"],
            publisher="University of Minnesota Press",
            publication_year=1986,
            edition_notes="English translation, Minnesota 1986",
            pdf_path=pdf(
                "Cinema 1 The Movement-Image (Gilles Deleuze, Hugh Tomlinson etc.) (Z-Library).pdf"
            ),
            page_offset=-7,
            tags=["C1", "cinema", "movement"],
        ),
        BookRecord(
            book_id="cinema2_time_image_1985",
            title="Cinema 2: The Time-Image",
            translators=["Hugh Tomlinson", "Robert Galeta"],
            publisher="University of Minnesota Press",
            publication_year=1989,
            edition_notes="English translation, Minnesota 1989",
            pdf_path=pdf(
                "Cinema 2 The Time-Image (Gilles Deleuze, Hugh Tomlinson, Robert Galeta) (Z-Library).pdf"
            ),
            page_offset=-7,
            tags=["C2", "cinema", "time"],
        ),
    ]


def load_catalog(base_dir: Path | str = "data/raw/pdf_books") -> Dict[str, BookRecord]:
    """Return a mapping of book_id → BookRecord."""
    base_path = Path(base_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Base PDF directory not found: {base_path}")

    catalog: Dict[str, BookRecord] = {}
    for record in _catalog_entries(base_path):
        if not record.pdf_path.exists():
            # We don't fail hard; warn so missing PDFs can be added later.
            print(f"⚠️  Missing PDF for {record.book_id}: {record.pdf_path}")
            continue
        catalog[record.book_id] = record
    return catalog


__all__ = ["BookRecord", "load_catalog", "CATALOG_VERSION"]

