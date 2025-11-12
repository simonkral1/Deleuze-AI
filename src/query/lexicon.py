from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple


@dataclass(frozen=True)
class ConceptEntry:
    canonical: str
    aliases: Tuple[str, ...]
    summary: str
    preferred_books: Tuple[str, ...]
    tags: Tuple[str, ...] = ()
    canonical_fr: str | None = None


CONCEPT_ENTRIES: Tuple[ConceptEntry, ...] = (
    ConceptEntry(
        canonical="body without organs",
        aliases=("BwO", "body-without-organs", "corps sans organes"),
        summary="Plane of consistency stripped of stratified organization; an intensive surface for flows.",
        preferred_books=("A Thousand Plateaus", "Anti-Oedipus"),
        tags=("desire", "plane", "schizoanalysis"),
        canonical_fr="corps sans organes",
    ),
    ConceptEntry(
        canonical="plane of immanence",
        aliases=("plane of consistency", "plan d'immanence"),
        summary="Infinite field where concepts take shape without transcendent ordering.",
        preferred_books=("What Is Philosophy?", "A Thousand Plateaus"),
        tags=("ontology", "immanence"),
        canonical_fr="plan d'immanence",
    ),
    ConceptEntry(
        canonical="deterritorialization",
        aliases=("reterritorialization", "deterritorialize"),
        summary="Process of breaking from fixed coordinates; creating lines of flight.",
        preferred_books=("A Thousand Plateaus", "Anti-Oedipus"),
        tags=("territory", "lines of flight"),
        canonical_fr="deterritorialisation",
    ),
    ConceptEntry(
        canonical="line of flight",
        aliases=("ligne de fuite",),
        summary="Vector of escape from structuring systems; creative break in assemblages.",
        preferred_books=("A Thousand Plateaus",),
        tags=("escape", "assemblage"),
        canonical_fr="ligne de fuite",
    ),
    ConceptEntry(
        canonical="assemblage",
        aliases=("agencement",),
        summary="Heterogeneous composition linking bodies, statements, territories, intensities.",
        preferred_books=("A Thousand Plateaus", "What Is Philosophy?"),
        tags=("composition", "multiplicity"),
        canonical_fr="agencement",
    ),
    ConceptEntry(
        canonical="rhizome",
        aliases=("rhizomatic",),
        summary="Non-hierarchical networked structure; principle of connection and heterogeneity.",
        preferred_books=("A Thousand Plateaus",),
        tags=("network", "nonlinearity"),
        canonical_fr="rhizome",
    ),
    ConceptEntry(
        canonical="difference in itself",
        aliases=("pure difference",),
        summary="Difference that is productive, not derivative of identity.",
        preferred_books=("Difference and Repetition",),
        tags=("ontology", "difference"),
        canonical_fr="difference en soi",
    ),
    ConceptEntry(
        canonical="repetition for itself",
        aliases=("pure repetition",),
        summary="Repetition as singular event; beyond representation.",
        preferred_books=("Difference and Repetition",),
        tags=("ontology", "repetition"),
        canonical_fr="repetition pour soi",
    ),
    ConceptEntry(
        canonical="virtual",
        aliases=("virtual multiplicity", "virtuality"),
        summary="Real but non-actual dimension of multiplicities; contrasted with actual.",
        preferred_books=("Difference and Repetition", "The Logic of Sense"),
        tags=("virtual", "actual"),
        canonical_fr="virtuel",
    ),
    ConceptEntry(
        canonical="event",
        aliases=("sense-event",),
        summary="Surface effect; incorporeal happening that actualizes sense.",
        preferred_books=("The Logic of Sense",),
        tags=("sense", "series"),
        canonical_fr="evenement",
    ),
    ConceptEntry(
        canonical="dividual",
        aliases=("dividuality",),
        summary="Subjectivity as divisible multiplicity beyond the individual.",
        preferred_books=("A Thousand Plateaus", "Control Societies"),
        tags=("subjectivity",),
        canonical_fr="dividuel",
    ),
    ConceptEntry(
        canonical="image of thought",
        aliases=("dogmatic image of thought",),
        summary="Implicit presuppositions governing philosophy's concept of thinking.",
        preferred_books=("Difference and Repetition",),
        tags=("epistemology",),
        canonical_fr="image de la pensee",
    ),
    ConceptEntry(
        canonical="concept",
        aliases=("philosophical concept",),
        summary="Self-referential creation on the plane of immanence defined by components.",
        preferred_books=("What Is Philosophy?",),
        tags=("concept", "creation"),
        canonical_fr="concept",
    ),
    ConceptEntry(
        canonical="affect",
        aliases=("affection",),
        summary="Prepersonal intensity relating bodies; distinct from feelings.",
        preferred_books=("Spinoza: Practical Philosophy", "A Thousand Plateaus"),
        tags=("affect", "spinoza"),
        canonical_fr="affect",
    ),
)


class ConceptLexicon:
    def __init__(self, entries: Iterable[ConceptEntry] = CONCEPT_ENTRIES) -> None:
        self.entries = tuple(entries)
        self._alias_map: Dict[str, ConceptEntry] = {}
        for entry in self.entries:
            self._alias_map[self._normalize(entry.canonical)] = entry
            if entry.canonical_fr:
                self._alias_map[self._normalize(entry.canonical_fr)] = entry
            for alias in entry.aliases:
                self._alias_map[self._normalize(alias)] = entry

    def canonical_terms(self, entries: Iterable[ConceptEntry], language: str = "en") -> List[str]:
        lang = language.lower()
        terms: List[str] = []
        for entry in entries:
            if lang.startswith("fr"):
                term = entry.canonical_fr or entry.canonical
            else:
                term = entry.canonical
            if term:
                terms.append(term)
        return terms

    def lookup(self, term: str) -> Optional[ConceptEntry]:
        return self._alias_map.get(self._normalize(term))

    def match_terms(self, text: str) -> List[ConceptEntry]:
        words = re.findall(r"\w[\w'-]*", text.lower())
        seen: Set[ConceptEntry] = set()
        matches: List[ConceptEntry] = []
        for i in range(len(words)):
            for span in range(5, 0, -1):
                segment = " ".join(words[i : i + span])
                if not segment:
                    continue
                entry = self.lookup(segment)
                if entry and entry not in seen:
                    seen.add(entry)
                    matches.append(entry)
                    break
        return matches

    @staticmethod
    def _normalize(term: str) -> str:
        return re.sub(r"\s+", " ", term.strip().lower())


__all__ = ["ConceptLexicon", "ConceptEntry", "CONCEPT_ENTRIES"]

