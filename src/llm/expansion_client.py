from __future__ import annotations

import json
import os
from typing import Iterable, List, Optional, Sequence
import logging

import httpx

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore


def _default_provider() -> str:
    env_provider = os.getenv("QUERY_PLANNER_PROVIDER")
    if env_provider:
        return env_provider.lower()
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY"):
        return "kimi"
    return "fallback"


DEFAULT_PROVIDER = _default_provider()
DEFAULT_MODEL = os.getenv(
    "QUERY_PLANNER_MODEL",
    os.getenv("ANSWER_MODEL", "claude-opus-4-1"),
)
MAX_TERMS = 30


class LLMExpansionClient:
    """Vendor-agnostic wrapper that returns JSON arrays of search terms."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self._logger = logging.getLogger("deleuze_ai")
        # Recompute default provider at instantiation time (env may have changed since import)
        requested_provider = (provider or _default_provider()).lower()
        answer_model = os.getenv("ANSWER_MODEL", "claude-opus-4-1")
        planner_model = os.getenv("QUERY_PLANNER_MODEL", answer_model)
        default_model = planner_model or answer_model
        # Placeholder; may override after provider is set
        self.model = model or planner_model or default_model
        self.timeout = timeout

        self._anthropic = None
        self._openai = None
        self._kimi = None

        self.provider = "fallback"
        kimi_key = _kimi_api_key()
        if requested_provider == "anthropic" and anthropic and os.getenv("ANTHROPIC_API_KEY"):
            self._anthropic = anthropic.Anthropic()
            self.provider = "anthropic"
        elif requested_provider == "openai" and OpenAI and os.getenv("OPENAI_API_KEY"):
            self._openai = OpenAI()
            self.provider = "openai"
        elif requested_provider == "kimi" and OpenAI and kimi_key:
            self._kimi = OpenAI(api_key=kimi_key, base_url="https://api.moonshot.ai/v1")
            self.provider = "kimi"

        if not model:
            if self.provider == "kimi":
                self.model = "kimi-k2-thinking"
            elif self.provider == "anthropic":
                self.model = answer_model
            elif self.provider == "openai":
                self.model = planner_model or answer_model or "gpt-4o-mini"

    def expand(self, query: str, seed_terms: Sequence[str], max_terms: int = MAX_TERMS) -> List[str]:
        if self.provider == "anthropic" and self._anthropic:
            return self._anthropic_expand(query, seed_terms, max_terms)
        if self.provider == "openai" and self._openai:
            return self._openai_expand(query, seed_terms, max_terms)
        if self.provider == "kimi":
            return self._kimi_expand(query, seed_terms, max_terms)
        # fallback: return seed terms plus query keywords
        return dedupe_terms(seed_terms + keyword_split(query))

    # ------------------------------------------------------------------ #
    def _anthropic_expand(self, query: str, seed_terms: Sequence[str], max_terms: int) -> List[str]:
        prompt = build_prompt(query, seed_terms, max_terms)
        if os.getenv("PLANNER_VERBOSE", "0").lower() in ("1", "true"):
            try:
                self._logger.info("Planner provider=anthropic model=%s", self.model)
                self._logger.info("Planner prompt:\n%s", prompt)
            except Exception:
                pass
        response = self._anthropic.messages.create(
            model=self.model,
            max_tokens=400,
            temperature=0.3,
            system="Return only a JSON array of search terms; no narration.",
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in response.content if getattr(block, "text", None))
        if os.getenv("PLANNER_VERBOSE", "0").lower() in ("1", "true"):
            try:
                self._logger.info("Planner raw response:\n%s", text)
            except Exception:
                pass
        return parse_terms(text, seed_terms)

    def _openai_expand(self, query: str, seed_terms: Sequence[str], max_terms: int) -> List[str]:
        prompt = build_prompt(query, seed_terms, max_terms)
        if os.getenv("PLANNER_VERBOSE", "0").lower() in ("1", "true"):
            try:
                self._logger.info("Planner provider=openai model=%s", self.model)
                self._logger.info("Planner prompt:\n%s", prompt)
            except Exception:
                pass
        response = self._openai.chat.completions.create(
            model=self.model,
            temperature=0.3,
            messages=[
                {"role": "system", "content": "Return only JSON array of search terms; no narration."},
                {"role": "user", "content": prompt},
            ],
        )
        text = response.choices[0].message.content or "[]"
        if os.getenv("PLANNER_VERBOSE", "0").lower() in ("1", "true"):
            try:
                self._logger.info("Planner raw response:\n%s", text)
            except Exception:
                pass
        return parse_terms(text, seed_terms)

    def _kimi_expand(self, query: str, seed_terms: Sequence[str], max_terms: int) -> List[str]:
        if not self._kimi:
            return dedupe_terms(seed_terms + keyword_split(query))
        system_msg = (
            "You are Kimi, an assistant that returns semantic search terms as JSON. "
            "Do not add commentary—respond with a JSON array of strings."
        )
        prompt = build_prompt(query, seed_terms, max_terms)
        if os.getenv("PLANNER_VERBOSE", "0").lower() in ("1", "true"):
            try:
                self._logger.info("Planner provider=kimi model=%s", self.model or "kimi-k2-thinking")
                self._logger.info("Planner prompt:\n%s", prompt)
            except Exception:
                pass
        response = self._kimi.chat.completions.create(
            model=self.model or "kimi-k2-thinking",
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
        )
        text = (response.choices[0].message.content or "").strip()
        if os.getenv("PLANNER_VERBOSE", "0").lower() in ("1", "true"):
            try:
                self._logger.info("Planner raw response:\n%s", text)
            except Exception:
                pass
        return parse_terms(text, seed_terms)


def build_prompt(query: str, seed_terms: Sequence[str], max_terms: int) -> str:
    seeds = ", ".join(f'"{term}"' for term in seed_terms[:10])
    target = min(20, max_terms)
    examples = (
        'Examples:\n'
        'Query: "What is the body without organs?"\n'
        'Seed terms: ["body without organs", "BwO", "plane of consistency"]\n'
        'Output: ["body without organs", "BwO intensity surface", "plane of consistency", "anti-production", "repulsion of desiring-machines", "limit-surface of desire"]\n\n'
        'Query: "How do assemblages transform through deterritorialization?"\n'
        'Seed terms: ["assemblage", "deterritorialization"]\n'
        'Output: ["deterritorialization/reterritorialization", "lines of flight", "assemblage (agencement)", "coding/decoding flows", "apparatus of capture", "smooth vs striated space"]\n'
    )
    return (
        "Expand the following philosophical query into Deleuzian search terms. "
        "Return ONLY a JSON array of distinct short phrases (multi-word where appropriate), no commentary. "
        "Do NOT include generic words (e.g., what, should, life, learning), question words, or punctuation-only items. "
        "Prefer domain-specific, content-bearing phrases (1–5 words) used in scholarly discussions.\n\n"
        + examples + "\n"
        f"Query: {query}\n"
        f"Seed terms: [{seeds}]\n"
        f"Return {target} high-value terms; avoid near duplicates."
    )

def parse_terms(text: str, fallback: Sequence[str]) -> List[str]:
    def _clean(t: str) -> str:
        t = (t or "").strip().strip('"\''"()[]{}.,;:?!").strip()
        # drop trailing question marks and stray punctuation
        while t and t[-1] in "?!.;,:":
            t = t[:-1].strip()
        # collapse internal whitespace
        return " ".join(t.split())

    def _is_valid(t: str) -> bool:
        if not t:
            return False
        low = t.lower()
        if low in STOPWORDS:
            return False
        if any(ch.isalpha() for ch in t) is False:
            return False
        # discard very short single words unless hyphenated/acronym-like
        if " " not in t and len(low) < 4 and "-" not in t and "/" not in t:
            return False
        # filter obvious question words or generic verbs/nouns
        bad_prefix = {"what", "why", "how", "should", "would", "could", "when", "where"}
        if low in bad_prefix:
            return False
        # discard if mostly punctuation
        if sum(ch.isalnum() for ch in t) < max(2, len(t) // 3):
            return False
        return True

    candidates: List[str] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            candidates = [str(x) for x in parsed]
    except json.JSONDecodeError:
        candidates = list(fallback)
    cleaned = []
    for cand in candidates:
        term = _clean(cand)
        if _is_valid(term):
            cleaned.append(term)
    # Final dedupe and cap
    return dedupe_terms(cleaned)[:MAX_TERMS]


def dedupe_terms(terms: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for term in terms:
        cleaned = term.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def keyword_split(query: str) -> List[str]:
    return [token for token in query.split() if len(token) > 3]


def _kimi_api_key() -> Optional[str]:
    return os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY")

STOPWORDS = {
    "a","an","the","and","or","but","of","in","on","at","to","from","by","for","with","as","is","are",
    "be","being","been","it","its","that","this","those","these","their","there","here","which","who",
    "whom","whose","i","you","he","she","we","they","me","him","her","us","them","my","your","our",
    "his","hers","its","ours","yours","theirs","do","does","did","doing","done","make","makes","made",
    "have","has","had","having","can","could","may","might","must","shall","should","will","would",
    "not","no","yes","if","then","else","than","so","very","more","most","some","any","all","each",
    "every","few","many","much","such","what","why","how","when","where","which","should","would",
    "learning","life","clothed","distinguish","concepts","deleuze"
}

__all__ = ["LLMExpansionClient"]

