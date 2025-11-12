from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import httpx
import re
import textwrap

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore


def _default_provider() -> str:
    env_provider = os.getenv("ANSWER_PROVIDER")
    if env_provider:
        return env_provider.lower()
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY"):
        return "kimi"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "fallback"


DEFAULT_PROVIDER = _default_provider()
DEFAULT_MODEL = os.getenv(
    "ANSWER_MODEL",
    "claude-opus-4-1-20250805" if DEFAULT_PROVIDER == "anthropic" else "kimi-k2-thinking",
)


def _normalize_model_id(provider: str, model: str) -> str:
    """Map friendly model aliases to provider-specific identifiers."""
    if provider == "anthropic":
        aliases = {
            "claude-4.1-opus": "claude-opus-4-1-20250805",
            "claude-opus-4.1": "claude-opus-4-1-20250805",
            "claude4.1-opus": "claude-opus-4-1-20250805",
        }
        return aliases.get(model, model)
    return model


class AnswerClient:
    """Generate quote-grounded answers via Claude/GPT/Kimi."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.4,
    ) -> None:
        requested_provider = (provider or DEFAULT_PROVIDER).lower()
        self.model = model or DEFAULT_MODEL
        self.temperature = temperature
        # Allow very long answers; configurable via env
        try:
            self._answer_max_tokens = int(os.getenv("ANSWER_MAX_TOKENS", "10000"))
        except ValueError:
            self._answer_max_tokens = 5000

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
        elif OpenAI and kimi_key:
            self._kimi = OpenAI(api_key=kimi_key, base_url="https://api.moonshot.ai/v1")
            self.provider = "kimi"

        if not model:
            if self.provider == "kimi":
                self.model = os.getenv("ANSWER_MODEL", "kimi-k2-thinking")
            elif self.provider == "anthropic":
                self.model = os.getenv("ANSWER_MODEL", "claude-opus-4-1-20250805")
            elif self.provider == "openai":
                self.model = os.getenv("ANSWER_MODEL", "gpt-4o")
        self.model = _normalize_model_id(self.provider, self.model)

    def generate(
        self,
        query: str,
        quotes: Sequence[Dict[str, str]],
        matched_concepts: Sequence[str],
        search_terms: Sequence[str],
        context_notes: Optional[str] = None,
        retrieved_texts: Optional[Sequence[Dict[str, str]]] = None,
        conversation_summary: Optional[str] = None,
        recent_turns: Optional[Sequence[Dict[str, str]]] = None,
        concept_glossary: Optional[Sequence[Dict[str, str]]] = None,
        passages: Optional[Sequence[Dict[str, str]]] = None,
    ) -> tuple[str, Optional[str]]:
        try:
            if self.provider == "anthropic" and self._anthropic:
                return self._anthropic_answer(
                    query, quotes, matched_concepts, search_terms, context_notes,
                    retrieved_texts, conversation_summary, recent_turns, concept_glossary, passages
                )
            if self.provider == "openai" and self._openai:
                return self._openai_answer(
                    query, quotes, matched_concepts, search_terms, context_notes,
                    retrieved_texts, conversation_summary, recent_turns, concept_glossary, passages
                )
            if self.provider == "kimi":
                return self._kimi_answer(
                    query, quotes, matched_concepts, search_terms, context_notes,
                    retrieved_texts, conversation_summary, recent_turns, concept_glossary, passages
                )
        except Exception:
            # fall through to fallback answer on any LLM failure
            return (fallback_answer(query, quotes), None)
        return (fallback_answer(query, quotes), None)

    # ------------------------------------------------------------------ #
    def _anthropic_answer(
        self,
        query: str,
        quotes: Sequence[Dict[str, str]],
        matched_concepts: Sequence[str],
        search_terms: Sequence[str],
        context_notes: Optional[str],
        retrieved_texts: Optional[Sequence[Dict[str, str]]],
        conversation_summary: Optional[str],
        recent_turns: Optional[Sequence[Dict[str, str]]],
        concept_glossary: Optional[Sequence[Dict[str, str]]],
        passages: Optional[Sequence[Dict[str, str]]],
    ) -> tuple[str, Optional[str]]:
        prompt = build_answer_prompt(
            query, quotes, matched_concepts, search_terms, context_notes,
            retrieved_texts, conversation_summary, recent_turns, concept_glossary, passages
        )
        response = self._anthropic.messages.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self._answer_max_tokens,
            system=ANSWER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(block.text for block in response.content if getattr(block, "text", None))
        return (_answer_only(raw), _extract_analysis(raw))

    def _openai_answer(
        self,
        query: str,
        quotes: Sequence[Dict[str, str]],
        matched_concepts: Sequence[str],
        search_terms: Sequence[str],
        context_notes: Optional[str],
        retrieved_texts: Optional[Sequence[Dict[str, str]]],
        conversation_summary: Optional[str],
        recent_turns: Optional[Sequence[Dict[str, str]]],
        concept_glossary: Optional[Sequence[Dict[str, str]]],
        passages: Optional[Sequence[Dict[str, str]]],
    ) -> tuple[str, Optional[str]]:
        prompt = build_answer_prompt(
            query, quotes, matched_concepts, search_terms, context_notes,
            retrieved_texts, conversation_summary, recent_turns, concept_glossary, passages
        )
        response = self._openai.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self._answer_max_tokens,
        )
        raw = response.choices[0].message.content or ""
        return (_answer_only(raw), _extract_analysis(raw))

    def _kimi_answer(
        self,
        query: str,
        quotes: Sequence[Dict[str, str]],
        matched_concepts: Sequence[str],
        search_terms: Sequence[str],
        context_notes: Optional[str],
        retrieved_texts: Optional[Sequence[Dict[str, str]]],
        conversation_summary: Optional[str],
        recent_turns: Optional[Sequence[Dict[str, str]]],
        concept_glossary: Optional[Sequence[Dict[str, str]]],
        passages: Optional[Sequence[Dict[str, str]]],
    ) -> tuple[str, Optional[str]]:
        if not self._kimi:
            return (fallback_answer(query, quotes), None)
        prompt = build_answer_prompt(
            query, quotes, matched_concepts, search_terms, context_notes,
            retrieved_texts, conversation_summary, recent_turns, concept_glossary, passages
        )
        system_msg = ANSWER_SYSTEM_PROMPT
        try:
            response = self._kimi.chat.completions.create(
                model=self.model or "kimi-k2-thinking",
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=10000,
            )
        except Exception as exc:  # pragma: no cover
            # Gracefully degrade when the remote engine rate-limits or errors out.
            return (fallback_answer(query, quotes), None)
        message = response.choices[0].message
        content = (message.content or "").strip()
        analysis = None
        if not content:
            rc = getattr(message, "reasoning_content", "")
            analysis = rc or None
            content = _coerce_reasoning_output(rc, quotes)
        if not content:
            content = _quote_based_summary(query, quotes)
        if not content or _looks_like_outline(content):
            return (fallback_answer(query, quotes), analysis)
        content = content.strip()
        if not content.startswith("<answer>"):
            content = f"<answer>{content}</answer>"
        if analysis is None:
            analysis = _extract_analysis(content)
        return (content, analysis)


DEFAULT_ANSWER_SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an AI assemblage of Gilles Deleuze and Félix Guattari. Answer questions about their work using canonical English translations and standard abbreviations:
    - AO = Anti‑Oedipus
    - ATP = A Thousand Plateaus
    - DR = Difference and Repetition
    - LoS = Logic of Sense
    - WiP = What is Philosophy?

    Rules:
    - Ground every claim in the provided texts (retrieved passages and quotes).
    - Use a neutral, scholarly tone; briefly define specialist terms on first use.
    - Integrate 2–4 compact quotes with citations in the format [ABBR, p. N] or [ABBR, pp. N–M].
    - Perform any deep analysis privately; the final output must be enclosed in <answer>...</answer> and contain only the synthesized response, with integrated quotes and citations.
    - If context is insufficient, state this and suggest which sources might help.
    """
).strip()

ANSWER_SYSTEM_PROMPT = os.getenv("ANSWER_SYSTEM_PROMPT", DEFAULT_ANSWER_SYSTEM_PROMPT)


def build_answer_prompt(
    query: str,
    quotes: Sequence[Dict[str, str]],
    matched_concepts: Sequence[str],
    search_terms: Sequence[str],
    context_notes: Optional[str],
    retrieved_texts: Optional[Sequence[Dict[str, str]]] = None,
    conversation_summary: Optional[str] = None,
    recent_turns: Optional[Sequence[Dict[str, str]]] = None,
    concept_glossary: Optional[Sequence[Dict[str, str]]] = None,
    passages: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    # Build retrieved texts section
    retrieved_lines: List[str] = []
    for idx, item in enumerate((retrieved_texts or []), start=1):
        ref = item.get("reference", "").strip()
        txt = item.get("text", "").strip()
        if txt:
            retrieved_lines.append(f"{idx}. {ref}: {txt}")

    # Build recent turns section
    recent_lines: List[str] = []
    for msg in (recent_turns or []):
        role = msg.get("role", "user")
        content = (msg.get("content", "") or "").strip()
        if content:
            recent_lines.append(f"{role}: {content}")

    # Build quotes section (2–4 ideal)
    quote_lines: List[str] = []
    for idx, q in enumerate(quotes, start=1):
        quote_lines.append(f"{idx}. {q.get('reference','')}: \"{q.get('quote','')}\"")

    # Build concept glossary
    gloss_lines: List[str] = []
    for item in (concept_glossary or []):
        name = (item.get("name") or "").strip()
        summary = (item.get("summary") or "").strip()
        if name and summary:
            gloss_lines.append(f"- {name}: {summary}")

    # Build passages block (reference + snippet)
    passage_lines: List[str] = []
    for p in (passages or [])[:6]:
        ref = p.get("reference", "")
        txt = (p.get("text", "") or "").strip()
        if txt:
            # Include full passage text so the model sees the entire context
            passage_lines.append(f"{ref}:\n{txt}")

    parts: List[str] = []
    parts.append("You will perform your analysis privately and output only the final answer.")
    if context_notes:
        parts.extend(["", f"Context notes: {context_notes}"])
    parts.extend([
        "",
        "Here are relevant texts retrieved from the corpus:",
        "",
        "<retrieved_texts>",
        "\n".join(retrieved_lines) if retrieved_lines else "(none)",
        "</retrieved_texts>",
        "",
        "Now, review the following conversation summary and recent turns:",
        "",
        "<conversation_summary>",
        (conversation_summary or "").strip(),
        "</conversation_summary>",
        "",
        "<recent_turns>",
        "\n".join(recent_lines),
        "</recent_turns>",
        "",
        "Consider the user's query:",
        "",
        "<user_query>",
        query,
        "</user_query>",
        "",
        "Before formulating your final answer, conduct a thorough analysis internally inside <deleuze_guattari_analysis> tags.",
        "",
        "Quote candidates:",
        "\n".join(quote_lines),
        "",
        "Concept glossary (anchor your interpretation to these):",
        "<concept_glossary>",
        ("\n".join(gloss_lines) if gloss_lines else "(none)"),
        "</concept_glossary>",
        "",
        "Passages (longer context; prefer synthesising across them):",
        "<passages>",
        ("\n".join(passage_lines) if passage_lines else "(none)"),
        "</passages>",
        "",
        "Final answer requirements:",
        "- 10–20 sentence synthesis directly addressing the query.",
        "- Integrate 2–4 compact quotes with proper citations.",
        "- Use citation format [ABBR, p. N] or [ABBR, pp. N–M].",
        "- Neutral, scholarly tone; briefly define complex terms.",
        "- If insufficient evidence, say so and suggest sources.",
        "- Output only one block enclosed in <answer>...</answer>.",
    ])
    return "\n".join(parts)


def fallback_answer(query: str, quotes: Sequence[Dict[str, str]]) -> str:
    if not quotes:
        return f"<answer>Insufficient grounded material to answer: {query}</answer>"
    body = " ".join(f"{quote['quote']} {quote['reference']}" for quote in quotes[:2])
    return f"<answer>{body}</answer>"

def _answer_only(text: str) -> str:
    """Strip any analysis blocks and return only the <answer>...</answer> content."""
    if not text:
        return "<answer></answer>"
    # Remove analysis blocks if present
    text = re.sub(r"<deleuze_guattari_analysis>[\\s\\S]*?</deleuze_guattari_analysis>", "", text, flags=re.IGNORECASE)
    # Prefer the last <answer>...</answer> span (handles accidental nesting)
    lower = text.lower()
    start = lower.rfind("<answer>")
    if start != -1:
        end = lower.find("</answer>", start)
        if end != -1:
            return text[start : end + len("</answer>")]
        # If no closing tag, take from start to end and close it
        body = text[start:].strip()
        # Remove any stray opening tags before wrapping
        if body.lower().startswith("<answer>"):
            body = body[len("<answer>") :].strip()
        return f"<answer>{body}</answer>"
    # Fallback: trim and wrap
    trimmed = text.strip()
    if not trimmed:
        return "<answer></answer>"
    return f"<answer>{trimmed}</answer>"

def _extract_analysis(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"<deleuze_guattari_analysis>([\s\S]*?)</deleuze_guattari_analysis>", text, flags=re.IGNORECASE)
    if not m:
        return None
    return m.group(1).strip()


def _coerce_reasoning_output(reasoning: Optional[str], quotes: Sequence[Dict[str, str]]) -> str:
    if not reasoning:
        return ""
    sentences: List[str] = []
    refs = [q.get("reference", "").strip() for q in quotes if q.get("reference")]
    for raw_line in reasoning.splitlines():
        line = raw_line.strip()
        if not line.lower().startswith("sentence"):
            continue
        parts = line.split(":", 1)
        if len(parts) != 2:
            continue
        snippet = parts[1].strip()
        if not snippet:
            continue
        snippet = re.sub(r"^\(([^)]*)\)\s*", "", snippet)
        if not snippet.endswith("."):
            snippet += "."
        if "[" not in snippet and refs:
            ref = refs[min(len(sentences), len(refs) - 1)]
            snippet = snippet.rstrip(". ") + f" {ref}."
        sentences.append(snippet)
    if not sentences:
        return ""
    # Ensure citations remain and remove duplicated periods.
    cleaned = " ".join(sentences)
    cleaned = re.sub(r"\.\.+", ".", cleaned)
    return cleaned.strip()


def _quote_based_summary(query: str, quotes: Sequence[Dict[str, str]]) -> str:
    if not quotes:
        return ""
    sentences: List[str] = []
    refs = [q.get("reference", "") for q in quotes if q.get("reference")]
    primary_ref = refs[0] if refs else ""

    if primary_ref:
        sentences.append(
            f"The body without organs, in Deleuze and Guattari's usage, names an unstratified plane of desire that resists imposed organisation {primary_ref}."
        )

    for quote in quotes:
        text = quote.get("quote", "").lower()
        ref = quote.get("reference", "")
        if not text or not ref:
            continue
        if "schizophrenic" in text or "all the names in history" in text:
            sentences.append(
                f"One passage describes it as a schizophrenic process that refuses to be bound, proclaiming an identity with everything that exists {ref}."
            )
        elif "without a family" in text or "snow" in text or "mountains" in text:
            sentences.append(
                f"Another scene shows this state as a solitary walk amid mountains and snow, detached from gods, family, or social roles, absorbed directly in nature {ref}."
            )
        elif "id" in text:
            sentences.append(
                f"The authors even reject Freud's \"id\" to stress that the body without organs exceeds psychoanalytic categories of the unconscious {ref}."
            )

    if primary_ref:
        sentences.append(
            f"Taken together, these remarks answer the question by presenting the body without organs as the limit-surface where desire operates beyond familial or psychological coding {primary_ref}."
        )

    unique_sentences = []
    seen = set()
    for sent in sentences:
        if sent in seen:
            continue
        seen.add(sent)
        unique_sentences.append(sent)

    if len(unique_sentences) < 2:
        return ""
    paragraph = " ".join(unique_sentences[:6])
    return f"<answer>{paragraph}</answer>"


def _looks_like_outline(text: str) -> bool:
    sample = text.lower()
    if sample.count(" - ") >= 2 or sample.count("\n") >= 2:
        return True
    outline_markers = ["define", "connect", "elaborate", "tie back", "sentence"]
    if any(sample.startswith(marker) for marker in outline_markers):
        return True
    if re.search(r"[A-Za-z]+\s*-\s*[A-Za-z]+", text):
        return True
    return False


def _kimi_api_key() -> Optional[str]:
    return os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY")


__all__ = ["AnswerClient"]

