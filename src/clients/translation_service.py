from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, Optional, Sequence

import httpx

from ..cache.query_cache import QueryCache


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_language(code: str) -> str:
    return code.strip().lower()


def _hash_key(parts: Iterable[str]) -> str:
    digest = hashlib.md5()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\x1d")
    return digest.hexdigest()


@dataclass
class TranslationResult:
    text: str
    source_language: str
    target_language: str
    confidence: float
    provider: str
    cached: bool = False
    back_translation: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class TranslationService:
    """Translate queries and quotes with caching and back-translation QC."""

    def __init__(
        self,
        provider: Optional[str] = None,
        cache: Optional[QueryCache] = None,
        timeout: float = 45.0,
    ) -> None:
        self.provider = (provider or os.getenv("TRANSLATION_PROVIDER") or "identity").strip().lower()
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        ttl = int(os.getenv("TRANSLATION_CACHE_TTL", "86400"))
        self.cache = cache or QueryCache(ttl_seconds=ttl, max_entries=2048)
        self.backtranslate = _to_bool(os.getenv("TRANSLATION_BACKTRANSLATE", "1"), default=True)
        self.confidence_floor = float(os.getenv("TRANSLATION_CONFIDENCE_FLOOR", "0.5"))
        self.identity_language = os.getenv("TRANSLATION_IDENTITY_LANGUAGE", "en")

        self._deepl_api_key = os.getenv("DEEPL_API_KEY")
        self._deepl_api_url = os.getenv("DEEPL_API_URL", "https://api.deepl.com/v2/translate")
        self._openai_api_key = os.getenv("OPENAI_API_KEY")
        self._openai_model = os.getenv("TRANSLATION_MODEL", "gpt-4o-mini")
        self._anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        self._anthropic_model = os.getenv("TRANSLATION_MODEL", "claude-3-5-sonnet-20240620")

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def translate_query(
        self,
        text: str,
        source_language: str = "en",
        target_language: str = "fr",
        canonical_terms: Optional[Sequence[str]] = None,
        use_cache: bool = True,
    ) -> TranslationResult:
        return self._translate_with_cache(
            text=text,
            source_language=source_language,
            target_language=target_language,
            prompt_type="query",
            canonical_terms=canonical_terms,
            use_cache=use_cache,
        )

    def translate_text(
        self,
        text: str,
        source_language: str,
        target_language: str,
        prompt_type: str = "quote",
        canonical_terms: Optional[Sequence[str]] = None,
        use_cache: bool = True,
    ) -> TranslationResult:
        return self._translate_with_cache(
            text=text,
            source_language=source_language,
            target_language=target_language,
            prompt_type=prompt_type,
            canonical_terms=canonical_terms,
            use_cache=use_cache,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _translate_with_cache(
        self,
        text: str,
        source_language: str,
        target_language: str,
        prompt_type: str,
        canonical_terms: Optional[Sequence[str]],
        use_cache: bool,
    ) -> TranslationResult:
        sl = _normalize_language(source_language)
        tl = _normalize_language(target_language)
        canonical = tuple(term.strip() for term in canonical_terms or [])
        cache_key = f"translate:{prompt_type}:{_hash_key((text, sl, tl, json.dumps(canonical)))}"
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached:
                return TranslationResult(
                    text=cached["text"],
                    source_language=sl,
                    target_language=tl,
                    confidence=cached.get("confidence", 1.0),
                    provider=cached.get("provider", self.provider),
                    cached=True,
                    back_translation=cached.get("back_translation"),
                    metadata=cached.get("metadata"),
                )

        translated_text, metadata = self._dispatch(
            text=text,
            source_language=sl,
            target_language=tl,
            prompt_type=prompt_type,
            canonical_terms=canonical,
        )
        back_translation = None
        confidence = 1.0
        if self.backtranslate and sl != tl and translated_text:
            try:
                bt_result = self._dispatch(
                    text=translated_text,
                    source_language=tl,
                    target_language=sl,
                    prompt_type="back-translation",
                    canonical_terms=None,
                )
                back_translation = bt_result[0]
                confidence = self._similarity(text, back_translation)
            except Exception as exc:  # pragma: no cover
                self.logger.warning("Back-translation failed: %s", exc)
                confidence = self.confidence_floor
        confidence = max(self.confidence_floor, min(confidence, 1.0))

        result = TranslationResult(
            text=translated_text,
            source_language=sl,
            target_language=tl,
            confidence=confidence,
            provider=self.provider,
            cached=False,
            back_translation=back_translation,
            metadata=metadata,
        )
        if use_cache:
            self.cache.set(
                cache_key,
                {
                    "text": translated_text,
                    "confidence": confidence,
                    "provider": self.provider,
                    "back_translation": back_translation,
                    "metadata": metadata,
                },
            )
        return result

    def _dispatch(
        self,
        text: str,
        source_language: str,
        target_language: str,
        prompt_type: str,
        canonical_terms: Optional[Sequence[str]],
    ) -> tuple[str, Dict[str, Any]]:
        provider = self.provider
        if provider in {"identity", "none"}:
            return self._translate_identity(text, source_language, target_language), {"provider": provider}
        if provider == "deepl":
            return self._translate_deepl(text, source_language, target_language, canonical_terms)
        if provider == "openai":
            return self._translate_openai(text, source_language, target_language, prompt_type, canonical_terms)
        if provider == "anthropic":
            return self._translate_anthropic(text, source_language, target_language, prompt_type, canonical_terms)
        raise ValueError(f"Unsupported translation provider: {provider}")

    def _translate_identity(self, text: str, source_language: str, target_language: str) -> str:
        if _normalize_language(source_language) == _normalize_language(target_language):
            return text
        # Best-effort: when provider is identity but languages differ, log and return original.
        self.logger.debug("Identity translator requested for %s -> %s; returning original text.", source_language, target_language)
        return text

    def _translate_deepl(
        self,
        text: str,
        source_language: str,
        target_language: str,
        canonical_terms: Optional[Sequence[str]],
    ) -> tuple[str, Dict[str, Any]]:
        if not self._deepl_api_key:
            raise RuntimeError("DEEPL_API_KEY not configured.")
        payload: Dict[str, Any] = {
            "text": [text],
            "source_lang": source_language.upper(),
            "target_lang": target_language.upper(),
            "preserve_formatting": 1,
            "formality": "prefer_more",
        }
        if canonical_terms:
            memory = "; ".join(term for term in canonical_terms if term)
            payload["tag_handling"] = "xml"
            payload["text"] = [f"<keep>{memory}</keep>\n{text}"]
        headers = {"Authorization": f"DeepL-Auth-Key {self._deepl_api_key}"}
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self._deepl_api_url, data=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        translations = data.get("translations", [])
        if not translations:
            raise RuntimeError("No translation returned from DeepL.")
        translated_text = translations[0].get("text", "")
        return translated_text, {"provider": "deepl", "usage": data.get("usage")}

    def _translate_openai(
        self,
        text: str,
        source_language: str,
        target_language: str,
        prompt_type: str,
        canonical_terms: Optional[Sequence[str]],
    ) -> tuple[str, Dict[str, Any]]:
        if not self._openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not configured.")
        system_prompt = self._openai_system_prompt(prompt_type, canonical_terms)
        user_prompt = self._openai_user_prompt(text, source_language, target_language)
        payload = {
            "model": self._openai_model,
            "temperature": 0.0,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._openai_api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        content = data["choices"][0]["message"]["content"].strip()
        return content, {"provider": "openai", "model": self._openai_model}

    def _translate_anthropic(
        self,
        text: str,
        source_language: str,
        target_language: str,
        prompt_type: str,
        canonical_terms: Optional[Sequence[str]],
    ) -> tuple[str, Dict[str, Any]]:
        if not self._anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not configured.")
        system_prompt = self._openai_system_prompt(prompt_type, canonical_terms)
        user_prompt = self._openai_user_prompt(text, source_language, target_language)
        payload = {
            "model": self._anthropic_model,
            "max_tokens": 512,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": self._anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post("https://api.anthropic.com/v1/messages", json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        content = "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")
        return content.strip(), {"provider": "anthropic", "model": self._anthropic_model}

    @staticmethod
    def _openai_system_prompt(prompt_type: str, canonical_terms: Optional[Sequence[str]]) -> str:
        canonical = ", ".join(sorted({term for term in canonical_terms or [] if term}))
        term_guidance = (
            f"\nCanonical terms (use exactly when applicable): {canonical}."
            if canonical
            else ""
        )
        if prompt_type == "query":
            return (
                "You are a professional translator specializing in French philosophical texts."
                " Translate user queries for retrieval. Preserve the precise meaning and technical vocabulary."
                " Avoid paraphrasing. Output only the translated sentence." + term_guidance
            )
        if prompt_type == "quote":
            return (
                "You translate French philosophical quotations into clear, literal English."
                " Preserve Deleuze's terminology faithfully. Output only the translated text." + term_guidance
            )
        return (
            "You are a bilingual translator for philosophical content. Provide a faithful translation."
            " Output only the translated text." + term_guidance
        )

    @staticmethod
    def _openai_user_prompt(text: str, source_language: str, target_language: str) -> str:
        return (
            f"Source language: {source_language}\n"
            f"Target language: {target_language}\n"
            f"Text:\n{text.strip()}"
        )

    @staticmethod
    def _similarity(original: str, back_translated: str) -> float:
        if not original or not back_translated:
            return 0.0
        ratio = SequenceMatcher(None, original.lower(), back_translated.lower()).ratio()
        return float(ratio)


__all__ = ["TranslationService", "TranslationResult"]

