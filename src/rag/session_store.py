from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import time


@dataclass
class SessionData:
    summary: str = ""
    messages: List[Dict[str, Any]] = field(default_factory=list)
    retrieval_state: Dict[str, Any] = field(default_factory=lambda: {
        "queries": [],  # List[str]
        "chunk_keys": [],  # List[str]
        "target_books": [],  # List[str]
        "pinned": [],  # Optional pinned citations/chunks
    })


class SessionStore:
    def __init__(self, base_dir: str = "data/sessions"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, conversation_id: str) -> Path:
        return self.base_dir / f"{conversation_id}.json"

    def load(self, conversation_id: str) -> SessionData:
        p = self._path(conversation_id)
        if not p.exists():
            return SessionData()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return SessionData(
                summary=data.get("summary", ""),
                messages=data.get("messages", []),
                retrieval_state=data.get("retrieval_state", {
                    "queries": [],
                    "chunk_keys": [],
                    "target_books": [],
                    "pinned": [],
                }),
            )
        except Exception:
            # On any corruption, start fresh to avoid blocking
            return SessionData()

    def save(self, conversation_id: str, session: SessionData) -> None:
        p = self._path(conversation_id)
        obj = {
            "summary": session.summary or "",
            "messages": session.messages or [],
            "retrieval_state": session.retrieval_state or {
                "queries": [],
                "chunk_keys": [],
                "target_books": [],
                "pinned": [],
            },
        }
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> SessionData:
        session = self.load(conversation_id)
        msg = {
            "role": role,
            "content": content,
            "time": int(time.time()),
        }
        if citations:
            msg["citations"] = citations
        if extra:
            msg.update(extra)
        session.messages.append(msg)
        self.save(conversation_id, session)
        return session

    def update_retrieval_state(self, conversation_id: str, **updates: Any) -> SessionData:
        session = self.load(conversation_id)
        rs = session.retrieval_state or {}
        for k, v in updates.items():
            if k in ("queries", "chunk_keys", "target_books", "pinned") and isinstance(v, list):
                # Extend unique
                existing = set(rs.get(k, []))
                rs[k] = list(existing.union(v))
            else:
                rs[k] = v
        session.retrieval_state = rs
        self.save(conversation_id, session)
        return session

    def get_last_turns(self, conversation_id: str, n_pairs: int = 2) -> List[Dict[str, Any]]:
        session = self.load(conversation_id)
        msgs = session.messages or []
        # Return last 2n messages (n user+assistant pairs), if possible
        return msgs[-2 * n_pairs :]

    def set_summary(self, conversation_id: str, summary: str) -> SessionData:
        session = self.load(conversation_id)
        session.summary = summary or ""
        self.save(conversation_id, session)
        return session

