"""Persistent JSON-backed multi-conversation chat history store."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config.settings import settings


class ConversationStore:
    """Manages persistent conversations in data/conversations/."""

    def __init__(self, conversations_dir: Optional[Path] = None) -> None:
        self.conversations_dir = Path(conversations_dir or settings.conversations_dir)
        self.conversations_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, conv_id: str) -> Path:
        safe_id = "".join(ch for ch in conv_id if ch.isalnum() or ch in ("-", "_"))
        return self.conversations_dir / f"{safe_id}.json"

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_conversation(self, title: str = "New Research") -> dict[str, Any]:
        """Create and persist a new conversation."""
        conv_id = uuid.uuid4().hex[:12]
        now = self._now_iso()
        data = {
            "id": conv_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        self._save(data)
        return data

    def _save(self, data: dict[str, Any]) -> None:
        path = self._path_for(data["id"])
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp.replace(path)

    def get_conversation(self, conv_id: str) -> Optional[dict[str, Any]]:
        """Load a single conversation by ID."""
        path = self._path_for(conv_id)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def list_conversations(self) -> list[dict[str, Any]]:
        """List all saved conversations ordered by most recently updated."""
        items: list[dict[str, Any]] = []
        for path in self.conversations_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict) and "id" in data:
                        items.append(data)
            except Exception:
                continue
        items.sort(key=lambda c: c.get("updated_at", ""), reverse=True)
        return items

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Append a message to a conversation and persist it."""
        conv = self.get_conversation(conv_id) or self.create_conversation()
        if conv["id"] != conv_id:
            conv["id"] = conv_id

        msg: dict[str, Any] = {
            "role": role,
            "content": content,
            "timestamp": self._now_iso(),
        }
        if metadata:
            msg["metadata"] = metadata

        conv["messages"].append(msg)
        if role == "user" and conv.get("title") in ("New Research", "", None):
            snippet = content.strip().replace("\n", " ")
            conv["title"] = (snippet[:42] + "...") if len(snippet) > 42 else snippet
        conv["updated_at"] = self._now_iso()
        self._save(conv)
        return conv

    def clear_conversation(self, conv_id: str) -> Optional[dict[str, Any]]:
        """Clear all messages in an existing conversation."""
        conv = self.get_conversation(conv_id)
        if not conv:
            return None
        conv["messages"] = []
        conv["title"] = "New Research"
        conv["updated_at"] = self._now_iso()
        self._save(conv)
        return conv

    def delete_conversation(self, conv_id: str) -> bool:
        """Delete a conversation file from disk."""
        path = self._path_for(conv_id)
        if path.exists():
            path.unlink()
            return True
        return False
