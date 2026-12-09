"""Prompt template loader and injection-safe outline renderer."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_VALID_PROMPT_NAME = re.compile(r"^[a-z0-9_]+$")


class PromptLoader:
    """Loads prompt markdown files and renders XML-escaped JSON outlines."""

    def __init__(self, prompt_dir: Path | None = None) -> None:
        self._dir = prompt_dir or Path(__file__).resolve().parent
        self._cache: dict[str, str] = {}

    def load(self, name: str) -> str:
        """Load and cache one markdown prompt by base name."""
        if not _VALID_PROMPT_NAME.fullmatch(name):
            raise ValueError(f"Invalid prompt name: {name!r}")
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        text = (self._dir / f"{name}.md").read_text(encoding="utf-8")
        self._cache[name] = text
        return text

    @staticmethod
    def encode_json_line(payload: dict[str, Any]) -> str:
        """Encode one dict as single-line JSON with '<' escaped to prevent XML breakout."""
        return json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c")

    @classmethod
    def render_outline(
        cls,
        tag: str,
        header: str,
        entries: Sequence[dict[str, Any]],
        *,
        footer: str | None = None,
    ) -> str:
        """Render untrusted outline rows as XML-escaped JSON lines inside <tag>...</tag>."""
        if not entries:
            return ""
        if not _VALID_PROMPT_NAME.fullmatch(tag):
            raise ValueError(f"Invalid outline tag: {tag!r}")
        lines = [f"<{tag}>", header]
        for entry in entries:
            lines.append(cls.encode_json_line(entry))
        if footer:
            lines.append(footer)
        lines.append(f"</{tag}>")
        return "\n".join(lines)
