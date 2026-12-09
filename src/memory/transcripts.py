"""Thread-safe bounded LRU store for specialist consultation continuation state."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from src.guardrails.evidence import EvidenceLedger
from src.runtime.context import ObservationStore


@dataclass
class ConsultationSession:
    """In-process continuation state for one completed specialist consultation."""

    session_id: str
    specialist: str
    transcript: list[dict[str, Any]]
    evidence: EvidenceLedger
    observations: ObservationStore


class ConsultationSessionStore:
    """Thread-safe bounded LRU store of ConsultationSession objects keyed by consultation ID."""

    def __init__(self, max_entries: int = 256) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer.")
        self._max_entries = max_entries
        self._entries: OrderedDict[str, ConsultationSession] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, consultation_id: str, session: ConsultationSession) -> None:
        """Store or update one consultation session, evicting the oldest entry if full."""
        with self._lock:
            if consultation_id in self._entries:
                self._entries.move_to_end(consultation_id)
            self._entries[consultation_id] = session
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def get(self, consultation_id: str) -> ConsultationSession | None:
        """Return one consultation session and mark it most recently used."""
        with self._lock:
            session = self._entries.get(consultation_id)
            if session is not None:
                self._entries.move_to_end(consultation_id)
            return session

    def delete_session(self, session_id: str) -> None:
        """Remove all consultation sessions belonging to a workspace session."""
        with self._lock:
            stale = [
                key
                for key, entry in self._entries.items()
                if entry.session_id == session_id
            ]
            for key in stale:
                del self._entries[key]
