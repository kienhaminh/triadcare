"""Doctor-facing CareAgent and participant-scoped DirectCareAgent."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from collections.abc import Iterator, Sequence
from contextlib import aclosing, contextmanager
from typing import Any

from src.agents.base import BaseAgent, SpecialistAgent, SpecialistConversationView
from src.agents.specs import CARE_DIRECT_SPEC, CARE_SPEC, AgentSpec
from src.guardrails.base import NoopGuard, OutputGuard
from src.integrations.ledger.corpus import MAX_CONTENT_LENGTH
from src.integrations.ledger.store import LedgerStore
from src.runtime.budget import RequestBudget
from src.runtime.context import AgentRunContext
from src.runtime.llm import LLMError, LLMGateway
from src.runtime.types import ExecutionScope, TurnCompletedEvent, TurnMessage
from src.tools.care import build_care_tools
from src.tools.registry import ToolRegistry

MAX_INPUT_CHARS = 8_000
MAX_HISTORY_MESSAGES = 40
MAX_HISTORY_CHARS = 24_000
_DIRECT_AUDIENCES = frozenset({"patient", "caregiver"})

_lock_guard = threading.Lock()
_session_locks: dict[str, tuple[threading.Lock, int]] = {}


def _registry(tools: Sequence[Any]) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


class CareAgent(SpecialistAgent):
    """Doctor-facing specialist reviewing stored patient and caregiver check-ins."""

    def __init__(
        self,
        conversation: SpecialistConversationView | Sequence[TurnMessage | dict[str, Any]] = (),
        *,
        ledger_store: LedgerStore | None = None,
        patient_id: str | None = None,
        audience: str = "doctor",
        participant_id: str | None = None,
        spec: AgentSpec | None = None,
        guard: OutputGuard | None = None,
        llm: LLMGateway | None = None,
        structured_handback: bool = False,
    ) -> None:
        active_spec = spec or CARE_SPEC
        tools = _registry(
            build_care_tools(
                store=ledger_store,
                patient_id=patient_id,
                audience=audience,
                participant_id=participant_id,
            )
        )
        super().__init__(
            name=active_spec.name,
            system_prompt=active_spec.prompt,
            conversation=conversation,
            tools=tools,
            guard=guard,
            llm=llm,
            structured_handback=structured_handback,
        )


class DirectCareAgent(BaseAgent):
    """Ungoverned, audience-locked Care agent for direct patient or caregiver chat."""

    def __init__(
        self,
        patient_id: str,
        audience: str,
        participant_id: str | None,
        *,
        ledger_store: LedgerStore | None = None,
        spec: AgentSpec | None = None,
        llm: LLMGateway | None = None,
    ) -> None:
        if audience not in _DIRECT_AUDIENCES:
            raise ValueError("DirectCareAgent audience must be 'patient' or 'caregiver'.")
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise ValueError("DirectCareAgent requires a nonblank patient_id.")
        if not isinstance(participant_id, str) or not participant_id.strip():
            raise ValueError("DirectCareAgent requires a nonblank participant_id.")

        active_spec = spec or CARE_DIRECT_SPEC
        self.scope = ExecutionScope(
            patient_id=patient_id,
            audience=audience,
            participant_id=participant_id,
        )
        prompt = (
            f"{active_spec.prompt}\n\n"
            f"Participant role: {audience}. Patient ID: {patient_id}."
        )
        tools = _registry(
            build_care_tools(
                store=ledger_store,
                patient_id=patient_id,
                audience=audience,
                participant_id=participant_id,
            )
        )
        super().__init__(
            name=active_spec.name,
            system_prompt=prompt,
            tools=tools,
            guard=NoopGuard(),
            llm=llm,
        )

    async def run_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        budget: RequestBudget | None = None,
    ) -> TurnCompletedEvent:
        """Run one direct check-in turn with an audience-locked ExecutionScope."""
        ctx = AgentRunContext(
            agent_name=self.name,
            tools=self.tools,
            budget=budget or RequestBudget(),
            scope=self.scope,
            governed=False,
        )
        completed: TurnCompletedEvent | None = None
        loop = self.build_loop()
        async with aclosing(loop.run(messages, ctx, stream=False)) as events:
            async for event in events:
                if isinstance(event, TurnCompletedEvent):
                    completed = event
        if completed is None:
            raise LLMError("Care Agent ended without an answer.")
        return completed


def _default_store() -> LedgerStore:
    return LedgerStore()


@contextmanager
def _session_lock(session_id: str) -> Iterator[None]:
    """Serialize turns for one session inside this process."""
    with _lock_guard:
        entry = _session_locks.get(session_id)
        if entry is None:
            lock, references = threading.Lock(), 0
        else:
            lock, references = entry
        _session_locks[session_id] = (lock, references + 1)

    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _lock_guard:
            current_lock, references = _session_locks[session_id]
            if references == 1:
                del _session_locks[session_id]
            else:
                _session_locks[session_id] = (current_lock, references - 1)


@contextmanager
def _cross_process_session_lock(store: Any, session_id: str) -> Iterator[None]:
    """Serialize turns across processes using the store advisory lock when present."""
    acquire_lock = getattr(store, "session_lock", None)
    if acquire_lock is None:
        yield
        return
    with acquire_lock(session_id):
        yield


def _message_ids(session_id: str, request_id: str) -> tuple[str, str]:
    key = hashlib.sha256(f"{session_id}\0{request_id}".encode()).hexdigest()
    return f"care-{key}-user", f"care-{key}-assistant"


def _nonblank_text(value: Any, error_message: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LLMError(error_message)
    return value


def _load_history(store: Any, session_id: str, audience: str) -> list[dict[str, str]]:
    history = store.session_history(session_id, limit=MAX_HISTORY_MESSAGES)
    if not isinstance(history, list):
        raise LLMError("The Care session history is unavailable.")

    messages: list[dict[str, str]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        speaker = item.get("speaker")
        content = item.get("content")
        if not isinstance(content, str):
            continue
        if speaker == audience:
            role = "user"
        elif speaker == "care_agent":
            role = "assistant"
        else:
            continue
        messages.append({"role": role, "content": content})

    while len(messages) > MAX_HISTORY_MESSAGES:
        messages.pop(0)
    while sum(len(message["content"]) for message in messages) > MAX_HISTORY_CHARS:
        if len(messages) <= 1:
            raise LLMError("The latest Care message exceeds the history limit.")
        messages.pop(0)
    while len(messages) > 1 and messages[0]["role"] != "user":
        messages.pop(0)
    return messages


def _recorded_answer(store: Any, session: dict[str, Any], message_id: str) -> dict[str, Any] | None:
    return store.read_message(
        session["patient_id"],
        message_id,
        audience=session["audience"],
        participant_id=session.get("participant_id"),
    )


def _response(session_id: str, request_id: str, message_id: str, content: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "request_id": request_id,
        "message_id": message_id,
        "message": {"role": "assistant", "content": content},
    }


def run_direct_care_turn(
    session_id: str,
    content: str,
    request_id: str,
    *,
    store: LedgerStore | None = None,
) -> dict[str, Any]:
    """Persist one direct Care turn with replay-safe deterministic message IDs."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("content must be nonblank text")
    if len(content) > MAX_INPUT_CHARS:
        raise ValueError(f"content must be at most {MAX_INPUT_CHARS} characters")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("request_id must be nonblank text")
    if len(request_id) > 200:
        raise ValueError("request_id must be at most 200 characters")

    active_store = _default_store() if store is None else store
    with _session_lock(session_id), _cross_process_session_lock(active_store, session_id):
        return _run_locked_turn(active_store, session_id, content, request_id)


def _run_locked_turn(
    store: Any, session_id: str, content: str, request_id: str
) -> dict[str, Any]:
    session = store.get_session(session_id)
    if session is None:
        raise ValueError("Care session not found")
    if session.get("audience") not in _DIRECT_AUDIENCES:
        raise ValueError("Care session audience is invalid")

    user_message_id, answer_message_id = _message_ids(session_id, request_id)
    store.append_message(
        session_id,
        session["audience"],
        content,
        message_id=user_message_id,
    )

    cached = _recorded_answer(store, session, answer_message_id)
    if cached is not None and cached.get("speaker") == "care_agent":
        answer = _nonblank_text(cached.get("content"), "Care Agent returned no final text answer.")
        return _response(session_id, request_id, answer_message_id, answer)

    latest = store.session_history(session_id, limit=1)
    if not latest or latest[-1].get("message_id") != user_message_id:
        raise ValueError("This Care request is no longer the latest message and cannot be retried.")

    messages = _load_history(store, session_id, session["audience"])
    if not messages or messages[-1] != {"role": "user", "content": content}:
        raise LLMError("The latest Care message is unavailable in session history.")

    agent = DirectCareAgent(
        session["patient_id"],
        session["audience"],
        session.get("participant_id"),
        ledger_store=store,
    )
    completed = asyncio.run(agent.run_turn(messages))
    if completed.response.finish_reason != "stop":
        raise LLMError("Care Agent did not complete its answer.")

    raw_answer = completed.answer or completed.response.message.get("content")
    answer = _nonblank_text(raw_answer, "Care Agent returned no final text answer.")
    if len(answer) > MAX_CONTENT_LENGTH:
        raise LLMError(
            f"Care Agent answer exceeded the {MAX_CONTENT_LENGTH}-character storage limit."
        )

    stored_answer = store.append_message(
        session_id,
        "care_agent",
        answer,
        message_id=answer_message_id,
    )
    persisted = _nonblank_text(
        stored_answer.get("content"), "Care Agent returned no final text answer."
    )
    return _response(session_id, request_id, answer_message_id, persisted)
