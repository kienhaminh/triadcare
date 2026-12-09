"""Base agent abstractions, specialist conversation view, and consultation runner."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import replace
from typing import Any

from src.guardrails.base import CompositeGuard, OutputGuard
from src.guardrails.citations import CitationGuard
from src.guardrails.handback import SpecialistHandbackGuard
from src.prompts import PromptLoader
from src.runtime.budget import AgentSlot
from src.runtime.context import NESTED_OBSERVATION_LIMIT, AgentRunContext
from src.runtime.llm import LLMError, LLMGateway
from src.runtime.loop import AgentLoop
from src.runtime.types import (
    AgentEvent,
    ConsultationRequest,
    MessageKind,
    ToolEndEvent,
    TurnCompletedEvent,
    TurnMessage,
)
from src.tools.base import BaseTool, ToolArguments, ToolKind
from src.tools.registry import ToolRegistry

_EXCLUDED_USER_KINDS = frozenset({MessageKind.TASK_NOTIFICATION, MessageKind.REVIEW_DECISION})
_TRUNCATED_NOTE = (
    "[This answer is incomplete: {name} reached its output limit and the text stops "
    "here. Items after this point are missing. Ask a narrower question to get them.]"
)


def _is_genuine_physician_message(message: TurnMessage | dict[str, Any]) -> tuple[bool, str | None]:
    """Return (True, content) only for genuine physician messages."""
    if isinstance(message, TurnMessage):
        is_physician = message.kind == MessageKind.PHYSICIAN or (
            message.role == "user" and message.kind not in _EXCLUDED_USER_KINDS
        )
        content = message.content if isinstance(message.content, str) else None
        return is_physician and content is not None, content

    if not isinstance(message, dict):
        return False, None

    role = message.get("role")
    kind = message.get("kind")
    content = message.get("content")
    is_physician = kind == MessageKind.PHYSICIAN or (
        role == "user" and kind not in _EXCLUDED_USER_KINDS
    )
    return is_physician and isinstance(content, str), content if isinstance(content, str) else None


class SpecialistConversationView:
    """Immutable view exposing only genuine physician messages to a specialist."""

    def __init__(self, messages: Sequence[TurnMessage | dict[str, Any]] = ()) -> None:
        entries: list[dict[str, Any]] = []
        for index, message in enumerate(messages):
            keep, content = _is_genuine_physician_message(message)
            if keep and content is not None:
                entries.append({"message_id": index, "role": "user", "content": content})
        self._entries: tuple[dict[str, Any], ...] = tuple(entries)

    @property
    def physician_request(self) -> str | None:
        """Return the latest genuine physician message text, or None."""
        return self._entries[-1]["content"] if self._entries else None

    @property
    def messages(self) -> list[dict[str, Any]]:
        """Return copies of all genuine physician message entries."""
        return [dict(entry) for entry in self._entries]

    def read(self, message_ids: list[int] | None = None) -> dict[str, Any]:
        """Return genuine physician messages filtered by optional message_ids."""
        if message_ids is not None:
            known = {entry["message_id"] for entry in self._entries}
            missing = set(message_ids) - known
            if missing:
                raise ValueError("A requested message_id does not exist.")
        selected = [
            dict(entry)
            for entry in self._entries
            if message_ids is None or entry["message_id"] in message_ids
        ]
        return {
            "source": "conversation",
            "context_only": True,
            "messages": selected,
        }

    def as_tool(self) -> ReadConversationTool:
        """Create a ReadConversationTool bound to this view."""
        return ReadConversationTool(self)


class ReadConversationArgs(ToolArguments):
    """Arguments for reading genuine physician messages from the conversation."""

    message_ids: list[int] | None = None


class ReadConversationTool(BaseTool[ReadConversationArgs]):
    """Read genuine physician messages without Doctor answers or task notifications."""

    name = "read_physician_messages"
    description = (
        "Read the physician's messages in this conversation, without the Doctor's answers. "
        "Pass the message_ids you need; omit message_ids only to read all of them. This "
        "context is not source evidence."
    )
    kind = ToolKind.HISTORY
    args_model = ReadConversationArgs

    def __init__(self, view: SpecialistConversationView) -> None:
        self._view = view

    async def execute(self, args: ReadConversationArgs, ctx: AgentRunContext) -> dict[str, Any]:
        del ctx
        return self._view.read(args.message_ids)


def _bound_nested_event(event: AgentEvent) -> AgentEvent:
    """Truncate large ToolEndEvent observations before forwarding to parent event_sink."""
    if not isinstance(event, ToolEndEvent) or event.observation is None:
        return event
    text = json.dumps(event.observation, ensure_ascii=False, default=str)
    if len(text) <= NESTED_OBSERVATION_LIMIT:
        return event
    preview = {
        "truncated": True,
        "total_characters": len(text),
        "preview": text[:NESTED_OBSERVATION_LIMIT],
    }
    return replace(event, observation=preview)


def _serialize_consultation_request(
    request: ConsultationRequest, physician_request: str | None
) -> dict[str, Any]:
    """Convert ConsultationRequest into the specialist's initial JSON message payload."""
    payload: dict[str, Any] = {"question": request.question}
    if request.why is not None:
        payload["why"] = request.why
    payload["scope"] = dict(request.scope)
    if request.expected_return:
        payload["return"] = list(request.expected_return)
    if request.context:
        payload["context"] = [dict(item) for item in request.context]
    if physician_request:
        payload["physician_request"] = physician_request
    return payload


class BaseAgent:
    """Base runtime holder for agent identity, prompt, tools, guard, and LLM gateway."""

    def __init__(
        self,
        *,
        name: str,
        system_prompt: str,
        tools: ToolRegistry | None = None,
        guard: OutputGuard | None = None,
        llm: LLMGateway | None = None,
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools or ToolRegistry()
        self.guard: OutputGuard = guard or CitationGuard()
        self.llm = llm or LLMGateway()

    def build_loop(self) -> AgentLoop:
        """Create an AgentLoop configured with this agent's prompt, gateway, and guard."""
        return AgentLoop(system_prompt=self.system_prompt, llm=self.llm, guard=self.guard)


class SpecialistAgent(BaseAgent):
    """Specialist agent operating over isolated evidence tools and physician context."""

    def __init__(
        self,
        *,
        name: str,
        system_prompt: str,
        conversation: SpecialistConversationView | Sequence[TurnMessage | dict[str, Any]],
        tools: ToolRegistry | None = None,
        guard: OutputGuard | None = None,
        llm: LLMGateway | None = None,
        structured_handback: bool = False,
    ) -> None:
        view = (
            conversation
            if isinstance(conversation, SpecialistConversationView)
            else SpecialistConversationView(conversation)
        )
        registry = tools or ToolRegistry()
        if "read_physician_messages" not in registry:
            registry = registry.with_tool(ReadConversationTool(view))
        full_prompt = system_prompt
        effective_guard = guard
        if structured_handback:
            handback_fragment = PromptLoader().load("specialist_handback")
            full_prompt = f"{full_prompt}\n\n{handback_fragment}"
            if effective_guard is None:
                effective_guard = CompositeGuard((SpecialistHandbackGuard(), CitationGuard()))
        super().__init__(
            name=name,
            system_prompt=full_prompt,
            tools=registry,
            guard=effective_guard,
            llm=llm,
        )
        self.conversation_view = view
        self.physician_request: str | None = view.physician_request

    async def run_consultation(
        self,
        request: ConsultationRequest,
        *,
        ctx: AgentRunContext,
        stream: bool = False,
        slot: AgentSlot | None = None,
        earlier: list[dict[str, Any]] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Execute one specialist consultation and return (answer_text, transcript)."""
        payload = _serialize_consultation_request(request, self.physician_request)
        initial_message = {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
        messages = [*(earlier or []), initial_message]
        transcript: list[dict[str, Any]] = []

        parent_sink = ctx.event_sink

        async def _forward_event(event: AgentEvent) -> None:
            if parent_sink is not None:
                await parent_sink(_bound_nested_event(event))

        run_ctx = replace(
            ctx,
            agent_name=ctx.agent_name or self.name,
            tools=ctx.tools if ctx.tools.names() else self.tools,
            event_sink=_forward_event if parent_sink is not None else None,
        )

        completed: TurnCompletedEvent | None = None
        loop = self.build_loop()
        async with aclosing(
            loop.run(messages, run_ctx, stream=stream, slot=slot, transcript=transcript)
        ) as events:
            async for event in events:
                if isinstance(event, TurnCompletedEvent):
                    completed = event

        if completed is None:
            raise LLMError(f"{self.name} ended without completing its consultation.")

        answer = completed.answer
        finish_reason = completed.response.finish_reason
        if isinstance(answer, str) and answer.strip():
            if finish_reason == "stop":
                return answer, transcript
            if finish_reason == "length":
                return f"{answer}\n\n{_TRUNCATED_NOTE.format(name=self.name)}", transcript
        raise LLMError(
            f"{self.name} did not complete its consultation "
            f"(finish_reason: {finish_reason}, answer length: {len(answer or '')})."
        )
