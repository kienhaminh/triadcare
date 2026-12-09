"""Context window planning for Doctor turns over saved workspace conversations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.memory.archive import ConversationArchive
from src.runtime.types import MessageKind, TurnMessage

_HISTORY_WINDOW_SHARE = 0.4
DEFAULT_CONTEXT_WINDOW = 128_000
MAX_CONTEXT_WINDOW = 262_144
_CHARS_PER_TOKEN = 3
_MESSAGE_OVERHEAD_TOKENS = 8


class TurnInputError(ValueError):
    """The saved conversation cannot produce model input for a new turn."""


def estimate_tokens(text: str) -> int:
    """Estimate the token count of one message conservatively for Vietnamese and English text."""
    return -(-len(text) // _CHARS_PER_TOKEN)


def _history_budget(context_window: int | None) -> int:
    window = context_window if context_window and context_window > 0 else DEFAULT_CONTEXT_WINDOW
    return int(min(window, MAX_CONTEXT_WINDOW) * _HISTORY_WINDOW_SHARE)


def classify_message_kind(message: dict[str, Any]) -> MessageKind:
    """Classify one stored workspace message into its canonical MessageKind."""
    if message.get("role") == "assistant":
        return MessageKind.ASSISTANT
    raw_kind = message.get("kind")
    if raw_kind == MessageKind.TASK_NOTIFICATION.value:
        return MessageKind.TASK_NOTIFICATION
    if raw_kind == MessageKind.REVIEW_DECISION.value:
        return MessageKind.REVIEW_DECISION
    return MessageKind.PHYSICIAN


def _to_turn_message(message: dict[str, Any], kind: MessageKind) -> TurnMessage:
    raw_events = message.get("events")
    events = (
        tuple(item for item in raw_events if isinstance(item, dict))
        if isinstance(raw_events, list)
        else ()
    )
    raw_task_ids = message.get("taskIds")
    task_ids = (
        tuple(item for item in raw_task_ids if isinstance(item, str) and item)
        if isinstance(raw_task_ids, list)
        else ()
    )
    created_at = message.get("createdAt")
    return TurnMessage(
        id=str(message["id"]),
        role=str(message["role"]),
        content=str(message["content"]),
        kind=kind,
        status=str(message.get("status") or "done"),
        created_at=created_at if isinstance(created_at, str) else None,
        events=events,
        task_ids=task_ids,
    )


@dataclass(frozen=True)
class PlannedTurn:
    """Prepared model messages, physician context, archive, and notification citations."""

    model_messages: list[dict[str, str]]
    physician_messages: list[TurnMessage]
    archive: ConversationArchive
    notification_known_ids: frozenset[str]


class ContextWindowPlanner:
    """Builds bounded Doctor turn input from a saved workspace conversation."""

    @classmethod
    def plan(
        cls,
        stored: list[dict[str, Any]],
        context_start_message_id: str | None = None,
        *,
        context_window: int | None = None,
    ) -> PlannedTurn:
        """Plan model messages, physician history, archive, and notification known source IDs."""
        if not stored or stored[-1].get("role") != "user":
            raise TurnInputError("The conversation has no message waiting for an answer.")

        context_start = 0
        if context_start_message_id is not None:
            context_start = next(
                (
                    index
                    for index, item in enumerate(stored)
                    if item.get("id") == context_start_message_id and item.get("role") == "user"
                ),
                -1,
            )
            if context_start < 0:
                raise TurnInputError("The saved conversation context is unavailable.")

        answered: list[dict[str, Any]] = []
        block: list[dict[str, Any]] = []
        for item in stored[context_start:]:
            role = item.get("role")
            if role == "user":
                block.append(item)
            elif role == "assistant":
                if item.get("status") == "done":
                    answered.extend(block)
                    answered.append(item)
                block = []

        segment = [
            item
            for item in [*answered, *block]
            if item.get("status") == "done"
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ]
        if not segment or segment[-1].get("role") != "user":
            raise TurnInputError("The conversation has no message waiting for an answer.")

        # Coalesce consecutive same-role messages into logical turns before slicing.
        groups: list[dict[str, Any]] = []
        for item in segment:
            role = item["role"]
            content = item["content"]
            if groups and groups[-1]["role"] == role:
                groups[-1]["items"].append(item)
                groups[-1]["content"] += "\n\n" + content
            else:
                groups.append({"role": role, "items": [item], "content": content})

        budget = _history_budget(context_window)
        pending_group = groups[-1]
        used = estimate_tokens(pending_group["content"]) + _MESSAGE_OVERHEAD_TOKENS
        kept_reversed = [pending_group]

        index = len(groups) - 2
        while index >= 1:
            assistant_group = groups[index]
            user_group = groups[index - 1]
            if assistant_group["role"] != "assistant" or user_group["role"] != "user":
                break
            pair_tokens = (
                estimate_tokens(user_group["content"])
                + _MESSAGE_OVERHEAD_TOKENS
                + estimate_tokens(assistant_group["content"])
                + _MESSAGE_OVERHEAD_TOKENS
            )
            if used + pair_tokens > budget:
                break
            used += pair_tokens
            kept_reversed.append(assistant_group)
            kept_reversed.append(user_group)
            index -= 2

        kept_groups = list(reversed(kept_reversed))
        model_messages = [
            {"role": group["role"], "content": group["content"]} for group in kept_groups
        ]
        kept_items = [item for group in kept_groups for item in group["items"]]
        physician_messages = [
            _to_turn_message(item, MessageKind.PHYSICIAN)
            for item in kept_items
            if classify_message_kind(item) == MessageKind.PHYSICIAN
        ]

        known_ids: set[str] = set()
        for item in pending_group["items"]:
            if classify_message_kind(item) != MessageKind.TASK_NOTIFICATION:
                continue
            raw_known = item.get("knownSourceIds")
            if isinstance(raw_known, list):
                for source_id in raw_known:
                    if isinstance(source_id, str) and source_id:
                        known_ids.add(source_id)

        pending_start = len(stored)
        while pending_start > 0 and stored[pending_start - 1].get("role") == "user":
            pending_start -= 1
        archive = ConversationArchive(
            stored[:pending_start],
            in_context_ids={item["id"] for item in kept_items},
        )
        return PlannedTurn(
            model_messages=model_messages,
            physician_messages=physician_messages,
            archive=archive,
            notification_known_ids=frozenset(known_ids),
        )
