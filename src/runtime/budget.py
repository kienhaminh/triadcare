"""Deterministic request budget and usage accumulator for single and parallel agents."""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from src.infra.config.agent import agent_settings


class RunLimitError(RuntimeError):
    """The agent team exhausted its shared LLM request budget."""


@dataclass
class AgentSlot:
    """Closing-request reservation owned by one running agent."""

    agent_name: str
    consumed: bool = False


def _accumulate_usage(total: dict[str, Any], step: dict[str, Any]) -> bool:
    """Add numeric usage counters into total; return False if any encountered field is invalid."""
    for key, value in step.items():
        if isinstance(value, dict):
            nested = total.setdefault(key, {})
            if not isinstance(nested, dict) or not _accumulate_usage(nested, value):
                return False
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            return False
        else:
            current = total.get(key, 0)
            if isinstance(current, bool) or not isinstance(current, (int, float)):
                return False
            total[key] = current + value
    return True


@dataclass
class RequestBudget:
    """Per-turn shared request budget enforcing closing-slot reservations."""

    max_requests: int = field(default_factory=lambda: agent_settings().max_requests)
    spent: int = 0
    reserved_closing: int = 0
    responses: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    usage_complete: bool = True
    usage_samples: list[dict[str, Any] | None] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return max(0, self.max_requests - self.spent)

    def can_step(self) -> bool:
        """Whether one non-closing request can be spent while keeping all closing slots."""
        return self.spent + self.reserved_closing < self.max_requests

    def enter_agents(self, names: Sequence[str]) -> list[AgentSlot]:
        """Atomically reserve one closing slot per entering agent, or raise RunLimitError."""
        count = len(names)
        if self.spent + self.reserved_closing + count > self.max_requests:
            raise RunLimitError(
                "The agent team does not have enough remaining budget to enter new agents."
            )
        self.reserved_closing += count
        return [AgentSlot(agent_name=name) for name in names]

    def try_acquire_step(self) -> bool:
        """Acquire one non-closing request if all reserved closing slots remain protected."""
        if not self.can_step():
            return False
        self.spent += 1
        return True

    def acquire_closing(self, slot: AgentSlot) -> None:
        """Consume the agent's own reserved closing slot (or raise if already consumed)."""
        if slot.consumed:
            raise RunLimitError(f"{slot.agent_name} already consumed its closing slot.")
        if self.spent >= self.max_requests:
            raise RunLimitError("The agent team reached its request limit.")
        slot.consumed = True
        self.reserved_closing = max(0, self.reserved_closing - 1)
        self.spent += 1

    def release(self, slot: AgentSlot) -> None:
        """Release an unused closing reservation when an agent finishes early."""
        if not slot.consumed:
            slot.consumed = True
            self.reserved_closing = max(0, self.reserved_closing - 1)

    def record_usage(self, usage: dict[str, Any] | None) -> None:
        """Record token and cost usage for one completed or empty/truncated LLM call."""
        self.responses += 1
        if not isinstance(usage, dict) or not usage:
            self.usage_samples.append(None)
            self.usage_complete = False
            return
        self.usage_samples.append(deepcopy(usage))
        if not _accumulate_usage(self.usage, usage):
            self.usage_complete = False

    def summed_metric(self, *path: str, integer: bool = False) -> int | float | None:
        """Sum a usage metric across all responses only when every response reported it validly."""
        if not self.usage_samples or self.responses != self.spent:
            return None
        values: list[int | float] = []
        for sample in self.usage_samples:
            value: Any = sample
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
                or (integer and not isinstance(value, int))
            ):
                return None
            values.append(value)
        return sum(values)

    def complete_usage(self) -> dict[str, Any] | None:
        """Return summed usage only when every spent request reported complete valid counters."""
        if self.usage_complete and self.responses == self.spent and self.usage:
            return deepcopy(self.usage)
        return None
