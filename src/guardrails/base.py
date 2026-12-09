"""Base guard protocol and guard decisions."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from src.guardrails.evidence import EvidenceLedger


@dataclass(frozen=True)
class GuardDecision:
    """Result of evaluating an agent answer before delivery."""

    passed: bool
    issues: tuple[str, ...] = ()
    repair_instruction: str | None = None
    trace_entries: tuple[dict[str, Any], ...] = ()


class OutputGuard(Protocol):
    """Evaluates an agent's final response against retrieved evidence."""

    def check(
        self, answer: str, ledger: EvidenceLedger, *, agent_name: str
    ) -> GuardDecision | Awaitable[GuardDecision]: ...


async def evaluate_guard(
    guard: OutputGuard,
    answer: str,
    ledger: EvidenceLedger,
    *,
    agent_name: str,
) -> GuardDecision:
    """Run a sync or async OutputGuard and return its GuardDecision."""
    if hasattr(guard, "check_async"):
        return await guard.check_async(answer, ledger, agent_name=agent_name)
    result = guard.check(answer, ledger, agent_name=agent_name)
    if inspect.isawaitable(result):
        return await result
    return result


def _merge_decisions(decisions: Sequence[GuardDecision]) -> GuardDecision:
    issues: list[str] = []
    instructions: list[str] = []
    merged_trace = tuple(entry for decision in decisions for entry in decision.trace_entries)
    for decision in decisions:
        if decision.passed:
            continue
        for issue in decision.issues:
            if issue not in issues:
                issues.append(issue)
        if decision.repair_instruction and decision.repair_instruction not in instructions:
            instructions.append(decision.repair_instruction)
    if not issues and not instructions:
        return GuardDecision(passed=True, trace_entries=merged_trace)
    return GuardDecision(
        passed=False,
        issues=tuple(issues),
        repair_instruction="\n\n".join(instructions) or None,
        trace_entries=merged_trace,
    )


class NoopGuard:
    """Ungoverned pass-through guard for ablations and direct patient chat."""

    def check(
        self, answer: str, ledger: EvidenceLedger, *, agent_name: str
    ) -> GuardDecision:
        return GuardDecision(passed=True)


class CompositeGuard:
    """Run multiple OutputGuards in sequence and merge any failed findings."""

    def __init__(
        self,
        guards: Sequence[OutputGuard],
        *,
        fail_fast_before_async: bool = True,
    ) -> None:
        self._guards: tuple[OutputGuard, ...] = tuple(guards)
        self.fail_fast_before_async = fail_fast_before_async

    def check(
        self, answer: str, ledger: EvidenceLedger, *, agent_name: str
    ) -> GuardDecision:
        decisions: list[GuardDecision] = []
        for guard in self._guards:
            decision = guard.check(answer, ledger, agent_name=agent_name)
            if inspect.isawaitable(decision):
                raise TypeError("Async OutputGuard requires check_async().")
            decisions.append(decision)
        return _merge_decisions(decisions)

    async def check_async(
        self, answer: str, ledger: EvidenceLedger, *, agent_name: str
    ) -> GuardDecision:
        """Run sync deterministic guards before async LLM guards."""
        sync_guards = [
            guard
            for guard in self._guards
            if not hasattr(guard, "check_async")
            and not inspect.iscoroutinefunction(getattr(guard, "check", None))
        ]
        async_guards = [guard for guard in self._guards if guard not in sync_guards]

        sync_decisions = [
            await evaluate_guard(guard, answer, ledger, agent_name=agent_name)
            for guard in sync_guards
        ]
        if self.fail_fast_before_async and any(not item.passed for item in sync_decisions):
            return _merge_decisions(sync_decisions)

        async_decisions = [
            await evaluate_guard(guard, answer, ledger, agent_name=agent_name)
            for guard in async_guards
        ]
        return _merge_decisions([*sync_decisions, *async_decisions])
