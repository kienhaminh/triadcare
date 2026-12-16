"""Pure ReAct execution loop with hidden citation-guard buffering and safe retries."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import AsyncIterator
from contextlib import aclosing
from contextvars import copy_context
from copy import deepcopy
from time import monotonic
from typing import Any

from src.guardrails.base import (
    CompositeGuard,
    GuardDecision,
    NoopGuard,
    OutputGuard,
    _merge_decisions,
    evaluate_guard,
)
from src.guardrails.citations import CitationCodec, CitationGuard
from src.guardrails.synthesis import SynthesisGuard
from src.runtime.budget import AgentSlot
from src.runtime.context import AgentRunContext
from src.runtime.draft import DraftBuffer, run_staged_repair
from src.runtime.llm import (
    LLMEmptyAnswer,
    LLMError,
    LLMGateway,
    LLMOutputLimit,
)
from src.runtime.types import (
    AgentEvent,
    CitationRepairEvent,
    LLMResponse,
    ReasoningEvent,
    TextDeltaEvent,
    ToolEndEvent,
    ToolStartEvent,
    TurnCompletedEvent,
)
from src.tools.base import ToolKind, ToolOutcome, invoke_tool
from src.tools.paging import READ_TOOL_RESULT, ReadToolResultTool
from src.tools.registry import ToolRegistry

MAX_CALLS_PER_STEP = 16
EMPTY_ANSWER_RETRIES = 1
OUTPUT_LIMIT_RETRIES = 1
_REVIEW_DATE = re.compile(r"Review date:\s*(\d{4}-\d{2}-\d{2})\b")

REQUEST_LIMIT_NOTICE = (
    "Request limit reached: no more tool calls are available. Answer now from the "
    "evidence you already retrieved, and state which parts of the request you could not review."
)
OUTPUT_LIMIT_NOTICE = (
    "Your last response reached the output limit. Give a complete, shorter answer. "
    "Leave out background explanation; keep only the findings, their limits, and their source IDs."
)
HIDDEN_REPAIR_PREFIX = (
    "Your previous draft was NOT shown to the user. Write a COMPLETE, standalone "
    "replacement answer that directly answers the request and preserves all valid "
    "facts and citations from your draft while fixing the issues below. Never write "
    "an addendum or refer to an earlier answer.\n\n"
)
SELF_REVIEW_PROMPT = (
    "Review your draft carefully against every patient/caregiver check-in message, "
    "FHIR record, and imaging analysis already retrieved in this session. Check whether "
    "any reported symptom, medication change, safety event, negative or unestablished finding, "
    "disagreement between patient and caregiver, exact event date, reporter attribution, "
    "uncertainty qualifier, or inline source citation was omitted or compressed away. "
    "Your previous draft was NOT shown to the user. Produce a COMPLETE, standalone revised "
    "final answer incorporating all verified details without referring to an earlier draft."
)
SELF_REVIEW_TOOL_PROMPT = (
    "Review your draft carefully against the clinical request and every patient/caregiver "
    "check-in message, FHIR record, and imaging analysis retrieved so far. If any relevant "
    "check-in session, FHIR resource (conditions, medications, observations, encounters, notes), "
    "or imaging study/analysis has not been checked yet, call the record tools now to retrieve "
    "and verify it. Check whether any reported symptom, medication change, safety event, "
    "negative or unestablished finding, disagreement between patient and caregiver, exact event "
    "date, reporter attribution, uncertainty qualifier, or inline source citation was omitted or "
    "compressed away. Your previous draft was NOT shown to the user. Produce a COMPLETE, "
    "standalone revised final answer incorporating all verified details without referring to an "
    "earlier draft."
)


def _reject_nonstandard_json(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {constant!r} is not allowed.")


def _parse_json_strict(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_nonstandard_json)


def _replayable_message(message: dict[str, Any]) -> dict[str, Any]:
    """Sanitize invalid JSON tool arguments so later provider requests never fail replay."""
    calls = message.get("tool_calls") or []
    sanitized: list[dict[str, Any]] = []
    changed = False
    for call in calls:
        function = call.get("function") or {}
        raw = function.get("arguments", "")
        try:
            _parse_json_strict(raw)
            sanitized.append(call)
        except (ValueError, TypeError):
            changed = True
            sanitized.append(
                {**call, "function": {**function, "arguments": json.dumps({"_raw": raw})}}
            )
    return {**message, "tool_calls": sanitized} if changed else message


def _append_user_notice(history: list[dict[str, Any]], notice: str) -> list[dict[str, Any]]:
    """Append notice without creating two consecutive user-role messages."""
    updated = list(history)
    if updated and updated[-1].get("role") == "user":
        last = dict(updated[-1])
        prior = str(last.get("content") or "")
        last["content"] = f"{prior}\n\n{notice}" if prior else notice
        updated[-1] = last
    else:
        updated.append({"role": "user", "content": notice})
    return updated


class AnswerAccumulator:
    """Collects verified user-visible answer prose across tool steps."""

    def __init__(self) -> None:
        self._text: str = ""
        self._need_separator: bool = False

    def append_stream_chunk(self, chunk: str) -> str:
        """Append one live streaming delta, inserting a paragraph break once after tool steps."""
        if not chunk:
            return ""
        prefix = "\n\n" if self._need_separator and self._text else ""
        self._need_separator = False
        self._text += prefix + chunk
        return f"{prefix}{chunk}"

    def end_step(self) -> None:
        """Mark the end of a tool-calling step so the next step starts a new paragraph."""
        if self._text:
            self._need_separator = True

    def commit_step_text(self, text: str | None) -> str:
        """Append the full text of a buffered or non-streaming step."""
        if not text:
            return ""
        prefix = "\n\n" if self._need_separator and self._text else ""
        self._text += prefix + text
        self._need_separator = True
        return f"{prefix}{text}"

    def preview_with(self, text: str | None) -> str:
        """Return full accumulated answer if text were committed as the next segment."""
        if not text:
            return self._text
        prefix = "\n\n" if self._need_separator and self._text else ""
        return f"{self._text}{prefix}{text}"

    @property
    def text(self) -> str:
        return self._text


class AgentLoop:
    """Bounded ReAct execution engine with hidden OutputGuard verification."""

    def __init__(
        self,
        *,
        system_prompt: str,
        llm: LLMGateway | None = None,
        guard: OutputGuard | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.llm = llm or LLMGateway()
        self.guard: OutputGuard = guard or CitationGuard()

    async def run(
        self,
        messages: list[dict[str, Any]],
        ctx: AgentRunContext,
        *,
        stream: bool = True,
        slot: AgentSlot | None = None,
        transcript: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run ReAct steps until final answer or budget limit."""
        history = deepcopy(messages)
        if self.system_prompt and (not history or history[0].get("role") != "system"):
            history.insert(0, {"role": "system", "content": self.system_prompt})
        if ctx.evidence.review_date is None:
            for msg in reversed(history):
                if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    match = _REVIEW_DATE.search(msg["content"])
                    if match:
                        ctx.evidence.review_date = match.group(1)
                        break

        active_registry = ctx.tools
        if ctx.observations.has_entries and READ_TOOL_RESULT not in active_registry:
            active_registry = active_registry.with_tool(ReadToolResultTool())

        owned_slot = slot or ctx.budget.enter_agents([ctx.agent_name])[0]
        try:
            async with aclosing(
                self._steps(history, active_registry, ctx, owned_slot, stream=stream)
            ) as events:
                async for event in events:
                    if isinstance(event, TurnCompletedEvent) and transcript is not None:
                        transcript[:] = [m for m in history if m.get("role") != "system"]
                    yield event
        finally:
            ctx.budget.release(owned_slot)

    async def _call_model(
        self,
        request_messages: list[dict[str, Any]],
        schemas: list[dict[str, Any]],
        options: dict[str, Any],
        *,
        stream: bool,
        buffer_text: bool,
        accumulator: AnswerAccumulator,
    ) -> AsyncIterator[tuple[AgentEvent | None, LLMResponse | None, str]]:
        """Invoke LLMGateway and yield (event, final_response, buffered_step_text)."""
        if not stream:
            response = await self.llm.complete(request_messages, tools=schemas, **options)
            yield None, response, ""
            return

        step_chunks: list[str] = []
        final_response: LLMResponse | None = None
        async with aclosing(
            self.llm.stream(request_messages, tools=schemas, **options)
        ) as stream_events:
            async for item in stream_events:
                if isinstance(item, ReasoningEvent):
                    yield item, None, ""
                elif isinstance(item, TextDeltaEvent):
                    step_chunks.append(item.text)
                    if not buffer_text:
                        emitted = accumulator.append_stream_chunk(item.text)
                        if emitted:
                            yield TextDeltaEvent(text=emitted), None, ""
                elif isinstance(item, LLMResponse):
                    final_response = item
        if final_response is None:
            raise LLMError("The response stream ended before completion.")
        yield None, final_response, "".join(step_chunks)

    async def _steps(
        self,
        history: list[dict[str, Any]],
        registry: ToolRegistry,
        ctx: AgentRunContext,
        slot: AgentSlot,
        *,
        stream: bool,
    ) -> AsyncIterator[AgentEvent]:
        step = 0
        force_closing = False
        citations_checked = False
        self_reviews_done = 0
        self_review_pending = False
        accumulator = AnswerAccumulator()
        effective_guard: OutputGuard = self.guard if ctx.governed else NoopGuard()

        while True:
            step += 1
            closing = force_closing or not ctx.budget.try_acquire_step()
            options: dict[str, Any] = {}
            if closing:
                ctx.budget.acquire_closing(slot)
                history = _append_user_notice(history, REQUEST_LIMIT_NOTICE)
                options["tool_choice"] = "none"
                self_review_pending = False
            elif self_review_pending:
                options["tool_choice"] = "none"
                self_review_pending = False

            schemas = registry.schemas()
            request_messages = history
            request_options = options
            empty_retries = 0
            output_retries = 0
            response: LLMResponse | None = None
            buffered_text = ""
            should_buffer = (
                stream
                and not closing
                and not citations_checked
                and not isinstance(effective_guard, NoopGuard)
            )
            started = monotonic()

            while True:
                emitted_unbuffered = False
                try:
                    async with aclosing(
                        self._call_model(
                            request_messages,
                            schemas,
                            request_options,
                            stream=stream,
                            buffer_text=should_buffer,
                            accumulator=accumulator,
                        )
                    ) as model_events:
                        async for event, final_resp, step_buf in model_events:
                            if event is not None:
                                if isinstance(event, TextDeltaEvent):
                                    emitted_unbuffered = True
                                yield event
                            if final_resp is not None:
                                response = final_resp
                                buffered_text = step_buf
                    break
                except LLMOutputLimit as error:
                    resp = error.response
                    msg = resp.get("message")
                    draft = msg.get("content") if isinstance(msg, dict) else None
                    draft_str = draft if isinstance(draft, str) else ""
                    usage = resp.get("usage")
                    ctx.budget.record_usage(usage if isinstance(usage, dict) else None)
                    trace_record = {
                        "agent": ctx.agent_name,
                        "tool": "output_limit",
                        "arguments": {"requested_max_tokens": error.max_tokens},
                        "observation": {
                            "finish_reason": resp.get("finish_reason"),
                            "usage": usage,
                            "partial_content_length": len(draft_str),
                            "partial_draft": draft_str,
                            "recovery": "unavailable",
                        },
                        "error": None,
                    }
                    ctx.trace.append(trace_record)
                    can_recover = (
                        output_retries < OUTPUT_LIMIT_RETRIES
                        and not emitted_unbuffered
                        and not error.has_tool_calls
                        and ctx.budget.try_acquire_step()
                    )
                    if not can_recover:
                        trace_record["error"] = str(error)
                        raise
                    output_retries += 1
                    force_closing = True
                    closing = True
                    should_buffer = False
                    trace_record["observation"]["recovery"] = "attempted"
                    request_messages = _append_user_notice(history, OUTPUT_LIMIT_NOTICE)
                    request_options = {**options, "tool_choice": "none"}
                except LLMEmptyAnswer as error:
                    ctx.budget.record_usage(error.usage)
                    if (
                        empty_retries >= EMPTY_ANSWER_RETRIES
                        or emitted_unbuffered
                        or not ctx.budget.try_acquire_step()
                    ):
                        raise
                    empty_retries += 1

            assert response is not None
            ctx.budget.record_usage(response.usage)
            message = response.message
            calls = message.get("tool_calls") or []
            ctx.trace.append(
                {
                    "agent": ctx.agent_name,
                    "tool": "llm_request",
                    "step": step,
                    "model": response.model,
                    "provider": response.provider,
                    "usage": response.usage,
                    "finish_reason": response.finish_reason,
                    "latency": round(monotonic() - started, 3),
                    "tool_calls": len(calls),
                    "text_length": len(message.get("content") or ""),
                }
            )

            if not calls:
                content = message.get("content") or ""
                if should_buffer:
                    candidate_answer = accumulator.preview_with(content)
                elif stream:
                    candidate_answer = accumulator.text or content
                else:
                    candidate_answer = accumulator.preview_with(content)

                if (
                    not closing
                    and not citations_checked
                    and ctx.agent_name == "Doctor Agent"
                    and self_reviews_done < ctx.single_self_review_passes
                    and ctx.budget.try_acquire_step()
                ):
                    self_reviews_done += 1
                    allow_tools = ctx.single_self_review_tools and self_reviews_done == 1
                    ctx.trace.append(
                        {
                            "agent": ctx.agent_name,
                            "tool": "self_review",
                            "arguments": {"pass": self_reviews_done, "allow_tools": allow_tools},
                            "observation": None,
                            "error": None,
                        }
                    )
                    history.append({"role": "assistant", "content": candidate_answer})
                    prompt = SELF_REVIEW_TOOL_PROMPT if allow_tools else SELF_REVIEW_PROMPT
                    history = _append_user_notice(history, prompt)
                    self_review_pending = not allow_tools
                    continue

                if not closing and not citations_checked:
                    if (
                        ctx.staged_repair
                        and ctx.agent_name == "Doctor Agent"
                        and not isinstance(effective_guard, NoopGuard)
                    ):
                        final_text = await self._run_staged_guard_loop(
                            candidate_answer=candidate_answer,
                            effective_guard=effective_guard,
                            history=history,
                            ctx=ctx,
                            step=step,
                        )
                        if final_text != candidate_answer:
                            citations_checked = True
                            history.append({"role": "assistant", "content": final_text})
                            if not accumulator.text:
                                emitted = accumulator.commit_step_text(final_text)
                                if emitted:
                                    yield TextDeltaEvent(text=emitted)
                            elif final_text.startswith(accumulator.text):
                                remainder = final_text[len(accumulator.text) :].lstrip("\n")
                                if remainder:
                                    emitted = accumulator.commit_step_text(remainder)
                                    if emitted:
                                        yield TextDeltaEvent(text=emitted)
                            yield TurnCompletedEvent(response=response, answer=final_text)
                            return
                        citations_checked = True
                    else:
                        decision = await evaluate_guard(
                            effective_guard,
                            candidate_answer,
                            ctx.evidence,
                            agent_name=ctx.agent_name,
                        )
                        if decision.trace_entries:
                            ctx.trace.extend(decision.trace_entries)
                        if not decision.passed and not ctx.repair:
                            ctx.trace.append(
                                {
                                    "agent": ctx.agent_name,
                                    "tool": "citation_check",
                                    "arguments": {
                                        "unresolved": list(decision.issues),
                                        "repaired": False,
                                    },
                                    "observation": None,
                                    "error": None,
                                }
                            )
                        elif not decision.passed and ctx.budget.try_acquire_step():
                            citations_checked = True
                            ctx.trace.append(
                                {
                                    "agent": ctx.agent_name,
                                    "tool": "citation_check",
                                    "arguments": {"unresolved": list(decision.issues)},
                                    "observation": None,
                                    "error": None,
                                }
                            )
                            history.append({"role": "assistant", "content": content})
                            instruction = decision.repair_instruction or ""
                            if ctx.agent_name == "Doctor Agent" and (should_buffer or not stream):
                                instruction = f"{HIDDEN_REPAIR_PREFIX}{instruction}"
                            history = _append_user_notice(history, instruction)
                            yield CitationRepairEvent(
                                agent=ctx.agent_name, unresolved=decision.issues
                            )
                            continue

                history.append({"role": "assistant", "content": content})
                if should_buffer and buffered_text:
                    emitted = accumulator.commit_step_text(buffered_text)
                    if emitted:
                        yield TextDeltaEvent(text=emitted)
                elif not stream and content:
                    emitted = accumulator.commit_step_text(content)
                    if emitted:
                        yield TextDeltaEvent(text=emitted)
                yield TurnCompletedEvent(response=response, answer=accumulator.text or content)
                return

            # Tool calls present: flush any pre-tool prose and verify step is not closing.
            pre_tool_text = buffered_text if should_buffer else (message.get("content") or "")
            if (should_buffer or not stream) and pre_tool_text:
                emitted = accumulator.commit_step_text(pre_tool_text)
                if emitted:
                    yield TextDeltaEvent(text=emitted)
            else:
                accumulator.end_step()

            if closing:
                raise LLMError(
                    f"{ctx.agent_name} reached the request limit without a final answer."
                )
            if response.finish_reason != "tool_calls":
                raise LLMError("The provider did not complete its tool calls.")

            history.append(_replayable_message(message))
            registry_after, tool_messages = await self._run_tools(
                calls, step, registry, ctx
            )
            registry = registry_after
            history.extend(tool_messages)

    async def _apply_staged_stage(
        self,
        *,
        stage_name: str,
        decision: GuardDecision,
        draft: DraftBuffer,
        physician_request: str,
        codec: CitationCodec,
        ctx: AgentRunContext,
        step: int,
    ) -> bool:
        if decision.passed or not ctx.budget.try_acquire_step():
            return False
        ctx.trace.append(
            {
                "agent": ctx.agent_name,
                "tool": "citation_check",
                "arguments": {"unresolved": list(decision.issues), "stage": stage_name},
                "observation": None,
                "error": None,
            }
        )
        if ctx.event_sink is not None:
            await ctx.event_sink(
                CitationRepairEvent(agent=ctx.agent_name, unresolved=decision.issues)
            )
        target_text = f"{draft.text}\n{decision.repair_instruction or ''}"
        target_refs = codec.extract(target_text)
        direct_sources = ctx.evidence.render_cited_sources(target_text, codec).strip()
        missing_from_direct = [
            ref
            for ref in target_refs
            if ref not in ctx.evidence.items and not ref.startswith("imaging:")
        ]
        handback_sources = (
            ctx.evidence.handback_sources_text.strip()
            if (missing_from_direct or not direct_sources)
            else ""
        )
        sources_text = "\n\n".join(part for part in (direct_sources, handback_sources) if part)
        core_findings_text = (
            ctx.evidence.render_core_findings_for_refs(target_refs)
            if stage_name in {"stage2_grounding", "stage2_grounding_recheck", "stage3_safety"}
            else ""
        )
        return await run_staged_repair(
            llm=self.llm,
            draft=draft,
            decision=decision,
            physician_request=physician_request,
            sources_text=sources_text,
            core_findings_text=core_findings_text,
            ctx=ctx,
            step=step,
        )

    @staticmethod
    def _unpack_guards(
        effective_guard: OutputGuard,
    ) -> tuple[list[OutputGuard], list[SynthesisGuard], list[OutputGuard]]:
        guards = (
            list(effective_guard._guards)
            if isinstance(effective_guard, CompositeGuard)
            else [effective_guard]
        )
        sync_other: list[OutputGuard] = []
        synthesis_guards: list[SynthesisGuard] = []
        async_guards: list[OutputGuard] = []
        for guard in guards:
            if isinstance(guard, SynthesisGuard):
                synthesis_guards.append(guard)
            elif hasattr(guard, "check_async") or inspect.iscoroutinefunction(
                getattr(guard, "check", None)
            ):
                async_guards.append(guard)
            else:
                sync_other.append(guard)
        return sync_other, synthesis_guards, async_guards

    @staticmethod
    def _eval_sync_guards(
        sync_other: list[OutputGuard],
        synthesis_guards: list[SynthesisGuard],
        text: str,
        ctx: AgentRunContext,
        *,
        include_omissions: bool,
    ) -> GuardDecision:
        decisions: list[GuardDecision] = []
        for guard in sync_other:
            res = guard.check(text, ctx.evidence, agent_name=ctx.agent_name)
            if inspect.isawaitable(res):
                raise TypeError("Unexpected awaitable sync guard.")
            decisions.append(res)
        for guard in synthesis_guards:
            decisions.append(
                guard.check(
                    text,
                    ctx.evidence,
                    agent_name=ctx.agent_name,
                    include_omissions=include_omissions,
                )
            )
        return _merge_decisions(decisions)

    async def _run_staged_guard_loop(
        self,
        *,
        candidate_answer: str,
        effective_guard: OutputGuard,
        history: list[dict[str, Any]],
        ctx: AgentRunContext,
        step: int,
    ) -> str:
        """Run non-starving Stage 1 (structure/omissions), Stage 2 (grounding), Stage 3 (safety)."""
        draft = DraftBuffer(candidate_answer)
        physician_request = next(
            (
                str(msg.get("content") or "")
                for msg in reversed(history)
                if msg.get("role") == "user"
            ),
            "",
        )
        codec = CitationCodec()
        sync_other, synthesis_guards, async_guards = self._unpack_guards(effective_guard)

        max_repairs = ctx.max_final_repair_rounds
        repairs_used = 0

        def _can_repair() -> bool:
            return max_repairs is None or repairs_used < max_repairs

        def _record_skipped(stage_name: str, decision: GuardDecision) -> None:
            ctx.trace.append(
                {
                    "agent": ctx.agent_name,
                    "tool": "citation_check",
                    "arguments": {
                        "unresolved": list(decision.issues),
                        "repaired": False,
                        "stage": stage_name,
                    },
                    "observation": None,
                    "error": None,
                }
            )

        # Stage 1: Deterministic structural, citation, and specialist-omission check.
        pre_repair_sources = set(codec.extract(draft.text))
        stage1_patched = False
        stage1_decision = self._eval_sync_guards(
            sync_other, synthesis_guards, draft.text, ctx, include_omissions=True
        )
        if not stage1_decision.passed:
            if _can_repair():
                repairs_used += 1
                stage1_patched = await self._apply_staged_stage(
                    stage_name="stage1_structure",
                    decision=stage1_decision,
                    draft=draft,
                    physician_request=physician_request,
                    codec=codec,
                    ctx=ctx,
                    step=step + 1,
                )
            else:
                _record_skipped("stage1_structure", stage1_decision)
        pre_repair_sources |= set(codec.extract(draft.text))

        async def _eval_grounding() -> GuardDecision:
            sync_dec = self._eval_sync_guards(
                sync_other, synthesis_guards, draft.text, ctx, include_omissions=False
            )
            async_decs = [
                await evaluate_guard(guard, draft.text, ctx.evidence, agent_name=ctx.agent_name)
                for guard in async_guards
            ]
            merged = _merge_decisions([sync_dec, *async_decs])
            if merged.trace_entries:
                ctx.trace.extend(merged.trace_entries)
            return merged

        # Stage 2: Grounding verifier + hard deterministic invariants with recheck after edit.
        stage2_issues: set[str] = set()
        stage2_patched = False
        stage_names = (
            "stage2_grounding",
            "stage2_grounding_recheck",
            "stage2_grounding_final",
        )
        for attempt, stage_label in enumerate(stage_names):
            stage2_decision = await _eval_grounding()
            if stage2_decision.passed:
                break
            if not _can_repair():
                _record_skipped(stage_label, stage2_decision)
                break
            stage2_issues.update(stage2_decision.issues)
            repairs_used += 1
            patched = await self._apply_staged_stage(
                stage_name=stage_label,
                decision=stage2_decision,
                draft=draft,
                physician_request=physician_request,
                codec=codec,
                ctx=ctx,
                step=step + 2 + attempt,
            )
            if not patched:
                break
            stage2_patched = True

        # Stage 3: Deterministic safety pass + restore accidentally dropped valid citations.
        if stage1_patched or stage2_patched:
            stage3_sync = self._eval_sync_guards(
                sync_other, synthesis_guards, draft.text, ctx, include_omissions=True
            )
            dropped_valid = sorted(
                ref
                for ref in pre_repair_sources - set(codec.extract(draft.text))
                if ref in ctx.evidence.known_ids
                and ref not in ctx.evidence.care_agent_question_ids
                and not any(ref in issue for issue in stage2_issues)
            )[:4]
            decisions = [stage3_sync]
            if dropped_valid:
                formatted_refs = ", ".join(
                    f"fhir:{ref}" if "/" in ref and not ref.startswith("query:") else ref
                    for ref in dropped_valid
                )
                decisions.append(
                    GuardDecision(
                        passed=False,
                        issues=tuple(f"dropped_evidence:{ref}" for ref in dropped_valid),
                        repair_instruction=(
                            "Your previous edit removed valid supported findings for these "
                            f"verified source IDs: {formatted_refs}. Restore the relevant "
                            "supported findings with their exact dates, reporter attribution, "
                            "uncertainty, and inline source IDs without reintroducing the "
                            "earlier grounding error."
                        ),
                    )
                )
            stage3_decision = _merge_decisions(decisions)
            if not stage3_decision.passed:
                if _can_repair():
                    repairs_used += 1
                    stage3_patched = await self._apply_staged_stage(
                        stage_name="stage3_safety",
                        decision=stage3_decision,
                        draft=draft,
                        physician_request=physician_request,
                        codec=codec,
                        ctx=ctx,
                        step=step + 5,
                    )
                    if stage3_patched and async_guards:
                        stage3_recheck = await _eval_grounding()
                        if not stage3_recheck.passed:
                            if _can_repair():
                                repairs_used += 1
                                await self._apply_staged_stage(
                                    stage_name="stage3_grounding_recheck",
                                    decision=stage3_recheck,
                                    draft=draft,
                                    physician_request=physician_request,
                                    codec=codec,
                                    ctx=ctx,
                                    step=step + 6,
                                )
                            else:
                                _record_skipped("stage3_grounding_recheck", stage3_recheck)
                else:
                    _record_skipped("stage3_safety", stage3_decision)

        return draft.text

    async def _run_tools(
        self,
        calls: list[dict[str, Any]],
        step: int,
        registry: ToolRegistry,
        ctx: AgentRunContext,
    ) -> tuple[ToolRegistry, list[dict[str, Any]]]:
        """Validate and run up to MAX_CALLS_PER_STEP tool calls concurrently."""
        prepared: list[tuple[str, str, dict[str, Any] | None, str, str | None]] = []
        for idx, call in enumerate(calls):
            call_id = str(call.get("id") or f"call-{step}-{idx}")
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            raw_args = function.get("arguments") or "{}"
            if idx >= MAX_CALLS_PER_STEP:
                prepared.append(
                    (
                        call_id,
                        name,
                        None,
                        raw_args,
                        f"Too many tool calls in one step (max {MAX_CALLS_PER_STEP}).",
                    )
                )
                continue
            tool = registry.get(name)
            if tool is None:
                prepared.append((call_id, name, None, raw_args, f"Unknown tool: {name}."))
                continue
            try:
                parsed_args = _parse_json_strict(raw_args)
            except (ValueError, TypeError) as exc:
                prepared.append(
                    (call_id, name, None, raw_args, f"Invalid JSON arguments: {exc}")
                )
                continue
            if not isinstance(parsed_args, dict):
                prepared.append(
                    (call_id, name, None, raw_args, "Tool arguments must be a JSON object.")
                )
                continue
            prepared.append((call_id, name, parsed_args, raw_args, None))

        results_by_index: dict[int, tuple[ToolOutcome, ToolKind | None]] = {}
        tasks: list[asyncio.Task[tuple[int, ToolOutcome, ToolKind]]] = []

        async def _emit_sink(event: AgentEvent) -> None:
            if ctx.event_sink is not None:
                await ctx.event_sink(event)

        async def _execute_one(
            index: int, call_id: str, name: str, parsed_args: dict[str, Any], raw_args: str
        ) -> tuple[int, ToolOutcome, ToolKind]:
            tool = registry.get(name)
            assert tool is not None
            await _emit_sink(
                ToolStartEvent(
                    call_id=call_id,
                    agent=ctx.agent_name,
                    name=name,
                    arguments=parsed_args,
                    raw_arguments=raw_args,
                )
            )
            outcome = await invoke_tool(tool, parsed_args, ctx, extra_recoverable=(LLMError,))
            await _emit_sink(
                ToolEndEvent(
                    call_id=call_id,
                    agent=ctx.agent_name,
                    name=name,
                    duration_ms=round(outcome.duration_seconds * 1000),
                    observation=outcome.data if outcome.ok else None,
                    error=outcome.error,
                )
            )
            return index, outcome, tool.kind

        for idx, (call_id, name, parsed_args, raw_args, prep_error) in enumerate(prepared):
            if prep_error is not None:
                results_by_index[idx] = (ToolOutcome(ok=False, error=prep_error), None)
            else:
                assert parsed_args is not None
                tasks.append(
                    asyncio.create_task(
                        _execute_one(idx, call_id, name, parsed_args, raw_args),
                        context=copy_context(),
                    )
                )

        if tasks:
            try:
                completed = await asyncio.gather(*tasks)
                for index, outcome, kind in completed:
                    results_by_index[index] = (outcome, kind)
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

        tool_messages: list[dict[str, Any]] = []
        updated_registry = registry
        for idx, (call_id, name, parsed_args, _, _) in enumerate(prepared):
            outcome, kind = results_by_index[idx]
            if outcome.ok and kind is not None:
                ctx.evidence.record_tool_output(
                    name,
                    kind.value,
                    parsed_args or {},
                    outcome.data,
                    ok=True,
                )
            tool = registry.get(name)
            explicit_limit = tool.observation_limit if tool is not None else None
            if outcome.ok:
                model_text, truncated_at = ctx.observations.prepare_for_model(
                    name, outcome.data, explicit_limit=explicit_limit
                )
                observation_for_trace = outcome.data
            else:
                err_payload = {"error": outcome.error}
                model_text = json.dumps(err_payload, ensure_ascii=False)
                observation_for_trace = err_payload
                truncated_at = None

            trace_entry: dict[str, Any] = {
                "agent": ctx.agent_name,
                "step": step,
                "call_id": call_id,
                "tool": name,
                "arguments": parsed_args or {},
                "observation": observation_for_trace,
                "error": outcome.error,
                "duration": round(outcome.duration_seconds, 3),
            }
            if truncated_at is not None:
                trace_entry["truncated_at"] = truncated_at
            ctx.trace.append(trace_entry)
            tool_messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": model_text}
            )

        if ctx.observations.has_entries and READ_TOOL_RESULT not in updated_registry:
            updated_registry = updated_registry.with_tool(ReadToolResultTool())
        return updated_registry, tool_messages
