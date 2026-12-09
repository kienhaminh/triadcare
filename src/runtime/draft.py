"""Isolated staged draft buffer and surgical edit_draft repair loop."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from time import monotonic
from typing import Any, Literal

from pydantic import Field, ValidationError

from src.guardrails.base import GuardDecision
from src.prompts import PromptLoader
from src.runtime.context import AgentRunContext
from src.runtime.llm import LLMEmptyAnswer, LLMError, LLMGateway, LLMOutputLimit
from src.tools.base import BaseTool, ToolArguments, ToolKind

_TOP_LEVEL_ITEM = re.compile(r"^(?:#{1,6}\s+|(?:[-*]|\d+[.)])\s+)")
_LIST_ITEM = re.compile(r"^(?:[-*]|\d+[.)])\s+")
_MAX_SOURCES_CHARS = 40_000


def _split_markdown_blocks(text: str) -> list[tuple[str, str]]:
    """Split markdown text into (separator_before, block_body) pairs."""
    lines = text.splitlines()
    blocks: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_sep = ""
    saw_blank = False

    def flush() -> None:
        if current_lines:
            body = "\n".join(current_lines).rstrip()
            if body:
                sep = "" if not blocks else (current_sep or "\n\n")
                blocks.append((sep, body))
            current_lines.clear()

    for raw_line in lines:
        if not raw_line.strip():
            flush()
            saw_blank = True
            current_sep = "\n\n"
            continue
        is_new_top = bool(_TOP_LEVEL_ITEM.match(raw_line))
        if current_lines and is_new_top:
            flush()
            current_sep = "\n\n" if saw_blank else "\n"
        elif not current_lines:
            current_sep = "" if not blocks else ("\n\n" if saw_blank else "\n")
        current_lines.append(raw_line.rstrip())
        saw_blank = False

    flush()
    return blocks


def _insert_separator(prev_body: str | None, new_body: str) -> str:
    if prev_body is None:
        return ""
    if _LIST_ITEM.match(new_body) and (
        _LIST_ITEM.match(prev_body) or prev_body.rstrip().endswith(":")
    ):
        return "\n"
    return "\n\n"


class DraftBuffer:
    """Block-addressed staging buffer enabling surgical patches without full rewrites."""

    def __init__(self, text: str) -> None:
        self._blocks: list[tuple[str, str]] = _split_markdown_blocks(text)

    @property
    def block_count(self) -> int:
        return len(self._blocks)

    @property
    def text(self) -> str:
        """Reassemble all blocks into clean markdown with normalized leading separator."""
        if not self._blocks:
            return ""
        parts = [self._blocks[0][1]]
        parts.extend(f"{sep or '\n\n'}{body}" for sep, body in self._blocks[1:])
        return "".join(parts)

    def render_numbered(self) -> str:
        """Render 1-based [B1]..[BN] blocks for targeted editing."""
        if not self._blocks:
            return "(empty draft)"
        return "\n\n".join(
            f"[B{idx}]\n{body}" for idx, (_, body) in enumerate(self._blocks, start=1)
        )

    def apply(self, operations: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Apply operations addressed by original 1-based block indices atomically per batch."""
        total = len(self._blocks)
        errors: list[str] = []
        replacements: dict[int, str] = {}
        deletions: set[int] = set()
        insertions: dict[int, list[str]] = {}

        for idx, raw_op in enumerate(operations):
            op = str(raw_op.get("op") or "").strip()
            block = raw_op.get("block")
            body = str(raw_op.get("text") or "").strip()
            if not isinstance(block, int) or isinstance(block, bool):
                errors.append(f"op {idx}: block must be an integer.")
                continue
            if op == "replace":
                if not 1 <= block <= total:
                    errors.append(f"op {idx}: block {block} out of range 1..{total}.")
                elif not body:
                    errors.append(f"op {idx}: replace text cannot be empty.")
                else:
                    deletions.discard(block)
                    replacements[block] = body
            elif op == "delete":
                if not 1 <= block <= total:
                    errors.append(f"op {idx}: block {block} out of range 1..{total}.")
                else:
                    replacements.pop(block, None)
                    deletions.add(block)
            elif op == "insert_after":
                if not 0 <= block <= total:
                    errors.append(f"op {idx}: block {block} out of range 0..{total}.")
                elif not body:
                    errors.append(f"op {idx}: insert_after text cannot be empty.")
                else:
                    insertions.setdefault(block, []).append(body)
            else:
                errors.append(f"op {idx}: unknown operation {op!r}.")

        applied = len(replacements) + len(deletions) + sum(len(v) for v in insertions.values())
        if applied == 0:
            return {"applied": 0, "block_count": len(self._blocks), "errors": errors}

        updated: list[tuple[str, str]] = []
        for ins_text in insertions.get(0, ()):
            for sep, sub_body in _split_markdown_blocks(ins_text):
                use_sep = "" if not updated else (sep or "\n\n")
                updated.append((use_sep, sub_body))

        for pos in range(1, total + 1):
            orig_sep, orig_body = self._blocks[pos - 1]
            if pos in replacements:
                rep_blocks = _split_markdown_blocks(replacements[pos])
                for r_idx, (sub_sep, sub_body) in enumerate(rep_blocks):
                    use_sep = orig_sep if r_idx == 0 else (sub_sep or "\n")
                    updated.append(("" if not updated else (use_sep or "\n\n"), sub_body))
            elif pos not in deletions:
                updated.append(("" if not updated else (orig_sep or "\n\n"), orig_body))

            for ins_text in insertions.get(pos, ()):
                for sub_sep, sub_body in _split_markdown_blocks(ins_text):
                    prev_body = updated[-1][1] if updated else None
                    use_sep = _insert_separator(prev_body, sub_body) if updated else ""
                    if sub_sep == "\n\n" and prev_body and _LIST_ITEM.match(prev_body) and _LIST_ITEM.match(sub_body):
                        use_sep = "\n"
                    updated.append((use_sep, sub_body))

        if updated:
            updated[0] = ("", updated[0][1])
        self._blocks = updated
        return {"applied": applied, "block_count": len(self._blocks), "errors": errors}


class EditDraftOperation(ToolArguments):
    """Single block edit targeting original 1-based block numbers."""

    op: Literal["replace", "insert_after", "delete"]
    block: int = Field(ge=0)
    text: str = ""


class EditDraftArgs(ToolArguments):
    """Batch of surgical edits applied to the staged draft."""

    operations: list[EditDraftOperation] = Field(min_length=1)


class EditDraftTool(BaseTool[EditDraftArgs]):
    """Internal tool allowing surgical edits to Doctor Agent's staged draft."""

    name = "edit_draft"
    description = (
        "Apply one or more surgical block edits (replace, insert_after, delete) to the "
        "numbered staged draft without rewriting unrelated blocks."
    )
    kind = ToolKind.PROPOSAL
    args_model = EditDraftArgs

    def __init__(self, buffer: DraftBuffer) -> None:
        self._buffer = buffer

    async def execute(self, args: EditDraftArgs, ctx: AgentRunContext) -> dict[str, Any]:
        del ctx
        return self._buffer.apply([op.model_dump() for op in args.operations])


def _extract_edit_operations(message: dict[str, Any], tool_name: str) -> list[dict[str, Any]]:
    calls = message.get("tool_calls") or []
    ops: list[dict[str, Any]] = []
    for call in calls:
        fn = call.get("function") or {}
        if fn.get("name") != tool_name:
            continue
        raw_args = fn.get("arguments") or "{}"
        parsed = json.loads(raw_args)
        validated = EditDraftArgs.model_validate(parsed)
        ops.extend(op.model_dump() for op in validated.operations)
    return ops


async def run_staged_repair(
    *,
    llm: LLMGateway,
    draft: DraftBuffer,
    decision: GuardDecision,
    physician_request: str,
    sources_text: str,
    core_findings_text: str = "",
    ctx: AgentRunContext,
    step: int,
) -> bool:
    """Run one isolated edit_draft repair call; return True when the draft changed."""
    edit_tool = EditDraftTool(draft)
    clipped_sources = (
        sources_text
        if len(sources_text) <= _MAX_SOURCES_CHARS
        else sources_text[:_MAX_SOURCES_CHARS] + "\n[more sources cut]"
    )
    core_block = (
        f"Core specialist findings to preserve (when supported by Source evidence):\n"
        f"{core_findings_text.strip()}\n\n"
        if core_findings_text.strip()
        else ""
    )
    user_payload = (
        f"Physician request:\n{physician_request or '(not provided)'}\n\n"
        f"Staged draft:\n{draft.render_numbered()}\n\n"
        f"Guard issues to fix:\n{decision.repair_instruction or ', '.join(decision.issues)}\n\n"
        f"{core_block}"
        f"Source evidence:\n{clipped_sources or '(none)'}"
    )
    messages = [
        {"role": "system", "content": PromptLoader().load("draft_repair")},
        {"role": "user", "content": user_payload},
    ]

    started = monotonic()
    try:
        try:
            response = await llm.complete(
                messages,
                tools=[edit_tool.json_schema()],
                tool_choice="required",
                max_tokens=4096,
            )
        except LLMError as exc:
            # If the provider rejects tool_choice="required", fall back once if budget permits.
            if "tool_choice" not in str(exc).lower() or not ctx.budget.try_acquire_step():
                raise
            ctx.budget.record_usage(None)
            response = await llm.complete(
                messages,
                tools=[edit_tool.json_schema()],
                max_tokens=4096,
            )
    except (LLMEmptyAnswer, LLMOutputLimit) as err:
        usage = err.usage if isinstance(err, LLMEmptyAnswer) else err.response.get("usage")
        ctx.budget.record_usage(usage if isinstance(usage, dict) else None)
        ctx.trace.append(
            {
                "agent": ctx.agent_name,
                "tool": "edit_draft",
                "step": step,
                "arguments": {},
                "observation": None,
                "error": str(err),
                "duration": round(monotonic() - started, 3),
            }
        )
        return False
    except LLMError as exc:
        ctx.budget.record_usage(None)
        ctx.trace.append(
            {
                "agent": ctx.agent_name,
                "tool": "edit_draft",
                "step": step,
                "arguments": {},
                "observation": None,
                "error": str(exc),
                "duration": round(monotonic() - started, 3),
            }
        )
        return False

    ctx.budget.record_usage(response.usage)
    calls = response.message.get("tool_calls") or []
    ctx.trace.append(
        {
            "agent": ctx.agent_name,
            "tool": "llm_request",
            "purpose": "draft_repair",
            "step": step,
            "model": response.model,
            "provider": response.provider,
            "usage": response.usage,
            "finish_reason": response.finish_reason,
            "latency": round(monotonic() - started, 3),
            "tool_calls": len(calls),
            "text_length": len(response.message.get("content") or ""),
        }
    )

    try:
        ops = _extract_edit_operations(response.message, edit_tool.name)
    except (ValueError, TypeError, ValidationError) as err:
        ctx.trace.append(
            {
                "agent": ctx.agent_name,
                "tool": "edit_draft",
                "step": step,
                "arguments": {},
                "observation": None,
                "error": f"Invalid edit_draft arguments: {err}",
                "duration": round(monotonic() - started, 3),
            }
        )
        return False

    if not ops:
        return False
    outcome = draft.apply(ops)
    ctx.trace.append(
        {
            "agent": ctx.agent_name,
            "tool": "edit_draft",
            "step": step,
            "arguments": {"operations": ops},
            "observation": outcome,
            "error": None if outcome["applied"] > 0 else "; ".join(outcome["errors"]) or "No edits applied.",
            "duration": round(monotonic() - started, 3),
        }
    )
    return int(outcome.get("applied") or 0) > 0
