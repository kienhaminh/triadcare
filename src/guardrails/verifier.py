"""Async grounding verifier checking cited Doctor claims against verbatim sources."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from time import monotonic
from typing import TYPE_CHECKING, Any

from src.guardrails.base import GuardDecision
from src.guardrails.citations import CitationCodec
from src.prompts import PromptLoader
from src.runtime.llm import LLMError, LLMGateway

if TYPE_CHECKING:
    from src.guardrails.evidence import EvidenceLedger

logger = logging.getLogger(__name__)


def _parse_verifier_json(raw: str) -> dict[str, Any]:
    """Parse a verifier JSON object from raw text or a fenced code block."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    try:
        payload = json.loads(text)
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise TypeError("Verifier output must be a JSON object.")
    return payload


def _format_defects(raw_defects: Any, max_defects: int) -> tuple[list[str], list[str]]:
    """Validate verifier defects and format issue keys and repair lines."""
    if not isinstance(raw_defects, list):
        raise TypeError("Verifier defects must be a list.")
    issues: list[str] = []
    lines: list[str] = []
    for item in raw_defects:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip()
        fix = str(item.get("fix") or "").strip()
        quote = str(item.get("quote") or "").strip()
        cited_id = str(item.get("cited_id") or "").strip()
        if not kind or not fix:
            continue
        issue = f"grounding_{kind}:{cited_id}" if cited_id else f"grounding_{kind}"
        if issue not in issues:
            issues.append(issue)
        cited_label = f" ({cited_id})" if cited_id else ""
        lines.append(f'- [{kind}]{cited_label}: "{quote}" -> {fix}')
        if len(lines) >= max_defects:
            break
    return issues, lines


class GroundingVerifierGuard:
    """Verify cited Doctor Agent claims against verbatim source records."""

    def __init__(
        self,
        *,
        llm: LLMGateway | None = None,
        codec: CitationCodec | None = None,
        model: str | None = None,
        max_defects: int = 6,
    ) -> None:
        self.llm = llm or LLMGateway()
        self.codec = codec or CitationCodec()
        self.model = model
        self.max_defects = max_defects

    async def check(
        self, answer: str, ledger: EvidenceLedger, *, agent_name: str
    ) -> GuardDecision:
        """Check cited Doctor claims against verbatim ledger and handback sources."""
        if agent_name != "Doctor Agent":
            return GuardDecision(passed=True)
        cited_refs = self.codec.extract(answer)
        if not cited_refs:
            return GuardDecision(passed=True)

        direct_sources = ledger.render_cited_sources(answer, self.codec).strip()
        missing_from_direct = [
            ref
            for ref in cited_refs
            if ref not in ledger.items and not ref.startswith("imaging:")
        ]
        handback_sources = ""
        if missing_from_direct or not direct_sources:
            handback_raw = getattr(ledger, "handback_sources_text", "")
            handback_sources = handback_raw.strip() if isinstance(handback_raw, str) else ""
        sections = [part for part in (direct_sources, handback_sources) if part]
        sources_text = "\n\n".join(sections)
        if not sources_text:
            return GuardDecision(passed=True)

        trace_entry: dict[str, Any] | None = None
        prompt = PromptLoader().load("grounding_verifier")
        user_text = f"Draft answer:\n{answer}\n\nCited sources:\n{sources_text}"
        issues: list[str] = []
        defect_lines: list[str] = []
        for attempt in range(2):
            trace_entry = None
            try:
                started = monotonic()
                response = await self.llm.complete(
                    [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_text},
                    ],
                    max_tokens=2048,
                    reasoning={
                        "effort": os.environ.get("VERIFIER_REASONING_EFFORT", "low").strip()
                        or "low"
                    },
                    model=self.model,
                )
                content = response.message.get("content")
                trace_entry = {
                    "agent": "Grounding Verifier",
                    "tool": "llm_request",
                    "purpose": "grounding_verifier",
                    "model": response.model,
                    "provider": response.provider,
                    "usage": response.usage,
                    "finish_reason": response.finish_reason,
                    "latency": round(monotonic() - started, 3),
                    "tool_calls": 0,
                    "text_length": len(content) if isinstance(content, str) else 0,
                }
                if not isinstance(content, str):
                    raise TypeError("Verifier response content must be text.")
                payload = _parse_verifier_json(content)
                passed = payload["passed"]
                if not isinstance(passed, bool):
                    raise TypeError("Verifier passed field must be a boolean.")
                if passed:
                    return GuardDecision(passed=True, trace_entries=(trace_entry,))
                issues, defect_lines = _format_defects(
                    payload.get("defects", []), self.max_defects
                )
                break
            except (LLMError, ValueError, TypeError, KeyError) as exc:
                if attempt == 0:
                    logger.warning(
                        "GroundingVerifierGuard attempt 1 failed (%s); retrying", exc
                    )
                    await asyncio.sleep(2.0)
                    continue
                logger.warning("GroundingVerifierGuard failed open: %s", exc)
                return GuardDecision(
                    passed=True,
                    trace_entries=(trace_entry,) if trace_entry is not None else (),
                )

        if not defect_lines:
            return GuardDecision(passed=True, trace_entries=(trace_entry,))

        repair_instruction = (
            "Your previous draft contains claims that do not match the cited sources:\n"
            + "\n".join(defect_lines)
            + "\nFix each cited ID, date, or speaker framing against the retrieved source records "
            "verbatim while keeping all supported clinical facts and answering the physician's "
            "question directly. Do not delete valid facts or turn supported observations into "
            "\"not established\"."
        )
        return GuardDecision(
            passed=False,
            issues=tuple(issues),
            repair_instruction=repair_instruction,
            trace_entries=(trace_entry,),
        )
