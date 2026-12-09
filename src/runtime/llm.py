"""Async OpenRouter gateway with unified retry, error classification, and SSE parsing."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import httpx

from src.infra.config import ConfigError
from src.infra.config.llm import DEFAULT_MODEL, LLMSettings, llm_settings
from src.infra.http_client import get_async_client
from src.runtime.types import LLMResponse, ReasoningEvent, TextDeltaEvent

API_URL = "https://openrouter.ai/api/v1/chat/completions"
SESSION_ID_LIMIT = 256
TRANSIENT_WAITS = (10, 30, 60)
PROVIDER_WITH_TOOL_CHOICE = {"require_parameters": True}
_READABLE_REASONING = frozenset({"reasoning.text", "reasoning.summary"})
_SESSION_ID: ContextVar[str | None] = ContextVar("harness_llm_session_id", default=None)

_CONTEXT_PHRASES = (
    "context length",
    "context_length_exceeded",
    "maximum context",
    "prompt is too long",
    "exceeds the maximum number of tokens",
    "too many tokens",
)


class LLMError(RuntimeError):
    """A configuration, transport, or provider response error."""


class LLMContextError(LLMError):
    """The provider rejected the request because it exceeds the model's context window."""

    def __init__(self, message: str, code: str = "context_limit_exceeded") -> None:
        super().__init__(message)
        self.code = code


class LLMTransientError(LLMError):
    """A transient failure (408/429/5xx, timeout, network error) safe to retry."""


class LLMEmptyAnswer(LLMError):
    """A response with neither text nor tool calls; caller may ask once more."""

    def __init__(self, message: str, *, usage: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class LLMOutputLimit(LLMError):
    """A response that reached its output token limit before completion."""

    def __init__(
        self, response: dict[str, Any], max_tokens: int, *, has_tool_calls: bool = False
    ) -> None:
        self.response = response
        self.max_tokens = max_tokens
        self.has_tool_calls = has_tool_calls
        super().__init__("OpenRouter reached the output token limit before completing the answer.")


@contextmanager
def session(session_id: str) -> Iterator[None]:
    """Group OpenRouter requests made in this block under one session_id."""
    token = _SESSION_ID.set(session_id)
    try:
        yield
    finally:
        _SESSION_ID.reset(token)


def load_settings() -> LLMSettings:
    """Return validated LLM settings, mapping ConfigError to LLMError."""
    try:
        return llm_settings()
    except ConfigError as error:
        raise LLMError(str(error)) from None


def _without_encrypted(message: dict[str, Any]) -> dict[str, Any]:
    """Strip encrypted reasoning blocks that must not be replayed."""
    details = message.get("reasoning_details")
    if not isinstance(details, list):
        return message
    readable = [
        detail
        for detail in details
        if isinstance(detail, dict) and detail.get("type") in _READABLE_REASONING
    ]
    kept = {key: value for key, value in message.items() if key != "reasoning_details"}
    if readable:
        kept["reasoning_details"] = readable
    return kept


class OpenRouterErrorClassifier:
    """Classifies HTTP rejections and HTTP-200 error payloads across upstream providers."""

    @staticmethod
    def extract_detail(data: object) -> tuple[str | None, int | str | None]:
        error = data.get("error") if isinstance(data, dict) else None
        if not isinstance(error, dict):
            return None, None
        parts: list[str] = []
        message = error.get("message")
        if isinstance(message, str) and message.strip():
            parts.append(message.strip())
        metadata = error.get("metadata")
        if isinstance(metadata, dict):
            raw = metadata.get("raw")
            if isinstance(raw, str) and raw.strip() and raw.strip() not in parts:
                parts.append(raw.strip())
        code = error.get("code")
        return (" | ".join(parts) if parts else None), code

    @classmethod
    def is_context_limit(cls, status: int | None, detail: str | None, code: Any) -> bool:
        if status == 413:
            return True
        if str(code) == "context_length_exceeded":
            return True
        if detail:
            lowered = detail.lower()
            if any(phrase in lowered for phrase in _CONTEXT_PHRASES):
                return True
        return False

    @classmethod
    def from_http_status(cls, exc: httpx.HTTPStatusError) -> LLMError:
        status = exc.response.status_code
        detail: str | None = None
        code: Any = None
        try:
            detail, code = cls.extract_detail(json.loads(exc.response.content))
        except (ValueError, httpx.StreamError):
            pass
        if cls.is_context_limit(status, detail, code):
            return LLMContextError(detail or f"OpenRouter returned HTTP {status}.")
        if status in (408, 429) or status >= 500:
            return LLMTransientError(
                f"OpenRouter returned HTTP {status}" + (f": {detail}" if detail else ".")
            )
        return LLMError(
            f"OpenRouter returned HTTP {status}" + (f": {detail}" if detail else ".")
        )

    @classmethod
    def from_error_payload(cls, data: dict[str, Any]) -> LLMError:
        detail, code = cls.extract_detail(data)
        status_code = code if isinstance(code, int) else None
        if cls.is_context_limit(status_code, detail, code):
            return LLMContextError(detail or "Context limit exceeded.")
        if status_code in (401, 402, 403):
            return LLMError(f"OpenRouter failed: {detail or f'HTTP {status_code}'}.")
        return LLMTransientError(f"OpenRouter failed: {detail or 'provider error'}.")


class ToolCallDeltaAssembler:
    """Assembles streaming OpenAI/OpenRouter tool_call delta chunks safely across providers."""

    def __init__(self) -> None:
        self._parts: dict[int, dict[str, Any]] = {}
        self.saw_delta = False

    def __bool__(self) -> bool:
        return bool(self._parts)

    def feed(self, updates: Any) -> None:
        if not isinstance(updates, list):
            raise TypeError("tool_calls delta must be a list.")
        self.saw_delta = self.saw_delta or bool(updates)
        for update in updates:
            if not isinstance(update, dict):
                raise TypeError("tool_call delta item must be an object.")
            index = update.get("index")
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ValueError("tool_call delta index must be a non-negative integer.")
            partial = self._parts.setdefault(
                index,
                {"id": "", "type": None, "name": "", "arguments": "", "has_arguments": False},
            )
            call_id = update.get("id")
            if call_id is not None:
                if not isinstance(call_id, str):
                    raise ValueError("tool_call id must be a string.")
                if call_id and call_id != partial["id"]:
                    partial["id"] += call_id
            call_type = update.get("type")
            if call_type is not None and call_type != "":
                if call_type != "function":
                    raise ValueError("tool_call type must be 'function'.")
                partial["type"] = call_type
            function = update.get("function")
            if function is not None:
                if not isinstance(function, dict):
                    raise TypeError("tool_call function must be an object.")
                name = function.get("name")
                if name is not None:
                    if not isinstance(name, str):
                        raise ValueError("tool_call function.name must be a string.")
                    if name and name != partial["name"]:
                        partial["name"] += name
                arguments = function.get("arguments")
                if arguments is not None:
                    if not isinstance(arguments, str):
                        raise ValueError("tool_call function.arguments must be a string.")
                    partial["arguments"] += arguments
                    partial["has_arguments"] = True

    def snapshot_partial(self) -> list[dict[str, Any]]:
        """Return raw assembled tool calls (for truncated output-limit diagnostics)."""
        return [
            {
                "id": partial["id"],
                "type": partial["type"] or "function",
                "function": {
                    "name": partial["name"],
                    "arguments": partial["arguments"],
                },
            }
            for _, partial in sorted(self._parts.items())
        ]

    def finalize(self) -> list[dict[str, Any]]:
        """Validate and return completed tool calls in index order."""
        finalized: list[dict[str, Any]] = []
        ids: set[str] = set()
        for index in sorted(self._parts):
            partial = self._parts[index]
            call_id = partial["id"]
            name = partial["name"]
            call_type = partial["type"] or "function"
            if not call_id.strip() or call_id in ids or call_type != "function" or not name.strip():
                raise ValueError("Incomplete tool_call delta.")
            ids.add(call_id)
            arguments = partial["arguments"] if partial["has_arguments"] else "{}"
            finalized.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
        return finalized


def _same_reasoning_detail(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if "index" in left and "index" in right:
        return left["index"] == right["index"] and (
            left.get("type") is None
            or right.get("type") is None
            or left.get("type") == right.get("type")
        )
    return left.get("id") is not None and left.get("id") == right.get("id")


def _merge_reasoning_details(details: list[dict[str, Any]], updates: list[Any]) -> None:
    for update in updates:
        if not isinstance(update, dict):
            raise TypeError("reasoning_details update must be an object.")
        existing = next(
            (detail for detail in details if _same_reasoning_detail(detail, update)),
            None,
        )
        if existing is None:
            details.append(dict(update))
            continue
        for key, value in update.items():
            if value is None and existing.get(key) is not None:
                continue
            previous = existing.get(key)
            if key in {"text", "summary"} and isinstance(previous, str) and isinstance(value, str):
                existing[key] = previous + value
            else:
                existing[key] = value


def _validate_tool_calls(message: dict[str, Any]) -> bool:
    if "tool_calls" not in message:
        return False
    tool_calls = message["tool_calls"]
    if tool_calls is None or tool_calls == []:
        return False
    if not isinstance(tool_calls, list):
        raise TypeError("tool_calls must be a list.")
    ids: set[str] = set()
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            raise TypeError("tool_call must be an object.")
        call_id = tool_call.get("id")
        if not isinstance(call_id, str) or not call_id.strip() or call_id in ids:
            raise ValueError("Invalid or duplicate tool_call id.")
        ids.add(call_id)
        if tool_call.get("type") != "function":
            raise ValueError("Invalid tool_call type.")
        function = tool_call.get("function")
        if not isinstance(function, dict):
            raise TypeError("tool_call function must be an object.")
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, str):
            raise ValueError("Invalid tool_call function name or arguments.")
    return True


def _empty_answer_message(finish_reason: str | None) -> str:
    return (
        f"OpenRouter returned no valid text answer (finish_reason: {finish_reason}). "
        "Check the model and output token limit."
    )


class LLMGateway:
    """Async OpenRouter gateway with shared transient retry and unified error handling."""

    def __init__(self, *, api_url: str = API_URL) -> None:
        self._api_url = api_url

    @staticmethod
    def _build_request(
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        reasoning: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> tuple[str, float, float, dict[str, Any]]:
        config = load_settings()
        if not config.api_key:
            raise LLMError("Set OPENROUTER_API_KEY in .env.")
        if max_tokens is not None and max_tokens <= 0:
            raise LLMError("max_tokens must be positive.")
        payload: dict[str, Any] = {
            "model": model or config.model,
            "messages": messages,
            "max_tokens": max_tokens if max_tokens is not None else config.max_output_tokens,
            "reasoning": (
                reasoning if reasoning is not None else {"effort": config.reasoning_effort}
            ),
        }
        if config.temperature is not None:
            payload["temperature"] = config.temperature
        session_id = _SESSION_ID.get() or config.session_id
        if session_id:
            payload["session_id"] = session_id[:SESSION_ID_LIMIT]
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
            payload["provider"] = dict(PROVIDER_WITH_TOOL_CHOICE)
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return config.api_key, config.timeout_seconds, config.deadline_seconds, payload

    @staticmethod
    def _check_deadline(deadline: float) -> None:
        if time.monotonic() > deadline:
            raise LLMTransientError("OpenRouter did not complete within the request deadline.")

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        reasoning: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a non-streaming request with async transient retries."""
        for wait in (*TRANSIENT_WAITS, None):
            try:
                return await self._complete_once(
                    messages,
                    model=model,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_tokens=max_tokens,
                    reasoning=reasoning,
                )
            except LLMTransientError:
                if wait is None:
                    raise
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    async def _complete_once(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
        max_tokens: int | None,
        reasoning: dict[str, Any] | None,
    ) -> LLMResponse:
        settings = load_settings()
        if settings.transport == "chatgpt":
            from src.runtime.chatgpt import complete_chatgpt

            return await complete_chatgpt(
                messages, model=(model or settings.model).removeprefix("openai/"), tools=tools, tool_choice=tool_choice,
                reasoning=reasoning, settings=settings,
                max_tokens=max_tokens if max_tokens is not None else settings.max_output_tokens,
            )
        key, timeout, deadline_seconds, payload = self._build_request(
            messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            reasoning=reasoning,
            stream=False,
        )
        deadline = time.monotonic() + deadline_seconds
        client = get_async_client("openrouter", timeout=timeout)
        try:
            async with client.stream(
                "POST",
                self._api_url,
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
            ) as response:
                if response.is_error:
                    await response.aread()
                response.raise_for_status()
                body = bytearray()
                async for part in response.aiter_bytes():
                    self._check_deadline(deadline)
                    body += part
        except httpx.HTTPStatusError as exc:
            raise OpenRouterErrorClassifier.from_http_status(exc) from None
        except httpx.TimeoutException:
            raise LLMTransientError("The OpenRouter request timed out.") from None
        except httpx.RequestError as exc:
            raise LLMTransientError(f"Cannot reach OpenRouter: {type(exc).__name__}.") from None

        try:
            data = json.loads(body)
        except ValueError as exc:
            raise LLMError(f"OpenRouter returned invalid JSON: {exc}.") from None

        if isinstance(data, dict) and data.get("error"):
            raise OpenRouterErrorClassifier.from_error_payload(data)

        try:
            choice = data["choices"][0]
            if not isinstance(choice, dict):
                raise TypeError("the choice is not an object")
            finish_reason = choice.get("finish_reason")
            if not isinstance(finish_reason, str) or not finish_reason.strip():
                raise ValueError("no finish_reason")
            if finish_reason == "error":
                raise OpenRouterErrorClassifier.from_error_payload(data)
            if finish_reason == "length":
                message = choice.get("message")
                cleaned = _without_encrypted(message) if isinstance(message, dict) else message
                raise LLMOutputLimit(
                    {
                        "message": cleaned,
                        "model": data.get("model") or payload["model"],
                        "usage": data.get("usage"),
                        "finish_reason": finish_reason,
                    },
                    payload["max_tokens"],
                    has_tool_calls=bool(cleaned.get("tool_calls"))
                    if isinstance(cleaned, dict)
                    else False,
                )
            message = choice["message"]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ValueError("the message is not an assistant message")
            content = message.get("content")
            if "content" not in message or (content is not None and not isinstance(content, str)):
                raise ValueError("the content is not text")
            has_tool_calls = _validate_tool_calls(message)
            if has_tool_calls and finish_reason != "tool_calls":
                raise ValueError(f"tool calls with finish_reason {finish_reason}")
            if finish_reason == "tool_calls" and not has_tool_calls:
                raise ValueError("finish_reason tool_calls without tool calls")
            if not has_tool_calls and (content is None or not content.strip()):
                raw_usage = data.get("usage")
                raise LLMEmptyAnswer(
                    _empty_answer_message(finish_reason),
                    usage=raw_usage if isinstance(raw_usage, dict) else None,
                )
            return LLMResponse(
                message=_without_encrypted(message),
                model=str(data.get("model") or payload["model"]),
                provider=data.get("provider"),
                usage=data.get("usage"),
                finish_reason=finish_reason,
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                f"OpenRouter returned an invalid response: {exc or type(exc).__name__}."
            ) from None

    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        reasoning: dict[str, Any] | None = None,
    ) -> AsyncIterator[ReasoningEvent | TextDeltaEvent | LLMResponse]:
        """Yield reasoning/content deltas and final LLMResponse, retrying pre-output transients."""
        if load_settings().transport == "chatgpt":
            result = await self.complete(
                messages, tools=tools, tool_choice=tool_choice,
                max_tokens=max_tokens, reasoning=reasoning,
            )
            if result.message.get("content"):
                yield TextDeltaEvent(text=result.message["content"])
            yield result
            return
        for wait in (*TRANSIENT_WAITS, None):
            yielded_output = False
            try:
                async for item in self._stream_once(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_tokens=max_tokens,
                    reasoning=reasoning,
                ):
                    if isinstance(item, TextDeltaEvent):
                        yielded_output = True
                    yield item
                return
            except LLMTransientError:
                if yielded_output or wait is None:
                    raise
                await asyncio.sleep(wait)

    async def _stream_once(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
        max_tokens: int | None,
        reasoning: dict[str, Any] | None,
    ) -> AsyncIterator[ReasoningEvent | TextDeltaEvent | LLMResponse]:
        key, timeout, deadline_seconds, payload = self._build_request(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            reasoning=reasoning,
            stream=True,
        )
        deadline = time.monotonic() + deadline_seconds
        client = get_async_client("openrouter", timeout=timeout)

        content_parts: list[str] = []
        has_content_string = False
        assembler = ToolCallDeltaAssembler()
        reasoning_fields: dict[str, str] = {}
        reasoning_details: list[dict[str, Any]] = []
        model: str = payload["model"]
        provider: str | None = None
        usage: dict[str, Any] | None = None
        finish_reason: str | None = None
        done = False

        def consume_event(event_data: str) -> tuple[str | None, bool]:
            nonlocal model, provider, usage, finish_reason, done, has_content_string
            if event_data == "[DONE]":
                done = True
                return None, False
            data = json.loads(event_data)
            if not isinstance(data, dict):
                raise TypeError("SSE event is not an object.")
            if data.get("error"):
                raise OpenRouterErrorClassifier.from_error_payload(data)
            if isinstance(data.get("model"), str) and data["model"]:
                model = data["model"]
            if data.get("provider") is not None:
                provider = data["provider"]
            if isinstance(data.get("usage"), dict):
                usage = data["usage"]

            choices = data.get("choices")
            if choices is None and "usage" in data:
                choices = []
            if not isinstance(choices, list):
                raise TypeError("SSE choices must be a list.")
            if not choices:
                return None, False
            choice = choices[0]
            if not isinstance(choice, dict):
                raise TypeError("SSE choice must be an object.")
            new_finish = choice.get("finish_reason")
            if new_finish is not None:
                if not isinstance(new_finish, str):
                    raise ValueError("finish_reason must be a string.")
                if new_finish == "error":
                    raise OpenRouterErrorClassifier.from_error_payload(data)
                finish_reason = new_finish
            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                raise TypeError("SSE delta must be an object.")
            chunk_content = delta.get("content")
            if chunk_content is not None and not isinstance(chunk_content, str):
                raise ValueError("SSE delta.content must be a string.")
            if isinstance(chunk_content, str):
                has_content_string = True
            if delta.get("tool_calls") is not None:
                assembler.feed(delta["tool_calls"])

            has_reasoning = False
            for field in ("reasoning", "reasoning_content"):
                part = delta.get(field)
                if part is not None:
                    if not isinstance(part, str):
                        raise ValueError("SSE reasoning field must be a string.")
                    reasoning_fields[field] = reasoning_fields.get(field, "") + part
                    has_reasoning = has_reasoning or bool(part)
            details = delta.get("reasoning_details")
            if details is not None:
                if not isinstance(details, list):
                    raise TypeError("SSE reasoning_details must be a list.")
                _merge_reasoning_details(reasoning_details, details)
                has_reasoning = has_reasoning or bool(details)
            return chunk_content, has_reasoning

        try:
            async with client.stream(
                "POST",
                self._api_url,
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
            ) as response:
                if response.is_error:
                    await response.aread()
                response.raise_for_status()
                data_lines: list[str] = []

                def flush_lines() -> tuple[str | None, bool]:
                    nonlocal data_lines
                    if not data_lines:
                        return None, False
                    raw = "\n".join(data_lines)
                    data_lines = []
                    return consume_event(raw)

                async for line in response.aiter_lines():
                    self._check_deadline(deadline)
                    if line.startswith(":"):
                        continue
                    if line == "":
                        chunk_content, has_reasoning = flush_lines()
                        if has_reasoning:
                            yield ReasoningEvent()
                        if chunk_content:
                            content_parts.append(chunk_content)
                            yield TextDeltaEvent(text=chunk_content)
                        if done:
                            break
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].removeprefix(" "))

                if data_lines and not done:
                    chunk_content, has_reasoning = flush_lines()
                    if has_reasoning:
                        yield ReasoningEvent()
                    if chunk_content:
                        content_parts.append(chunk_content)
                        yield TextDeltaEvent(text=chunk_content)
        except httpx.HTTPStatusError as exc:
            raise OpenRouterErrorClassifier.from_http_status(exc) from None
        except httpx.TimeoutException:
            raise LLMTransientError("The OpenRouter request timed out.") from None
        except httpx.RequestError as exc:
            raise LLMTransientError(f"Cannot reach OpenRouter: {type(exc).__name__}.") from None
        except (ValueError, TypeError, KeyError, IndexError):
            raise LLMError("OpenRouter returned an invalid streaming response.") from None

        if finish_reason == "length":
            truncated_message: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content_parts) if has_content_string else None,
            }
            if assembler:
                truncated_message["tool_calls"] = assembler.snapshot_partial()
            elif assembler.saw_delta:
                truncated_message["tool_calls"] = []
            raise LLMOutputLimit(
                {
                    "message": truncated_message,
                    "model": model,
                    "usage": usage,
                    "finish_reason": finish_reason,
                },
                payload["max_tokens"],
                has_tool_calls=bool(assembler) or assembler.saw_delta,
            )

        if not done or finish_reason is None:
            raise LLMError("OpenRouter ended the stream before the answer was complete.")
        try:
            tool_calls = assembler.finalize()
        except (ValueError, TypeError, KeyError):
            raise LLMError("OpenRouter returned an invalid streaming response.") from None
        if tool_calls and finish_reason != "tool_calls":
            raise LLMError("OpenRouter returned an invalid streaming response.")
        if finish_reason == "tool_calls" and not tool_calls:
            raise LLMError("OpenRouter returned an invalid streaming response.")

        content = "".join(content_parts)
        if not content.strip() and not tool_calls:
            raise LLMEmptyAnswer(_empty_answer_message(finish_reason), usage=usage)

        message: dict[str, Any] = {
            "role": "assistant",
            "content": content if has_content_string else None,
            **reasoning_fields,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        if reasoning_details:
            message["reasoning_details"] = reasoning_details
        yield LLMResponse(
            message=_without_encrypted(message),
            model=model,
            provider=provider,
            usage=usage,
            finish_reason=finish_reason,
        )


__all__ = [
    "DEFAULT_MODEL",
    "LLMContextError",
    "LLMEmptyAnswer",
    "LLMError",
    "LLMGateway",
    "LLMOutputLimit",
    "LLMTransientError",
    "OpenRouterErrorClassifier",
    "ToolCallDeltaAssembler",
    "session",
]
