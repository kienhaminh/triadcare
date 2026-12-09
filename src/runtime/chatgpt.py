"""ChatGPT plan inference through the public Responses API."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx

from src.infra.config.llm import LLMSettings
from src.infra.http_client import get_async_client
from src.integrations.chatgpt_auth import access_token
from src.runtime.llm import LLMEmptyAnswer, LLMError, LLMTransientError
from src.runtime.types import LLMResponse

_log = logging.getLogger(__name__)
_API_URL = "https://api.openai.com/v1/responses"
_NAMESPACE = "functions"


def _input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": content if isinstance(content, str) else json.dumps(content),
                }
            )
        elif role == "assistant" and message.get("tool_calls"):
            native = message.get("_chatgpt_output")
            if isinstance(native, list):
                calls = {call["id"]: call for call in message["tool_calls"]}
                for original in native:
                    if original.get("type") == "reasoning":
                        continue  # Match OpenRouter: never replay encrypted reasoning.
                    item = dict(original)
                    if item.get("type") == "function_call" and item.get("call_id") in calls:
                        item["arguments"] = calls[item["call_id"]]["function"]["arguments"]
                    items.append(item)
            else:
                if content:
                    items.append({"role": "assistant", "content": content})
                for call in message["tool_calls"]:
                    function = call["function"]
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": call["id"],
                            "namespace": _NAMESPACE,
                            "name": function["name"],
                            "arguments": function["arguments"],
                        }
                    )
        elif role in {"system", "developer", "user", "assistant"}:
            if not isinstance(content, str):
                raise LLMError("ChatGPT requires text conversation messages.")
            items.append({"role": "developer" if role == "system" else role, "content": content})
        else:
            raise LLMError(f"ChatGPT cannot replay message role {role!r}.")
    return items


def _tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    functions = []
    for tool in tools:
        function = tool.get("function")
        if tool.get("type") != "function" or not isinstance(function, dict):
            raise LLMError("ChatGPT supports only function tools in this runtime.")
        functions.append(
            {
                "type": "function",
                "name": function["name"],
                "description": function.get("description", ""),
                "parameters": function.get("parameters", {"type": "object"}),
                "strict": False,
            }
        )
    return [
        {
            "type": "namespace",
            "name": _NAMESPACE,
            "description": "Functions provided by the application.",
            "tools": functions,
        }
    ]


def _result(response: dict[str, Any], model: str) -> LLMResponse:
    output = response.get("output")
    if not isinstance(output, list):
        raise LLMError("ChatGPT returned an invalid output.")
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for item in output:
        if not isinstance(item, dict):
            raise LLMError("ChatGPT returned an invalid output item.")
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "refusal":
                    texts.append(part.get("refusal", ""))
        elif item.get("type") == "function_call":
            if item.get("namespace") not in (None, _NAMESPACE):
                raise LLMError("ChatGPT returned a call from an unknown namespace.")
            call_id, name, arguments = item.get("call_id"), item.get("name"), item.get("arguments")
            if not all(isinstance(value, str) and value for value in (call_id, name, arguments)):
                raise LLMError("ChatGPT returned an invalid function call.")
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
        elif item.get("type") != "reasoning":
            raise LLMError("ChatGPT returned an unsupported output item.")
    content = "".join(texts)
    raw_usage = response.get("usage")
    usage = None
    if isinstance(raw_usage, dict):
        usage = {}
        for source, target in (
            ("input_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
        ):
            if isinstance(raw_usage.get(source), int):
                usage[target] = raw_usage[source]
        details = raw_usage.get("input_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
            usage["prompt_tokens_details"] = {"cached_tokens": details["cached_tokens"]}
    if not calls and not content.strip():
        raise LLMEmptyAnswer("ChatGPT returned an empty answer.", usage=usage)
    message: dict[str, Any] = {"role": "assistant", "content": content or None}
    if calls:
        message["tool_calls"] = calls
        message["_chatgpt_output"] = output
    return LLMResponse(
        message=message,
        model=response.get("model") or model,
        provider="openai-chatgpt",
        usage=usage,
        finish_reason="tool_calls" if calls else "stop",
    )


async def complete_chatgpt(
    messages: list[dict[str, Any]],
    *,
    model: str,
    tools: list[dict[str, Any]] | None,
    tool_choice: str | None,
    reasoning: dict[str, Any] | None,
    settings: LLMSettings,
    max_tokens: int | None = None,
) -> LLMResponse:
    """Complete one model response with the user's ChatGPT plan."""
    payload: dict[str, Any] = {
        "model": model,
        "input": _input(messages),
        "store": False,
        "stream": True,
    }
    if max_tokens is not None:
        payload["max_output_tokens"] = max_tokens
    if settings.service_tier:
        payload["service_tier"] = settings.service_tier
    if tools and tool_choice != "none":
        payload["tools"] = _tools(tools)
    if tool_choice is not None and tool_choice != "none":
        payload["tool_choice"] = tool_choice
    if reasoning is not None:
        payload["reasoning"] = reasoning
    elif settings.reasoning_effort:
        payload["reasoning"] = {"effort": settings.reasoning_effort}
    try:
        async with asyncio.timeout(settings.deadline_seconds):
            token = await asyncio.to_thread(access_token)
            client = get_async_client("chatgpt", timeout=settings.timeout_seconds)
            async with client.stream(
                "POST",
                _API_URL,
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
                timeout=settings.timeout_seconds,
            ) as stream:
                if stream.is_error:
                    await stream.aread()
                    try:
                        error = stream.json()
                    except ValueError:
                        error = {}
                    detail = error.get("error", error) if isinstance(error, dict) else {}
                    code = detail.get("code") or detail.get("message") or detail.get("detail")
                    request_id = stream.headers.get("x-request-id")
                    message = f"ChatGPT HTTP {stream.status_code}: {code or 'request failed'}"
                    if request_id:
                        message += f" (request ID: {request_id})"
                    _log.warning("ChatGPT HTTP %s: %s", stream.status_code, code)
                    if stream.status_code >= 500 or stream.status_code in (408, 429):
                        raise LLMTransientError(message)
                    raise LLMError(message)
                data: list[str] = []
                async for line in stream.aiter_lines():
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip())
                    elif not line and data:
                        raw = "\n".join(data)
                        data.clear()
                        if raw == "[DONE]":
                            continue
                        try:
                            event = json.loads(raw)
                        except ValueError as exc:
                            raise LLMError("ChatGPT returned invalid stream JSON.") from exc
                        kind = event.get("type")
                        if kind == "response.completed":
                            return _result(event["response"], model)
                        if kind in {"response.failed", "response.incomplete", "error"}:
                            error = (
                                event.get("response", {}).get("error") or event.get("error") or {}
                            )
                            raise LLMError(
                                f"ChatGPT response {kind}: {error.get('code', 'unknown')}."
                            )
                raise LLMTransientError("ChatGPT stream ended before completion.")
    except (TimeoutError, httpx.TimeoutException):
        raise LLMTransientError("ChatGPT request timed out.") from None
    except httpx.RequestError as exc:
        raise LLMTransientError(f"Cannot reach ChatGPT: {type(exc).__name__}.") from None
