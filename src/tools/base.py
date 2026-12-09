"""Typed tool base classes, Pydantic schema generation, and safe invocation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from time import monotonic
from typing import TYPE_CHECKING, Any

import httpx
import psycopg
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic.json_schema import GenerateJsonSchema

if TYPE_CHECKING:
    from src.runtime.context import AgentRunContext


class ToolKind(str, Enum):
    """Governance classification controlling evidence recording and observation handling."""

    EVIDENCE_READ = "evidence_read"
    INDEX_ONLY = "index_only"
    DELEGATION = "delegation"
    PROPOSAL = "proposal"
    HISTORY = "history"
    TASK_CONTROL = "task_control"
    PAGING = "paging"


class ToolSchema(GenerateJsonSchema):
    """JSON schema generator preserving $defs and descriptions while omitting titles."""

    def field_title_should_be_set(self, schema) -> bool:
        return False

    def sort(self, value, parent_key=None):
        return value

    def nullable_schema(self, schema):
        return self.generate_inner(schema["schema"])

    def default_schema(self, schema):
        return self.generate_inner(schema["schema"])

    def literal_schema(self, schema):
        generated = super().literal_schema(schema)
        literal_type = generated.pop("type", None)
        return {"type": literal_type, **generated} if literal_type is not None else generated

    def model_schema(self, schema):
        generated = super().model_schema(schema)
        order = ("$defs", "type", "description", "properties", "required", "additionalProperties")
        return {key: generated[key] for key in order if key in generated}


class ToolArguments(BaseModel):
    """Strict, closed tool arguments: no coercion and no unknown keys."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


def tool_parameters_schema(model: type[ToolArguments]) -> dict[str, Any]:
    """Generate a JSON schema dict from a ToolArguments subclass."""
    return model.model_json_schema(schema_generator=ToolSchema)


@dataclass(frozen=True)
class ToolOutcome:
    """Normalized result of invoking one tool."""

    ok: bool
    data: Any = None
    error: str | None = None
    duration_seconds: float = 0.0


class BaseTool[ArgsT: ToolArguments](ABC):
    """Abstract typed tool with Pydantic argument checking and governance classification."""

    name: str
    description: str
    kind: ToolKind
    args_model: type[ArgsT]
    observation_limit: float | None = None

    def json_schema(self) -> dict[str, Any]:
        """Return a fresh deep-copied OpenAI/OpenRouter tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": deepcopy(tool_parameters_schema(self.args_model)),
            },
        }

    def parse_args(self, raw: dict[str, Any]) -> ArgsT:
        """Validate raw JSON arguments strictly against args_model."""
        if not isinstance(raw, dict):
            raise TypeError(f"Tool arguments for {self.name} must be a JSON object.")
        try:
            return self.args_model.model_validate(raw)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'input'}: {err['msg']}"
                for err in exc.errors()
            )
            raise ValueError(f"Invalid arguments for {self.name}: {details}") from None

    @abstractmethod
    async def execute(self, args: ArgsT, ctx: AgentRunContext) -> Any:
        """Execute the validated tool call within ctx."""


class FunctionTool[ArgsT: ToolArguments](BaseTool[ArgsT]):
    """Concrete BaseTool delegating execution to an async callable."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        kind: ToolKind,
        args_model: type[ArgsT],
        handler: Callable[[ArgsT, AgentRunContext], Awaitable[Any]],
        observation_limit: float | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.kind = kind
        self.args_model = args_model
        self._handler = handler
        self.observation_limit = observation_limit

    async def execute(self, args: ArgsT, ctx: AgentRunContext) -> Any:
        return await self._handler(args, ctx)


async def invoke_tool(
    tool: BaseTool[Any],
    raw_args: dict[str, Any],
    ctx: AgentRunContext,
    *,
    extra_recoverable: tuple[type[Exception], ...] = (),
) -> ToolOutcome:
    """Validate arguments, invoke tool.execute, and convert recoverable failures to errors."""
    started = monotonic()
    try:
        parsed = tool.parse_args(raw_args)
        data = await tool.execute(parsed, ctx)
        return ToolOutcome(ok=True, data=data, duration_seconds=monotonic() - started)
    except (
        TypeError,
        ValueError,
        ValidationError,
        httpx.HTTPError,
        psycopg.Error,
        *extra_recoverable,
    ) as exc:
        return ToolOutcome(
            ok=False,
            error=str(exc) or type(exc).__name__,
            duration_seconds=monotonic() - started,
        )
