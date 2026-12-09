"""Per-agent paging tool for reading truncated tool observations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import Field

from src.tools.base import BaseTool, ToolArguments, ToolKind

if TYPE_CHECKING:
    from src.runtime.context import AgentRunContext

READ_TOOL_RESULT = "read_tool_result"
RESULT_PAGE_LIMIT = 8_000


class ReadToolResultArgs(ToolArguments):
    """Arguments for paging through an oversized observation stored in ObservationStore."""

    result_id: str = Field(min_length=1)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=RESULT_PAGE_LIMIT, ge=1, le=RESULT_PAGE_LIMIT)


class ReadToolResultTool(BaseTool[ReadToolResultArgs]):
    """Reads slices of truncated observations belonging only to the current agent."""

    name = READ_TOOL_RESULT
    description = (
        "Read more of a tool result that was cut to fit model input. The content is "
        "serialized JSON text paged by character offset; use next_offset until it is null."
    )
    kind = ToolKind.PAGING
    args_model = ReadToolResultArgs

    async def execute(self, args: ReadToolResultArgs, ctx: AgentRunContext) -> dict[str, Any]:
        return ctx.observations.read_page(args.result_id, offset=args.offset, limit=args.limit)
