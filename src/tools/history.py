"""Typed conversation history tools wrapping ConversationArchive."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from pydantic import Field

from src.tools.base import BaseTool, ToolArguments, ToolKind

if TYPE_CHECKING:
    from src.runtime.context import AgentRunContext


class SearchHistoryArgs(ToolArguments):
    """Arguments for search_history."""

    query: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=5, ge=1, le=10)
    offset: int = Field(default=0, ge=0)


class ListHistoryArgs(ToolArguments):
    """Arguments for list_history."""

    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=40)


class ReadHistoryArgs(ToolArguments):
    """Arguments for read_history."""

    message_id: str = Field(min_length=1, max_length=200)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=4000, ge=1, le=8000)


class SearchHistoryTool(BaseTool[SearchHistoryArgs]):
    """Search saved messages and specialist answers in a worker thread."""

    name = "search_history"
    description = (
        "Search only the saved conversation snapshot, including saved specialist "
        "answers, for a substring. Matching ignores case and Vietnamese diacritics. "
        "Results are newest first and contain bounded excerpts; use next_offset "
        "to continue."
    )
    kind = ToolKind.HISTORY
    args_model = SearchHistoryArgs

    def __init__(self, archive: Any) -> None:
        self._archive = archive

    async def execute(self, args: SearchHistoryArgs, ctx: AgentRunContext) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._archive.search,
            args.query,
            args.limit,
            args.offset,
        )


class ListHistoryTool(BaseTool[ListHistoryArgs]):
    """List saved conversation messages oldest first."""

    name = "list_history"
    description = (
        "List saved conversation messages oldest first, with id, role, status, "
        "first line, and the ids of saved specialist answers. Use next_offset to "
        "continue."
    )
    kind = ToolKind.HISTORY
    args_model = ListHistoryArgs

    def __init__(self, archive: Any) -> None:
        self._archive = archive

    async def execute(self, args: ListHistoryArgs, ctx: AgentRunContext) -> dict[str, Any]:
        return self._archive.list_messages(args.offset, args.limit)


class ReadHistoryTool(BaseTool[ReadHistoryArgs]):
    """Read one saved conversation message or specialist answer by ID."""

    name = "read_history"
    description = (
        "Read the original text of one saved conversation message or specialist "
        "answer (answer ids look like message_id:tool_id). Content is paged "
        "by character offset; use next_offset until it is null. Error and interrupted "
        "messages remain explicitly marked by status."
    )
    kind = ToolKind.HISTORY
    args_model = ReadHistoryArgs

    def __init__(self, archive: Any) -> None:
        self._archive = archive

    async def execute(self, args: ReadHistoryArgs, ctx: AgentRunContext) -> dict[str, Any]:
        return self._archive.read(args.message_id, args.offset, args.limit)


def build_history_tools(archive: Any) -> list[BaseTool[Any]]:
    """Build typed conversation history tools over a ConversationArchive instance."""
    if archive is None:
        return []
    return [
        SearchHistoryTool(archive),
        ListHistoryTool(archive),
        ReadHistoryTool(archive),
    ]
