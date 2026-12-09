"""Immutable-copy tool registry for agent runtimes."""

from __future__ import annotations

from typing import Any

from src.tools.base import BaseTool


class ToolRegistry:
    """Ordered collection of BaseTool instances exposed to one agent."""

    def __init__(self, tools: dict[str, BaseTool[Any]] | None = None) -> None:
        self._tools: dict[str, BaseTool[Any]] = dict(tools or {})

    def register(self, tool: BaseTool[Any]) -> ToolRegistry:
        """Add or replace a tool in this registry."""
        self._tools[tool.name] = tool
        return self

    def get(self, name: str) -> BaseTool[Any] | None:
        return self._tools.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """Return deep-copied tool schemas in registration order."""
        return [tool.json_schema() for tool in self._tools.values()]

    def with_tool(self, tool: BaseTool[Any]) -> ToolRegistry:
        """Return a new registry containing all existing tools plus tool."""
        copy = ToolRegistry(self._tools)
        copy.register(tool)
        return copy

    def without(self, *names: str) -> ToolRegistry:
        """Return a new registry excluding the named tools."""
        excluded = set(names)
        return ToolRegistry({k: v for k, v in self._tools.items() if k not in excluded})

    def __contains__(self, name: str) -> bool:
        return name in self._tools
