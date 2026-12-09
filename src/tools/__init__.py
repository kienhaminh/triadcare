"""Typed tool contracts, domain tool builders, registry, and paging tool."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from src.tools.base import (
    BaseTool,
    FunctionTool,
    ToolArguments,
    ToolKind,
    ToolOutcome,
    ToolSchema,
    invoke_tool,
    tool_parameters_schema,
)
from src.tools.paging import ReadToolResultArgs, ReadToolResultTool
from src.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from src.tools.care import build_care_tools
    from src.tools.consultation import build_consultation_tools
    from src.tools.ehr import build_ehr_tools
    from src.tools.history import build_history_tools
    from src.tools.imaging import build_imaging_tools
    from src.tools.records import build_record_tools

_BUILDERS: dict[str, str] = {
    "build_care_tools": "src.tools.care",
    "build_consultation_tools": "src.tools.consultation",
    "build_ehr_tools": "src.tools.ehr",
    "build_history_tools": "src.tools.history",
    "build_imaging_tools": "src.tools.imaging",
    "build_record_tools": "src.tools.records",
}


def __getattr__(name: str) -> Any:
    module_name = _BUILDERS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    "BaseTool",
    "FunctionTool",
    "ReadToolResultArgs",
    "ReadToolResultTool",
    "ToolArguments",
    "ToolKind",
    "ToolOutcome",
    "ToolRegistry",
    "ToolSchema",
    "build_care_tools",
    "build_consultation_tools",
    "build_ehr_tools",
    "build_history_tools",
    "build_imaging_tools",
    "build_record_tools",
    "invoke_tool",
    "tool_parameters_schema",
]
