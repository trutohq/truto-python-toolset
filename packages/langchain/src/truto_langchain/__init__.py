"""LangChain tools for Truto's unified APIs."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import version as _version
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from truto_agent_core import (
    UNIFIED_TOOL_NAMES,
    UnifiedTool,
    aload_unified_tools,
    load_unified_tools,
)

__version__ = _version("truto-langchain")
_CLIENT = {"client_name": "truto-langchain", "client_version": __version__}


def get_unified_tools(
    integrated_account_id: str,
    *,
    token: str,
    base_url: str | None = None,
    unified_model: str | None = None,
    tools: Sequence[str] | None = None,
) -> list[BaseTool]:
    """Tools for Truto's unified APIs on one connected account.

    List, get, create, update and delete records, and run custom methods, in
    Truto's unified shape. The same tools work for every app in a category
    (for example every CRM). Only the read tools (``list_unified_records`` and
    ``get_unified_record``) are given unless ``tools`` names the others.

    The account is pinned: the model never sees it and can't change it.

    Args:
        integrated_account_id: The connected account the tools act on.
        token: A Truto API token. The tools call Truto's Platform MCP server,
            so the token needs the ``platform:operate`` scope (API tokens
            have it).
        base_url: Truto's API, ``https://api.truto.one`` by default.
        unified_model: Pin the unified model (for example ``"crm"``), so the
            model only picks the resource.
        tools: Only these tools, by name (see ``UNIFIED_TOOL_NAMES``).
    """
    definitions = load_unified_tools(
        integrated_account_id,
        token=token,
        base_url=base_url,
        unified_model=unified_model,
        tools=tools,
        **_CLIENT,
    )
    return [_to_langchain(definition) for definition in definitions]


async def aget_unified_tools(
    integrated_account_id: str,
    *,
    token: str,
    base_url: str | None = None,
    unified_model: str | None = None,
    tools: Sequence[str] | None = None,
) -> list[BaseTool]:
    """``get_unified_tools``, without blocking the event loop."""
    definitions = await aload_unified_tools(
        integrated_account_id,
        token=token,
        base_url=base_url,
        unified_model=unified_model,
        tools=tools,
        **_CLIENT,
    )
    return [_to_langchain(definition) for definition in definitions]


def _to_langchain(definition: UnifiedTool) -> BaseTool:
    # Errors come back as text (run never raises), so the agent loop keeps
    # going and the model can read what went wrong.
    def run(**kwargs: Any) -> str:
        return definition.run(kwargs)

    async def arun(**kwargs: Any) -> str:
        return await definition.arun(kwargs)

    return StructuredTool(
        name=definition.name,
        description=definition.description,
        args_schema=definition.input_schema,
        func=run,
        coroutine=arun,
    )


__all__ = ["UNIFIED_TOOL_NAMES", "aget_unified_tools", "get_unified_tools"]
