"""LangChain tools for Truto's unified APIs."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import version as _version
from typing import Any

from langchain_core.tools import BaseTool
from pydantic import PrivateAttr
from truto_agent_core import (
    UNIFIED_TOOL_NAMES,
    UnifiedTool,
    aload_unified_tools,
    load_unified_tools,
)

__version__ = _version("langchain-truto")
# The User-Agent keeps the name `truto-langchain`, like the other Truto clients
# (`truto-<name>/<version>`), so the developer adoption dashboard counts it.
_CLIENT = {"client_name": "truto-langchain", "client_version": __version__}


class TrutoUnifiedTool(BaseTool):
    """A Truto unified API tool, pinned to one connected account.

    Its schema is the server's own, less the pinned arguments. Errors come
    back as text (the core never raises), so the agent loop keeps going and
    the model can read what went wrong.
    """

    _definition: UnifiedTool = PrivateAttr()

    # `self` is positional-only, so an argument the model names `self` lands
    # in kwargs (and is refused as unknown) instead of breaking the call.
    def _run(self, /, **kwargs: Any) -> str:
        return self._definition.run(kwargs)

    async def _arun(self, /, **kwargs: Any) -> str:
        return await self._definition.arun(kwargs)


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
    tool = TrutoUnifiedTool(
        name=definition.name,
        description=definition.description,
        args_schema=definition.input_schema,
    )
    tool._definition = definition
    return tool


__all__ = [
    "UNIFIED_TOOL_NAMES",
    "TrutoUnifiedTool",
    "aget_unified_tools",
    "get_unified_tools",
]
