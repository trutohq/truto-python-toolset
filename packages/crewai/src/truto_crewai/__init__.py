"""CrewAI tools for Truto's unified APIs."""

from __future__ import annotations

import json
import keyword
from collections.abc import Sequence
from importlib.metadata import version as _version
from typing import Any, Optional

from crewai.tools import BaseTool
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    create_model,
)
from truto_agent_core import (
    UNIFIED_TOOL_NAMES,
    UnifiedTool,
    aload_unified_tools,
    load_unified_tools,
)

__version__ = _version("truto-crewai")
_CLIENT = {"client_name": "truto-crewai", "client_version": __version__}

_JSON_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "object": dict[str, Any],
    "array": list[Any],
}


class TrutoUnifiedTool(BaseTool):
    """A Truto unified API tool, pinned to one connected account."""

    _definition: UnifiedTool = PrivateAttr()
    _fields: dict[str, str] = PrivateAttr()

    def _run(self, **kwargs: Any) -> str:
        args = self._arguments(kwargs)
        return args if isinstance(args, str) else self._definition.run(args)

    async def _arun(self, **kwargs: Any) -> str:
        args = self._arguments(kwargs)
        return args if isinstance(args, str) else await self._definition.arun(args)

    def _arguments(self, kwargs: dict[str, Any]) -> dict[str, Any] | str:
        """The arguments to send, or the error to return as text.

        Validated here as well, since CrewAI before 1.10 passes the model's
        arguments through as sent. Fields not in the schema (the account among
        them) are dropped, and so are fields left out or None: CrewAI passes
        every field, and Truto refuses a null body.
        """
        try:
            validated = self.args_schema.model_validate(kwargs)
        except ValidationError as error:
            return _error_text(f"{self.name} arguments: {error}")
        return {
            self._fields.get(name, name): value
            for name, value in validated.model_dump(exclude_none=True).items()
        }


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
    return [_to_crewai(definition) for definition in definitions]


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
    return [_to_crewai(definition) for definition in definitions]


def _to_crewai(definition: UnifiedTool) -> BaseTool:
    model, fields = _args_model(definition)
    tool = TrutoUnifiedTool(
        name=definition.name,
        description=definition.description,
        args_schema=model,
    )
    tool._definition = definition
    tool._fields = fields
    return tool


def _args_model(definition: UnifiedTool) -> tuple[type[BaseModel], dict[str, str]]:
    """A pydantic model of the tool's top-level arguments, which CrewAI needs.

    Returns the model and a map from each renamed field back to its argument.
    """
    schema = definition.input_schema
    properties = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    fields: dict[str, Any] = {}
    renamed: dict[str, str] = {}
    for index, (key, spec) in enumerate(properties.items()):
        spec = spec if isinstance(spec, dict) else {}
        kind = (
            _JSON_TYPES.get(spec.get("type"), Any)
            if isinstance(spec.get("type"), str)
            else Any
        )
        name = key
        if (
            not key.isidentifier()
            or keyword.iskeyword(key)
            or key.startswith(("_", "model_"))
        ):
            name = f"argument_{index}"
            renamed[name] = key
        description = spec.get("description")
        if key in required:
            field = Field(..., alias=key, description=description)
        else:
            kind = Optional[kind]  # noqa: UP045 - kind is a runtime value
            field = Field(None, alias=key, description=description)
        fields[name] = (kind, field)
    model = create_model(
        f"{''.join(p.title() for p in definition.name.split('_'))}Arguments",
        __config__=ConfigDict(populate_by_name=True, extra="ignore"),
        **fields,
    )
    return model, renamed


def _error_text(message: str) -> str:
    # The shape the core gives its own errors, so the model reads one format.
    return json.dumps(
        {"error": "INVALID_ARGUMENTS", "message": message},
        ensure_ascii=False,
        separators=(",", ":"),
    )


__all__ = [
    "UNIFIED_TOOL_NAMES",
    "TrutoUnifiedTool",
    "aget_unified_tools",
    "get_unified_tools",
]
