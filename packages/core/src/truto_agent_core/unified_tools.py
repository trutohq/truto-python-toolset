"""The Platform MCP tools that call Truto's unified APIs.

Each takes the connected account, a unified model and a resource (for example
crm + contacts), so one set of tools works across every app in a category.
Each framework package turns these framework-neutral tools into its own type.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from .platform_mcp import PlatformMcpClient

UNIFIED_TOOL_NAMES: tuple[str, ...] = (
    "list_unified_records",
    "get_unified_record",
    "create_unified_record",
    "update_unified_record",
    "delete_unified_record",
    "run_unified_method",
)

# Without a ``tools`` option only the read tools are given, so an agent can't
# change data unless the caller asks for the write tools by name.
DEFAULT_TOOLS: tuple[str, ...] = ("list_unified_records", "get_unified_record")

# The account is set by the caller, never by the query: a query that names it
# in any form is refused, and a query is capped at 100 parameters.
MAX_QUERY_KEYS = 100
_ACCOUNT_KEY = re.compile(r"^\[?integrated_account_id(?:$|[\[\]])")
# Results past this are refused rather than cut off, as Platform MCP does.
MAX_RESULT_CHARS = 100_000


class UnifiedTool:
    """A unified API tool on one connected account.

    ``run`` and ``arun`` return the tool's result as text (JSON) and never
    raise for a bad argument, the app's API error or a failed request: those
    come back as text too, so the agent loop keeps going and the model can act
    on them.
    """

    def __init__(
        self,
        *,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        client: PlatformMcpClient,
        pinned: dict[str, str],
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self._client = client
        self._pinned = pinned

    def run(self, args: Any) -> str:
        checked = self._check(args)
        if isinstance(checked, str):
            return checked
        try:
            return self._result_text(self._client.call_tool(self.name, checked))
        except Exception as error:
            return self._failed(error)

    async def arun(self, args: Any) -> str:
        checked = self._check(args)
        if isinstance(checked, str):
            return checked
        try:
            return self._result_text(await self._client.acall_tool(self.name, checked))
        except Exception as error:
            return self._failed(error)

    def _check(self, args: Any) -> dict[str, Any] | str:
        """The arguments to send, with the pinned ones set, or the error text.

        Checked against the tool's schema, as LangChain.js and the other
        TypeScript frameworks do before a tool runs, so the model hears what
        was wrong without a request. A top-level null counts as left out.
        """
        if not isinstance(args, dict):
            return _error("INVALID_ARGUMENTS", "arguments must be an object")
        args = {key: value for key, value in args.items() if value is not None}
        properties = self.input_schema.get("properties") or {}
        if self.input_schema.get("additionalProperties") is False:
            unknown = [
                str(key)
                for key in args
                if key not in properties and key not in self._pinned
            ]
            if unknown:
                return _error(
                    "INVALID_ARGUMENTS", f"unknown arguments: {', '.join(unknown)}"
                )
        missing = [
            key for key in self.input_schema.get("required") or [] if key not in args
        ]
        if missing:
            return _error(
                "INVALID_ARGUMENTS", f"missing arguments: {', '.join(missing)}"
            )
        for key, spec in properties.items():
            expected = spec.get("type") if isinstance(spec, dict) else None
            if key in args and not _is_type(args[key], expected):
                return _error("INVALID_ARGUMENTS", f"{key} must be of type {expected}")
        invalid = _check_query(args.get("query"))
        if invalid:
            return _error("INVALID_ARGUMENTS", invalid)
        # Pinned arguments always override what the model sends.
        return {**args, **self._pinned}

    def _failed(self, error: Exception) -> str:
        return _error("TOOL_FAILED", self._client.redact(str(error)))

    def _result_text(self, result: dict[str, Any]) -> str:
        # A result can echo the request; the token never reaches the model.
        return self._client.redact(_result_text(result))


def load_unified_tools(
    integrated_account_id: str,
    *,
    token: str,
    client_name: str,
    client_version: str,
    base_url: str | None = None,
    unified_model: str | None = None,
    tools: Sequence[str] | None = None,
) -> list[UnifiedTool]:
    """Connects to Truto's Platform MCP server as ``client_name`` (sent in the
    User-Agent so Truto can count each package's calls) and returns the unified
    tools for one connected account."""
    pinned, wanted = _options(integrated_account_id, unified_model, tools)
    client = PlatformMcpClient(
        token=token,
        client_name=client_name,
        client_version=client_version,
        base_url=base_url,
    )
    return _build(client, client.list_tools(wanted), pinned, wanted, unified_model)


async def aload_unified_tools(
    integrated_account_id: str,
    *,
    token: str,
    client_name: str,
    client_version: str,
    base_url: str | None = None,
    unified_model: str | None = None,
    tools: Sequence[str] | None = None,
) -> list[UnifiedTool]:
    """``load_unified_tools``, listing the tools without blocking the loop."""
    pinned, wanted = _options(integrated_account_id, unified_model, tools)
    client = PlatformMcpClient(
        token=token,
        client_name=client_name,
        client_version=client_version,
        base_url=base_url,
    )
    return _build(
        client, await client.alist_tools(wanted), pinned, wanted, unified_model
    )


def _options(
    integrated_account_id: str,
    unified_model: str | None,
    tools: Sequence[str] | None,
) -> tuple[dict[str, str], tuple[str, ...]]:
    if not isinstance(integrated_account_id, str) or not integrated_account_id:
        raise ValueError("integrated_account_id must be a non-empty string")
    if unified_model is not None and (
        not isinstance(unified_model, str) or not unified_model
    ):
        raise ValueError("unified_model must be a non-empty string")
    # A plain string is a sequence of characters, never a list of tool names.
    if isinstance(tools, str):
        raise ValueError("tools must be a list of tool names, not a string")
    wanted = DEFAULT_TOOLS if tools is None else tuple(tools)
    for name in wanted:
        if name not in UNIFIED_TOOL_NAMES:
            raise ValueError(f"Unknown unified tool: {name}")
    # Pinned arguments are removed from the schema the model sees and always
    # override what it sends, so a tool call cannot reach another account.
    pinned = {"integrated_account_id": integrated_account_id}
    if unified_model:
        pinned["unified_model"] = unified_model
    return pinned, wanted


def _build(
    client: PlatformMcpClient,
    listed: list[dict[str, Any]],
    pinned: dict[str, str],
    wanted: tuple[str, ...],
    unified_model: str | None,
) -> list[UnifiedTool]:
    available = [tool for tool in listed if tool.get("name") in wanted]
    missing = [
        name for name in wanted if not any(t.get("name") == name for t in available)
    ]
    if missing:
        raise ValueError(
            f"Truto's Platform MCP server does not offer: {', '.join(missing)}"
        )
    built = []
    for tool in available:
        description = tool.get("description")
        description = description if isinstance(description, str) else ""
        if unified_model:
            description = f"{description} The unified model is {unified_model}.".strip()
        built.append(
            UnifiedTool(
                name=tool["name"],
                description=description,
                input_schema=_without_pinned(tool.get("inputSchema"), pinned),
                client=client,
                pinned=pinned,
            )
        )
    return built


def _check_query(query: Any) -> str | None:
    if not isinstance(query, dict):
        return None
    # Keys as Truto sends them: a nested object becomes ``key[inner]``.
    keys: list[str] = []
    for key, value in query.items():
        if isinstance(value, dict):
            keys.extend(f"{key}[{inner}]" for inner in value)
        else:
            keys.append(str(key))
    if any(_ACCOUNT_KEY.match(key) for key in keys):
        return "query must not set integrated_account_id: the account is fixed"
    if len(keys) > MAX_QUERY_KEYS:
        return f"query can have at most {MAX_QUERY_KEYS} parameters"
    return None


def _without_pinned(schema: Any, pinned: dict[str, str]) -> dict[str, Any]:
    schema = dict(schema) if isinstance(schema, dict) else {"type": "object"}
    properties = schema.get("properties")
    properties = dict(properties) if isinstance(properties, dict) else {}
    for key in pinned:
        properties.pop(key, None)
    required = schema.get("required")
    required = required if isinstance(required, list) else []
    schema["properties"] = properties
    schema["required"] = [key for key in required if key not in pinned]
    return schema


def _result_text(result: dict[str, Any]) -> str:
    content = result.get("content")
    parts = content if isinstance(content, list) else []
    text = "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )
    out = text or _json(result.get("structuredContent"))
    # Counted in UTF-16 units, as JavaScript counts a string's length.
    if len(out.encode("utf-16-le")) // 2 > MAX_RESULT_CHARS:
        return _error(
            "RESULT_TOO_LARGE",
            "The result is too large. Ask for fewer rows with query.limit, or "
            "add truto_ignore_remote_data: true to query.",
        )
    return out


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "object": (dict,),
    "array": (list,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


def _is_type(value: Any, expected: Any) -> bool:
    """Whether ``value`` has JSON type ``expected``; any other type passes."""
    kinds = _JSON_TYPES.get(expected) if isinstance(expected, str) else None
    if kinds is None:
        return True
    # A bool is an int in Python, never a number in JSON.
    if isinstance(value, bool) and expected != "boolean":
        return False
    return isinstance(value, kinds)


def _error(code: str, message: str) -> str:
    return _json({"error": code, "message": message})


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


__all__ = [
    "DEFAULT_TOOLS",
    "UNIFIED_TOOL_NAMES",
    "UnifiedTool",
    "aload_unified_tools",
    "load_unified_tools",
]
