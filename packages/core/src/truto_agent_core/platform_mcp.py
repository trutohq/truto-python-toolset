"""A client for Truto's Platform MCP server (``<base_url>/platform/mcp``).

It speaks MCP 2026-07-28, which is stateless: every request carries the
protocol version and the client's name in ``_meta``, with matching headers,
and there is no handshake or session. The server answers each request with one
JSON body (or one server-sent event), so a plain HTTP POST is enough.
"""

from __future__ import annotations

import asyncio
import codecs
import concurrent.futures
import itertools
import json
import re
from collections.abc import Collection, Coroutine
from typing import Any, TypeVar

import httpx

DEFAULT_BASE_URL = "https://api.truto.one"
PROTOCOL_VERSION = "2026-07-28"
# Platform MCP sends its whole tool list in one page; this only stops a
# misbehaving server from looping forever.
MAX_TOOL_PAGES = 5
# A unified call waits on the app behind it; past this the request is dropped.
# It bounds the whole request, headers and body, not each read.
REQUEST_TIMEOUT_SECONDS = 120.0
# Results over 100,000 characters are refused anyway; this stops a huge or
# endless response from filling memory first. Responses are read as sent, never
# decompressed, so this is also the most that is held in memory.
MAX_BODY_BYTES = 5_000_000
# An error message from the server reaches the model, so it is kept short.
MAX_ERROR_CHARS = 1_000
# A bearer token's characters (RFC 6750). Anything else can't go in a header,
# where the HTTP library would print the whole value in its error, and none of
# these changes when written as JSON, so redacting the token always finds it.
VALID_TOKEN = re.compile(r"[A-Za-z0-9._~+/=-]+")

_T = TypeVar("_T")


class PlatformMcpError(Exception):
    """A Platform MCP request failed. The message never contains the token."""

    def __init__(self, message: str, code: int | None = None, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


class PlatformMcpClient:
    """Lists and calls Platform MCP tools, with a sync and an async method each.

    ``client_name`` and ``client_version`` are sent as the MCP client name and
    in the User-Agent, so Truto's logs and dashboards can tell the packages
    apart.
    """

    def __init__(
        self,
        *,
        token: str,
        client_name: str,
        client_version: str,
        base_url: str | None = None,
    ) -> None:
        if not isinstance(token, str) or not token:
            raise PlatformMcpError("A Truto API token is required")
        if not VALID_TOKEN.fullmatch(token):
            raise PlatformMcpError(
                "The Truto API token contains a space, a line break or another "
                "character a bearer token can't hold"
            )
        self._token = token
        self._url = (base_url or DEFAULT_BASE_URL).rstrip("/") + "/platform/mcp"
        self._client_info = {"name": client_name, "version": client_version}
        self._user_agent = f"{client_name}/{client_version}"
        self._ids = itertools.count(1)

    def redact(self, text: str) -> str:
        """``text`` with the token replaced, for anything that reaches the model."""
        return text.replace(self._token, "[token]")

    # -- tools/list ---------------------------------------------------------

    def list_tools(self, names: Collection[str] | None = None) -> list[dict[str, Any]]:
        """The server's tools; only those in ``names`` when given."""
        return _sync(self.alist_tools(names))

    async def alist_tools(
        self, names: Collection[str] | None = None
    ) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        seen: set[str] = set()
        cursor: str | None = None
        for _ in range(MAX_TOOL_PAGES):
            result = await self._request(
                "tools/list", {"cursor": cursor} if cursor else {}
            )
            # Each page is filtered as it arrives, so a huge list is not kept.
            tools.extend(_tools_of(result, names))
            cursor = result.get("nextCursor")
            if not isinstance(cursor, str) or not cursor:
                return tools
            if cursor in seen:
                break
            seen.add(cursor)
        raise PlatformMcpError("Platform MCP tools/list did not finish")

    # -- tools/call ---------------------------------------------------------

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return _sync(self.acall_tool(name, args))

    async def acall_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return await self._request(
            "tools/call", {"name": name, "arguments": args}, name
        )

    # -- requests -----------------------------------------------------------

    async def _request(
        self, method: str, params: dict[str, Any], name: str | None = None
    ) -> dict[str, Any]:
        request_id = next(self._ids)
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            # A compressed body would be inflated before it could be counted.
            "Accept-Encoding": "identity",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            "Mcp-Method": method,
            "User-Agent": self._user_agent,
        }
        # tools/call repeats the tool name in the Mcp-Name header.
        if name is not None:
            headers["Mcp-Name"] = name
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": {
                    **params,
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
                        "io.modelcontextprotocol/clientInfo": self._client_info,
                    },
                },
            },
            # NaN and Infinity are not JSON; the server can't read them.
            allow_nan=False,
        ).encode()

        failure: PlatformMcpError | None = None
        try:
            status, message = await asyncio.wait_for(
                self._send(headers, body, request_id), REQUEST_TIMEOUT_SECONDS
            )
        except (asyncio.TimeoutError, httpx.TimeoutException):
            failure = PlatformMcpError(
                f"Platform MCP {method} timed out after "
                f"{int(REQUEST_TIMEOUT_SECONDS)} seconds"
            )
        except httpx.HTTPError as error:
            failure = PlatformMcpError(
                f"Platform MCP {method} failed: "
                f"{self._error_text(f'{type(error).__name__}: {error}')}"
            )
        # Raised here, not in the except block: the httpx error, whose request
        # holds the Authorization header, is not chained to it.
        if failure is not None:
            raise failure
        return self._result(method, status, message)

    async def _send(
        self, headers: dict[str, str], body: bytes, request_id: int
    ) -> tuple[int, Any]:
        # Redirects are not followed: one could carry the Authorization header
        # to another host.
        async with httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=False
        ) as http:
            async with http.stream(
                "POST", self._url, headers=headers, content=body
            ) as res:
                encoding = res.headers.get("content-encoding", "identity").strip()
                if encoding.lower() not in ("", "identity"):
                    raise PlatformMcpError(
                        f"Platform MCP sent a {encoding}-encoded response, "
                        "which is not read"
                    )
                reader = _MessageReader(res, request_id)
                async for chunk in res.aiter_raw():
                    message = reader.feed(chunk)
                    if message is not None:
                        return res.status_code, message
                return res.status_code, reader.finish()

    def _result(self, method: str, status: int, message: Any) -> dict[str, Any]:
        if isinstance(message, dict) and message.get("error"):
            error = message["error"]
            text = error.get("message") if isinstance(error, dict) else error
            raise PlatformMcpError(
                f"Platform MCP {method} failed: {self._error_text(text)}",
                error.get("code") if isinstance(error, dict) else None,
                error.get("data") if isinstance(error, dict) else None,
            )
        # The body is left out of the message, which can reach the model: a
        # proxy in front of base_url could echo the request back.
        result = message.get("result") if isinstance(message, dict) else None
        if not 200 <= status < 300 or not isinstance(result, dict):
            raise PlatformMcpError(f"Platform MCP {method} failed with HTTP {status}")
        return result

    def _error_text(self, value: Any) -> str:
        """The token never goes into an error, even if the server echoes it."""
        if value is None:
            text = ""
        elif isinstance(value, str):
            text = value
        else:
            text = json.dumps(value, ensure_ascii=False, default=str)
        text = self.redact(text)
        if len(text) > MAX_ERROR_CHARS:
            return text[:MAX_ERROR_CHARS] + "…"
        return text


def _sync(coroutine: Coroutine[Any, Any, _T]) -> _T:
    """Runs the async request from sync code, on its own thread and loop.

    So the sync methods share the async path's single deadline, and work
    whether or not the caller's thread already runs an event loop.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


def _tools_of(
    result: dict[str, Any], names: Collection[str] | None
) -> list[dict[str, Any]]:
    tools = result.get("tools")
    if not isinstance(tools, list):
        return []
    return [
        tool
        for tool in tools
        if isinstance(tool, dict) and (names is None or tool.get("name") in names)
    ]


_EVENT_BREAK = re.compile(r"\r?\n\r?\n")
_LINE_BREAK = re.compile(r"\r?\n")


class _MessageReader:
    """Reads the response to request ``request_id``.

    A JSON body, or the first server-sent event that answers it (its
    ``data:`` lines joined, as the SSE format defines). A stream that stays
    open is read only until that event arrives, each event is parsed once, and
    no body is read past MAX_BODY_BYTES.
    """

    def __init__(self, res: httpx.Response, request_id: int) -> None:
        content_type = res.headers.get("content-type", "")
        self._stream = "text/event-stream" in content_type
        self._id = request_id
        # utf-8-sig drops a leading byte order mark, as fetch's TextDecoder does.
        self._decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="replace")
        self._text = ""
        self._bytes = 0
        # The last event parsed: taken at the end if none answered the id.
        self._last: Any = None

    def feed(self, chunk: bytes) -> Any:
        """Adds a chunk; returns the answer once a complete event holds it."""
        self._bytes += len(chunk)
        if self._bytes > MAX_BODY_BYTES:
            raise PlatformMcpError(
                f"Platform MCP response is larger than {MAX_BODY_BYTES} bytes"
            )
        self._text += self._decoder.decode(chunk)
        if not self._stream:
            return None
        # Only the complete events are read; the rest waits for more text.
        *complete, self._text = _EVENT_BREAK.split(self._text)
        return self._read_events(complete)

    def finish(self) -> Any:
        self._text += self._decoder.decode(b"", final=True)
        if not self._stream:
            return _parse_json(self._text)
        # At the end the last event may have no trailing blank line, and an
        # answer without an id (or the last event) is taken.
        answer = self._read_events(_EVENT_BREAK.split(self._text))
        return answer if answer is not None else self._last

    def _read_events(self, events: list[str]) -> Any:
        for event in events:
            data = "\n".join(
                line[5:].removeprefix(" ")
                for line in _LINE_BREAK.split(event)
                if line.startswith("data:")
            )
            if not data:
                continue
            message = _parse_json(data)
            if not isinstance(message, dict):
                continue
            request_id = message.get("id")
            # `true == 1` in Python; JSON-RPC ids are compared as JSON values.
            if (
                type(request_id) is int
                and request_id == self._id
                and ("result" in message or "error" in message)
            ):
                return message
            self._last = message
        return None


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


__all__ = [
    "DEFAULT_BASE_URL",
    "PROTOCOL_VERSION",
    "PlatformMcpClient",
    "PlatformMcpError",
]
