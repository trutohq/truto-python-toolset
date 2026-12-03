"""A client for Truto's Platform MCP server (``<base_url>/platform/mcp``).

It speaks MCP 2026-07-28, which is stateless: every request carries the
protocol version and the client's name in ``_meta``, with matching headers,
and there is no handshake or session. The server answers each request with one
JSON body (or one server-sent event), so a plain HTTP POST is enough.
"""

from __future__ import annotations

import asyncio
import codecs
import itertools
import json
import re
import time
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://api.truto.one"
PROTOCOL_VERSION = "2026-07-28"
# Platform MCP sends its whole tool list in one page; this only stops a
# misbehaving server from looping forever.
MAX_TOOL_PAGES = 20
# A unified call waits on the app behind it; past this the request is dropped.
REQUEST_TIMEOUT_SECONDS = 120.0
# Results over 100,000 characters are refused anyway; this stops a huge or
# endless response from filling memory first.
MAX_BODY_BYTES = 5_000_000
# An error message from the server reaches the model, so it is kept short.
MAX_ERROR_CHARS = 1_000
# Truto API tokens are printable ASCII. Anything else can't go in a header,
# and the HTTP library would print the whole header value in its error.
VALID_TOKEN = re.compile(r"[\x21-\x7e]+")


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
                "character an HTTP header can't hold"
            )
        self._token = token
        self._url = (base_url or DEFAULT_BASE_URL).rstrip("/") + "/platform/mcp"
        self._client_info = {"name": client_name, "version": client_version}
        self._user_agent = f"{client_name}/{client_version}"
        self._ids = itertools.count(1)

    # -- tools/list ---------------------------------------------------------

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        pages = _Pages()
        cursor = None
        while pages.next():
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend(_tools_of(result))
            cursor = pages.cursor(result)
            if cursor is None:
                return tools
        raise PlatformMcpError("Platform MCP tools/list did not finish")

    async def alist_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        pages = _Pages()
        cursor = None
        while pages.next():
            result = await self._arequest(
                "tools/list", {"cursor": cursor} if cursor else {}
            )
            tools.extend(_tools_of(result))
            cursor = pages.cursor(result)
            if cursor is None:
                return tools
        raise PlatformMcpError("Platform MCP tools/list did not finish")

    # -- tools/call ---------------------------------------------------------

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return self._request("tools/call", {"name": name, "arguments": args}, name)

    async def acall_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return await self._arequest(
            "tools/call", {"name": name, "arguments": args}, name
        )

    # -- requests -----------------------------------------------------------

    def _prepare(
        self, method: str, params: dict[str, Any], name: str | None
    ) -> tuple[int, dict[str, str], bytes]:
        request_id = next(self._ids)
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            "Mcp-Method": method,
            "User-Agent": self._user_agent,
        }
        # tools/call repeats the tool name in the Mcp-Name header.
        if name is not None:
            headers["Mcp-Name"] = name
        body = {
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
        }
        return request_id, headers, json.dumps(body).encode()

    def _request(
        self, method: str, params: dict[str, Any], name: str | None = None
    ) -> dict[str, Any]:
        request_id, headers, body = self._prepare(method, params, name)
        deadline = time.monotonic() + REQUEST_TIMEOUT_SECONDS
        try:
            # Redirects are not followed: one could carry the Authorization
            # header to another host.
            with httpx.Client(
                timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=False
            ) as http:
                with http.stream(
                    "POST", self._url, headers=headers, content=body
                ) as res:
                    reader = _MessageReader(res, request_id)
                    message = None
                    for chunk in res.iter_bytes():
                        if time.monotonic() > deadline:
                            raise self._timed_out(method)
                        message = reader.feed(chunk)
                        if message is not None:
                            break
                    else:
                        message = reader.finish()
                    status = res.status_code
        except httpx.TimeoutException:
            raise self._timed_out(method) from None
        except httpx.HTTPError as error:
            raise self._failed(method, error) from None
        return self._result(method, status, message)

    async def _arequest(
        self, method: str, params: dict[str, Any], name: str | None = None
    ) -> dict[str, Any]:
        request_id, headers, body = self._prepare(method, params, name)

        async def send() -> tuple[int, Any]:
            async with httpx.AsyncClient(
                timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=False
            ) as http:
                async with http.stream(
                    "POST", self._url, headers=headers, content=body
                ) as res:
                    reader = _MessageReader(res, request_id)
                    async for chunk in res.aiter_bytes():
                        message = reader.feed(chunk)
                        if message is not None:
                            return res.status_code, message
                    return res.status_code, reader.finish()

        try:
            status, message = await asyncio.wait_for(send(), REQUEST_TIMEOUT_SECONDS)
        except (asyncio.TimeoutError, httpx.TimeoutException):
            raise self._timed_out(method) from None
        except httpx.HTTPError as error:
            raise self._failed(method, error) from None
        return self._result(method, status, message)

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

    def _timed_out(self, method: str) -> PlatformMcpError:
        return PlatformMcpError(
            f"Platform MCP {method} timed out after "
            f"{int(REQUEST_TIMEOUT_SECONDS)} seconds"
        )

    def _failed(self, method: str, error: Exception) -> PlatformMcpError:
        return PlatformMcpError(
            f"Platform MCP {method} failed: "
            f"{self._error_text(f'{type(error).__name__}: {error}')}"
        )

    def _error_text(self, value: Any) -> str:
        """The token never goes into an error, even if the server echoes it."""
        text = "" if value is None else str(value)
        text = text.replace(self._token, "[token]")
        if len(text) > MAX_ERROR_CHARS:
            return text[:MAX_ERROR_CHARS] + "…"
        return text


class _Pages:
    """Counts tools/list pages and stops on a repeated cursor."""

    def __init__(self) -> None:
        self._page = 0
        self._seen: set[str] = set()
        self._looped = False

    def next(self) -> bool:
        self._page += 1
        return self._page <= MAX_TOOL_PAGES and not self._looped

    def cursor(self, result: dict[str, Any]) -> str | None:
        cursor = result.get("nextCursor")
        if not isinstance(cursor, str) or not cursor:
            return None
        if cursor in self._seen:
            self._looped = True
        self._seen.add(cursor)
        return cursor


def _tools_of(result: dict[str, Any]) -> list[dict[str, Any]]:
    tools = result.get("tools")
    if not isinstance(tools, list):
        return []
    return [tool for tool in tools if isinstance(tool, dict)]


class _MessageReader:
    """Reads the response to request ``request_id``.

    A JSON body, or the first server-sent event that answers it (its
    ``data:`` lines joined, as the SSE format defines). A stream that stays
    open is read only until that event arrives, and no body is read past
    MAX_BODY_BYTES.
    """

    def __init__(self, res: httpx.Response, request_id: int) -> None:
        content_type = res.headers.get("content-type", "")
        self._stream = "text/event-stream" in content_type
        self._id = request_id
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._text = ""
        self._bytes = 0

    def feed(self, chunk: bytes) -> Any:
        """Adds a chunk; returns the answer once a complete event holds it."""
        self._bytes += len(chunk)
        if self._bytes > MAX_BODY_BYTES:
            raise PlatformMcpError(
                f"Platform MCP response is larger than {MAX_BODY_BYTES} bytes"
            )
        self._text += self._decoder.decode(chunk)
        if self._stream:
            return _find_answer(self._text, self._id, ended=False)
        return None

    def finish(self) -> Any:
        self._text += self._decoder.decode(b"", final=True)
        if self._stream:
            return _find_answer(self._text, self._id, ended=True)
        return _parse_json(self._text)


_EVENT_BREAK = re.compile(r"\r?\n\r?\n")
_LINE_BREAK = re.compile(r"\r?\n")


def _find_answer(text: str, request_id: int, *, ended: bool) -> Any:
    """The first complete event in ``text`` that answers ``request_id``.

    At the end of the stream the last event may have no trailing blank line,
    and an answer without an id (or the last event) is taken.
    """
    parts = _EVENT_BREAK.split(text)
    complete = parts if ended else parts[:-1]
    messages = []
    for event in complete:
        data = "\n".join(
            line[5:].removeprefix(" ")
            for line in _LINE_BREAK.split(event)
            if line.startswith("data:")
        )
        if not data:
            continue
        message = _parse_json(data)
        if isinstance(message, dict):
            messages.append(message)
    for message in messages:
        if message.get("id") == request_id and (
            "result" in message or "error" in message
        ):
            return message
    if not ended or not messages:
        return None
    return messages[-1]


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


__all__ = [
    "DEFAULT_BASE_URL",
    "PROTOCOL_VERSION",
    "PlatformMcpClient",
    "PlatformMcpError",
]
