"""A stand-in for Truto's Platform MCP server (``POST /platform/mcp``).

A real HTTP server on localhost, so the tests go through httpx as users do. It
applies the server's MCP 2026-07-28 rules: the MCP-Protocol-Version and
Mcp-Method headers must match the body, and tools/call must repeat the tool
name in Mcp-Name.

Modes (what the next responses look like):
    ok          JSON responses
    sse         the same, as a server-sent event
    sse-multi   tools/call answered by an event whose data spans two lines
    paged       tools/list split over two pages
    loop        tools/list that keeps returning the same cursor
    html500     an HTML error page from a proxy in front of the server
    nullresult  a JSON-RPC response whose result is null
    redirect    a redirect to another host
    gzip        a gzip-compressed JSON body
    bom         a JSON body that starts with a byte order mark
    bom-sse     an event stream that starts with a byte order mark
    boolid      an event stream whose first answer has the id ``true``
    deepjson    tools/list answered with JSON nested past Python's limit

tools/call resources with their own answer:
    big         a result over 100,000 characters
    echoerr     a JSON-RPC error that echoes the Authorization header, in its
                message and its data
    huge        a 6 MB body
    openstream  an event stream that sends its answer and stays open
    hang        no answer at all
    apierr      the app's API error, as a tool error
    echoresult  a tool result that echoes the Authorization header
    chatty      4 MB of progress events, then the answer
    trickle     the status line one byte at a time, 0.3 s apart
"""

from __future__ import annotations

import gzip
import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TOKEN = "test-token"
ACCOUNT = "account-1"
OTHER_ACCOUNT = "11111111-1111-4111-8111-111111111111"


def _schema(extra: list[str], body: bool = False) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "integrated_account_id": {"type": "string"},
        "unified_model": {"type": "string", "description": "A unified model."},
        "resource": {"type": "string"},
    }
    for key in extra:
        properties[key] = {"type": "string"}
    properties["query"] = {"type": "object"}
    if body:
        properties["body"] = {"type": "object"}
    return {
        "type": "object",
        "properties": properties,
        "required": [
            "integrated_account_id",
            "unified_model",
            "resource",
            *extra,
            *(["body"] if body else []),
        ],
        "additionalProperties": False,
    }


# The six unified tools plus two others Platform MCP also lists, which the
# packages must leave out.
SERVER_TOOLS = [
    {"name": name, "description": f"{name} description.", "inputSchema": schema}
    for name, schema in [
        ("list_unified_records", _schema([])),
        ("get_unified_record", _schema(["id"])),
        ("create_unified_record", _schema([], body=True)),
        ("update_unified_record", _schema(["id"], body=True)),
        ("delete_unified_record", _schema(["id"])),
        ("run_unified_method", _schema(["method"])),
        ("list_integrations", _schema([])),
        ("run_proxy_method", _schema(["method"])),
    ]
]


@dataclass
class Seen:
    path: str
    headers: dict[str, str]
    body: Any


@dataclass
class FakePlatformMcp:
    base_url: str = ""
    mode: str = "ok"
    seen: list[Seen] = field(default_factory=list)
    release: threading.Event = field(default_factory=threading.Event)

    def calls(self) -> list[Seen]:
        return [s for s in self.seen if s.body.get("method") == "tools/call"]


def start() -> tuple[FakePlatformMcp, ThreadingHTTPServer]:
    fake = FakePlatformMcp()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length)
            headers = {k.lower(): v for k, v in self.headers.items()}
            body = json.loads(raw)
            fake.seen.append(Seen(self.path, headers, body))
            self._answer(headers, body)

        def _send(self, status: int, text: str, content_type: str) -> None:
            data = text.encode()
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _respond(self, message: Any, status: int = 200, sse: bool | None = None):
            sse = fake.mode == "sse" if sse is None else sse
            if sse:
                self._send(
                    status,
                    f"event: message\ndata: {json.dumps(message)}\n\n",
                    "text/event-stream",
                )
            else:
                self._send(status, json.dumps(message), "application/json")

        def _answer(self, headers: dict[str, str], body: dict[str, Any]) -> None:
            request_id = body.get("id")
            answer = {"jsonrpc": "2.0", "id": request_id}

            def result(value: Any) -> None:
                self._respond({"jsonrpc": "2.0", "id": request_id, "result": value})

            def tool_result(value: Any, is_error: bool = False) -> None:
                result(
                    {
                        "content": [{"type": "text", "text": json.dumps(value)}],
                        "structuredContent": value,
                        **({"isError": True} if is_error else {}),
                    }
                )

            # Truto answers a rejected token with an OAuth-style body.
            if headers.get("authorization") != f"Bearer {TOKEN}":
                return self._send(401, '{"error":"invalid_token"}', "application/json")
            if fake.mode == "html500":
                return self._send(502, "<html>gateway error</html>", "text/html")
            if fake.mode == "nullresult":
                return result(None)
            if fake.mode == "deepjson" and body.get("method") == "tools/list":
                return self._send(200, "[" * 100_000, "application/json")
            if fake.mode == "gzip":
                data = gzip.compress(
                    json.dumps({**answer, "result": {"tools": SERVER_TOOLS}}).encode()
                )
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-encoding", "gzip")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return None
            if fake.mode in ("bom", "bom-sse") and body.get("method") == "tools/list":
                text = json.dumps({**answer, "result": {"tools": SERVER_TOOLS}})
                if fake.mode == "bom-sse":
                    return self._send(
                        200,
                        f"\ufeffevent: message\ndata: {text}\n\n",
                        "text/event-stream",
                    )
                return self._send(200, "\ufeff" + text, "application/json")
            if fake.mode == "redirect":
                self.send_response(307)
                self.send_header("location", "https://elsewhere.example/steal")
                self.send_header("content-length", "0")
                self.end_headers()
                return None

            params = body.get("params") or {}
            version = (params.get("_meta") or {}).get(
                "io.modelcontextprotocol/protocolVersion"
            )
            if (
                headers.get("mcp-protocol-version") != version
                or headers.get("mcp-method") != body.get("method")
                or (
                    body.get("method") == "tools/call"
                    and headers.get("mcp-name") != params.get("name")
                )
            ):
                return self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32001, "message": "Header mismatch"},
                    },
                    400,
                )

            if body["method"] == "tools/list":
                if fake.mode == "loop":
                    return result({"tools": [], "nextCursor": "same"})
                if fake.mode == "paged":
                    if params.get("cursor"):
                        return result({"tools": SERVER_TOOLS[3:]})
                    return result({"tools": SERVER_TOOLS[:3], "nextCursor": "page-2"})
                return result({"tools": SERVER_TOOLS})

            args = params["arguments"]
            tool = next((t for t in SERVER_TOOLS if t["name"] == params["name"]), None)
            allowed = tool["inputSchema"]["properties"] if tool else {}
            unknown = [key for key in args if key not in allowed]
            if tool is None or unknown:
                return tool_result(
                    {"error": "INVALID_ARGUMENTS", "message": f"Unknown: {unknown}"},
                    True,
                )
            resource = args.get("resource")
            if resource == "big":
                return result({"content": [{"type": "text", "text": "x" * 100_001}]})
            if resource == "echoerr":
                return self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32000,
                            "message": f"echo: {headers['authorization']} "
                            + "y" * 5_000,
                            "data": {"sent": [headers["authorization"]]},
                        },
                    }
                )
            if resource == "huge":
                return self._send(200, "z" * 6_000_000, "application/json")
            if resource == "openstream":
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for event in (
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/progress",
                        "params": {},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": '{"result":[]}'}]
                        },
                    },
                ):
                    self.wfile.write(
                        f"event: message\ndata: {json.dumps(event)}\n\n".encode()
                    )
                    self.wfile.flush()
                fake.release.wait(30)
                return None
            if resource == "hang":
                fake.release.wait(30)
                return None
            if resource == "echoresult":
                return result(
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": f"upstream said: {headers['authorization']}",
                            }
                        ],
                        "isError": True,
                    }
                )
            if resource == "chatty":
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                note = b'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
                self.wfile.write(note * (4_000_000 // len(note)))
                done = {
                    **answer,
                    "result": {"content": [{"type": "text", "text": "{}"}]},
                }
                self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
                return None
            if resource == "trickle":
                for byte in b"HTTP/1.1 200 OK\r\n":
                    if fake.release.wait(0.3):
                        return None
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                return None
            if fake.mode == "boolid":
                wrong = {
                    "jsonrpc": "2.0",
                    "id": True,
                    "result": {"content": [{"type": "text", "text": '"wrong"'}]},
                }
                right = {
                    **answer,
                    "result": {"content": [{"type": "text", "text": '"right"'}]},
                }
                return self._send(
                    200,
                    f"data: {json.dumps(wrong)}\n\ndata: {json.dumps(right)}\n\n",
                    "text/event-stream",
                )
            if resource == "apierr":
                return tool_result(
                    {
                        "error": "API_ERROR",
                        "status": 404,
                        "body": {"message": "Not found"},
                    },
                    True,
                )
            records = {
                "result": [
                    {
                        "id": "1",
                        "account": args.get("integrated_account_id"),
                        "model": args.get("unified_model"),
                        "resource": resource,
                        "query": args.get("query"),
                        "body": args.get("body"),
                    }
                ]
            }
            if fake.mode == "sse-multi":
                text = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(records)}]
                        },
                    }
                )
                cut = text.index('"result"')
                return self._send(
                    200,
                    f"event: message\ndata: {text[:cut]}\ndata: {text[cut:]}\n\n",
                    "text/event-stream",
                )
            return tool_result(records)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    fake.base_url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return fake, server
