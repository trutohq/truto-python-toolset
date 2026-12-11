"""The shared core: which tools, the pinned account, results and requests.

Each framework package tests its own wiring on top of this. Most tests run
twice, through the sync and the async path.
"""

from __future__ import annotations

import _thread
import json
import threading
import time
import traceback

import pytest
import truto_agent_core.platform_mcp as platform_mcp
import truto_agent_core.unified_tools as unified_tools
from fake_platform_mcp import ACCOUNT, OTHER_ACCOUNT, TOKEN
from truto_agent_core import (
    UNIFIED_TOOL_NAMES,
    PlatformMcpClient,
    PlatformMcpError,
    aload_unified_tools,
    load_unified_tools,
)

CLIENT = {"client_name": "test-client", "client_version": "1.2.3"}


@pytest.fixture(params=["sync", "async"])
def path(request):
    return request.param


async def load(server, path: str, **options):
    options = {"token": TOKEN, "base_url": server.base_url, **CLIENT, **options}
    if path == "sync":
        return load_unified_tools(ACCOUNT, **options)
    return await aload_unified_tools(ACCOUNT, **options)


async def run(tool, path: str, args) -> str:
    return tool.run(args) if path == "sync" else await tool.arun(args)


def by_name(tools, name: str):
    return next(t for t in tools if t.name == name)


async def list_contacts(server, path: str, **extra):
    tool = by_name(await load(server, path), "list_unified_records")
    return json.loads(
        await run(tool, path, {"unified_model": "crm", "resource": "contacts", **extra})
    )


class TestWhichTools:
    async def test_only_the_read_tools_by_default(self, server, path):
        names = sorted(t.name for t in await load(server, path))
        assert names == ["get_unified_record", "list_unified_records"]

    async def test_the_write_tools_when_asked_for_by_name(self, server, path):
        tools = await load(server, path, tools=list(UNIFIED_TOOL_NAMES))
        assert sorted(t.name for t in tools) == sorted(UNIFIED_TOOL_NAMES)

    async def test_an_empty_list_gives_no_tools(self, server, path):
        assert await load(server, path, tools=[]) == []

    async def test_refuses_a_tool_that_is_not_a_unified_tool(self, server, path):
        with pytest.raises(ValueError, match="Unknown unified tool: run_proxy_method"):
            await load(server, path, tools=["run_proxy_method"])
        assert server.seen == []

    async def test_refuses_a_string_for_tools(self, server, path):
        with pytest.raises(ValueError, match="list of tool names"):
            await load(server, path, tools="list_unified_records")

    async def test_refuses_an_empty_account(self, server, path):
        with pytest.raises(ValueError, match="integrated_account_id"):
            if path == "sync":
                load_unified_tools("", token=TOKEN, base_url=server.base_url, **CLIENT)
            else:
                await aload_unified_tools(
                    "", token=TOKEN, base_url=server.base_url, **CLIENT
                )

    async def test_reads_a_tool_list_sent_over_several_pages(self, server, path):
        server.mode = "paged"
        assert len(await load(server, path, tools=list(UNIFIED_TOOL_NAMES))) == 6
        assert [s.body["params"].get("cursor") for s in server.seen] == [
            None,
            "page-2",
        ]

    async def test_stops_when_the_server_repeats_a_cursor(self, server, path):
        server.mode = "loop"
        with pytest.raises(PlatformMcpError, match="did not finish"):
            await load(server, path)
        assert len(server.seen) == 2


class TestThePinnedAccount:
    async def test_is_left_out_of_the_schema_and_sent_on_every_call(self, server, path):
        tool = by_name(await load(server, path), "list_unified_records")
        assert "integrated_account_id" not in tool.input_schema["properties"]
        assert "integrated_account_id" not in tool.input_schema["required"]
        assert "unified_model" in tool.input_schema["properties"]
        assert (await list_contacts(server, path))["result"][0]["account"] == ACCOUNT

    async def test_overrides_an_account_argument(self, server, path):
        output = await list_contacts(server, path, integrated_account_id=OTHER_ACCOUNT)
        assert output["result"][0]["account"] == ACCOUNT
        assert (
            server.calls()[0].body["params"]["arguments"]["integrated_account_id"]
            == ACCOUNT
        )

    async def test_does_not_change_the_servers_schema(self, server, path):
        from fake_platform_mcp import SERVER_TOOLS

        await load(server, path)
        assert "integrated_account_id" in SERVER_TOOLS[0]["inputSchema"]["properties"]

    # The account comes only from the caller, so a query naming it in any form
    # is refused before any request is made.
    @pytest.mark.parametrize(
        "query",
        [
            {"integrated_account_id[0]": OTHER_ACCOUNT},
            {"[integrated_account_id]": OTHER_ACCOUNT},
            {"integrated_account_id[]": OTHER_ACCOUNT},
            {"integrated_account_id": OTHER_ACCOUNT},
            {"integrated_account_id": {"0": OTHER_ACCOUNT}},
            {"integrated_account_id": {0: OTHER_ACCOUNT}},
            {"": {"integrated_account_id": OTHER_ACCOUNT}},
        ],
    )
    async def test_refuses_a_query_that_names_the_account(self, server, path, query):
        output = await list_contacts(server, path, query=query)
        assert output["error"] == "INVALID_ARGUMENTS"
        assert server.calls() == []

    async def test_refuses_a_query_with_more_than_100_parameters(self, server, path):
        query = {f"k{i}": "x" for i in range(1000)}
        output = await list_contacts(server, path, query=query)
        assert output["error"] == "INVALID_ARGUMENTS"
        assert server.calls() == []

    async def test_counts_nested_query_keys(self, server, path):
        query = {"filter": {f"k{i}": "x" for i in range(101)}}
        output = await list_contacts(server, path, query=query)
        assert output["error"] == "INVALID_ARGUMENTS"

    async def test_lets_a_normal_query_of_100_parameters_through(self, server, path):
        query = {"filter": {"name": "a"}, **{f"k{i}": "x" for i in range(99)}}
        output = await list_contacts(server, path, query=query)
        assert len(output["result"]) == 1
        assert server.calls()[0].body["params"]["arguments"]["query"] == query


class TestAPinnedUnifiedModel:
    async def test_is_left_out_of_the_schema_described_and_sent(self, server, path):
        tools = await load(server, path, unified_model="ticketing")
        tool = by_name(tools, "list_unified_records")
        assert "unified_model" not in tool.input_schema["properties"]
        assert tool.description.endswith("The unified model is ticketing.")
        output = json.loads(
            await run(tool, path, {"resource": "tickets", "unified_model": "crm"})
        )
        assert output["result"][0]["model"] == "ticketing"


class TestResults:
    async def test_the_apps_error_comes_back_as_text(self, server, path):
        assert (await list_contacts(server, path, resource="apierr"))[
            "error"
        ] == "API_ERROR"

    async def test_a_result_over_100000_characters_is_refused(self, server, path):
        output = await list_contacts(server, path, resource="big")
        assert output["error"] == "RESULT_TOO_LARGE"

    def test_the_limit_counts_utf_16_units_as_javascript_does(self):
        def text(n):
            return unified_tools._result_text(
                {"content": [{"type": "text", "text": "\U0001f600" * n}]}
            )

        # Each emoji is two UTF-16 units.
        assert text(50_000).startswith("\U0001f600")
        assert json.loads(text(50_001))["error"] == "RESULT_TOO_LARGE"

    async def test_a_result_that_cant_be_read_comes_back_as_text(
        self, server, path, monkeypatch
    ):
        tool = by_name(await load(server, path), "list_unified_records")

        def too_deep(result):
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(unified_tools, "_result_text", too_deep)
        output = await run(tool, path, {"unified_model": "crm", "resource": "x"})
        assert json.loads(output)["error"] == "TOOL_FAILED"

    @pytest.mark.parametrize("mode", ["sse", "sse-multi"])
    async def test_reads_a_server_sent_event_response(self, server, path, mode):
        tool = by_name(await load(server, path), "list_unified_records")
        server.mode = mode
        output = json.loads(
            await run(tool, path, {"unified_model": "crm", "resource": "x"})
        )
        assert len(output["result"]) == 1

    @pytest.mark.parametrize("mode", ["html500", "nullresult"])
    async def test_a_failed_request_comes_back_as_text_without_the_body(
        self, server, path, mode
    ):
        tool = by_name(await load(server, path), "list_unified_records")
        server.mode = mode
        output = await run(tool, path, {"unified_model": "crm", "resource": "x"})
        assert json.loads(output)["error"] == "TOOL_FAILED"
        assert "gateway" not in output
        assert TOKEN not in output


class TestHostileOrBrokenResponses:
    async def test_a_server_error_cant_echo_the_token_and_is_cut_short(
        self, server, path
    ):
        tool = by_name(await load(server, path), "list_unified_records")
        output = await run(tool, path, {"unified_model": "crm", "resource": "echoerr"})
        assert json.loads(output)["error"] == "TOOL_FAILED"
        assert TOKEN not in output
        assert "[token]" in output
        assert len(output) < 1_200

    async def test_a_body_over_5_mb_is_not_read(self, server, path):
        output = await list_contacts(server, path, resource="huge")
        assert output["error"] == "TOOL_FAILED"
        assert "larger than" in output["message"]

    async def test_an_event_stream_that_stays_open_is_read_up_to_the_answer(
        self, server, path
    ):
        # The fake keeps the stream open for 30 seconds after the answer.
        started = time.monotonic()
        output = await list_contacts(server, path, resource="openstream")
        assert output == {"result": []}
        assert time.monotonic() - started < 5

    async def test_a_request_that_gets_no_answer_times_out(
        self, server, path, monkeypatch
    ):
        tool = by_name(await load(server, path), "list_unified_records")
        monkeypatch.setattr(platform_mcp, "REQUEST_TIMEOUT_SECONDS", 0.5)
        output = json.loads(
            await run(tool, path, {"unified_model": "crm", "resource": "hang"})
        )
        assert output["error"] == "TOOL_FAILED"
        assert "timed out" in output["message"]

    async def test_a_redirect_is_not_followed(self, server, path):
        tool = by_name(await load(server, path), "list_unified_records")
        server.mode = "redirect"
        output = json.loads(
            await run(tool, path, {"unified_model": "crm", "resource": "x"})
        )
        assert output["error"] == "TOOL_FAILED"
        assert "HTTP 307" in output["message"]
        assert len(server.seen) == 2

    @pytest.mark.parametrize(
        "token", ["secret\nvalue", "secret\rvalue", " secret", "secret value", "sé"]
    )
    async def test_a_token_a_header_cant_hold_fails_at_setup_without_printing_it(
        self, server, path, token
    ):
        with pytest.raises(PlatformMcpError) as error:
            await load(server, path, token=token)
        assert "secret" not in str(error.value)
        assert server.seen == []

    async def test_an_empty_token_fails_at_setup(self, server, path):
        with pytest.raises(PlatformMcpError, match="token is required"):
            await load(server, path, token="")

    @pytest.mark.parametrize("args", [None, "x", [], 1])
    async def test_arguments_that_are_not_an_object_are_refused(
        self, server, path, args
    ):
        tool = by_name(await load(server, path), "list_unified_records")
        assert json.loads(await run(tool, path, args))["error"] == "INVALID_ARGUMENTS"
        assert server.calls() == []

    async def test_a_connection_error_comes_back_as_text(self, path):
        tools = load_unified_tools  # noqa: F841 - keeps the import used
        client = PlatformMcpClient(token=TOKEN, base_url="http://127.0.0.1:9", **CLIENT)
        with pytest.raises(PlatformMcpError) as error:
            if path == "sync":
                client.list_tools()
            else:
                await client.alist_tools()
        assert TOKEN not in str(error.value)


class TestRequests:
    async def test_carry_the_mcp_headers_and_client_name(self, server, path):
        await list_contacts(server, path)
        call = server.calls()[0]
        assert call.path == "/platform/mcp"
        assert call.headers["mcp-protocol-version"] == "2026-07-28"
        assert call.headers["mcp-method"] == "tools/call"
        assert call.headers["mcp-name"] == "list_unified_records"
        assert call.headers["user-agent"] == "test-client/1.2.3"
        assert call.body["params"]["_meta"]["io.modelcontextprotocol/clientInfo"] == {
            "name": "test-client",
            "version": "1.2.3",
        }

    async def test_a_trailing_slash_on_the_base_url_is_dropped(self, server, path):
        await load(server, path, base_url=server.base_url + "/")
        assert server.seen[0].path == "/platform/mcp"

    def test_go_to_api_truto_one_by_default(self):
        client = PlatformMcpClient(token=TOKEN, **CLIENT)
        assert client._url == "https://api.truto.one/platform/mcp"

    async def test_a_rejected_token_fails_at_setup_without_echoing_it(
        self, server, path
    ):
        with pytest.raises(PlatformMcpError) as error:
            await load(server, path, token="wrong-token")
        # The OAuth-style body's string error falls through to the status.
        assert str(error.value) == "Platform MCP tools/list failed with HTTP 401"
        assert "wrong-token" not in str(error.value)

    def test_ctrl_c_stops_a_sync_call_at_once(self, server, monkeypatch):
        tool = by_name(
            load_unified_tools(
                ACCOUNT, token=TOKEN, base_url=server.base_url, **CLIENT
            ),
            "list_unified_records",
        )
        monkeypatch.setattr(platform_mcp, "REQUEST_TIMEOUT_SECONDS", 10.0)
        threading.Timer(0.5, _thread.interrupt_main).start()
        started = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            tool.run({"unified_model": "crm", "resource": "hang"})
        assert time.monotonic() - started < 3


class TestResponsesThatCostMemoryOrTime:
    async def test_asks_for_an_uncompressed_body(self, server, path):
        await load(server, path)
        assert server.seen[0].headers["accept-encoding"] == "identity"

    async def test_a_compressed_body_is_refused_before_it_is_inflated(
        self, server, path
    ):
        server.mode = "gzip"
        with pytest.raises(PlatformMcpError, match="gzip-encoded"):
            await load(server, path)

    async def test_the_time_limit_covers_a_response_that_trickles_in(
        self, server, path, monkeypatch
    ):
        tool = by_name(await load(server, path), "list_unified_records")
        monkeypatch.setattr(platform_mcp, "REQUEST_TIMEOUT_SECONDS", 1.0)
        started = time.monotonic()
        output = json.loads(
            await run(tool, path, {"unified_model": "crm", "resource": "trickle"})
        )
        assert "timed out" in output["message"]
        assert time.monotonic() - started < 2

    async def test_a_long_event_stream_is_read_in_one_pass(self, server, path):
        started = time.monotonic()
        output = await list_contacts(server, path, resource="chatty")
        assert output == {}
        assert time.monotonic() - started < 5

    def test_one_long_event_is_split_once_not_once_per_chunk(self, monkeypatch):
        class Counting:
            splits = 0

            def search(self, *args):
                return BREAK.search(*args)

            def split(self, text):
                Counting.splits += 1
                return BREAK.split(text)

        BREAK = platform_mcp._EVENT_BREAK
        monkeypatch.setattr(platform_mcp, "_EVENT_BREAK", Counting())

        class Response:
            headers = {"content-type": "text/event-stream"}

        reader = platform_mcp._MessageReader(Response(), 1)
        event = 'data: {"jsonrpc":"2.0","id":1,"result":{"a":"' + "x" * 50_000
        chunks = [event[i : i + 100].encode() for i in range(0, len(event), 100)]
        # The break arrives split across two chunks.
        chunks += [b'"}}\r\n\r', b"\n"]
        answers = [reader.feed(chunk) for chunk in chunks]
        assert answers[-1] == {"jsonrpc": "2.0", "id": 1, "result": {"a": "x" * 50_000}}
        assert all(answer is None for answer in answers[:-1])
        assert Counting.splits == 1

    async def test_only_the_named_tools_are_kept_from_the_list(self, server, path):
        client = PlatformMcpClient(token=TOKEN, base_url=server.base_url, **CLIENT)
        names = ["get_unified_record"]
        tools = (
            client.list_tools(names)
            if path == "sync"
            else await client.alist_tools(names)
        )
        assert [t["name"] for t in tools] == names

    @pytest.mark.parametrize("mode", ["bom", "bom-sse"])
    async def test_a_byte_order_mark_is_dropped(self, server, path, mode):
        server.mode = mode
        assert len(await load(server, path)) == 2

    async def test_an_answer_with_the_id_true_is_not_taken_for_id_1(self, server, path):
        # A new client's first request has the id 1.
        client = PlatformMcpClient(token=TOKEN, base_url=server.base_url, **CLIENT)
        server.mode = "boolid"
        args = {
            "integrated_account_id": ACCOUNT,
            "unified_model": "crm",
            "resource": "x",
        }
        if path == "sync":
            result = client.call_tool("list_unified_records", args)
        else:
            result = await client.acall_tool("list_unified_records", args)
        assert server.calls()[0].body["id"] == 1
        assert result["content"][0]["text"] == '"right"'

    async def test_json_nested_too_deep_fails_as_a_platform_mcp_error(
        self, server, path
    ):
        server.mode = "deepjson"
        with pytest.raises(PlatformMcpError, match="HTTP 200"):
            await load(server, path)


class TestTheTokenStaysOut:
    async def test_of_a_result_that_echoes_it(self, server, path):
        tool = by_name(await load(server, path), "list_unified_records")
        output = await run(
            tool, path, {"unified_model": "crm", "resource": "echoresult"}
        )
        assert TOKEN not in output
        assert "Bearer [token]" in output

    async def test_of_the_exception_chain(self, path):
        client = PlatformMcpClient(token=TOKEN, base_url="http://127.0.0.1:9", **CLIENT)
        with pytest.raises(PlatformMcpError) as error:
            if path == "sync":
                client.list_tools()
            else:
                await client.alist_tools()
        assert error.value.__context__ is None
        assert error.value.__cause__ is None

    @pytest.mark.parametrize("token", ["abc\\def", 'abc"def', "abc,def"])
    def test_a_token_json_would_escape_is_refused(self, token):
        with pytest.raises(PlatformMcpError, match="bearer token"):
            PlatformMcpClient(token=token, **CLIENT)

    @pytest.mark.parametrize(
        ("base_url", "resource"),
        [
            ("http://127.0.0.1:9", None),  # connection refused
            (None, "echoerr"),  # a JSON-RPC error
            (None, "huge"),  # too large, raised while reading
        ],
    )
    async def test_of_the_locals_a_crash_reporter_records(
        self, server, path, base_url, resource
    ):
        # Sentry and others record every frame's locals on an error's traceback.
        client = PlatformMcpClient(
            token=TOKEN, base_url=base_url or server.base_url, **CLIENT
        )
        args = {"integrated_account_id": ACCOUNT, "resource": resource}
        with pytest.raises(PlatformMcpError) as error:
            if path == "sync":
                client.call_tool("list_unified_records", args)
            else:
                await client.acall_tool("list_unified_records", args)
        # The package's own frames; the caller's locals are the caller's.
        report = "\n".join(
            f"{name} = {value!r}"
            for frame, _ in traceback.walk_tb(error.value.__traceback__)
            if "truto_agent_core" in frame.f_code.co_filename
            for name, value in frame.f_locals.items()
        )
        assert "headers = " in report
        assert TOKEN not in report

    async def test_of_error_data(self, server, path):
        client = PlatformMcpClient(token=TOKEN, base_url=server.base_url, **CLIENT)
        args = {"integrated_account_id": ACCOUNT, "resource": "echoerr"}
        with pytest.raises(PlatformMcpError) as error:
            if path == "sync":
                client.call_tool("list_unified_records", args)
            else:
                await client.acall_tool("list_unified_records", args)
        assert error.value.data == {"sent": ["Bearer [token]"]}

    def test_a_server_error_that_is_not_text_is_redacted(self):
        client = PlatformMcpClient(token=TOKEN, **CLIENT)
        with pytest.raises(PlatformMcpError) as error:
            client._result(
                "tools/call", 200, {"error": {"message": {"echo": f"Bearer {TOKEN}"}}}
            )
        assert TOKEN not in str(error.value)


class TestArgumentsAreCheckedAgainstTheSchema:
    @pytest.mark.parametrize(
        ("args", "message"),
        [
            ({"unified_model": "crm"}, "missing arguments: resource"),
            ({"unified_model": "crm", "resource": None}, "missing arguments"),
            ({"unified_model": "crm", "resource": 1}, "resource must be of type"),
            ({"unified_model": "crm", "resource": True}, "resource must be of type"),
            (
                {"unified_model": "crm", "resource": "x", "query": []},
                "query must be of type object",
            ),
            (
                {"unified_model": "crm", "resource": "x", "self": {}},
                "unknown arguments: self",
            ),
        ],
    )
    async def test_refuses_before_any_request(self, server, path, args, message):
        tool = by_name(await load(server, path), "list_unified_records")
        output = json.loads(await run(tool, path, args))
        assert output["error"] == "INVALID_ARGUMENTS"
        assert message in output["message"]
        assert server.calls() == []

    async def test_a_null_optional_argument_is_left_out(self, server, path):
        tool = by_name(await load(server, path), "list_unified_records")
        await run(tool, path, {"unified_model": "crm", "resource": "x", "query": None})
        assert "query" not in server.calls()[0].body["params"]["arguments"]

    async def test_nan_is_refused_without_a_request(self, server, path):
        output = await list_contacts(server, path, query={"limit": float("nan")})
        assert output["error"] == "TOOL_FAILED"
        assert server.calls() == []
