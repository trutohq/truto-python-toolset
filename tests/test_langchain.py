"""LangChain wiring on top of the core (test_core.py covers the rest).

``invoke`` and ``ainvoke`` are how LangChain runs a tool, and a ToolCall is
what a chat model hands it.
"""

from __future__ import annotations

import json
import re

import pytest
from fake_platform_mcp import ACCOUNT, OTHER_ACCOUNT, TOKEN
from truto_langchain import UNIFIED_TOOL_NAMES, aget_unified_tools, get_unified_tools

CONTACTS = {"unified_model": "crm", "resource": "contacts"}


def by_name(tools, name):
    return next(t for t in tools if t.name == name)


def config(server):
    return {"token": TOKEN, "base_url": server.base_url}


def test_gives_the_read_tools_by_default_the_rest_by_name(server):
    read = get_unified_tools(ACCOUNT, **config(server))
    assert sorted(t.name for t in read) == [
        "get_unified_record",
        "list_unified_records",
    ]
    every = get_unified_tools(ACCOUNT, **config(server), tools=list(UNIFIED_TOOL_NAMES))
    assert len(every) == 6


def test_the_model_sees_a_schema_without_the_account(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    properties = tool.tool_call_schema["properties"]
    assert "integrated_account_id" not in properties
    assert "resource" in properties


def test_calls_the_pinned_account(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    assert json.loads(tool.invoke(CONTACTS))["result"][0]["account"] == ACCOUNT


def test_an_account_the_model_sends_never_reaches_truto(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    message = tool.invoke(
        {
            "type": "tool_call",
            "id": "call-1",
            "name": tool.name,
            "args": {**CONTACTS, "integrated_account_id": OTHER_ACCOUNT},
        }
    )
    assert json.loads(message.content)["result"][0]["account"] == ACCOUNT
    calls = server.calls()
    assert len(calls) == 1
    assert calls[0].body["params"]["arguments"]["integrated_account_id"] == ACCOUNT


def test_passes_query_and_body_through(server):
    tools = get_unified_tools(
        ACCOUNT, **config(server), tools=["create_unified_record"]
    )
    output = json.loads(
        tools[0].invoke({**CONTACTS, "body": {"name": "Ada"}, "query": {"a": "b"}})
    )
    assert output["result"][0]["body"] == {"name": "Ada"}
    assert output["result"][0]["query"] == {"a": "b"}


async def test_runs_async(server):
    tools = await aget_unified_tools(ACCOUNT, **config(server))
    tool = by_name(tools, "list_unified_records")
    assert json.loads(await tool.ainvoke(CONTACTS))["result"][0]["account"] == ACCOUNT
    # Both the tool list and the call went out without blocking.
    assert [s.body["method"] for s in server.seen] == ["tools/list", "tools/call"]


def test_a_failed_request_comes_back_as_text(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    server.mode = "html500"
    assert json.loads(tool.invoke(CONTACTS))["error"] == "TOOL_FAILED"


def test_a_query_that_names_the_account_is_refused(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    output = tool.invoke({**CONTACTS, "query": {"integrated_account_id": "x"}})
    assert json.loads(output)["error"] == "INVALID_ARGUMENTS"
    assert server.calls() == []


def test_names_itself_truto_langchain(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    tool.invoke(CONTACTS)
    assert re.fullmatch(
        r"truto-langchain/\d+\.\d+\.\d+", server.calls()[0].headers["user-agent"]
    )


def test_refuses_an_unknown_tool(server):
    with pytest.raises(ValueError, match="Unknown unified tool"):
        get_unified_tools(ACCOUNT, **config(server), tools=["run_proxy_method"])


@pytest.mark.parametrize("name", ["self", "run_manager", "config", "callbacks"])
async def test_an_argument_named_like_a_parameter_comes_back_as_text(server, name):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    args = {**CONTACTS, name: {}}
    for output in (tool.invoke(args), await tool.ainvoke(args)):
        assert json.loads(output)["error"] == "INVALID_ARGUMENTS"
    assert server.calls() == []


def test_the_schema_is_the_servers_own(server):
    from langchain_core.utils.function_calling import convert_to_openai_tool

    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    parameters = convert_to_openai_tool(tool)["function"]["parameters"]
    assert parameters["properties"]["query"] == {"type": "object"}
    assert parameters["required"] == ["unified_model", "resource"]
