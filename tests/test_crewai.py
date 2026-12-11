"""CrewAI wiring on top of the core (test_core.py covers the rest).

``run`` and ``arun`` validate the arguments against the tool's pydantic model
first, and ``to_structured_tool().invoke`` is the path a crew's agent takes.
"""

from __future__ import annotations

import json
import re

import pytest
from fake_platform_mcp import ACCOUNT, OTHER_ACCOUNT, TOKEN
from truto_crewai import UNIFIED_TOOL_NAMES, aget_unified_tools, get_unified_tools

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


def test_the_model_sees_arguments_without_the_account(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    fields = tool.args_schema.model_fields
    assert "integrated_account_id" not in fields
    assert fields["unified_model"].is_required()
    assert fields["unified_model"].description == "A unified model."
    assert not fields["query"].is_required()
    assert "integrated_account_id" not in tool.description


def test_calls_the_pinned_account(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    assert json.loads(tool.run(**CONTACTS))["result"][0]["account"] == ACCOUNT


@pytest.mark.parametrize("via", ["run", "structured"])
def test_an_account_the_model_sends_never_reaches_truto(server, via):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    args = {**CONTACTS, "integrated_account_id": OTHER_ACCOUNT}
    if via == "run":
        output = tool.run(**args)
    else:
        output = tool.to_structured_tool().invoke(json.dumps(args))
    assert json.loads(output)["result"][0]["account"] == ACCOUNT
    calls = server.calls()
    assert len(calls) == 1
    assert calls[0].body["params"]["arguments"]["integrated_account_id"] == ACCOUNT


def test_fields_the_model_leaves_out_are_not_sent_as_null(server):
    tools = get_unified_tools(ACCOUNT, **config(server), tools=["run_unified_method"])
    tools[0].run(**CONTACTS, method="search")
    sent = server.calls()[0].body["params"]["arguments"]
    assert "query" not in sent
    assert "body" not in sent


def test_passes_query_and_body_through(server):
    tools = get_unified_tools(
        ACCOUNT, **config(server), tools=["create_unified_record"]
    )
    output = json.loads(
        tools[0].run(**CONTACTS, body={"name": "Ada"}, query={"a": "b"})
    )
    assert output["result"][0]["body"] == {"name": "Ada"}
    assert output["result"][0]["query"] == {"a": "b"}


def test_a_missing_required_argument_is_refused_before_any_request(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    # CrewAI 1.10 and later refuse it in run(); earlier versions pass it
    # through, and the tool refuses it itself.
    try:
        output = tool.run(unified_model="crm")
    except ValueError as error:
        assert "resource" in str(error)
    else:
        assert json.loads(output)["error"] == "INVALID_ARGUMENTS"
    output = json.loads(tool._run(unified_model="crm"))
    assert output["error"] == "INVALID_ARGUMENTS"
    assert "resource" in output["message"]
    assert server.calls() == []


def test_the_tool_drops_an_account_it_is_handed_unvalidated(server):
    # What CrewAI before 1.10 hands _run: the model's arguments as sent.
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    tool._run(**CONTACTS, integrated_account_id=OTHER_ACCOUNT)
    sent = server.calls()[0].body["params"]["arguments"]
    assert sent["integrated_account_id"] == ACCOUNT


async def test_runs_async(server):
    tools = await aget_unified_tools(ACCOUNT, **config(server))
    tool = by_name(tools, "list_unified_records")
    output = await tool.arun(**CONTACTS)
    assert json.loads(output)["result"][0]["account"] == ACCOUNT


def test_a_failed_request_comes_back_as_text(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    server.mode = "html500"
    assert json.loads(tool.run(**CONTACTS))["error"] == "TOOL_FAILED"


def test_a_query_that_names_the_account_is_refused(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    output = tool.run(**CONTACTS, query={"integrated_account_id[0]": "x"})
    assert json.loads(output)["error"] == "INVALID_ARGUMENTS"
    assert server.calls() == []


def test_names_itself_truto_crewai(server):
    tool = by_name(get_unified_tools(ACCOUNT, **config(server)), "list_unified_records")
    tool.run(**CONTACTS)
    assert re.fullmatch(
        r"truto-crewai/\d+\.\d+\.\d+", server.calls()[0].headers["user-agent"]
    )


def test_objects_are_shown_to_the_model_as_json_strings(server):
    # CrewAI sends tool schemas in strict mode, where an object with no listed
    # fields can only be empty.
    tools = get_unified_tools(
        ACCOUNT, **config(server), tools=["create_unified_record"]
    )
    properties = tools[0].args_schema.model_json_schema()["properties"]
    for key in ("query", "body"):
        shown = properties[key]
        types = [shown.get("type")] + [s.get("type") for s in shown.get("anyOf", [])]
        assert "object" not in types
        assert "string" in types


def test_a_json_string_body_is_sent_as_an_object(server):
    tools = get_unified_tools(
        ACCOUNT, **config(server), tools=["create_unified_record"]
    )
    output = json.loads(
        tools[0].run(**CONTACTS, body='{"name": "Ada"}', query='{"a": "b"}')
    )
    assert output["result"][0]["body"] == {"name": "Ada"}
    assert output["result"][0]["query"] == {"a": "b"}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("{not json", "body must be JSON"),
        ("[1]", "body must be an object"),
        ("[" * 100_000, "body must be JSON"),  # too deep for the parser
    ],
)
def test_a_body_that_is_not_a_json_object_is_refused(server, body, message):
    tools = get_unified_tools(
        ACCOUNT, **config(server), tools=["create_unified_record"]
    )
    output = json.loads(tools[0].run(**CONTACTS, body=body))
    assert output["error"] == "INVALID_ARGUMENTS"
    assert message in output["message"]
    assert server.calls() == []


def test_renamed_arguments_never_share_a_field():
    from truto_crewai import _args_model

    class Definition:
        name = "t"
        input_schema = {
            "properties": {
                "bad-key": {"type": "string"},
                "argument_0": {"type": "string"},
            },
            "required": [],
        }

    model, renamed, _ = _args_model(Definition())
    assert len(model.model_fields) == 2
    assert renamed == {"argument_1": "bad-key"}
