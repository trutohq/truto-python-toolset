# langchain-truto

Give your [LangChain](https://python.langchain.com) or LangGraph agent tools over your customers' connected SaaS apps, through [Truto](https://truto.one)'s unified APIs.

One set of tools works for every app in a category. The same `list_unified_records` call lists contacts from whichever CRM your customer connected, and the records come back in one shape.

## Installation

```bash
pip install langchain-truto
```

It works with `langchain-core` 0.3.36 and later, including 1.x, on Python 3.10 or later. The example below also uses `langchain` and `langchain-openai`.

## Before you start

- A Truto API token: [create one](https://truto.one/docs/guides/api-tokens/creating-api-tokens).
- The ID of a connected account, which Truto calls an integrated account: [connect one](https://truto.one/docs/guides/integrated-accounts/connecting-an-account).

## Usage

```python
import os

from langchain.agents import create_agent
from langchain_truto import get_unified_tools

tools = get_unified_tools(
    "your-integrated-account-id",
    token=os.environ["TRUTO_API_TOKEN"],
    unified_model="crm",  # optional: the model then only picks the resource, e.g. contacts
)

agent = create_agent("openai:gpt-5", tools=tools)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Who are my five newest contacts?"}]}
)
print(result["messages"][-1].content)
```

`get_unified_tools` returns a list of LangChain tools, so you can also give them to a LangGraph graph or to `model.bind_tools`. It makes one request to Truto to load the tools, and fails right away if the token is rejected.

In async code, use `await aget_unified_tools(...)`. The tools themselves run either way (`invoke` or `ainvoke`).

To let the agent create and update records too, name the tools:

```python
tools = get_unified_tools(
    "your-integrated-account-id",
    token=os.environ["TRUTO_API_TOKEN"],
    tools=[
        "list_unified_records",
        "get_unified_record",
        "create_unified_record",
        "update_unified_record",
    ],
)
```

## Parameters

`get_unified_tools(integrated_account_id, *, token, base_url=None, unified_model=None, tools=None)`

- `integrated_account_id` (str): the connected account every call goes to. The model never sees it and can't change it.
- `token` (str): a Truto API token. It needs the `platform:operate` scope, which API tokens have.
- `base_url` (str, optional): defaults to `https://api.truto.one`.
- `unified_model` (str, optional): pins the unified model, such as `crm` or `ticketing`. Without it, the model passes the unified model on each call.
- `tools` (list of str, optional): the tools to give, from `UNIFIED_TOOL_NAMES`. Defaults to the read tools, `list_unified_records` and `get_unified_record`.

## Tools

| Tool | What it does |
| --- | --- |
| `list_unified_records` | Lists records of a resource, such as `crm` contacts |
| `get_unified_record` | Gets one record by ID |
| `create_unified_record` | Creates a record |
| `update_unified_record` | Updates a record |
| `delete_unified_record` | Deletes a record |
| `run_unified_method` | Runs a custom method of a resource, which can change data |

Only the read tools are given unless you name the others in `tools`. Treat `run_unified_method` as a write tool.

Tools return their result as JSON text. Errors, such as a bad argument or the app's own API error, come back as text too, so the model can read them and try again. Your API token is removed from any error text.

A query can have at most 100 parameters, and a result over 100,000 characters is refused, so one call can't flood the model's context. Each request times out after 120 seconds.

The tools call Truto's [Platform MCP server](https://truto.one/docs/guides/assistant/platform-mcp-server).

## License

MIT
