# Truto Python Toolset

Give your AI agent tools over your customers' connected SaaS apps, through [Truto](https://truto.one)'s unified APIs.

One set of tools works for every app in a category. The same `list_unified_records` call lists contacts from whichever CRM your customer connected, and the records come back in one shape.

| Package | For | Install |
| --- | --- | --- |
| [langchain-truto](packages/langchain) | LangChain and LangGraph | `pip install langchain-truto` |
| [truto-crewai](packages/crewai) | CrewAI | `pip install truto-crewai` |
| [truto-agent-core](packages/core) | The shared core both use. You don't install it yourself. | |

For TypeScript (LangChain.js, Vercel AI SDK, Mastra, OpenAI Agents), see [truto-langchainjs-toolset](https://github.com/trutohq/truto-langchainjs-toolset).

## Quick start

You need a Truto API token ([create one](https://truto.one/docs/guides/api-tokens/creating-api-tokens)) and the ID of a connected account, which Truto calls an integrated account ([connect one](https://truto.one/docs/guides/integrated-accounts/connecting-an-account)).

```bash
pip install langchain-truto langchain langchain-openai
```

```python
import os

from langchain.agents import create_agent
from langchain_truto import get_unified_tools

tools = get_unified_tools(
    "your-integrated-account-id",
    token=os.environ["TRUTO_API_TOKEN"],
    unified_model="crm",
)

agent = create_agent("openai:gpt-5", tools=tools)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Who are my five newest contacts?"}]}
)
print(result["messages"][-1].content)
```

The [CrewAI package](packages/crewai) works the same way.

## How the tools behave

- **Read-only by default.** You get `list_unified_records` and `get_unified_record`. The tools that create, update or delete records, and `run_unified_method`, are given only when you name them.
- **One account, fixed.** Every call goes to the account you pass in. The model never sees the account ID and can't change it.
- **Errors go back to the model.** A bad argument or the app's own API error comes back as text, so the model can read it and try again. Your API token is removed from any error text.
- **Limits.** A query can have at most 100 parameters, and a result over 100,000 characters is refused, so one call can't flood the model's context. Each request times out after 120 seconds.

The tools call Truto's [Platform MCP server](https://truto.one/docs/guides/assistant/platform-mcp-server), so the API token needs the `platform:operate` scope. API tokens have it.

## Development

The repository is a [uv](https://docs.astral.sh/uv/) workspace.

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests run against a fake Platform MCP server on localhost, so they need no Truto account.

## Releasing

Bump `version` in a package's `pyproject.toml` and merge to `main`. The workflow tests and builds every package, then publishes each one whose version isn't on PyPI yet, through PyPI trusted publishing (no stored token). Each package publishes from its own GitHub environment (`pypi-truto-agent-core`, `pypi-langchain-truto`, `pypi-truto-crewai`), with `truto-agent-core` first.

When a package needs a change in `truto-agent-core`, bump `truto-agent-core` first or in the same change, and raise the package's lower bound on it.

## License

MIT
