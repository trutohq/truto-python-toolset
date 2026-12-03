# Truto Python Toolset

Truto's unified APIs as tools for Python agent frameworks. One set of tools works for every app in a category: the same `list_unified_records` call lists contacts from whichever CRM your customer connected.

| Package | Framework |
| --- | --- |
| [truto-langchain](packages/langchain) | LangChain and LangGraph |
| [truto-crewai](packages/crewai) | CrewAI |
| [truto-agent-core](packages/core) | The shared core both depend on |

Each package's README shows how to use it.

## Development

The repo is a [uv](https://docs.astral.sh/uv/) workspace.

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests run against a fake Platform MCP server on localhost, so they need no Truto account.

## Releasing

Bump `version` in a package's `pyproject.toml` and merge to `main`. The publish workflow builds and tests every package, then publishes each one whose version isn't on PyPI yet. Bump `truto-agent-core` first, or together with, a package that needs its change, and raise the lower bound on `truto-agent-core` in that package.

## License

MIT
