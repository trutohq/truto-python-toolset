from __future__ import annotations

import pytest
from fake_platform_mcp import FakePlatformMcp, start


@pytest.fixture(scope="session")
def _server():
    fake, server = start()
    yield fake
    fake.release.set()
    server.shutdown()


@pytest.fixture
def server(_server: FakePlatformMcp) -> FakePlatformMcp:
    """The fake Platform MCP server, reset for each test."""
    _server.mode = "ok"
    _server.seen.clear()
    return _server
