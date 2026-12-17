"""Connect the graph to the MCP server through langchain-mcp-adapters.

The server runs as a stdio subprocess. We keep ONE session open for the app's
lifetime (the default `get_tools()` would spawn a process per tool call).
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

SERVER_NAME = "research-tools"


def mcp_connections() -> dict:
    return {
        SERVER_NAME: {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "app.mcp_server"],
        }
    }


@asynccontextmanager
async def mcp_tools() -> AsyncIterator[list[BaseTool]]:
    client = MultiServerMCPClient(mcp_connections())
    async with client.session(SERVER_NAME) as session:
        yield await load_mcp_tools(session)
