"""Tests for the MCP client (``scoutbot.mcp_client``), all over the in-memory transport."""
from contextlib import asynccontextmanager

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

from scoutbot.mcp_client import (
    MCPToolProvider,
    in_memory_provider,
    to_observation,
)

ORDERS = {"ORD-1": {"order_id": "ORD-1", "status": "shipped", "carrier": "DHL"}}


def make_server() -> FastMCP:
    """A tiny order server: one lookup tool and one tool that always raises."""
    server = FastMCP("test-orders")

    @server.tool()
    def get_order_status(order_id: str) -> dict:
        """Look up one order by id."""
        order = ORDERS.get(order_id)
        if order is None:
            return {"found": False, "order_id": order_id}
        return {"found": True, **order}

    @server.tool()
    def broken_tool(order_id: str) -> dict:
        """Always fails."""
        raise ValueError("database is down")

    return server


@pytest.fixture
def provider() -> MCPToolProvider:
    """A provider wired to :func:`make_server` in memory."""
    return in_memory_provider(make_server())


def test_schemas_are_translated_to_anthropic_shape(provider):
    schemas = {schema["name"]: schema for schema in provider.tool_schemas()}

    assert set(schemas) == {"get_order_status", "broken_tool"}
    tool = schemas["get_order_status"]
    assert set(tool) == {"name", "description", "input_schema"}
    assert tool["description"] == "Look up one order by id."
    assert tool["input_schema"]["type"] == "object"
    assert tool["input_schema"]["properties"]["order_id"]["type"] == "string"
    assert tool["input_schema"]["required"] == ["order_id"]


def test_has_tool(provider):
    assert provider.has_tool("get_order_status")
    assert not provider.has_tool("look_up_customer")


def test_call_returns_structured_result(provider):
    assert provider.call("get_order_status", {"order_id": "ORD-1"}) == {
        "found": True,
        "order_id": "ORD-1",
        "status": "shipped",
        "carrier": "DHL",
    }


def test_not_found_is_data(provider):
    assert provider.call("get_order_status", {"order_id": "ORD-404"}) == {
        "found": False,
        "order_id": "ORD-404",
    }


def test_raising_tool_becomes_error_observation(provider):
    observation = provider.call("broken_tool", {"order_id": "ORD-1"})

    assert set(observation) == {"error"}
    assert "database is down" in observation["error"]


def test_failed_connection_becomes_error_observation():
    @asynccontextmanager
    async def dead_server():
        raise ConnectionError("server process exited")
        yield  # pragma: no cover - makes this an async generator

    observation = MCPToolProvider(dead_server).call("get_order_status", {"order_id": "ORD-1"})

    assert "server process exited" in observation["error"]


def test_to_observation_handles_non_object_payloads():
    def text_result(text, is_error=False):
        return CallToolResult(content=[TextContent(type="text", text=text)], isError=is_error)

    assert to_observation(text_result("[1, 2]")) == {"result": [1, 2]}
    assert to_observation(text_result("plain text")) == {"result": "plain text"}
    assert to_observation(CallToolResult(content=[], structuredContent={"a": 1})) == {"a": 1}
