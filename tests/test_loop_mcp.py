"""Tests for MCP tools inside the agent loop: offered to the model and dispatched to the server."""
import json

from fakes import response, text_block, tool_use_block
from mcp.server.fastmcp import FastMCP

from scoutbot.agent import ALL_TOOLS, run_agent_loop
from scoutbot.mcp_client import in_memory_provider


def make_provider():
    """An in-memory provider for a server publishing ``get_order_status``."""
    server = FastMCP("test-orders")

    @server.tool()
    def get_order_status(order_id: str) -> dict:
        """Look up one order by id."""
        return {"found": True, "order_id": order_id, "status": "shipped"}

    return in_memory_provider(server)


def ask_for_order(messages_create):
    """Make the fake model call ``get_order_status`` once, then answer."""
    messages_create.side_effect = [
        response(
            text_block("Let me check the order."),
            tool_use_block("get_order_status", {"order_id": "ORD-1"}, tool_use_id="toolu_7"),
        ),
        response(text_block("Your order ORD-1 has shipped.")),
    ]


def test_loop_offers_mcp_tools_next_to_native_ones(messages_create):
    messages_create.return_value = response(text_block("Done."))

    run_agent_loop("Where is my order?", customer_id="1001", mcp=make_provider())

    tool_names = [tool["name"] for tool in messages_create.call_args.kwargs["tools"]]
    assert tool_names == [*(tool["name"] for tool in ALL_TOOLS), "get_order_status"]


def test_loop_dispatches_mcp_tool_to_provider(messages_create):
    ask_for_order(messages_create)

    result = run_agent_loop("Where is my order ORD-1?", customer_id="1001", mcp=make_provider())

    assert result.final_answer == "Your order ORD-1 has shipped."
    assert result.steps[0].action == "get_order_status"
    assert result.steps[0].observation == {
        "found": True,
        "order_id": "ORD-1",
        "status": "shipped",
    }
    # The server's result is fed back to the model as the tool_result.
    tool_result = messages_create.call_args_list[1].kwargs["messages"][2]["content"][0]
    assert tool_result["tool_use_id"] == "toolu_7"
    assert json.loads(tool_result["content"])["status"] == "shipped"


def test_without_provider_mcp_tool_is_unknown(messages_create):
    ask_for_order(messages_create)

    result = run_agent_loop("Where is my order ORD-1?", customer_id="1001")

    assert result.steps[0].observation == {"error": "Unknown tool: get_order_status"}
    assert messages_create.call_args.kwargs["tools"] == ALL_TOOLS
