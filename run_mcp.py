"""Watch ScoutBot call a tool it did not write: ``get_order_status`` from a separate MCP server.

The provider launches ``order_status_server.py`` as a subprocess over stdio. Two tickets: a
real order (the model calls the tool and reports the status) and a missing one (the tool
returns ``found: false`` and the model says so plainly). Makes real Anthropic calls.

Usage:
    uv run python run_mcp.py
"""
import sys
from pathlib import Path

from dotenv import load_dotenv

from scoutbot import AgentResult, run_agent_loop
from scoutbot.mcp_client import MCPToolProvider, stdio_provider

#: The example MCP server, launched with the current interpreter.
SERVER_SCRIPT = Path(__file__).parent / "order_status_server.py"

#: (ticket id, customer id, ticket text).
TICKETS = [
    ("MCP-1", "1001", "Hi, where is my order ORD-1001 right now? When will it arrive?"),
    ("MCP-2", "1002", "My order ORD-9999 never showed up. Where is it?"),
]


def decline_escalation(reason: str) -> bool:
    """Auto-decline escalations so the demo never waits for input."""
    print(f"           (escalation requested: {reason!r} - auto-declined for the demo)")
    return False


def print_tools(mcp: MCPToolProvider) -> None:
    """Print the tools the MCP server publishes, as the model will see them."""
    print("MCP tools discovered:")
    for tool in mcp.tool_schemas():
        print(f"  - {tool['name']}: {tool['input_schema']['properties']}")
    print()


def print_trace(result: AgentResult, mcp: MCPToolProvider) -> None:
    """Print each step, marking the ones run by the MCP server.

    Args:
        result: The agent loop result.
        mcp: The provider, to tell MCP tools from native ones.
    """
    for i, step in enumerate(result.steps, start=1):
        print(f"  Step {i} - Thought: {step.thought}")
        if step.action:
            origin = "MCP" if mcp.has_tool(step.action) else "native"
            print(f"           Action [{origin}]: {step.action}({step.action_input})")
            print(f"           Observation: {step.observation}")
    print(f"  Final answer: {result.final_answer}")
    print()


def run_tickets(mcp: MCPToolProvider) -> None:
    """List the server's tools, then run every demo ticket through the loop.

    Args:
        mcp: A connected provider (any transport).
    """
    print_tools(mcp)
    for ticket_id, customer_id, text in TICKETS:
        print(f"=== {ticket_id} (customer {customer_id}): {text}")
        result = run_agent_loop(
            text, customer_id, approve_fn=decline_escalation, ticket_id=ticket_id, mcp=mcp
        )
        print_trace(result, mcp)


def main() -> None:
    """Run the demo against the order server over stdio."""
    load_dotenv()
    run_tickets(stdio_provider(sys.executable, [str(SERVER_SCRIPT)]))


if __name__ == "__main__":
    main()
