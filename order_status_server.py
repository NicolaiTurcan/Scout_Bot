"""Example MCP server that publishes one order-status tool.

A separate program, not part of the ``scoutbot`` package: ScoutBot never imports it, it only
talks to it over MCP. The tool's JSON schema is derived by FastMCP from the type hints.

Usage:
    uv run python order_status_server.py                    # stdio (spawned by run_mcp.py)
    uv run python order_status_server.py --transport http   # http://127.0.0.1:8000/mcp
    uv run mcp dev order_status_server.py                   # MCP Inspector
"""
import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

#: Mock order database, keyed by order id.
ORDERS_PATH = Path(__file__).parent / "mock_orders.json"

mcp = FastMCP("order-status", log_level="WARNING")


def _load_orders() -> dict[str, dict]:
    """Read the mock order database from disk."""
    return json.loads(ORDERS_PATH.read_text(encoding="utf-8"))


@mcp.tool()
def get_order_status(order_id: str) -> dict:
    """Look up the current shipping status of one order by its order id (e.g. ORD-1001).

    Args:
        order_id: The order id the customer gave.

    Returns:
        ``{"found": True, ...order fields}``, or ``{"found": False, "order_id": ...}`` if the
        order does not exist.
    """
    order = _load_orders().get(order_id.strip().upper())
    if order is None:
        return {"found": False, "order_id": order_id}
    return {"found": True, **order}


def main() -> None:
    """Serve the tool over stdio (default) or streamable HTTP."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.transport == "http":
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
