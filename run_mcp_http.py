"""Same demo as ``run_mcp.py``, but over HTTP to an order server that is already running.

Start the server first, in another terminal:
    uv run python order_status_server.py --transport http

Then:
    uv run python run_mcp_http.py [--url http://127.0.0.1:8000/mcp] [--check]

``--check`` only lists the tools and calls ``get_order_status`` directly (no model, no API
key): a quick availability test of the server.
"""
import argparse

from dotenv import load_dotenv

from run_mcp import print_tools, run_tickets
from scoutbot.mcp_client import http_provider

DEFAULT_URL = "http://127.0.0.1:8000/mcp"


def main() -> None:
    """Check the HTTP server, then optionally run the demo tickets through the loop."""
    parser = argparse.ArgumentParser(description="ScoutBot as an MCP client over HTTP.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--check", action="store_true", help="availability check only")
    args = parser.parse_args()

    mcp = http_provider(args.url)
    if args.check:
        print_tools(mcp)
        for order_id in ("ORD-1001", "ORD-9999"):
            observation = mcp.call("get_order_status", {"order_id": order_id})
            print(f"get_order_status({order_id!r}) -> {observation}")
        return

    load_dotenv()
    run_tickets(mcp)


if __name__ == "__main__":
    main()
