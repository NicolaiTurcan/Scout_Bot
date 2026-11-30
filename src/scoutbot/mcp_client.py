"""MCP client side: tools published by a separate server, usable by the agent loop.

:class:`MCPToolProvider` exposes what the loop needs - ``tool_schemas()``, ``has_tool(name)``
and ``call(name, args)`` - and hides the protocol behind them.

Design choices:

- An MCP tool (``name``, ``description``, ``inputSchema``) maps onto an Anthropic tool
  (``name``, ``description``, ``input_schema``) almost by renaming: both use JSON Schema.
- The MCP client is async, the loop is sync. Each operation runs to completion with
  ``asyncio.run`` (connect, list or call, close), so the loop stays sync. A production client
  would keep one pooled session open instead of connecting per call. Because of
  ``asyncio.run``, the provider must not be used from inside a running event loop.
- A tool's result becomes an Observation dict: JSON text is parsed back, an error result or a
  failed connection becomes ``{"error": ...}`` so the model can react like to any failed tool.
- One provider class, several transports: :func:`stdio_provider` (subprocess, demo),
  :func:`http_provider` (running server) and :func:`in_memory_provider` (tests, no I/O).
"""
import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult, TextContent, Tool

#: Opens an initialized client session; used once per provider operation.
Connector = Callable[[], AbstractAsyncContextManager[ClientSession]]


def to_anthropic_tool(tool: Tool) -> dict:
    """Translate an MCP tool description into the Anthropic tool shape.

    Args:
        tool: A tool as listed by an MCP server.

    Returns:
        ``{"name", "description", "input_schema"}`` for the Messages API ``tools`` list.
    """
    return {
        "name": tool.name,
        "description": tool.description or "",
        "input_schema": tool.inputSchema,
    }


def to_observation(result: CallToolResult) -> dict:
    """Turn an MCP tool result into an Observation dict for the loop.

    Args:
        result: The server's reply to ``call_tool``.

    Returns:
        ``{"error": ...}`` for an error result; otherwise the parsed JSON dict, or
        ``{"result": value}`` when the payload is not a JSON object.
    """
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))
    if result.isError:
        return {"error": text or "MCP tool reported an error."}
    if text:
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return {"result": text}
        return value if isinstance(value, dict) else {"result": value}
    # No text content: fall back to structured output, if the server sent any.
    if result.structuredContent is not None:
        return dict(result.structuredContent)
    return {"result": None}


class MCPToolProvider:
    """Sync facade over an MCP server's tools, for the agent loop."""

    def __init__(self, connect: Connector):
        """Create a provider.

        Args:
            connect: Factory returning an async context manager that yields an initialized
                ``ClientSession``.
        """
        self._connect = connect
        self._tools: list[Tool] | None = None

    def _run(self, operation: Callable[[ClientSession], Any]) -> Any:
        """Open a session, await ``operation(session)``, close the session.

        Args:
            operation: Coroutine function taking the session.

        Returns:
            Whatever ``operation`` returned.
        """
        async def runner():
            async with self._connect() as session:
                return await operation(session)

        return asyncio.run(runner())

    def _list_tools(self) -> list[Tool]:
        """Return the server's tools, listed once and cached."""
        if self._tools is None:
            self._tools = self._run(_all_tools)
        return self._tools

    def tool_schemas(self) -> list[dict]:
        """Return the server's tools in the Anthropic tool shape."""
        return [to_anthropic_tool(tool) for tool in self._list_tools()]

    def has_tool(self, name: str) -> bool:
        """Return whether the server publishes a tool called ``name``."""
        return any(tool.name == name for tool in self._list_tools())

    def call(self, name: str, args: dict) -> dict:
        """Forward one tool call to the server.

        Args:
            name: Tool name.
            args: Tool input dict from the model.

        Returns:
            The Observation dict; ``{"error": ...}`` if the tool or the connection failed.
        """
        try:
            result = self._run(lambda session: session.call_tool(name, args))
        except Exception as exc:  # noqa: BLE001 - any transport failure becomes data
            return {"error": f"MCP call to {name!r} failed: {exc}"}
        return to_observation(result)


async def _all_tools(session: ClientSession) -> list[Tool]:
    """List every tool of a session, following pagination cursors."""
    tools: list[Tool] = []
    cursor = None
    while True:
        page = await session.list_tools(cursor=cursor)
        tools.extend(page.tools)
        cursor = page.nextCursor
        if not cursor:
            return tools


def stdio_provider(
    command: str, args: Sequence[str] = (), env: dict[str, str] | None = None
) -> MCPToolProvider:
    """Build a provider that launches the server as a subprocess and talks over stdio.

    Args:
        command: Executable to run, e.g. ``sys.executable``.
        args: Its arguments, e.g. the server script path.
        env: Environment for the subprocess; ``None`` uses the MCP SDK's safe default.

    Returns:
        A provider; each operation starts and stops one server process.
    """
    params = StdioServerParameters(command=command, args=list(args), env=env)

    @asynccontextmanager
    async def connect() -> AsyncIterator[ClientSession]:
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session

    return MCPToolProvider(connect)


def http_provider(url: str) -> MCPToolProvider:
    """Build a provider for a server already running with the streamable HTTP transport.

    Args:
        url: The server's MCP endpoint, e.g. ``http://127.0.0.1:8000/mcp``.

    Returns:
        A provider; each operation opens one HTTP session.
    """

    @asynccontextmanager
    async def connect() -> AsyncIterator[ClientSession]:
        async with (
            streamable_http_client(url) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session

    return MCPToolProvider(connect)


def in_memory_provider(server: FastMCP) -> MCPToolProvider:
    """Build a provider wired straight to an in-process FastMCP server (no subprocess, no network).

    Args:
        server: The FastMCP instance to connect to.

    Returns:
        A provider for offline tests.
    """
    return MCPToolProvider(lambda: create_connected_server_and_client_session(server))
