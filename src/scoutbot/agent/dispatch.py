"""Execution of *client* tool calls requested by the model.

Only client tools reach this module: native ones run here, MCP ones are forwarded to the
server that publishes them. Server tools (``web_fetch``, ``code_execution``) have
already been run by Anthropic by the time the response arrives; see
:mod:`scoutbot.agent.server_results` for those.
"""
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..subagent import SubagentContractError
from ..tools import escalate_to_human, issue_refund, look_up_customer, record_triage
from ..tools.escalation import ApproveFn

if TYPE_CHECKING:
    from ..ledger import Ledger
    from ..mcp_client import MCPToolProvider
    from ..subagent import ResearchSubagent


def _research(subagent: "ResearchSubagent", question: str) -> dict:
    """Run the research subagent; an off-contract result becomes an error observation."""
    try:
        return subagent.run(question).model_dump()
    except SubagentContractError as exc:
        return {"error": str(exc)}


def _dispatch_table(
    approve_fn: ApproveFn | None,
    ledger: "Ledger | None" = None,
    subagent: "ResearchSubagent | None" = None,
) -> dict[str, Callable[[dict], dict]]:
    """Map each client tool name to a callable taking the tool's input dict.

    ``issue_refund`` exists only with a ledger and ``research_policy`` only with a subagent,
    so without them those names are unknown tools.
    """
    table = {
        "look_up_customer": lambda args: look_up_customer(args["customer_id"]),
        "escalate_to_human": lambda args: escalate_to_human(args["reason"], approve_fn=approve_fn),
        "triage_ticket": record_triage,
    }
    if ledger is not None:
        table["issue_refund"] = lambda args: issue_refund(
            args["customer_id"], args["amount"], ledger=ledger
        )
    if subagent is not None:
        table["research_policy"] = lambda args: _research(subagent, args["question"])
    return table


def execute_client_tool(
    name: str,
    args: dict,
    approve_fn: ApproveFn | None = None,
    mcp: "MCPToolProvider | None" = None,
    ledger: "Ledger | None" = None,
    subagent: "ResearchSubagent | None" = None,
) -> dict:
    """Run one client tool call and return its observation.

    Tools published by a connected MCP server are checked first and run by that server;
    everything else goes to the native dispatch table.

    Args:
        name: Tool name from the model's ``tool_use`` block.
        args: The tool's ``input`` dict.
        approve_fn: Approval callback forwarded to ``escalate_to_human``.
        mcp: Connected MCP tool provider, or ``None`` for native tools only.
        ledger: Refund ledger; enables ``issue_refund``.
        subagent: Research subagent; enables ``research_policy``.

    Returns:
        The tool's result dict, or ``{"error": "Unknown tool: <name>"}`` for an unknown tool
        so the model can see and react to the mistake.
    """
    if mcp is not None and mcp.has_tool(name):
        return mcp.call(name, args)
    handler = _dispatch_table(approve_fn, ledger, subagent).get(name)
    if handler is None:
        return {"error": f"Unknown tool: {name}"}
    return handler(args)
