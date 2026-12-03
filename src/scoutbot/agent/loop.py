"""Bounded ReAct agent loop on top of Anthropic tool calling.

Reason, act, observe, repeat, with a hard iteration cap and one human-in-the-loop gate.

Design choices:

- The model is reached through :func:`scoutbot.llm.get_client`; tests patch that single
  boundary to run offline.
- Only one *client* tool call is executed per turn. The model may request more; the first
  is executed and the next turn picks up from there, which keeps the trace easy to read.
  The others are answered with a "not executed" ``tool_result``, as the API requires.
- No retry on malformed output (unlike :func:`scoutbot.classifier.triage`): a bad tool call
  simply becomes an observation the model can react to, which is how ReAct recovers.
- Server tools (``web_fetch``, ``code_execution``) are run by Anthropic. The loop records
  them as steps but never executes them, and does not treat them as needing another turn.
- Telemetry is opt-in: pass ``log_path`` to append one JSONL record per step (see
  :mod:`scoutbot.telemetry`); the default ``None`` writes nothing.
- MCP is opt-in: pass ``mcp`` and the server's tools are offered next to the native ones and
  dispatched to that server; the default ``None`` leaves the API call unchanged.
- Hooks are opt-in: every client tool call (native or MCP) runs through
  :func:`scoutbot.hooks.run_hooked`, so pre-hooks can veto it and post-hooks record it.
  ``issue_refund`` is offered only with a ``ledger`` and ``research_policy`` only with a
  ``subagent``; with none of them the API call is the same as before.
"""
import json
import time
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

from .. import config, llm
from ..hooks import Hooks, run_hooked
from ..subagent import RESEARCH_TOOL
from ..telemetry import PathLike, log_step
from ..tools import CLIENT_TOOLS, ISSUE_REFUND_TOOL, SERVER_TOOLS
from ..tools.escalation import ApproveFn
from .dispatch import execute_client_tool
from .models import AgentResult, LoopStep
from .prompts import (
    SERVER_TOOL_THOUGHT,
    SKIPPED_TOOL_ERROR,
    STEP_CAP_ANSWER,
    SYSTEM_PROMPT,
    ticket_message,
)
from .server_results import find_server_tool_result, summarize_server_tool_result

if TYPE_CHECKING:
    from ..ledger import Ledger
    from ..mcp_client import MCPToolProvider
    from ..subagent import ResearchSubagent

#: Default maximum number of model turns per ticket.
MAX_STEPS = 6

#: Every tool the agent may call, client and server.
ALL_TOOLS = [*CLIENT_TOOLS, *SERVER_TOOLS]


def _blocks_of_type(response: Any, block_type: str) -> list:
    """Return the response content blocks with the given ``type``."""
    return [block for block in response.content if block.type == block_type]


def _thought_text(response: Any) -> str:
    """Join all text blocks of a response into one stripped string."""
    return "".join(block.text for block in _blocks_of_type(response, "text")).strip()


def _server_tool_steps(response: Any) -> list[LoopStep]:
    """Build one step per server tool call already executed within ``response``.

    Args:
        response: A Messages API response.

    Returns:
        A step for each ``server_tool_use`` block, with a summarized observation.
    """
    steps = []
    for server_call in _blocks_of_type(response, "server_tool_use"):
        result_block = find_server_tool_result(response.content, server_call.id)
        steps.append(
            LoopStep(
                thought=SERVER_TOOL_THOUGHT,
                action=server_call.name,
                action_input=server_call.input,
                observation=summarize_server_tool_result(result_block),
            )
        )
    return steps


def _tool_result_message(
    tool_use_id: str, observation: dict, skipped_ids: Sequence[str] = ()
) -> dict:
    """Build the user message that returns a client tool's observation to the model.

    The API requires a ``tool_result`` for every ``tool_use`` of the previous turn, so each
    extra parallel call the loop did not run is answered with a "not executed" error.

    Args:
        tool_use_id: Id of the executed tool call.
        observation: Its result.
        skipped_ids: Ids of the other tool calls of the same turn.

    Returns:
        The user message with one ``tool_result`` per tool call.
    """
    results = [
        {"type": "tool_result", "tool_use_id": tool_use_id, "content": json.dumps(observation)}
    ]
    for skipped_id in skipped_ids:
        results.append(
            {
                "type": "tool_result",
                "tool_use_id": skipped_id,
                "content": json.dumps({"error": SKIPPED_TOOL_ERROR}),
                "is_error": True,
            }
        )
    return {"role": "user", "content": results}


def _record_steps(
    steps: list[LoopStep],
    new_steps: list[LoopStep],
    ticket_id: str | None,
    duration_ms: float,
    log_path: PathLike | None,
) -> None:
    """Append ``new_steps`` to the trace and, if enabled, log each of them.

    All steps from one API response share the same turn-level ``duration_ms``: a client tool
    call and any server tool calls in the same response happened within one round trip, and
    the response exposes no finer-grained timing.

    Args:
        steps: The running trace; extended in place.
        new_steps: Steps produced by the current turn.
        ticket_id: Ticket id written to the log.
        duration_ms: Duration of the current turn.
        log_path: Log file, or ``None`` to skip logging.
    """
    first_index = len(steps) + 1
    steps.extend(new_steps)
    if not log_path:
        return
    for offset, step in enumerate(new_steps):
        log_step(ticket_id, first_index + offset, step, duration_ms, log_path)


def _elapsed_ms(start: float) -> float:
    """Milliseconds elapsed since a ``time.perf_counter()`` reading."""
    return (time.perf_counter() - start) * 1000


def _offered_tools(
    mcp: "MCPToolProvider | None",
    ledger: "Ledger | None",
    subagent: "ResearchSubagent | None",
) -> list[dict]:
    """Return the tools for the API call; with no extras it is exactly :data:`ALL_TOOLS`."""
    tools = list(ALL_TOOLS)
    if ledger is not None:
        tools.append(ISSUE_REFUND_TOOL)
    if subagent is not None:
        tools.append(RESEARCH_TOOL)
    if mcp is not None:
        tools.extend(mcp.tool_schemas())
    return tools


def run_agent_loop(
    ticket_text: str,
    customer_id: str,
    max_steps: int = MAX_STEPS,
    approve_fn: ApproveFn | None = None,
    ticket_id: str | None = None,
    log_path: PathLike | None = None,
    mcp: "MCPToolProvider | None" = None,
    hooks: Hooks | None = None,
    ledger: "Ledger | None" = None,
    subagent: "ResearchSubagent | None" = None,
) -> AgentResult:
    """Run the ReAct loop on one ticket.

    The loop stops when the model answers without calling a client tool, or after
    ``max_steps`` turns, which is treated as an automatic escalation.

    Args:
        ticket_text: The ticket body (plus any inlined attachment).
        customer_id: The customer's account id.
        max_steps: Maximum number of model turns.
        approve_fn: Approval callback for ``escalate_to_human``. Defaults to an
            interactive y/n prompt.
        ticket_id: Ticket id recorded in the telemetry log.
        log_path: JSONL file to append one record per step to; ``None`` disables logging.
        mcp: Connected MCP tool provider whose tools are added to the native ones.
        hooks: Pre/post hooks wrapped around every client tool call (e.g. ``refund_guard``,
            ``audit_hook``); ``None`` runs tools unwrapped.
        ledger: Refund ledger; offers ``issue_refund``, kept to once per refund key. Pass a
            ``refund_guard`` in ``hooks`` too: the tool itself checks no policy.
        subagent: Research subagent; offers ``research_policy``.

    Returns:
        The final answer, the full step trace, and whether the loop escalated.
    """
    messages: list[dict] = [{"role": "user", "content": ticket_message(ticket_text, customer_id)}]
    steps: list[LoopStep] = []
    tools = _offered_tools(mcp, ledger, subagent)

    for _ in range(max_steps):
        turn_start = time.perf_counter()
        response = llm.get_client().messages.create(
            model=config.get_model(),
            max_tokens=config.MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=tools,
        )
        thought = _thought_text(response)
        client_tool_uses = _blocks_of_type(response, "tool_use")

        # Server tools already ran: record each as its own step, never dispatch it.
        new_steps = _server_tool_steps(response)

        if not client_tool_uses:
            new_steps.append(LoopStep(thought=thought))
            _record_steps(steps, new_steps, ticket_id, _elapsed_ms(turn_start), log_path)
            return AgentResult(final_answer=thought, steps=steps)

        tool_use = client_tool_uses[0]
        observation = run_hooked(
            tool_use.name,
            tool_use.input,
            partial(
                execute_client_tool,
                tool_use.name,
                tool_use.input,
                approve_fn,
                mcp,
                ledger,
                subagent,
            ),
            hooks,
        )
        new_steps.append(
            LoopStep(
                thought=thought,
                action=tool_use.name,
                action_input=tool_use.input,
                observation=observation,
            )
        )
        _record_steps(steps, new_steps, ticket_id, _elapsed_ms(turn_start), log_path)
        messages.append({"role": "assistant", "content": response.content})
        skipped_ids = [extra.id for extra in client_tool_uses[1:]]
        messages.append(_tool_result_message(tool_use.id, observation, skipped_ids))

    cap_step = LoopStep(thought=f"Hit the {max_steps}-step cap without a final answer.")
    _record_steps(steps, [cap_step], ticket_id, 0.0, log_path)
    return AgentResult(final_answer=STEP_CAP_ANSWER, steps=steps, escalated=True)
