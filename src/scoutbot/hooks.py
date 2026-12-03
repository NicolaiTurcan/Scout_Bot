"""Hooks around client tool calls: a guard before a tool, a witness after it.

- A pre-hook ``(name, args) -> dict | None`` sees the pending call and can veto it: a returned
  dict becomes the observation and the tool never runs; ``None`` lets the call through.
- A post-hook ``(name, args, observation) -> None`` sees the finished call, blocked or not. It
  only records; it cannot change the result.

:func:`run_hooked` is the whole mechanism. The guard that matters is :func:`refund_guard`: the
refund policy and the human approval live in code every call passes through, not in the
prompt, so the model cannot talk its way past them. Server tools (``web_fetch``,
``code_execution``) run at Anthropic before this code sees them, so hooks cannot guard those.
"""
from collections.abc import Callable
from dataclasses import dataclass, field

from .policy import Approval, decide_approval
from .tools.escalation import ApproveFn

#: Inspects a pending call; returns a dict to block it (that dict is the observation) or None.
PreHook = Callable[[str, dict], dict | None]

#: Observes a finished call, blocked or not; returns nothing.
PostHook = Callable[[str, dict, dict], None]

#: Policy table: ``(amount, plan, past_refunds_90d, priority) -> Approval``.
DecideFn = Callable[..., Approval]

#: Name of the tool :func:`refund_guard` protects.
REFUND_TOOL_NAME = "issue_refund"


@dataclass
class Hooks:
    """Pre- and post-hooks run around every client tool call, in list order."""

    pre: list[PreHook] = field(default_factory=list)
    post: list[PostHook] = field(default_factory=list)


def run_hooked(
    name: str, args: dict, execute: Callable[[], dict], hooks: Hooks | None = None
) -> dict:
    """Run a tool call through pre-hooks, the tool, and post-hooks.

    The first pre-hook that returns a dict blocks the call: ``execute`` is not called and that
    dict is the observation. Post-hooks run with the final observation either way.

    Args:
        name: Tool name.
        args: Tool input.
        execute: Runs the actual tool and returns its observation.
        hooks: Hooks to apply; ``None`` runs ``execute`` unwrapped.

    Returns:
        The observation: the tool's result, or the blocking pre-hook's dict.
    """
    if hooks is None:
        return execute()
    observation = None
    for pre in hooks.pre:
        observation = pre(name, args)
        if observation is not None:
            break
    if observation is None:
        observation = execute()
    for post in hooks.post:
        post(name, args, observation)
    return observation


def _deny(_reason: str) -> bool:
    """Default approver: nobody is around, so nothing that needs a human is approved."""
    return False


def refund_guard(
    get_customer: Callable[[str], dict],
    approve_fn: ApproveFn | None = None,
    decide: DecideFn = decide_approval,
) -> PreHook:
    """Build a pre-hook that gates ``issue_refund`` on the refund policy and human approval.

    Every other tool passes straight through. For a refund, the customer's plan and refund
    history are read from the account (billing facts, never from what the model typed); an
    unknown customer is blocked; when the policy needs a human, ``approve_fn(reason)`` decides.

    Args:
        get_customer: Returns the customer record for an id, e.g. ``look_up_customer``.
        approve_fn: Asks a human; defaults to denying everything that needs approval.
        decide: The policy table; defaults to :func:`scoutbot.policy.decide_approval`.

    Returns:
        The pre-hook.
    """
    approve = approve_fn or _deny

    def hook(name: str, args: dict) -> dict | None:
        # Key off the tool name first: other tools' args have no customer_id/amount.
        if name != REFUND_TOOL_NAME:
            return None
        customer_id = str(args.get("customer_id", ""))
        customer = get_customer(customer_id) or {}
        if customer.get("found") is False:
            return {"issued": False, "blocked": True, "reason": f"unknown customer {customer_id}"}
        approval = decide(
            amount=float(args.get("amount") or 0.0),
            plan=str(customer.get("plan") or "unknown"),
            past_refunds_90d=int(customer.get("past_refunds_90d") or 0),
            priority="",  # A tool call carries no triage priority; amount and history decide.
        )
        if approval.needs_human and not approve(approval.reason):
            return {
                "issued": False,
                "blocked": True,
                "reason": f"needs {approval.approver} approval: {approval.reason}",
            }
        return None

    return hook


def audit_hook(sink: list) -> PostHook:
    """Build a post-hook that appends ``{tool, args, observation}`` to ``sink`` for every call.

    Args:
        sink: List the records are appended to.

    Returns:
        The post-hook.
    """

    def hook(name: str, args: dict, observation: dict) -> None:
        sink.append({"tool": name, "args": dict(args), "observation": observation})

    return hook
