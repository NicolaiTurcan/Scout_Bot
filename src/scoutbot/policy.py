"""Refund approval policy: who has to approve a refund, if anyone.

Plain rules over plain values: no model call, no database, no network. The model supplies
judgement (what kind of ticket this is); this module supplies policy (what a refund is worth
and who may sign it off). Ported from the course's Week 8 ``policy.py``.
"""
from dataclasses import dataclass

#: Below this amount, in euros, nobody has to approve.
AUTO_APPROVE_UNDER = 50.0
#: Below this a support lead can approve; at or above it a billing manager has to.
LEAD_APPROVES_UNDER = 500.0
#: This many refunds within 90 days makes an account a repeat case, whatever the amount.
REPEAT_REFUND_THRESHOLD = 3

SUPPORT_LEAD = "support_lead"
BILLING_MANAGER = "billing_manager"
NOBODY = "scoutbot"


@dataclass(frozen=True)
class Approval:
    """A policy decision and the human-readable rule behind it."""

    needs_human: bool
    approver: str
    reason: str


def decide_approval(
    amount: float,
    plan: str,
    past_refunds_90d: int,
    priority: str,
) -> Approval:
    """Decide whether a refund needs a human, and which one. The first matching rule wins.

    Args:
        amount: Refund amount in euros.
        plan: Customer plan; accepted but not used by the current table.
        past_refunds_90d: Refunds the customer got in the last 90 days.
        priority: Triage priority (``"high"`` always gets a human); ``""`` if unknown.

    Returns:
        The decision, with the approver role and the reason.
    """
    if past_refunds_90d >= REPEAT_REFUND_THRESHOLD:
        return Approval(True, BILLING_MANAGER, f"{past_refunds_90d} refunds in the last 90 days")
    if amount >= LEAD_APPROVES_UNDER:
        return Approval(
            True,
            BILLING_MANAGER,
            f"EUR {amount:.2f} is at or above the EUR {LEAD_APPROVES_UNDER:.0f} limit",
        )
    if amount >= AUTO_APPROVE_UNDER:
        return Approval(True, SUPPORT_LEAD, f"EUR {amount:.2f} needs a second pair of eyes")
    if priority == "high":
        return Approval(True, SUPPORT_LEAD, "triaged high priority, so a person should see it")
    return Approval(False, NOBODY, f"EUR {amount:.2f} on a clean account, under every threshold")
