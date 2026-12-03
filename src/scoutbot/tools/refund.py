"""Client tool with a real-world effect: issue a (mock) refund, at most once.

This tool owns the effect and its idempotency (the ledger), nothing else. It does NOT check
the refund policy or ask for approval: that is :func:`scoutbot.hooks.refund_guard`, a pre-hook
that runs before it. On its own this tool is not safe to offer to a model.
"""
from ..ledger import Ledger

ISSUE_REFUND_TOOL = {
    "name": "issue_refund",
    "description": (
        "Refund money to a customer's original payment method. This moves real money and "
        "cannot be undone. Large refunds and refunds for repeat refunders need human approval "
        "and may be blocked; if the result says blocked, tell the customer a teammate will "
        "review it instead of retrying."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "customer_id": {"type": "string", "description": "The customer's account ID."},
            "amount": {"type": "number", "description": "Refund amount in euros."},
        },
        "required": ["customer_id", "amount"],
    },
}


def refund_key(customer_id: str, amount: float) -> str:
    """Build the idempotency key for "refund this amount to this customer".

    One definition of "the same refund", derived from the action and never generated per
    attempt. Two genuinely separate refunds of the same amount would need a ticket or order id
    in the key.

    Args:
        customer_id: The customer's account id.
        amount: Refund amount in euros.

    Returns:
        A stable key such as ``"refund:1001:900.00"``.
    """
    return f"refund:{customer_id}:{float(amount):.2f}"


def issue_refund(customer_id: str, amount: float, ledger: Ledger | None = None) -> dict:
    """Issue a mock refund, at most once per :func:`refund_key` when a ledger is given.

    Args:
        customer_id: The customer's account id.
        amount: Refund amount in euros.
        ledger: Record of refunds already issued; ``None`` disables deduplication.

    Returns:
        ``{"issued": True, "skipped": False, ...}`` when the refund is paid, or
        ``{"issued": False, "skipped": True, ...}`` when the ledger already has it.
    """
    key = refund_key(customer_id, amount)
    result = {"customer_id": customer_id, "amount": float(amount), "key": key}
    if ledger is not None and ledger.already_done(key):
        return {**result, "issued": False, "skipped": True, "reason": "already refunded"}
    # The irreversible step would happen here (a payment API call). Record it immediately after.
    if ledger is not None:
        ledger.record(key, detail=f"refunded EUR {float(amount):.2f} to {customer_id}")
    return {**result, "issued": True, "skipped": False, "reason": "refunded"}
