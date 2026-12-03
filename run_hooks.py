"""Watch a guard stop a refund and an audit hook record it, fully offline (no API key).

Drives ``run_hooked`` on ``issue_refund`` exactly as the agent loop does, in four cases:

1. a small refund on a clean account runs untouched;
2. a large refund is blocked because the approver says no;
3. the same large refund, approved, is paid;
4. that approved refund issued again is kept to once by the ledger.

Usage:
    uv run python run_hooks.py
"""
from scoutbot.hooks import Hooks, audit_hook, refund_guard, run_hooked
from scoutbot.ledger import Ledger
from scoutbot.tools import issue_refund, look_up_customer

#: (label, customer id, amount, does the approver say yes).
CASES = [
    ("1) small refund, clean account (no human needed)", "1003", 20.0, False),
    ("2) large refund, approver says NO", "1003", 900.0, False),
    ("3) same large refund, approver says YES", "1003", 900.0, True),
    ("4) the approved refund issued again", "1003", 900.0, True),
]


def verdict(observation: dict) -> str:
    """Summarise a refund observation as one word."""
    if observation.get("blocked"):
        return "BLOCKED"
    if observation.get("skipped"):
        return "SKIPPED (already in ledger)"
    return "ISSUED"


def refund(
    customer_id: str, amount: float, approver_says_yes: bool, ledger: Ledger, trail: list
) -> dict:
    """Request one refund through the guard and the audit hook, as the loop would.

    Args:
        customer_id: Customer to refund.
        amount: Refund amount in euros.
        approver_says_yes: The simulated human's answer.
        ledger: Refunds already issued.
        trail: Audit records are appended here.

    Returns:
        The observation the model would see.
    """
    hooks = Hooks(
        pre=[refund_guard(look_up_customer, approve_fn=lambda _reason: approver_says_yes)],
        post=[audit_hook(trail)],
    )
    return run_hooked(
        "issue_refund",
        {"customer_id": customer_id, "amount": amount},
        lambda: issue_refund(customer_id, amount, ledger=ledger),
        hooks,
    )


def main() -> None:
    """Run the four refund cases through the hooks and print the audit trail and ledger."""
    ledger = Ledger.in_memory()
    trail: list[dict] = []

    for label, customer_id, amount, approver_says_yes in CASES:
        observation = refund(customer_id, amount, approver_says_yes, ledger, trail)
        print(label)
        print(f"   -> {observation}\n")

    print("Audit trail (every call, blocked ones included):")
    for record in trail:
        print(f"   {record['tool']}({record['args']}) -> {verdict(record['observation'])}")

    print("\nLedger (money actually moved):")
    for key, detail in ledger.entries():
        print(f"   {key}: {detail}")
    ledger.close()


if __name__ == "__main__":
    main()
