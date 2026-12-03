"""Triage the sample tickets with the Pydantic AI agent and print each validated result.

Makes real Anthropic calls, so it needs ``ANTHROPIC_API_KEY``; the offline proof lives in
``tests/test_typed_agent.py``.

Usage:
    uv run python run_typed.py
"""
from dotenv import load_dotenv

from scoutbot import load_customers, load_tickets, typed_triage


def main() -> None:
    """Triage every sample ticket, with its customer record as context."""
    load_dotenv()
    customers = load_customers()
    for ticket in load_tickets():
        customer = customers.get(ticket["customer_id"], {})
        text = f"{ticket['text']}\n\nCustomer record: {customer}"
        result = typed_triage(text)
        print(f"=== {ticket['id']}: {ticket['text'][:70]}")
        print(
            f"  category={result.category.value}  priority={result.priority.value}  "
            f"owner={result.suggested_owner}"
        )


if __name__ == "__main__":
    main()
