"""The LangGraph state schema for one ticket run."""
import operator
from typing import Annotated, Optional, TypedDict


class TicketState(TypedDict):
    """Everything one ticket run accumulates, declared once, in one place.

    Plain fields are *replaced* by each node update. ``notes`` uses ``operator.add`` as its
    reducer, so every node's notes are *appended* to the list.
    """

    ticket_id: str
    ticket_text: str
    customer_id: str
    customer: dict
    triage: dict
    recalled: list[dict]  # Past-ticket memories (ticket_id, text, score) for this customer.
    route: str  # QueryRoute value chosen by classify_query.
    search_query: str  # Last query written by formulate_query (replaced each pass).
    tried_queries: Annotated[list[str], operator.add]  # Every query so far; len = attempts.
    retrieved: list[dict]  # Passages as dicts (source, ordinal, text, score) for checkpointing.
    retrieval_ok: bool  # Critique verdict for the latest search.
    draft: str
    outcome: str
    notes: Annotated[list[str], operator.add]


def initial_state(
    ticket_text: str, customer_id: str, ticket_id: Optional[str] = None
) -> TicketState:
    """Build the starting state for one run.

    Args:
        ticket_text: The ticket body.
        customer_id: The customer's account id.
        ticket_id: Optional ticket id; stored as ``""`` when omitted.

    Returns:
        A fully populated :class:`TicketState` with empty outputs.
    """
    return {
        "ticket_id": ticket_id or "",
        "ticket_text": ticket_text,
        "customer_id": customer_id,
        "customer": {},
        "triage": {},
        "recalled": [],
        "route": "",
        "search_query": "",
        "tried_queries": [],
        "retrieved": [],
        "retrieval_ok": False,
        "draft": "",
        "outcome": "",
        "notes": [],
    }
