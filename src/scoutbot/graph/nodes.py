"""Node functions and the conditional router for the ticket graph.

Each node receives the current :class:`~scoutbot.graph.state.TicketState` and returns only
the fields it changed. Nodes take an injected ``StreamWriter`` with a no-op default, so they
emit ``"custom"`` progress events while running inside a graph and remain directly callable
in unit tests.

High-priority tickets pause inside :func:`escalate_ticket_node` via ``interrupt()`` until a
human answers with ``Command(resume=...)``.

Every node is wrapped with :func:`scoutbot.observability.traced_node`, which records timing,
ids, the state update and interrupts on an OpenTelemetry span. Nodes therefore contain no
``print()`` or logging calls.
"""
import json
import threading

from langgraph.types import StreamWriter, interrupt

from .. import config
from ..classifier import triage
from ..core import stream_reply
from ..knowledge import LOW_CONFIDENCE, KnowledgeStore, format_passages
from ..observability import traced_node
from ..schema import Priority
from ..tools import look_up_customer
from .state import TicketState

# Node names, shared by the nodes (in progress events), the router and the graph builder.
LOOK_UP_CUSTOMER = "look_up_customer"
TRIAGE_TICKET = "triage_ticket"
RETRIEVE_KNOWLEDGE = "retrieve_knowledge"
DRAFT_REPLY = "draft_reply"
ESCALATE_TICKET = "escalate_ticket"
AUTO_RESOLVE = "auto_resolve"

ESCALATION_QUESTION = (
    "Please review this high-priority ticket and provide a resolution decision."
)

#: Passages retrieved per search.
RETRIEVAL_K = 3


def noop_writer(_: dict) -> None:
    """Default ``StreamWriter`` that discards events, for calling nodes outside a graph."""
    return None  # noqa: RET501


# --- Process-wide knowledge base (lazy, so importing the graph never loads a model) -------

_default_kb: KnowledgeStore | None = None
_default_kb_lock = threading.Lock()


def default_knowledge_base() -> KnowledgeStore:
    """Return the shared DuckDB knowledge base, building and indexing it on first use.

    Returns:
        The process-wide store; tests replace ``_default_kb`` with a fake.
    """
    global _default_kb
    with _default_kb_lock:
        if _default_kb is None:
            # Imported here: fastembed and DuckDB are only needed when no store is injected.
            from ..duckdb_store import DuckDBKnowledgeBase
            from ..knowledge import fastembed_embedder, load_corpus

            store = DuckDBKnowledgeBase(fastembed_embedder(), config.DEFAULT_KNOWLEDGE_DUCKDB_PATH)
            store.index(load_corpus())
            _default_kb = store
        return _default_kb


def _ticket_with_customer(state: TicketState) -> str:
    """Fold the customer record into the text :func:`triage` sees.

    Args:
        state: State containing ``ticket_text`` and ``customer``.

    Returns:
        The ticket text followed by the customer record as sorted JSON.
    """
    return (
        f"{state['ticket_text']}\n\n"
        f"Customer record: {json.dumps(state['customer'], sort_keys=True)}"
    )


@traced_node(LOOK_UP_CUSTOMER)
def look_up_customer_node(state: TicketState, writer: StreamWriter = noop_writer) -> dict:
    """First node: read the customer record and write it into state.

    Args:
        state: Current state; ``customer_id`` is read.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``customer`` and one ``notes`` entry.
    """
    writer(
        {
            "node": LOOK_UP_CUSTOMER,
            "status": "looking up customer",
            "customer_id": state["customer_id"],
        }
    )
    record = look_up_customer(state["customer_id"])
    outcome = "found" if record.get("found") else "not found"
    return {
        "customer": record,
        "notes": [f"looked up {state['customer_id']}: {outcome}"],
    }


@traced_node(TRIAGE_TICKET)
def triage_ticket_node(state: TicketState, writer: StreamWriter = noop_writer) -> dict:
    """Second node: triage the ticket using the customer record from the first node.

    Args:
        state: Current state; ``ticket_text`` and ``customer`` are read.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``triage`` (as a JSON-compatible dict) and one ``notes`` entry.

    Raises:
        scoutbot.classifier.TriageError: If the model fails to triage twice.
    """
    writer(
        {
            "node": TRIAGE_TICKET,
            "status": "triaging ticket with model",
            "ticket_id": state["ticket_id"],
        }
    )
    result = triage(_ticket_with_customer(state))
    return {
        "triage": result.model_dump(mode="json"),
        "notes": [f"triaged as {result.category.value}/{result.priority.value}"],
    }


@traced_node(RETRIEVE_KNOWLEDGE)
def retrieve_knowledge_node(
    state: TicketState,
    kb: KnowledgeStore | None = None,
    writer: StreamWriter = noop_writer,
) -> dict:
    """Search the knowledge base with the ticket text and record the top passages.

    Args:
        state: Current state; ``ticket_text`` is read.
        kb: Store to search; ``None`` uses :func:`default_knowledge_base`.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``retrieved`` (passages as dicts, best first) and one ``notes`` entry.
    """
    writer(
        {
            "node": RETRIEVE_KNOWLEDGE,
            "status": "searching knowledge base",
            "ticket_id": state["ticket_id"],
        }
    )
    store = kb if kb is not None else default_knowledge_base()
    hits = store.search(state["ticket_text"], k=RETRIEVAL_K)
    best = hits[0].score if hits else 0.0
    cited = ", ".join(f"{h.source}#{h.ordinal} ({h.score:.2f})" for h in hits) or "none"
    note = f"retrieved: {cited}"
    if best < LOW_CONFIDENCE:
        note += f"; low confidence (best {best:.2f} < {LOW_CONFIDENCE})"
    return {
        "retrieved": [hit._asdict() for hit in hits],
        "notes": [note],
    }


@traced_node(DRAFT_REPLY)
def draft_reply_node(state: TicketState, writer: StreamWriter = noop_writer) -> dict:
    """Stream a reply draft grounded in the retrieved passages, emitting each text chunk.

    Args:
        state: Current state; ``ticket_text`` and ``retrieved`` are read.
        writer: Stream writer; receives a progress event, then one event per text chunk.

    Returns:
        Update with ``draft`` and one ``notes`` entry.
    """
    writer({"node": DRAFT_REPLY, "status": "drafting reply", "ticket_id": state["ticket_id"]})
    knowledge = format_passages(state.get("retrieved", []))
    draft = stream_reply(
        state["ticket_text"],
        on_text=lambda text: writer({"node": DRAFT_REPLY, "text": text}),
        knowledge=knowledge,
    )
    mode = "grounded" if knowledge else "ungrounded"
    return {"draft": draft, "notes": [f"drafted {mode} reply ({len(draft)} chars)"]}


def route_after_triage(state: TicketState) -> str:
    """Pure router: send high-priority tickets to a human, handle everything else.

    Args:
        state: State after drafting (triage is read).

    Returns:
        :data:`ESCALATE_TICKET` for high priority, otherwise :data:`AUTO_RESOLVE`.
    """
    if state.get("triage", {}).get("priority") == Priority.high.value:
        return ESCALATE_TICKET
    return AUTO_RESOLVE


@traced_node(ESCALATE_TICKET)
def escalate_ticket_node(state: TicketState, writer: StreamWriter = noop_writer) -> dict:
    """Terminal node for urgent tickets: pause via ``interrupt()`` until a human responds.

    On resume, LangGraph re-runs this node from the top and ``interrupt()`` immediately
    returns the value passed to ``Command(resume=...)``.

    Args:
        state: State after drafting.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``outcome`` and one ``notes`` entry describing the human decision.
    """
    writer(
        {
            "node": ESCALATE_TICKET,
            "status": "requesting human decision",
            "ticket_id": state["ticket_id"],
        }
    )

    human_decision = interrupt(
        {
            "ticket_id": state["ticket_id"],
            "customer_id": state["customer_id"],
            "ticket_text": state["ticket_text"],
            "customer": state["customer"],
            "triage": state["triage"],
            # The reviewer sees the draft and what it was based on.
            "draft": state.get("draft", ""),
            "retrieved": state.get("retrieved", []),
            "question": ESCALATION_QUESTION,
        }
    )
    return {
        "outcome": f"escalated_resolved: {human_decision}",
        "notes": [f"escalated and resolved by human: {human_decision}"],
    }


@traced_node(AUTO_RESOLVE)
def auto_resolve_node(state: TicketState, writer: StreamWriter = noop_writer) -> dict:
    """Terminal node for non-urgent tickets: record that ScoutBot handled it.

    Args:
        state: State after drafting.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``outcome="handled"`` and one ``notes`` entry.
    """
    writer(
        {
            "node": AUTO_RESOLVE,
            "status": "auto-resolving ticket",
            "ticket_id": state["ticket_id"],
        }
    )
    return {
        "outcome": "handled",
        "notes": ["resolved automatically by ScoutBot"],
    }
