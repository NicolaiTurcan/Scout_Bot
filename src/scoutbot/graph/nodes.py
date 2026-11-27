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
from collections.abc import Callable, Sequence

from langgraph.types import StreamWriter, interrupt

from .. import config
from ..classifier import triage
from ..core import classify_query, formulate_query, stream_reply
from ..knowledge import (
    LOW_CONFIDENCE,
    MAX_RETRIEVAL_ATTEMPTS,
    KnowledgeStore,
    format_passages,
)
from ..memory import MEMORY_K, MemoryBackend, format_memories
from ..observability import traced_node
from ..schema import Priority, QueryRoute
from ..tools import look_up_customer
from .state import TicketState

# Node names, shared by the nodes (in progress events), the router and the graph builder.
LOOK_UP_CUSTOMER = "look_up_customer"
RECALL_MEMORY = "recall_memory"
TRIAGE_TICKET = "triage_ticket"
CLASSIFY_QUERY = "classify_query"
FORMULATE_QUERY = "formulate_query"
RETRIEVE_KNOWLEDGE = "retrieve_knowledge"
CRITIQUE_RETRIEVAL = "critique_retrieval"
DRAFT_REPLY = "draft_reply"
#: Router label for the back-edge critique_retrieval -> formulate_query.
REFORMULATE = "reformulate"
ESCALATE_TICKET = "escalate_ticket"
AUTO_RESOLVE = "auto_resolve"
WRITE_MEMORY = "write_memory"

ESCALATION_QUESTION = (
    "Please review this high-priority ticket and provide a resolution decision."
)

#: Passages retrieved per search.
RETRIEVAL_K = 3

#: Same signature as :func:`scoutbot.core.formulate_query`; injected so tests stay offline.
Formulator = Callable[..., str]
#: Same signature as :func:`scoutbot.core.classify_query`; injected so tests stay offline.
QueryClassifier = Callable[[str], str]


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


_default_memory: MemoryBackend | None = None
_default_memory_lock = threading.Lock()


def default_memory_store() -> MemoryBackend:
    """Return the shared DuckDB memory store, opening it on first use.

    Returns:
        The process-wide store; tests replace ``_default_memory`` with a fake.
    """
    global _default_memory
    with _default_memory_lock:
        if _default_memory is None:
            from ..knowledge import fastembed_embedder
            from ..memory import MemoryStore

            _default_memory = MemoryStore(fastembed_embedder(), config.DEFAULT_MEMORY_DUCKDB_PATH)
        return _default_memory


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


@traced_node(RECALL_MEMORY)
def recall_memory_node(
    state: TicketState,
    store: MemoryBackend | None = None,
    writer: StreamWriter = noop_writer,
) -> dict:
    """Recall this customer's past-ticket memories relevant to the new ticket.

    Args:
        state: Current state; ``customer_id`` and ``ticket_text`` are read.
        store: Memory store; ``None`` uses :func:`default_memory_store`.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``recalled`` (memories as dicts, best first) and one note.
    """
    writer(
        {
            "node": RECALL_MEMORY,
            "status": "recalling customer memory",
            "customer_id": state["customer_id"],
        }
    )
    memory = store if store is not None else default_memory_store()
    found = memory.recall(state["customer_id"], state["ticket_text"], k=MEMORY_K)
    listed = ", ".join(f"{m.ticket_id} ({m.score:.2f})" for m in found) or "none"
    return {
        "recalled": [m._asdict() for m in found],
        "notes": [f"recalled memories: {listed}"],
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


@traced_node(CLASSIFY_QUERY)
def classify_query_node(
    state: TicketState,
    classify: QueryClassifier | None = None,
    writer: StreamWriter = noop_writer,
) -> dict:
    """Pick the retrieval strategy for the ticket: direct, retrieve or iterative.

    Args:
        state: Current state; ``ticket_text`` is read.
        classify: Router call; ``None`` uses :func:`scoutbot.core.classify_query`.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``route`` and one note naming the choice.
    """
    writer(
        {
            "node": CLASSIFY_QUERY,
            "status": "choosing retrieval strategy",
            "ticket_id": state["ticket_id"],
        }
    )
    # Resolved at call time (not as a default argument), so tests can patch the module global.
    route_call = classify if classify is not None else classify_query
    route = route_call(state["ticket_text"])
    return {"route": route, "notes": [f"route: {route}"]}


def route_query(state: TicketState) -> str:
    """Pure router: the adaptive fork after classification.

    Args:
        state: State after ``classify_query``; ``route`` is read.

    Returns:
        ``"direct"``, ``"retrieve"`` or ``"iterative"``; anything unexpected is ``"iterative"``.
    """
    route = state.get("route")
    if route in QueryRoute._value2member_map_:
        return route
    return QueryRoute.iterative.value  # When unsure, search harder.


@traced_node(FORMULATE_QUERY)
def formulate_query_node(
    state: TicketState,
    formulate: Formulator | None = None,
    writer: StreamWriter = noop_writer,
) -> dict:
    """Write the next search query: an opening one, or a reword after a weak search.

    Args:
        state: Current state; ``ticket_text``, ``tried_queries`` and ``retrieved`` are read.
        formulate: Query writer; ``None`` uses :func:`scoutbot.core.formulate_query`.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``search_query``, the query appended to ``tried_queries``, and a note.
    """
    tried: Sequence[str] = state.get("tried_queries", [])
    attempt = len(tried) + 1
    writer({"node": FORMULATE_QUERY, "status": "writing search query", "attempt": attempt})
    # Resolved at call time (not as a default argument), so tests can patch the module global.
    write_query = formulate if formulate is not None else formulate_query
    if tried:
        # Reword pass: show the model what failed and what it found, so it moves away from it.
        query = write_query(
            state["ticket_text"],
            tried_queries=list(tried),
            weak_passages=format_passages(state.get("retrieved", [])),
        )
    else:
        query = write_query(state["ticket_text"])
    return {
        "search_query": query,
        "tried_queries": [query],
        "notes": [f"search query {attempt}/{MAX_RETRIEVAL_ATTEMPTS}: {query!r}"],
    }


@traced_node(RETRIEVE_KNOWLEDGE)
def retrieve_knowledge_node(
    state: TicketState,
    kb: KnowledgeStore | None = None,
    writer: StreamWriter = noop_writer,
) -> dict:
    """Search the knowledge base with the current query and record the top passages.

    Args:
        state: Current state; ``search_query`` is read (falls back to ``ticket_text``).
        kb: Store to search; ``None`` uses :func:`default_knowledge_base`.
        writer: Stream writer for custom progress events.

    Returns:
        Update replacing ``retrieved`` (passages as dicts, best first), plus one note.
    """
    writer(
        {
            "node": RETRIEVE_KNOWLEDGE,
            "status": "searching knowledge base",
            "ticket_id": state["ticket_id"],
        }
    )
    query = state.get("search_query") or state["ticket_text"]
    store = kb if kb is not None else default_knowledge_base()
    hits = store.search(query, k=RETRIEVAL_K)
    cited = ", ".join(f"{h.source}#{h.ordinal} ({h.score:.2f})" for h in hits) or "none"
    return {
        "retrieved": [hit._asdict() for hit in hits],
        "notes": [f"retrieved: {cited}"],
    }


@traced_node(CRITIQUE_RETRIEVAL)
def critique_retrieval_node(state: TicketState, writer: StreamWriter = noop_writer) -> dict:
    """Judge the latest search by its best score alone: deterministic, no model call.

    Args:
        state: Current state; ``retrieved`` and ``tried_queries`` are read.
        writer: Stream writer for custom progress events.

    Returns:
        Update with ``retrieval_ok`` and one note (ok / rewording / drafting a decline).
    """
    writer(
        {
            "node": CRITIQUE_RETRIEVAL,
            "status": "checking retrieval",
            "ticket_id": state["ticket_id"],
        }
    )
    best = max((p["score"] for p in state.get("retrieved", [])), default=0.0)
    ok = best >= LOW_CONFIDENCE
    attempts = len(state.get("tried_queries", []))
    if ok:
        note = f"retrieval ok: best {best:.2f} >= {LOW_CONFIDENCE}"
    elif state.get("route") == QueryRoute.retrieve.value:
        note = f"retrieval weak: best {best:.2f} < {LOW_CONFIDENCE}, single-shot, drafting anyway"
    elif attempts >= MAX_RETRIEVAL_ATTEMPTS:
        note = f"retrieval weak: best {best:.2f} after {attempts} attempts, drafting a decline"
    else:
        note = f"retrieval weak: best {best:.2f} < {LOW_CONFIDENCE}, rewording the query"
    return {"retrieval_ok": ok, "notes": [note]}


def route_after_critique(state: TicketState) -> str:
    """Pure router: draft on a good search, a single-shot route or when out of attempts.

    Args:
        state: State after the critique.

    Returns:
        :data:`DRAFT_REPLY` or :data:`REFORMULATE`.
    """
    if state.get("retrieval_ok"):
        return DRAFT_REPLY
    if state.get("route") == QueryRoute.retrieve.value:
        return DRAFT_REPLY  # Single-shot route: one search, never reword.
    if len(state.get("tried_queries", [])) >= MAX_RETRIEVAL_ATTEMPTS:
        return DRAFT_REPLY  # The bound: never reword forever.
    return REFORMULATE


@traced_node(DRAFT_REPLY)
def draft_reply_node(state: TicketState, writer: StreamWriter = noop_writer) -> dict:
    """Stream a reply draft grounded in the retrieved passages, emitting each text chunk.

    Args:
        state: Current state; ``ticket_text``, ``retrieved`` and ``recalled`` are read.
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
        memory=format_memories(state.get("recalled", [])),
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


def memory_line(state: TicketState) -> str:
    """Compose the one-line memory of a finished ticket.

    Args:
        state: Final state; ``ticket_text``, ``triage`` and ``outcome`` are read.

    Returns:
        The ticket text tagged with its triage category and how it resolved.
    """
    category = state.get("triage", {}).get("category", "unknown")
    outcome = state.get("outcome") or "unknown"
    return f"{state['ticket_text']} (category: {category}; resolved: {outcome})"


@traced_node(WRITE_MEMORY)
def write_memory_node(
    state: TicketState,
    store: MemoryBackend | None = None,
    writer: StreamWriter = noop_writer,
) -> dict:
    """Last node: remember the finished ticket for this customer, once per ticket id.

    Args:
        state: Final state; ``customer_id``, ``ticket_id`` and the memory line fields are read.
        store: Memory store; ``None`` uses :func:`default_memory_store`.
        writer: Stream writer for custom progress events.

    Returns:
        Update with one note: written, already stored, or skipped (no ticket id).
    """
    writer(
        {
            "node": WRITE_MEMORY,
            "status": "writing customer memory",
            "ticket_id": state["ticket_id"],
        }
    )
    ticket_id = state["ticket_id"]
    if not ticket_id:
        # The ticket id is the idempotency key; without it a replay could not be detected.
        return {"notes": ["memory skipped: no ticket id"]}
    memory = store if store is not None else default_memory_store()
    written = memory.write(state["customer_id"], ticket_id, memory_line(state))
    status = "written" if written else "already stored"
    return {"notes": [f"memory {status} for {ticket_id}"]}
