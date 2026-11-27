"""Graph wiring plus small helpers for running and inspecting ticket threads.

Topology::

    START -> look_up_customer -> recall_memory -> triage_ticket -> classify_query
          -+-> draft_reply                                    ("direct": no retrieval)
           +-> formulate_query -> retrieve_knowledge          ("retrieve" / "iterative")
               -> critique_retrieval -+-> formulate_query     ("reformulate": iterative only)
                                      +-> draft_reply
    draft_reply -+-> escalate_ticket -+-> write_memory -> END  (escalate: high priority)
                 +-> auto_resolve    -+

The back-edge critique_retrieval -> formulate_query is the only cycle; it is bounded by
``MAX_RETRIEVAL_ATTEMPTS``.
"""
import functools
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ..knowledge import KnowledgeStore
from ..memory import MemoryBackend
from ..schema import QueryRoute
from .nodes import (
    AUTO_RESOLVE,
    CLASSIFY_QUERY,
    CRITIQUE_RETRIEVAL,
    DRAFT_REPLY,
    ESCALATE_TICKET,
    FORMULATE_QUERY,
    LOOK_UP_CUSTOMER,
    RECALL_MEMORY,
    REFORMULATE,
    RETRIEVE_KNOWLEDGE,
    TRIAGE_TICKET,
    WRITE_MEMORY,
    Formulator,
    QueryClassifier,
    auto_resolve_node,
    classify_query_node,
    critique_retrieval_node,
    draft_reply_node,
    escalate_ticket_node,
    formulate_query_node,
    look_up_customer_node,
    recall_memory_node,
    retrieve_knowledge_node,
    route_after_critique,
    route_after_triage,
    route_query,
    triage_ticket_node,
    write_memory_node,
)
from .state import TicketState, initial_state

#: Stream modes used by the demo scripts: node state updates plus custom progress events.
STREAM_MODES = ["updates", "custom"]


def build_ticket_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    knowledge_base: KnowledgeStore | None = None,
    formulate: Formulator | None = None,
    classify: QueryClassifier | None = None,
    memory: MemoryBackend | None = None,
) -> CompiledStateGraph:
    """Wire nodes and edges, then compile the graph.

    Args:
        checkpointer: Optional checkpointer; needed to resume after ``interrupt()``.
        knowledge_base: Store to search; ``None`` uses the lazy process-wide default.
        formulate: Query writer; ``None`` uses ``scoutbot.core.formulate_query``.
        classify: Query router; ``None`` uses ``scoutbot.core.classify_query``.
        memory: Customer memory store; ``None`` uses the lazy process-wide default.

    Returns:
        The compiled graph.
    """
    builder = StateGraph(TicketState)
    builder.add_node(LOOK_UP_CUSTOMER, look_up_customer_node)
    # Dependencies are bound with partial, so tests can inject fake stores and model calls.
    builder.add_node(RECALL_MEMORY, functools.partial(recall_memory_node, store=memory))
    builder.add_node(TRIAGE_TICKET, triage_ticket_node)
    builder.add_node(CLASSIFY_QUERY, functools.partial(classify_query_node, classify=classify))
    builder.add_node(FORMULATE_QUERY, functools.partial(formulate_query_node, formulate=formulate))
    builder.add_node(
        RETRIEVE_KNOWLEDGE, functools.partial(retrieve_knowledge_node, kb=knowledge_base)
    )
    builder.add_node(CRITIQUE_RETRIEVAL, critique_retrieval_node)
    builder.add_node(DRAFT_REPLY, draft_reply_node)
    builder.add_node(ESCALATE_TICKET, escalate_ticket_node)
    builder.add_node(AUTO_RESOLVE, auto_resolve_node)
    builder.add_node(WRITE_MEMORY, functools.partial(write_memory_node, store=memory))

    builder.add_edge(START, LOOK_UP_CUSTOMER)
    builder.add_edge(LOOK_UP_CUSTOMER, RECALL_MEMORY)
    builder.add_edge(RECALL_MEMORY, TRIAGE_TICKET)
    builder.add_edge(TRIAGE_TICKET, CLASSIFY_QUERY)
    builder.add_conditional_edges(
        CLASSIFY_QUERY,
        route_query,
        {
            QueryRoute.direct.value: DRAFT_REPLY,  # Skips the whole retrieval loop.
            QueryRoute.retrieve.value: FORMULATE_QUERY,
            QueryRoute.iterative.value: FORMULATE_QUERY,
        },
    )
    builder.add_edge(FORMULATE_QUERY, RETRIEVE_KNOWLEDGE)
    builder.add_edge(RETRIEVE_KNOWLEDGE, CRITIQUE_RETRIEVAL)
    builder.add_conditional_edges(
        CRITIQUE_RETRIEVAL,
        route_after_critique,
        {REFORMULATE: FORMULATE_QUERY, DRAFT_REPLY: DRAFT_REPLY},  # The only cycle.
    )
    builder.add_conditional_edges(
        DRAFT_REPLY,
        route_after_triage,
        {ESCALATE_TICKET: ESCALATE_TICKET, AUTO_RESOLVE: AUTO_RESOLVE},
    )
    # Memory is written only once the ticket is truly done (after a human, if escalated).
    builder.add_edge(ESCALATE_TICKET, WRITE_MEMORY)
    builder.add_edge(AUTO_RESOLVE, WRITE_MEMORY)
    builder.add_edge(WRITE_MEMORY, END)
    return builder.compile(checkpointer=checkpointer)


def run_ticket_graph(
    ticket_text: str,
    customer_id: str,
    ticket_id: str | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    config: dict | None = None,
    knowledge_base: KnowledgeStore | None = None,
    formulate: Formulator | None = None,
    classify: QueryClassifier | None = None,
    memory: MemoryBackend | None = None,
) -> TicketState:
    """Run one ticket through a freshly built graph.

    Args:
        ticket_text: The ticket body.
        customer_id: The customer's account id.
        ticket_id: Optional ticket id.
        checkpointer: Optional checkpointer passed to :func:`build_ticket_graph`.
        config: Optional LangGraph run config (e.g. from :func:`thread_config`).
        knowledge_base: Optional store passed to :func:`build_ticket_graph`.
        formulate: Optional query writer passed to :func:`build_ticket_graph`.
        classify: Optional query router passed to :func:`build_ticket_graph`.
        memory: Optional memory store passed to :func:`build_ticket_graph`.

    Returns:
        The resulting state. If the run paused, it contains an ``"__interrupt__"`` key.
    """
    graph = build_ticket_graph(
        checkpointer=checkpointer,
        knowledge_base=knowledge_base,
        formulate=formulate,
        classify=classify,
        memory=memory,
    )
    return graph.invoke(initial_state(ticket_text, customer_id, ticket_id), config=config)


def thread_config(thread_id: str) -> dict:
    """Build a run config that pins a graph run to one checkpoint thread.

    Args:
        thread_id: Thread id; ScoutBot uses the ticket id.

    Returns:
        ``{"configurable": {"thread_id": thread_id}}``.
    """
    return {"configurable": {"thread_id": thread_id}}


def pending_interrupt(graph: CompiledStateGraph, config: dict) -> Any | None:
    """Return the payload of the interrupt a thread is paused on, if any.

    Args:
        graph: A graph compiled with a checkpointer.
        config: Run config identifying the thread.

    Returns:
        The value passed to ``interrupt()``, or ``None`` if the thread is not paused.
    """
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


#: Checkpoint metadata keys written by ``scoutbot.observability.traced_ticket_run``.
RUN_METADATA_KEYS = ("trace_id", "run_mode", "run_by", "host", "pid")


def checkpoint_history(graph: CompiledStateGraph, config: dict) -> list[dict]:
    """List a thread's checkpoints, oldest first, with the run and trace that wrote each one.

    Args:
        graph: A graph compiled with a checkpointer.
        config: Run config identifying the thread.

    Returns:
        One dict per checkpoint: id, time, step, source, next nodes, outcome and run metadata.
    """
    rows = []
    for snapshot in graph.get_state_history(config):
        metadata = snapshot.metadata or {}
        rows.append(
            {
                "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"],
                "created_at": snapshot.created_at,
                "step": metadata.get("step"),
                "source": metadata.get("source"),
                "next": list(snapshot.next),
                "outcome": (snapshot.values or {}).get("outcome") or None,
                **{key: metadata.get(key) for key in RUN_METADATA_KEYS},
            }
        )
    return list(reversed(rows))
