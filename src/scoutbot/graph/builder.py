"""Graph wiring plus small helpers for running and inspecting ticket threads.

Topology::

    START -> look_up_customer -> triage_ticket -> retrieve_knowledge -> draft_reply
          -+-> escalate_ticket -> END   (high priority)
           +-> auto_resolve    -> END   (otherwise)
"""
import functools
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ..knowledge import KnowledgeStore
from .nodes import (
    AUTO_RESOLVE,
    DRAFT_REPLY,
    ESCALATE_TICKET,
    LOOK_UP_CUSTOMER,
    RETRIEVE_KNOWLEDGE,
    TRIAGE_TICKET,
    auto_resolve_node,
    draft_reply_node,
    escalate_ticket_node,
    look_up_customer_node,
    retrieve_knowledge_node,
    route_after_triage,
    triage_ticket_node,
)
from .state import TicketState, initial_state

#: Stream modes used by the demo scripts: node state updates plus custom progress events.
STREAM_MODES = ["updates", "custom"]


def build_ticket_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    knowledge_base: KnowledgeStore | None = None,
) -> CompiledStateGraph:
    """Wire nodes and edges, then compile the graph.

    Args:
        checkpointer: Optional checkpointer; needed to resume after ``interrupt()``.
        knowledge_base: Store to search; ``None`` uses the lazy process-wide default.

    Returns:
        The compiled graph.
    """
    builder = StateGraph(TicketState)
    builder.add_node(LOOK_UP_CUSTOMER, look_up_customer_node)
    builder.add_node(TRIAGE_TICKET, triage_ticket_node)
    # The store is injected like a dependency, so tests can pass a fake-embedder store.
    builder.add_node(RETRIEVE_KNOWLEDGE, functools.partial(retrieve_knowledge_node, kb=knowledge_base))
    builder.add_node(DRAFT_REPLY, draft_reply_node)
    builder.add_node(ESCALATE_TICKET, escalate_ticket_node)
    builder.add_node(AUTO_RESOLVE, auto_resolve_node)

    builder.add_edge(START, LOOK_UP_CUSTOMER)
    builder.add_edge(LOOK_UP_CUSTOMER, TRIAGE_TICKET)
    builder.add_edge(TRIAGE_TICKET, RETRIEVE_KNOWLEDGE)
    builder.add_edge(RETRIEVE_KNOWLEDGE, DRAFT_REPLY)
    builder.add_conditional_edges(
        DRAFT_REPLY,
        route_after_triage,
        {ESCALATE_TICKET: ESCALATE_TICKET, AUTO_RESOLVE: AUTO_RESOLVE},
    )
    builder.add_edge(ESCALATE_TICKET, END)
    builder.add_edge(AUTO_RESOLVE, END)
    return builder.compile(checkpointer=checkpointer)


def run_ticket_graph(
    ticket_text: str,
    customer_id: str,
    ticket_id: str | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    config: dict | None = None,
    knowledge_base: KnowledgeStore | None = None,
) -> TicketState:
    """Run one ticket through a freshly built graph.

    Args:
        ticket_text: The ticket body.
        customer_id: The customer's account id.
        ticket_id: Optional ticket id.
        checkpointer: Optional checkpointer passed to :func:`build_ticket_graph`.
        config: Optional LangGraph run config (e.g. from :func:`thread_config`).
        knowledge_base: Optional store passed to :func:`build_ticket_graph`.

    Returns:
        The resulting state. If the run paused, it contains an ``"__interrupt__"`` key.
    """
    graph = build_ticket_graph(checkpointer=checkpointer, knowledge_base=knowledge_base)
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
