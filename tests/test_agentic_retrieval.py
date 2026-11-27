"""Offline tests for the agentic retrieval loop: formulate, retrieve, critique, reword (W9D3)."""
from fakes import LOW_TRIAGE, ScriptedFormulate, triage_response
from langgraph.checkpoint.memory import InMemorySaver

from scoutbot.graph import (
    build_ticket_graph,
    critique_retrieval_node,
    formulate_query_node,
    initial_state,
    route_after_critique,
    thread_config,
)
from scoutbot.knowledge import LOW_CONFIDENCE, MAX_RETRIEVAL_ATTEMPTS

WEAK = {"source": "shipping.md", "ordinal": 0, "text": "Shipping is free.", "score": 0.2}
STRONG = {"source": "refunds.md", "ordinal": 0, "text": "Refunds take five days.", "score": 0.9}


def _state(tried=(), retrieved=(), ok=False):
    """Build a ticket state mid-loop.

    Args:
        tried: Queries already searched.
        retrieved: Passages of the latest search.
        ok: Critique verdict.

    Returns:
        A ``TicketState`` dict.
    """
    state = initial_state("I still have not got my money back!!!", "1001", "T-LOOP")
    state.update(tried_queries=list(tried), retrieved=list(retrieved), retrieval_ok=ok)
    return state


def _visited(graph, state, config):
    """Stream a graph run and list the visited node names.

    Args:
        graph: Compiled graph.
        state: Initial state.
        config: Run config (thread id).

    Returns:
        Node names in execution order.
    """
    chunks = graph.stream(state, config=config, stream_mode="updates")
    return [name for chunk in chunks for name in chunk]


# --- formulate_query_node ------------------------------------------------------------------


def test_formulate_node_records_the_opening_query():
    formulate = ScriptedFormulate(["refund status"])

    update = formulate_query_node(_state(), formulate=formulate)

    assert update["search_query"] == "refund status"
    assert update["tried_queries"] == ["refund status"]  # Appended by the reducer.
    assert update["notes"] == [f"search query 1/{MAX_RETRIEVAL_ATTEMPTS}: 'refund status'"]
    assert formulate.calls == [
        {"ticket": "I still have not got my money back!!!", "tried": [], "weak": ""}
    ]


def test_formulate_node_rewords_using_tried_queries_and_weak_passages():
    formulate = ScriptedFormulate(["refund processing time"])

    state = _state(tried=["money back"], retrieved=[WEAK])

    update = formulate_query_node(state, formulate=formulate)

    assert formulate.calls[0]["tried"] == ["money back"]
    assert formulate.calls[0]["weak"] == "[shipping.md] Shipping is free."
    assert update["search_query"] == "refund processing time"
    assert update["notes"][0].startswith(f"search query 2/{MAX_RETRIEVAL_ATTEMPTS}")


def test_formulate_node_defaults_to_the_module_query_writer():
    # conftest patches the module global to an echo fake: the query is the ticket text.
    update = formulate_query_node(_state())

    assert update["search_query"] == "I still have not got my money back!!!"


# --- critique_retrieval_node ---------------------------------------------------------------


def test_critique_passes_a_strong_score():
    update = critique_retrieval_node(_state(tried=["q1"], retrieved=[STRONG, WEAK]))

    assert update["retrieval_ok"] is True
    assert update["notes"] == [f"retrieval ok: best 0.90 >= {LOW_CONFIDENCE}"]


def test_critique_flags_a_weak_score_and_asks_for_a_reword():
    update = critique_retrieval_node(_state(tried=["q1"], retrieved=[WEAK]))

    assert update["retrieval_ok"] is False
    assert update["notes"][0].endswith("rewording the query")


def test_critique_says_decline_when_attempts_are_spent():
    tried = [f"q{i}" for i in range(MAX_RETRIEVAL_ATTEMPTS)]

    update = critique_retrieval_node(_state(tried=tried, retrieved=[WEAK]))

    assert update["retrieval_ok"] is False
    assert update["notes"][0].endswith("drafting a decline")


def test_critique_treats_no_passages_as_weak():
    assert critique_retrieval_node(_state(tried=["q1"]))["retrieval_ok"] is False


# --- route_after_critique ------------------------------------------------------------------


def test_router_drafts_when_retrieval_is_ok():
    assert route_after_critique(_state(tried=["q1"], ok=True)) == "draft_reply"


def test_router_rewords_when_weak_and_attempts_remain():
    assert route_after_critique(_state(tried=["q1"], ok=False)) == "reformulate"


def test_router_drafts_when_attempts_are_spent():
    tried = [f"q{i}" for i in range(MAX_RETRIEVAL_ATTEMPTS)]

    assert route_after_critique(_state(tried=tried, ok=False)) == "draft_reply"


# --- The loop, end to end ------------------------------------------------------------------


def test_weak_then_strong_script_rewords_once_and_succeeds(messages_create, messages_stream):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    formulate = ScriptedFormulate(["money back please", "refund days"])
    graph = build_ticket_graph(checkpointer=InMemorySaver(), formulate=formulate)
    config = thread_config("T-LOOP")

    visited = _visited(graph, _state(), config)
    final = graph.get_state(config).values

    loop = ["formulate_query", "retrieve_knowledge", "critique_retrieval"]
    assert visited == [
        "look_up_customer", "recall_memory", "triage_ticket", "classify_query",
        *loop, *loop, "draft_reply", "auto_resolve", "write_memory",
    ]
    assert final["tried_queries"] == ["money back please", "refund days"]
    assert final["retrieval_ok"] is True
    assert final["retrieved"][0]["source"] == "refunds.md"
    assert formulate.calls[1]["tried"] == ["money back please"]
    assert "[refunds.md]" in messages_stream.call_args.kwargs["messages"][0]["content"]
    assert messages_create.call_count == 1  # Only triage: the fake writes the queries.


def test_always_weak_script_stops_at_the_attempt_bound(messages_create):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    formulate = ScriptedFormulate(["nothing", "still nothing", "nope", "never used"])

    final = build_ticket_graph(formulate=formulate).invoke(_state())

    assert len(formulate.calls) == MAX_RETRIEVAL_ATTEMPTS
    assert final["tried_queries"] == ["nothing", "still nothing", "nope"]
    assert final["retrieval_ok"] is False
    assert any(note.endswith("drafting a decline") for note in final["notes"])
    assert final["outcome"] == "handled"  # The bounded loop still reaches the end.
    assert messages_create.call_count == 1  # The injected fake keeps the graph offline.


def test_graph_has_exactly_one_cycle_from_critique_back_to_formulate():
    graph = build_ticket_graph().get_graph()
    edges = {}
    for edge in graph.edges:
        edges.setdefault(edge.source, []).append(edge)

    # Depth-first search: an edge to a node still on the stack closes a cycle.
    back_edges, on_stack, done = [], set(), set()

    def visit(node):
        on_stack.add(node)
        for edge in edges.get(node, []):
            if edge.target in on_stack:
                back_edges.append(edge)
            elif edge.target not in done:
                visit(edge.target)
        on_stack.discard(node)
        done.add(node)

    visit("__start__")

    assert [(e.source, e.target, e.data) for e in back_edges] == [
        ("critique_retrieval", "formulate_query", "reformulate")
    ]
