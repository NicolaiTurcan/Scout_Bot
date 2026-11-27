"""Offline tests for adaptive retrieval: classify the ticket, then search as hard as it needs (W9D4)."""
import pytest
from fakes import (
    LOW_TRIAGE,
    ScriptedFormulate,
    fixed_route,
    response,
    text_block,
    triage_response,
)

from scoutbot.core import DRAFT_SYSTEM, ROUTE_MAX_TOKENS, ROUTER_SYSTEM, classify_query
from scoutbot.graph import (
    build_ticket_graph,
    classify_query_node,
    critique_retrieval_node,
    initial_state,
    route_after_critique,
    route_query,
)
from scoutbot.schema import QueryRoute

LOOP_NODES = {"formulate_query", "retrieve_knowledge", "critique_retrieval"}
WEAK = {"source": "shipping.md", "ordinal": 0, "text": "Shipping is free.", "score": 0.2}


def _state(route="", tried=(), retrieved=(), ok=False):
    """Build a ticket state with a chosen route, optionally mid-loop.

    Args:
        route: Value for ``route``.
        tried: Queries already searched.
        retrieved: Passages of the latest search.
        ok: Critique verdict.

    Returns:
        A ``TicketState`` dict.
    """
    state = initial_state("How long do refunds take?", "1001", "T-ROUTE")
    state.update(route=route, tried_queries=list(tried), retrieved=list(retrieved), retrieval_ok=ok)
    return state


def _visited(graph, state):
    """Stream a graph run and list the visited node names.

    Args:
        graph: Compiled graph.
        state: Initial state.

    Returns:
        Node names in execution order.
    """
    return [name for chunk in graph.stream(state, stream_mode="updates") for name in chunk]


# --- QueryRoute / classify_query -----------------------------------------------------------


def test_query_route_is_a_str_enum_with_three_strategies():
    assert [route.value for route in QueryRoute] == ["direct", "retrieve", "iterative"]
    assert QueryRoute.retrieve == "retrieve"  # Plain string in state, checkpointer-friendly.


@pytest.mark.parametrize(
    ("reply", "route"),
    [
        ("retrieve", "retrieve"),
        ("Direct.", "direct"),
        ("  ITERATIVE\n", "iterative"),
        ("I think it needs a search", "iterative"),  # Unrecognisable -> safe default.
        ("", "iterative"),
    ],
)
def test_classify_query_parses_reply_and_falls_back_to_iterative(messages_create, reply, route):
    messages_create.return_value = response(text_block(reply))

    assert classify_query("thanks!") == route


def test_classify_query_is_one_cheap_call_without_tools(messages_create):
    messages_create.return_value = response(text_block("direct"))

    classify_query("thanks, that's all!")

    kwargs = messages_create.call_args.kwargs
    assert messages_create.call_count == 1
    assert kwargs["max_tokens"] == ROUTE_MAX_TOKENS <= 15
    assert kwargs["system"] == ROUTER_SYSTEM
    assert "tools" not in kwargs


# --- classify_query_node / route_query -----------------------------------------------------


def test_classify_node_records_the_injected_route():
    update = classify_query_node(_state(), classify=fixed_route("retrieve"))

    assert update == {"route": "retrieve", "notes": ["route: retrieve"]}


def test_classify_node_defaults_to_the_module_router():
    # conftest patches the module global to an "iterative" fake.
    assert classify_query_node(_state())["route"] == "iterative"


@pytest.mark.parametrize("route", ["direct", "retrieve", "iterative"])
def test_route_query_follows_the_three_routes(route):
    assert route_query(_state(route=route)) == route


@pytest.mark.parametrize("route", ["", "skip", None])
def test_route_query_falls_back_to_iterative(route):
    assert route_query(_state(route=route)) == "iterative"


def test_route_query_falls_back_when_route_is_missing():
    state = _state()
    del state["route"]

    assert route_query(state) == "iterative"


# --- Single-shot clause in the critique --------------------------------------------------------


def test_retrieve_route_drafts_on_a_weak_search():
    assert route_after_critique(_state("retrieve", tried=["q1"], ok=False)) == "draft_reply"


def test_iterative_route_still_rewords_on_a_weak_search():
    assert route_after_critique(_state("iterative", tried=["q1"], ok=False)) == "reformulate"


def test_critique_note_says_drafting_anyway_on_a_single_shot():
    update = critique_retrieval_node(_state("retrieve", tried=["q1"], retrieved=[WEAK]))

    assert update["retrieval_ok"] is False
    assert update["notes"][0].endswith("single-shot, drafting anyway")


# --- The fork, end to end ------------------------------------------------------------------


def test_direct_ticket_skips_retrieval_entirely(messages_create, messages_stream):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    graph = build_ticket_graph(classify=fixed_route("direct"))

    visited = _visited(graph, initial_state("Thanks, that's all I needed!", "1003", "T-D"))

    assert not LOOP_NODES & set(visited)
    assert visited == [
        "look_up_customer", "recall_memory", "triage_ticket", "classify_query",
        "draft_reply", "auto_resolve", "write_memory",
    ]
    assert messages_stream.call_args.kwargs["system"] == DRAFT_SYSTEM  # Ungrounded.
    assert messages_create.call_count == 1  # Only triage: the router is a fake.


def test_retrieve_ticket_searches_exactly_once_even_when_weak(messages_create):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    formulate = ScriptedFormulate(["nothing relevant"])  # Always misses.
    graph = build_ticket_graph(classify=fixed_route("retrieve"), formulate=formulate)

    visited = _visited(graph, initial_state("Do you sell gift cards?", "1003", "T-R"))

    assert visited.count("retrieve_knowledge") == 1
    assert len(formulate.calls) == 1
    assert visited[-3:] == ["draft_reply", "auto_resolve", "write_memory"]
