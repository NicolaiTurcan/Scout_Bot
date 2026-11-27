"""Offline tests for retrieval inside the graph and the grounded draft (W9D2)."""
from fakes import (
    DRAFT_TEXT,
    HIGH_TRIAGE,
    LOW_TRIAGE,
    fake_knowledge_base,
    triage_response,
)
from langgraph.checkpoint.memory import InMemorySaver

from scoutbot.core import DRAFT_SYSTEM, GROUNDED_DRAFT_SYSTEM
from scoutbot.graph import build_ticket_graph, initial_state, thread_config
from scoutbot.graph.nodes import draft_reply_node, retrieve_knowledge_node
from scoutbot.knowledge import LOW_CONFIDENCE, Hit

REFUND_PASSAGE = Hit("refunds.md", 0, "A refund is issued within five business days.", 0.9)


def test_retrieve_node_writes_dicts_and_ranks_on_topic_passage_first():
    kb = fake_knowledge_base()

    update = retrieve_knowledge_node(initial_state("How long does a refund take?", "1001"), kb=kb)

    assert all(isinstance(passage, dict) for passage in update["retrieved"])
    assert update["retrieved"][0]["source"] == "refunds.md"
    assert update["retrieved"][0]["score"] > LOW_CONFIDENCE


def test_retrieve_node_searches_the_query_not_the_raw_ticket():
    kb = fake_knowledge_base()
    state = initial_state("This is the third time I ask!!!", "1001")
    state["search_query"] = "warranty"
    state["retrieved"] = [{"source": "old.md", "ordinal": 0, "text": "stale", "score": 0.1}]

    update = retrieve_knowledge_node(state, kb=kb)

    assert update["retrieved"][0]["source"] == "warranty.md"  # Previous attempt overwritten.


def test_retrieve_node_defaults_to_the_process_wide_store(_fake_default_knowledge_base):
    update = retrieve_knowledge_node(initial_state("Is shipping free?", "1001"))

    assert update["retrieved"][0]["source"] == "shipping.md"


def test_draft_is_grounded_and_carries_passages_when_retrieved_is_set(messages_stream):
    state = initial_state("How long does a refund take?", "1001")
    state["retrieved"] = [REFUND_PASSAGE._asdict()]
    events = []

    update = draft_reply_node(state, writer=events.append)

    kwargs = messages_stream.call_args.kwargs
    assert kwargs["system"] == GROUNDED_DRAFT_SYSTEM
    assert "[refunds.md] A refund is issued within five business days." in (
        kwargs["messages"][0]["content"]
    )
    assert update["draft"] == DRAFT_TEXT
    assert update["notes"] == [f"drafted grounded reply ({len(DRAFT_TEXT)} chars)"]
    # Every streamed chunk is forwarded as a custom event, in order.
    assert "".join(e["text"] for e in events if "text" in e) == DRAFT_TEXT


def test_draft_stays_ungrounded_when_retrieved_is_empty(messages_stream):
    draft_reply_node(initial_state("Hello there", "1001"))

    kwargs = messages_stream.call_args.kwargs
    assert kwargs["system"] == DRAFT_SYSTEM
    assert kwargs["messages"][0]["content"] == "Hello there"


def test_graph_retrieves_between_triage_and_draft(messages_create, messages_stream):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    graph = build_ticket_graph()

    visited = [
        name
        for chunk in graph.stream(initial_state("Refund days?", "1001"), stream_mode="updates")
        for name in chunk
    ]

    assert visited == [
        "look_up_customer",
        "recall_memory",
        "triage_ticket",
        "classify_query",
        "formulate_query",
        "retrieve_knowledge",
        "critique_retrieval",  # Echo query "Refund days?" hits on the first try.
        "draft_reply",
        "auto_resolve",
        "write_memory",
    ]
    assert "[refunds.md]" in messages_stream.call_args.kwargs["messages"][0]["content"]
    assert messages_create.call_count == 1  # Only triage uses messages.create.


def test_escalation_payload_shows_draft_and_passages_to_the_human(messages_create):
    messages_create.return_value = triage_response(HIGH_TRIAGE)
    graph = build_ticket_graph(checkpointer=InMemorySaver())

    paused = graph.invoke(initial_state("Refund now!", "1001", "T-2"), thread_config("T-2"))

    payload = paused["__interrupt__"][0].value
    assert payload["draft"] == DRAFT_TEXT
    assert payload["retrieved"][0]["source"] == "refunds.md"
