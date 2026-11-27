"""Offline tests for customer memory in the graph: recall before drafting, write after the end (W9D5)."""
from fakes import LOW_TRIAGE, fake_memory_store, triage_response
from langgraph.checkpoint.memory import InMemorySaver

from scoutbot.core import (
    DRAFT_SYSTEM,
    GROUNDED_DRAFT_SYSTEM,
    MEMORY_HEADER,
    MEMORY_SYSTEM,
    stream_reply,
)
from scoutbot.graph import (
    build_ticket_graph,
    initial_state,
    recall_memory_node,
    thread_config,
    write_memory_node,
)
from scoutbot.graph.nodes import memory_line


def _finished(ticket_text="My refund is late", customer_id="1001", ticket_id="T-M1"):
    """Build the state of a finished ticket, as write_memory sees it.

    Args:
        ticket_text: Ticket body.
        customer_id: Customer id.
        ticket_id: Ticket id.

    Returns:
        A ``TicketState`` dict with triage and outcome filled in.
    """
    state = initial_state(ticket_text, customer_id, ticket_id)
    state.update(triage=LOW_TRIAGE, outcome="handled")
    return state


def _draft_prompt(messages_stream):
    """Return the user message of the last streamed draft call."""
    return messages_stream.call_args.kwargs["messages"][0]["content"]


# --- recall_memory_node / write_memory_node ------------------------------------------------


def test_recall_node_records_what_the_store_returns():
    store = fake_memory_store()
    store.write("1001", "T-0", "refund refund")

    update = recall_memory_node(initial_state("where is my refund", "1001", "T-1"), store=store)

    assert update["recalled"] == [{"ticket_id": "T-0", "text": "refund refund", "score": 1.0}]
    assert update["notes"] == ["recalled memories: T-0 (1.00)"]


def test_recall_node_defaults_to_the_module_store(fake_memory):
    fake_memory.write("1001", "T-0", "refund refund")

    update = recall_memory_node(initial_state("refund?", "1001", "T-1"))

    assert [m["ticket_id"] for m in update["recalled"]] == ["T-0"]


def test_write_node_writes_once_then_declines():
    store = fake_memory_store()

    first = write_memory_node(_finished(), store=store)
    second = write_memory_node(_finished(), store=store)

    assert first["notes"] == ["memory written for T-M1"]
    assert second["notes"] == ["memory already stored for T-M1"]
    assert len(store) == 1


def test_write_node_skips_a_ticket_without_id():
    store = fake_memory_store()

    update = write_memory_node(_finished(ticket_id=None), store=store)

    assert update["notes"] == ["memory skipped: no ticket id"]
    assert len(store) == 0


def test_memory_line_tags_category_and_outcome():
    assert memory_line(_finished()) == "My refund is late (category: account; resolved: handled)"


# --- stream_reply: memory is a separate, uncited block -------------------------------------


def test_empty_memory_keeps_the_day4_call_exactly(fake_client, messages_stream):
    stream_reply("Refund?", knowledge="[refunds.md] Refunds take 5 days.")
    with_default = messages_stream.call_args.kwargs
    stream_reply("Refund?", knowledge="[refunds.md] Refunds take 5 days.", memory="")

    assert messages_stream.call_args.kwargs == with_default
    assert with_default["system"] == GROUNDED_DRAFT_SYSTEM
    assert _draft_prompt(messages_stream) == (
        "Policy passages:\n[refunds.md] Refunds take 5 days.\n\nCustomer ticket:\nRefund?"
    )


def test_memory_rides_in_its_own_block_before_the_passages(fake_client, messages_stream):
    stream_reply(
        "Refund?",
        knowledge="[refunds.md] Refunds take 5 days.",
        memory="- (ticket T-0) asked about a late refund",
    )

    kwargs = messages_stream.call_args.kwargs
    assert kwargs["system"] == GROUNDED_DRAFT_SYSTEM + MEMORY_SYSTEM
    assert _draft_prompt(messages_stream) == (
        f"{MEMORY_HEADER}\n- (ticket T-0) asked about a late refund\n\n"
        "Policy passages:\n[refunds.md] Refunds take 5 days.\n\nCustomer ticket:\nRefund?"
    )


def test_memory_without_passages_still_labels_the_ticket(fake_client, messages_stream):
    stream_reply("Thanks!", memory="- (ticket T-0) asked about a late refund")

    assert messages_stream.call_args.kwargs["system"] == DRAFT_SYSTEM + MEMORY_SYSTEM
    assert _draft_prompt(messages_stream).endswith("\n\nCustomer ticket:\nThanks!")


# --- The round trip, end to end ------------------------------------------------------------


def test_next_ticket_from_same_customer_recalls_the_first(messages_create, messages_stream):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    store = fake_memory_store()
    graph = build_ticket_graph(memory=store)

    first = graph.invoke(initial_state("My refund is late", "1001", "T-M1"))
    second = graph.invoke(initial_state("Still no refund, what now?", "1001", "T-M2"))

    assert first["recalled"] == []  # First contact: nothing to recall.
    assert [m["ticket_id"] for m in second["recalled"]] == ["T-M1"]
    prompt = _draft_prompt(messages_stream)
    assert f"{MEMORY_HEADER}\n- (ticket T-M1) My refund is late" in prompt
    assert prompt.index(MEMORY_HEADER) < prompt.index("Policy passages:")
    assert second["notes"][-1] == "memory written for T-M2"
    assert len(store) == 2


def test_other_customer_recalls_nothing_from_a_similar_ticket(messages_create, messages_stream):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    graph = build_ticket_graph(memory=fake_memory_store())

    graph.invoke(initial_state("My refund is late", "1001", "T-M1"))
    other = graph.invoke(initial_state("My refund is late", "1003", "T-M3"))

    assert other["recalled"] == []
    assert MEMORY_HEADER not in _draft_prompt(messages_stream)


def test_replaying_a_ticket_does_not_duplicate_its_memory(messages_create):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    store = fake_memory_store()
    graph = build_ticket_graph(checkpointer=InMemorySaver(), memory=store)

    graph.invoke(initial_state("My refund is late", "1001", "T-M1"), thread_config("run-1"))
    again = graph.invoke(initial_state("My refund is late", "1001", "T-M1"), thread_config("run-2"))

    assert again["notes"][-1] == "memory already stored for T-M1"
    assert len(store) == 1


def test_injected_store_replaces_the_default(messages_create, fake_memory):
    messages_create.return_value = triage_response(LOW_TRIAGE)
    store = fake_memory_store()

    build_ticket_graph(memory=store).invoke(initial_state("Refund?", "1001", "T-M1"))

    assert len(store) == 1
    assert len(fake_memory) == 0
