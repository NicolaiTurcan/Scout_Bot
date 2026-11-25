"""Offline tests for passage formatting, the (grounded) streamed draft and query writing."""
from fakes import FakeStream, response, text_block

from scoutbot.core import (
    DRAFT_SYSTEM,
    GROUNDED_DRAFT_SYSTEM,
    QUERY_SYSTEM,
    REQUERY_SYSTEM,
    formulate_query,
    stream_reply,
)
from scoutbot.knowledge import Hit, format_passages

HIT = Hit("refunds.md", 2, "Refunds are issued within five business days.", 0.91)


def test_format_passages_accepts_hits_and_dicts_and_hides_scores():
    text = format_passages([HIT, {"source": "shipping.md", "text": "Shipping is free."}])

    assert text == (
        "[refunds.md] Refunds are issued within five business days.\n"
        "[shipping.md] Shipping is free."
    )
    assert "0.91" not in text


def test_format_passages_of_nothing_is_empty():
    assert format_passages([]) == ""


def test_stream_reply_without_knowledge_is_ungrounded(messages_stream):
    stream_reply("Where is my order?")

    kwargs = messages_stream.call_args.kwargs
    assert kwargs["system"] == DRAFT_SYSTEM
    assert kwargs["messages"] == [{"role": "user", "content": "Where is my order?"}]


def test_stream_reply_with_knowledge_grounds_and_carries_passages(messages_stream):
    stream_reply("How long is a refund?", knowledge=format_passages([HIT]))

    kwargs = messages_stream.call_args.kwargs
    content = kwargs["messages"][0]["content"]
    assert kwargs["system"] == GROUNDED_DRAFT_SYSTEM
    assert "[refunds.md] Refunds are issued within five business days." in content
    assert content.endswith("How long is a refund?")


def test_stream_reply_forwards_chunks_and_returns_full_text(messages_stream):
    messages_stream.side_effect = lambda **_: FakeStream("Five business days [refunds.md].")
    chunks = []

    reply = stream_reply("How long is a refund?", on_text=chunks.append)

    assert len(chunks) > 1
    assert "".join(chunks) == reply == "Five business days [refunds.md]."


# --- formulate_query -------------------------------------------------------------------


def test_formulate_query_opening_uses_query_prompt_and_cleans_output(messages_create):
    messages_create.return_value = response(text_block("Refund, bank-transfer timing!\nextra"))

    query = formulate_query("Where is my money??")

    kwargs = messages_create.call_args.kwargs
    assert kwargs["system"] == QUERY_SYSTEM
    assert kwargs["messages"][0]["content"] == "Where is my money??"
    assert query == "Refund bank-transfer timing"


def test_formulate_query_rewords_with_tried_queries_and_weak_passages(messages_create):
    messages_create.return_value = response(text_block("refund processing time"))

    query = formulate_query(
        "Where is my money??",
        tried_queries=["money status"],
        weak_passages="[shipping.md] Shipping is free.",
    )

    kwargs = messages_create.call_args.kwargs
    content = kwargs["messages"][0]["content"]
    assert kwargs["system"] == REQUERY_SYSTEM
    assert "- money status" in content
    assert "[shipping.md] Shipping is free." in content
    assert query == "refund processing time"


def test_formulate_query_falls_back_to_ticket_text_on_unusable_output(messages_create):
    messages_create.return_value = response(text_block("?!..."))

    assert formulate_query("Where is my money??") == "Where is my money??"
