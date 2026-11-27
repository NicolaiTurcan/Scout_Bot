"""Offline tests for the per-customer memory store, using the keyword embedder (W9D5)."""
from fakes import keyword_embedder

from scoutbot.knowledge import LOW_CONFIDENCE
from scoutbot.memory import MEMORY_RELEVANCE, Memory, MemoryStore, format_memories


def counting_embedder(calls):
    """Wrap the keyword embedder and record every batch it embeds.

    Args:
        calls: List that receives each batch of texts.

    Returns:
        An embedder function.
    """

    def embed(texts):
        calls.append(list(texts))
        return keyword_embedder(texts)

    return embed


def test_write_is_idempotent_on_ticket_and_embeds_once():
    calls = []
    store = MemoryStore(counting_embedder(calls))

    assert store.write("1001", "T-1", "asked about a late refund") is True
    assert store.write("1001", "T-1", "asked about a late refund") is False

    assert len(store) == 1
    assert calls == [["asked about a late refund"]]  # The repeat embeds nothing.


def test_recall_is_scoped_to_the_customer():
    store = MemoryStore(keyword_embedder)
    store.write("1001", "T-1", "refund is late")
    store.write("1002", "T-2", "refund is late too")

    recalled = store.recall("1001", "where is my refund")

    assert [m.ticket_id for m in recalled] == ["T-1"]


def test_other_customer_with_identical_wording_recalls_nothing():
    # The WHERE clause is a privacy boundary: a perfect match from another customer must not leak.
    store = MemoryStore(keyword_embedder)
    store.write("1001", "T-1", "my refund for the warranty repair is late")

    assert store.recall("1002", "my refund for the warranty repair is late") == []


def test_recall_ranks_best_first_and_drops_sub_floor_matches():
    store = MemoryStore(keyword_embedder)
    store.write("1001", "T-1", "refund refund")  # Cosine 1.0 with a refund query.
    store.write("1001", "T-2", "refund shipping")  # ~0.71: above the memory floor.
    store.write("1001", "T-3", "shipping shipping shipping refund")  # ~0.32: below it.
    store.write("1001", "T-4", "password reset")  # 0.0.

    recalled = store.recall("1001", "refund please")

    assert [m.ticket_id for m in recalled] == ["T-1", "T-2"]
    assert recalled[0].score > recalled[1].score >= MEMORY_RELEVANCE


def test_recall_respects_k():
    store = MemoryStore(keyword_embedder)
    for i in range(5):
        store.write("1001", f"T-{i}", "refund")

    assert len(store.recall("1001", "refund", k=2)) == 2
    assert store.recall("1001", "refund", k=0) == []


def test_unknown_customer_recalls_nothing():
    assert MemoryStore(keyword_embedder).recall("nobody", "refund") == []


def test_file_backed_store_recalls_after_reopen(tmp_path):
    path = tmp_path / "memory.duckdb"
    with MemoryStore(keyword_embedder, path) as store:
        store.write("1001", "T-1", "refund is late")

    with MemoryStore(keyword_embedder, path) as reopened:
        assert [m.ticket_id for m in reopened.recall("1001", "refund")] == ["T-1"]
        assert reopened.write("1001", "T-1", "refund is late") is False  # Still idempotent.


def test_memory_floor_is_below_the_retrieval_floor():
    assert MEMORY_RELEVANCE < LOW_CONFIDENCE


def test_format_memories_is_background_not_a_citation():
    text = format_memories(
        [Memory("T-1", "asked about a late refund", 0.9), {"ticket_id": "T-2", "text": "thanks"}]
    )

    assert text == "- (ticket T-1) asked about a late refund\n- (ticket T-2) thanks"
    assert "[" not in text  # No [source] tag: memories are never cited.
    assert format_memories([]) == ""
