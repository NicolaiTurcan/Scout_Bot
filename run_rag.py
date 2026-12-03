"""Run a few tickets through the graph with retrieval and print passages, scores and the
grounded, streamed reply. The last ticket is outside the corpus and should be declined.

Usage:
    uv run python run_rag.py
"""
from dotenv import load_dotenv

from scoutbot import build_ticket_graph, config, initial_state
from scoutbot.knowledge import (
    LOW_CONFIDENCE,
    KnowledgeBase,
    fastembed_embedder,
    load_corpus,
)

#: (ticket id, customer id, ticket text). The last one is not covered by knowledge_base/.
TICKETS = [
    ("RAG-1", "1003", "How long does a refund to my bank account take?"),
    ("RAG-2", "1002", "Do you ship to Switzerland, and how long does delivery take?"),
    ("RAG-3", "1003", "Do you have a mobile app for Android?"),
]


def run_ticket(graph, ticket_id: str, customer_id: str, text: str) -> None:
    """Stream one ticket and print its retrieved passages and the reply as it is written.

    Args:
        graph: Compiled ticket graph.
        ticket_id: Ticket id for the run.
        customer_id: Customer account id.
        text: Ticket body.

    Returns:
        None; output goes to stdout.
    """
    print(f"=== {ticket_id}: {text}")
    state = initial_state(text, customer_id, ticket_id)
    for mode, chunk in graph.stream(state, stream_mode=["updates", "custom"]):
        if mode == "custom" and "text" in chunk:
            print(chunk["text"], end="", flush=True)  # Draft tokens, live.
        elif mode == "updates" and "retrieve_knowledge" in chunk:
            passages = chunk["retrieve_knowledge"]["retrieved"]
            best = passages[0]["score"] if passages else 0.0
            verdict = "ok" if best >= LOW_CONFIDENCE else "LOW CONFIDENCE"
            print(f"  retrieved (best {best:.3f}, {verdict}):")
            for p in passages:
                print(f"    {p['score']:.3f}  [{p['source']}#{p['ordinal']}] {p['text'][:70]}...")
            print("  reply:")
        elif mode == "updates" and "draft_reply" in chunk:
            print()
    print()


def main() -> None:
    """Open (or build) knowledge.db, build the graph on it and run the demo tickets."""
    load_dotenv()
    kb = KnowledgeBase(fastembed_embedder(), config.DEFAULT_KNOWLEDGE_DB_PATH)
    if len(kb) == 0:
        kb.build(load_corpus())
    print(f"Knowledge base: {len(kb)} chunks in {config.DEFAULT_KNOWLEDGE_DB_PATH.name}\n")

    graph = build_ticket_graph(knowledge_base=kb)
    for ticket in TICKETS:
        run_ticket(graph, *ticket)
    kb.close()


if __name__ == "__main__":
    main()
