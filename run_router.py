"""Watch adaptive retrieval: one ticket per route, printing the strategy the classifier chose
and the retrieval path it took (no search for direct, one pass for retrieve, the loop for
iterative).

Usage:
    uv run python run_router.py
"""
from dotenv import load_dotenv

from scoutbot import build_ticket_graph, config, initial_state
from scoutbot.duckdb_store import DuckDBKnowledgeBase
from scoutbot.knowledge import MAX_RETRIEVAL_ATTEMPTS, fastembed_embedder, load_corpus
from scoutbot.memory import MemoryStore

#: (ticket id, customer id, ticket text); expected routes: direct, retrieve, iterative.
TICKETS = [
    ("RT-1", "1003", "Thanks, that's all I needed!"),
    ("RT-2", "1003", "How long do refunds take?"),
    (
        "RT-3",
        "1003",
        (
            "This is the third time I'm writing!!! Nobody answers me and I still don't have "
            "my money back. Ridiculous."
        ),
    ),
]


def run_ticket(graph, ticket_id: str, customer_id: str, text: str) -> None:
    """Run one ticket and print its route, each search pass and the draft size.

    Args:
        graph: Compiled ticket graph.
        ticket_id: Ticket id for the run.
        customer_id: Customer account id.
        text: Ticket body.

    Returns:
        None; output goes to stdout.
    """
    print(f"=== {ticket_id}: {text}")
    passes = 0
    for chunk in graph.stream(initial_state(text, customer_id, ticket_id), stream_mode="updates"):
        if "classify_query" in chunk:
            print(f"  route: {chunk['classify_query']['route']}")
        elif "formulate_query" in chunk:
            passes += 1
            query = chunk["formulate_query"]["search_query"]
        elif "retrieve_knowledge" in chunk:
            passages = chunk["retrieve_knowledge"]["retrieved"]
            best = passages[0]["score"] if passages else 0.0
        elif "critique_retrieval" in chunk:
            print(f"  pass {passes}/{MAX_RETRIEVAL_ATTEMPTS} | best {best:.3f} | "
                  f"{chunk['critique_retrieval']['notes'][0]} | query: {query[:50]!r}")
        elif "draft_reply" in chunk:
            if passes == 0:
                print("  no search: drafted straight away")
            print(f"  {chunk['draft_reply']['notes'][0]}")
    print()


def main() -> None:
    """Open the DuckDB knowledge base and run one ticket per route."""
    load_dotenv()
    embedder = fastembed_embedder()
    kb = DuckDBKnowledgeBase(embedder, config.DEFAULT_KNOWLEDGE_DUCKDB_PATH)
    kb.index(load_corpus())
    # Throwaway memory, so this demo does not write into memory.duckdb.
    memory = MemoryStore(embedder)
    graph = build_ticket_graph(knowledge_base=kb, memory=memory)
    for ticket in TICKETS:
        run_ticket(graph, *ticket)
    kb.close()
    memory.close()


if __name__ == "__main__":
    main()
