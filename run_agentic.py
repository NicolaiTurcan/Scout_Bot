"""Watch the agentic retrieval loop: one line per pass (query, best score, verdict), then the
reply. Ticket 1 searches its raw text first (Day 2 behaviour), misses, and is reworded into a
hit; ticket 2 is outside the corpus, rewords until MAX_RETRIEVAL_ATTEMPTS and declines.

Usage:
    uv run python run_agentic.py
"""
import textwrap
from collections.abc import Sequence

from dotenv import load_dotenv

from scoutbot import build_ticket_graph, config, initial_state
from scoutbot.core import formulate_query
from scoutbot.duckdb_store import DuckDBKnowledgeBase
from scoutbot.knowledge import MAX_RETRIEVAL_ATTEMPTS, fastembed_embedder, load_corpus


def raw_first(ticket_text: str, tried_queries: Sequence[str] = (), weak_passages: str = "") -> str:
    """Query writer that searches the raw ticket first, then lets the model reword.

    Args:
        ticket_text: The customer's ticket.
        tried_queries: Queries already searched.
        weak_passages: Passages the failed queries found.

    Returns:
        The raw ticket on the first attempt, a model-written reword afterwards.
    """
    if not tried_queries:
        return ticket_text
    return formulate_query(ticket_text, tried_queries, weak_passages)


#: (ticket id, customer id, ticket text, query writer; None = model from the first pass).
TICKETS = [
    (
        "AG-1",
        "1003",
        (
            "This is the third time I'm writing!!! Nobody answers me and I still don't have "
            "my money back. Ridiculous."
        ),
        raw_first,
    ),
    ("AG-2", "1003", "Do you have a mobile app for Android?", None),
]


def run_ticket(kb, ticket_id: str, customer_id: str, text: str, formulate) -> None:
    """Run one ticket and print a line per loop pass, then the drafted reply.

    Args:
        kb: Knowledge base to search.
        ticket_id: Ticket id for the run.
        customer_id: Customer account id.
        text: Ticket body.
        formulate: Query writer for the graph, or ``None`` for the default.

    Returns:
        None; output goes to stdout.
    """
    print(f"=== {ticket_id}: {text}")
    graph = build_ticket_graph(knowledge_base=kb, formulate=formulate)
    attempt, query, best = 0, "", 0.0
    for chunk in graph.stream(initial_state(text, customer_id, ticket_id), stream_mode="updates"):
        if "formulate_query" in chunk:
            attempt += 1
            query = chunk["formulate_query"]["search_query"]
        elif "retrieve_knowledge" in chunk:
            passages = chunk["retrieve_knowledge"]["retrieved"]
            best = passages[0]["score"] if passages else 0.0
        elif "critique_retrieval" in chunk:
            if chunk["critique_retrieval"]["retrieval_ok"]:
                verdict = "ok -> draft"
            elif attempt >= MAX_RETRIEVAL_ATTEMPTS:
                verdict = "weak, out of attempts -> decline"
            else:
                verdict = "weak -> reword"
            print(f"  pass {attempt}/{MAX_RETRIEVAL_ATTEMPTS} | best {best:.3f} | {verdict:32} "
                  f"| query: {query[:60]!r}")
        elif "draft_reply" in chunk:
            print("  reply:")
            print(textwrap.indent(textwrap.fill(chunk["draft_reply"]["draft"], 96), "    "))
    print()


def main() -> None:
    """Open the DuckDB knowledge base and run the demo tickets through the loop."""
    load_dotenv()
    kb = DuckDBKnowledgeBase(fastembed_embedder(), config.DEFAULT_KNOWLEDGE_DUCKDB_PATH)
    kb.index(load_corpus())
    for ticket in TICKETS:
        run_ticket(kb, *ticket)
    kb.close()


if __name__ == "__main__":
    main()
