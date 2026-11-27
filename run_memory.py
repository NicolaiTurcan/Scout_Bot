"""Watch customer memory: the same customer sends two related tickets, another customer sends
a similar one. Ticket 2 recalls ticket 1 (continuity); ticket 3 recalls nothing (scope).

Memory persists in ``memory.duckdb``: run the script twice and the second run recalls the
first run's tickets across processes, while every write says "already stored" (idempotent).

Usage:
    uv run python run_memory.py
"""
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from scoutbot import build_ticket_graph, config, initial_state, thread_config
from scoutbot.duckdb_store import DuckDBKnowledgeBase
from scoutbot.knowledge import fastembed_embedder, load_corpus
from scoutbot.memory import MemoryStore

#: (ticket id, customer id, ticket text).
TICKETS = [
    ("MEM-1", "1001", "My refund for last month's double charge still hasn't arrived."),
    ("MEM-2", "1001", "Any news on that refund? It has been two weeks now."),
    ("MEM-3", "1002", "My refund for a double charge still hasn't arrived."),
]

#: Answer given to an escalation pause, so the ticket finishes and gets remembered.
DEMO_DECISION = "approved (demo)"


def run_ticket(graph, ticket_id: str, customer_id: str, text: str) -> None:
    """Run one ticket to the end and print what it recalled and wrote.

    Args:
        graph: Ticket graph compiled with a checkpointer.
        ticket_id: Ticket id; also the checkpoint thread.
        customer_id: Customer account id.
        text: Ticket body.

    Returns:
        None; output goes to stdout.
    """
    print(f"=== {ticket_id} (customer {customer_id}): {text}")
    run_config = thread_config(ticket_id)
    final = graph.invoke(initial_state(text, customer_id, ticket_id), config=run_config)
    if "__interrupt__" in final:
        # High priority pauses for a human; answer it so the ticket finishes.
        print(f"  escalated: resuming with {DEMO_DECISION!r}")
        final = graph.invoke(Command(resume=DEMO_DECISION), config=run_config)
    recalled = final["recalled"]
    print(f"  recalled {len(recalled)}:")
    for memory in recalled:
        print(f"    {memory['score']:.3f}  ({memory['ticket_id']}) {memory['text'][:80]}")
    print(f"  {final['notes'][-1]}")
    print()


def main() -> None:
    """Run the demo tickets against the persistent DuckDB memory store."""
    load_dotenv()
    embedder = fastembed_embedder()
    kb = DuckDBKnowledgeBase(embedder, config.DEFAULT_KNOWLEDGE_DUCKDB_PATH)
    kb.index(load_corpus())
    memory = MemoryStore(embedder, config.DEFAULT_MEMORY_DUCKDB_PATH)
    print(f"memory store: {config.DEFAULT_MEMORY_DUCKDB_PATH.name} ({len(memory)} memories)\n")
    graph = build_ticket_graph(checkpointer=InMemorySaver(), knowledge_base=kb, memory=memory)
    for ticket in TICKETS:
        run_ticket(graph, *ticket)
    kb.close()
    memory.close()


if __name__ == "__main__":
    main()
