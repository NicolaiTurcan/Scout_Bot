"""Delegate policy questions to the research subagent and print the contracted results.

The parent only ever sees a validated ``ResearchResult`` (answer, sources, confidence), never
the subagent's retrieval steps. No API key: the synthesis is the offline
``passage_synthesize``; the first run downloads the embedding model and indexes
``knowledge_base/`` into ``knowledge.duckdb``.

Usage:
    uv run python run_subagent.py
"""
from scoutbot import config
from scoutbot.duckdb_store import DuckDBKnowledgeBase
from scoutbot.knowledge import fastembed_embedder, load_corpus
from scoutbot.subagent import ResearchSubagent

QUESTIONS = [
    "How long does a refund take to arrive?",
    "Can I get a refund after 60 days?",
]

#: Below this confidence the parent should hedge or escalate.
LOW_CONFIDENCE = 0.6


def main() -> None:
    """Answer each question through the subagent and print its result."""
    with DuckDBKnowledgeBase(fastembed_embedder(), config.DEFAULT_KNOWLEDGE_DUCKDB_PATH) as kb:
        kb.index(load_corpus())
        subagent = ResearchSubagent(kb=kb)
        for question in QUESTIONS:
            result = subagent.run(question)
            print(f"Q: {question}")
            print(f"   answer:     {result.answer[:100]}")
            print(f"   sources:    {result.sources}")
            print(f"   confidence: {result.confidence}")
            if result.confidence < LOW_CONFIDENCE:
                print("   (low confidence: the parent should hedge or escalate)")
            print()


if __name__ == "__main__":
    main()
