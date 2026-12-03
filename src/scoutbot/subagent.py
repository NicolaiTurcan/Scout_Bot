"""A research subagent: an agent called like a tool that returns a result on a contract.

The parent hands over one bounded policy question and gets back one thing, a validated
:class:`ResearchResult` (answer, sources, confidence). It never sees the subagent's steps
(retrieval, reading); it depends only on the shape. Output that does not validate fails fast
with :class:`SubagentContractError` instead of reaching the parent.

The synthesis step is injected: the default :func:`passage_synthesize` is offline and
deterministic; a production subagent would put a model call there, returning the same shape.
Exposed to the agent loop as the ``research_policy`` tool (:data:`RESEARCH_TOOL`).
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from .knowledge import Hit


class ResearchResult(BaseModel):
    """The contract a research subagent must satisfy before its answer reaches the parent."""

    answer: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class SubagentContractError(RuntimeError):
    """Raised when a subagent's output does not validate as a :class:`ResearchResult`."""


class SearchBackend(Protocol):
    """What the subagent needs from a knowledge base (DuckDB, SQLite or a test stub)."""

    def search(self, query: str, k: int = 3) -> list[Hit]: ...


#: Turns ``(question, hits)`` into something that must validate as a ResearchResult.
Synthesize = Callable[[str, Sequence[Hit]], Any]


def passage_synthesize(question: str, hits: Sequence[Hit]) -> dict:
    """Default offline synthesis: answer with the best passage and cite every passage.

    Args:
        question: The policy question (unused by this deterministic version).
        hits: Retrieved passages, best first.

    Returns:
        A dict shaped like :class:`ResearchResult`.
    """
    if not hits:
        return {"answer": "No relevant policy was found.", "sources": [], "confidence": 0.0}
    top = hits[0]
    return {
        "answer": top.text,
        "sources": list(dict.fromkeys(hit.source for hit in hits)),
        "confidence": round(min(max(float(top.score), 0.0), 1.0), 3),
    }


@dataclass
class ResearchSubagent:
    """A scoped agent that answers one policy question with a :class:`ResearchResult`."""

    kb: SearchBackend
    synthesize: Synthesize = passage_synthesize
    k: int = 3

    def run(self, question: str) -> ResearchResult:
        """Retrieve, synthesise and enforce the contract.

        Args:
            question: A self-contained policy question.

        Returns:
            The validated result.

        Raises:
            SubagentContractError: If the synthesis output is off-contract.
        """
        hits = self.kb.search(question, k=self.k)
        raw = self.synthesize(question, hits)
        try:
            return ResearchResult.model_validate(raw)
        except ValidationError as exc:
            raise SubagentContractError(
                f"research subagent returned an off-contract result: {exc.error_count()} errors"
            ) from exc


RESEARCH_TOOL = {
    "name": "research_policy",
    "description": (
        "Delegate a focused policy question to a research subagent. It searches the "
        "support-policy knowledge base and returns a short answer with its sources and a "
        "confidence score between 0 and 1. Treat a low confidence as a reason to hedge or "
        "escalate rather than to state the answer flatly."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The policy question to research."},
        },
        "required": ["question"],
    },
}
