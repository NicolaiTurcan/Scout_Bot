"""Tests for the research subagent's contract and its wiring into the agent loop."""
import pytest
from fakes import response, text_block, tool_use_block

from scoutbot.agent import ALL_TOOLS, run_agent_loop
from scoutbot.knowledge import Hit
from scoutbot.subagent import (
    RESEARCH_TOOL,
    ResearchResult,
    ResearchSubagent,
    SubagentContractError,
    passage_synthesize,
)

HITS = [
    Hit("refunds", 0, "Refunds are issued within five business days.", 0.88),
    Hit("refunds", 1, "Refunds go back to the original payment method.", 0.71),
]


class StubKB:
    """A knowledge base returning fixed hits; no embedder."""

    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def search(self, query, k=3):
        self.queries.append((query, k))
        return self.hits[:k]


def off_contract(_question, _hits):
    """A synthesis that forgets ``answer`` and returns a confidence out of range."""
    return {"sources": ["refunds"], "confidence": 7}


def test_passage_synthesize_uses_the_best_passage():
    assert passage_synthesize("q", HITS) == {
        "answer": "Refunds are issued within five business days.",
        "sources": ["refunds"],
        "confidence": 0.88,
    }


def test_passage_synthesize_handles_no_hits():
    out = passage_synthesize("q", [])
    assert out["confidence"] == 0.0
    assert out["sources"] == []


def test_subagent_returns_a_validated_result():
    kb = StubKB(HITS)

    result = ResearchSubagent(kb=kb, k=2).run("how long do refunds take?")

    assert isinstance(result, ResearchResult)
    assert result.confidence == 0.88
    assert kb.queries == [("how long do refunds take?", 2)]


def test_injected_synthesis_is_what_runs():
    def fixed(_question, _hits):
        return {"answer": "42", "sources": [], "confidence": 1.0}

    result = ResearchSubagent(kb=StubKB(HITS), synthesize=fixed).run("q")

    assert result.model_dump() == {"answer": "42", "sources": [], "confidence": 1.0}


def test_off_contract_synthesis_fails_fast():
    with pytest.raises(SubagentContractError, match="off-contract"):
        ResearchSubagent(kb=StubKB(HITS), synthesize=off_contract).run("q")


def test_research_tool_schema():
    assert RESEARCH_TOOL["name"] == "research_policy"
    assert RESEARCH_TOOL["input_schema"]["properties"]["question"]["type"] == "string"
    assert RESEARCH_TOOL["input_schema"]["required"] == ["question"]


def ask_research(messages_create):
    messages_create.side_effect = [
        response(
            text_block("Let me check the policy."),
            tool_use_block("research_policy", {"question": "refund window?"}),
        ),
        response(text_block("Refunds take five business days.")),
    ]


def test_loop_delegates_to_the_subagent(messages_create):
    ask_research(messages_create)

    result = run_agent_loop(
        "When will my refund arrive?", customer_id="1001", subagent=ResearchSubagent(StubKB(HITS))
    )

    assert result.steps[0].action == "research_policy"
    assert result.steps[0].observation["confidence"] == 0.88
    tool_names = [tool["name"] for tool in messages_create.call_args_list[0].kwargs["tools"]]
    assert tool_names[-1] == "research_policy"


def test_loop_never_passes_an_off_contract_result_to_the_model(messages_create):
    ask_research(messages_create)
    subagent = ResearchSubagent(StubKB(HITS), synthesize=off_contract)

    result = run_agent_loop("When will my refund arrive?", customer_id="1001", subagent=subagent)

    observation = result.steps[0].observation
    assert set(observation) == {"error"}
    assert "off-contract" in observation["error"]


def test_research_tool_is_not_offered_without_a_subagent(messages_create):
    messages_create.return_value = response(text_block("Nothing to do."))

    run_agent_loop("hi", customer_id="1001")

    assert messages_create.call_args.kwargs["tools"] == ALL_TOOLS
