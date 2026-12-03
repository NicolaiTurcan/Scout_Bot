"""Tests for the Pydantic AI triage agent, driven by fake models only.

``ALLOW_MODEL_REQUESTS = False`` is the backstop: ``TestModel`` and ``FunctionModel`` are
exempt, any real model request raises.
"""
import pydantic_ai.models
import pytest
from pydantic_ai import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from scoutbot.schema import Category, Priority, TicketTriage
from scoutbot.typed_agent import anthropic_model, triage, triage_agent

pydantic_ai.models.ALLOW_MODEL_REQUESTS = False

TICKET = "I was charged twice for my Pro subscription this month."
VALID = {"category": "billing", "priority": "high", "suggested_owner": "billing-team"}


def replies(*outputs: dict):
    """Build a FunctionModel that returns ``outputs`` in order, plus its call log.

    Args:
        outputs: Output-tool arguments for each successive model call.

    Returns:
        ``(model, calls)``; ``calls`` collects the messages of every call.
    """
    calls: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(messages)
        tool_name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name, outputs[len(calls) - 1])])

    return FunctionModel(respond), calls


def test_agent_has_no_bound_model():
    assert triage_agent.model is None


def test_custom_output_is_returned_as_ticket_triage():
    result = triage(TICKET, model=TestModel(custom_output_args=VALID))

    assert result == TicketTriage(
        category=Category.billing, priority=Priority.high, suggested_owner="billing-team"
    )


def test_bare_test_model_produces_a_schema_valid_result():
    # TestModel invents an owner like "a", which happens to be a valid handle.
    result = triage(TICKET, model=TestModel())

    assert isinstance(result, TicketTriage)


def test_schema_invalid_first_reply_is_retried():
    model, calls = replies({**VALID, "priority": "urgent!!"}, VALID)

    result = triage(TICKET, model=model)

    assert result.priority is Priority.high
    assert len(calls) == 2


def test_validator_rejects_a_sentence_as_owner_and_retry_fixes_it():
    model, calls = replies(
        {**VALID, "suggested_owner": "Someone from billing should look at this."}, VALID
    )

    result = triage(TICKET, model=model)

    assert result.suggested_owner == "billing-team"
    assert len(calls) == 2
    # The retry prompt tells the model what was wrong.
    assert "single lowercase team handle" in str(calls[1][-1])


def test_validator_rejects_billing_ticket_for_technical_team():
    model, calls = replies({**VALID, "suggested_owner": "technical-team"}, VALID)

    result = triage(TICKET, model=model)

    assert result.suggested_owner == "billing-team"
    assert len(calls) == 2


def test_output_that_never_validates_fails_loudly():
    with pytest.raises(UnexpectedModelBehavior):
        triage(TICKET, model=TestModel(custom_output_args={**VALID, "priority": "urgent!!"}))


def test_backstop_blocks_a_real_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")

    with pytest.raises(RuntimeError):
        triage(TICKET, model=anthropic_model())
