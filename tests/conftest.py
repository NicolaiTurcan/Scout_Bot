"""Shared pytest fixtures.

Every test runs offline: the Anthropic SDK boundary (``scoutbot.llm.get_client``) is
patched, the graph's process-wide knowledge base is a keyword-embedder fake, and the graph's
query writer is an echo fake, so no API key, network access or model download is needed.
"""
from unittest.mock import patch

import pytest
from fakes import DRAFT_TEXT, FakeStream, echo_formulate, fake_knowledge_base

from scoutbot.graph import nodes


@pytest.fixture
def fake_client():
    """Patch the SDK boundary and return the fake client; streamed drafts return ``DRAFT_TEXT``."""
    with patch("scoutbot.llm.get_client") as get_client:
        client = get_client.return_value
        client.messages.stream.side_effect = lambda **_: FakeStream(DRAFT_TEXT)
        yield client


@pytest.fixture
def messages_create(fake_client):
    """Return the fake ``client.messages.create`` mock (configure ``.return_value``)."""
    return fake_client.messages.create


@pytest.fixture
def messages_stream(fake_client):
    """Return the fake ``client.messages.stream`` mock (inspect ``.call_args``)."""
    return fake_client.messages.stream


@pytest.fixture(autouse=True)
def _no_real_client():
    """Fail loudly if any test reaches the real SDK without using ``fake_client``."""
    def _refuse():
        raise AssertionError("Test tried to create a real Anthropic client.")

    with patch("scoutbot.llm.get_client", side_effect=_refuse):
        yield


@pytest.fixture(autouse=True)
def _fake_default_knowledge_base(monkeypatch):
    """Point the graph's lazy process-wide store at a fake, so no embedding model loads."""
    kb = fake_knowledge_base()
    monkeypatch.setattr(nodes, "_default_kb", kb)
    yield kb
    kb.close()


@pytest.fixture(autouse=True)
def _echo_formulate(monkeypatch):
    """Replace the graph's default query writer, so triage stays the only messages.create call."""
    monkeypatch.setattr(nodes, "formulate_query", echo_formulate)
