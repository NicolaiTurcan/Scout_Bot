"""Builders for fake Anthropic Messages API responses, plus a fake embedder.

Real responses are SDK objects; the code under test only reads attributes from them, so
``SimpleNamespace`` instances with the same attribute names are enough.
"""
import re
from types import SimpleNamespace

import numpy as np

HIGH_TRIAGE = {"category": "billing", "priority": "high", "suggested_owner": "billing-team"}
LOW_TRIAGE = {"category": "account", "priority": "low", "suggested_owner": "support-team"}


def response(*blocks):
    """A Message response whose ``content`` is the given blocks."""
    return SimpleNamespace(content=list(blocks))


def text_block(text):
    """A ``text`` content block."""
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name, input_, tool_use_id="toolu_1"):
    """A client ``tool_use`` content block. ``.input`` is already a parsed dict."""
    return SimpleNamespace(type="tool_use", name=name, input=input_, id=tool_use_id)


def triage_response(input_dict):
    """A response carrying exactly one ``triage_ticket`` tool call."""
    return response(tool_use_block("triage_ticket", input_dict))


def server_tool_use_block(name, input_, tool_use_id="srvtoolu_1"):
    """A ``server_tool_use`` content block (a tool Anthropic already ran)."""
    return SimpleNamespace(type="server_tool_use", name=name, input=input_, id=tool_use_id)


def web_fetch_result_block(tool_use_id, url, content_text):
    """The result block paired with a ``web_fetch`` server tool call."""
    return SimpleNamespace(
        type="web_fetch_tool_result",
        tool_use_id=tool_use_id,
        content=SimpleNamespace(
            type="web_fetch_result",
            url=url,
            content=SimpleNamespace(source=SimpleNamespace(data=content_text)),
        ),
    )


def bash_result_block(tool_use_id, stdout, return_code=0, stderr=""):
    """The result block paired with a ``bash_code_execution`` server tool call."""
    return SimpleNamespace(
        type="bash_code_execution_tool_result",
        tool_use_id=tool_use_id,
        content=SimpleNamespace(
            type="bash_code_execution_result",
            stdout=stdout,
            stderr=stderr,
            return_code=return_code,
        ),
    )


#: Each dimension of a ``keyword_embedder`` vector counts one of these words.
VOCAB = ["refund", "shipping", "warranty", "password", "days"]


def keyword_embedder(texts):
    """Fake embedder: count each ``VOCAB`` word in each text.

    Args:
        texts: Texts to embed.

    Returns:
        One float32 vector of length ``len(VOCAB)`` per text.
    """
    vectors = []
    for text in texts:
        words = re.findall(r"[a-z]+", text.lower())
        vectors.append(np.array([words.count(term) for term in VOCAB], dtype=np.float32))
    return vectors


#: Text every faked streamed draft returns unless a test configures another.
DRAFT_TEXT = "Thanks for reaching out. A teammate will follow up shortly."


class FakeStream:
    """Stands in for ``client.messages.stream(...)``: a context manager with ``text_stream``."""

    def __init__(self, text):
        # Stream word by word, so callbacks see several chunks that join back to ``text``.
        words = text.split(" ")
        self.text_stream = [word + " " for word in words[:-1]] + words[-1:]

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


#: Tiny corpus for the fake knowledge base: one on-topic document per VOCAB topic.
FAKE_DOCS = {
    "refunds.md": "A refund is issued within five business days. A refund to a bank takes longer.",
    "shipping.md": "Shipping is free over fifty euros. Express shipping arrives next day.",
    "warranty.md": "The warranty covers defects for two years after purchase.",
}


def fake_knowledge_base():
    """Build an in-memory knowledge base over ``FAKE_DOCS`` with ``keyword_embedder``.

    Returns:
        A seeded ``KnowledgeBase``; nothing is downloaded.
    """
    from scoutbot.knowledge import KnowledgeBase

    kb = KnowledgeBase(keyword_embedder)
    kb.build(FAKE_DOCS)
    return kb


def echo_formulate(ticket_text, tried_queries=(), weak_passages=""):
    """Offline stand-in for ``formulate_query``: the query is the ticket text itself."""
    return ticket_text


class ScriptedFormulate:
    """Offline query writer that returns a scripted query per attempt and records its calls."""

    def __init__(self, queries):
        self.queries = list(queries)
        self.calls = []

    def __call__(self, ticket_text, tried_queries=(), weak_passages=""):
        """Record the call and return the next scripted query (the last one repeats)."""
        self.calls.append(
            {"ticket": ticket_text, "tried": list(tried_queries), "weak": weak_passages}
        )
        return self.queries[min(len(self.calls), len(self.queries)) - 1]


def fixed_route(route):
    """Build an offline stand-in for ``classify_query`` that always returns ``route``.

    Args:
        route: ``"direct"``, ``"retrieve"`` or ``"iterative"``.

    Returns:
        A function ``ticket_text -> route``.
    """

    def classify(ticket_text):
        return route

    return classify


def fake_memory_store():
    """Build an empty in-memory ``MemoryStore`` with ``keyword_embedder``.

    Returns:
        A fresh store; nothing is downloaded.
    """
    from scoutbot.memory import MemoryStore

    return MemoryStore(keyword_embedder)
