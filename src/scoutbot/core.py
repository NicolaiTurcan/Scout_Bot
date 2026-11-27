"""Model calls for the ticket graph: query routing, search-query writing and the streamed reply."""
import re
from collections.abc import Callable, Sequence

from . import config, llm
from .schema import QueryRoute

#: Ungrounded drafting: the model answers from its own knowledge.
DRAFT_SYSTEM = (
    "You are ScoutBot, a support assistant for Anchorpoint. Write a short, polite reply to "
    "the customer's ticket. Do not promise anything you cannot guarantee."
)

#: Grounded drafting: the model may only use the passages it is given, and must cite them.
GROUNDED_DRAFT_SYSTEM = (
    "You are ScoutBot, a support assistant for Anchorpoint. Write a short, polite reply to "
    "the customer's ticket using ONLY the policy passages provided. After each fact you use, "
    "cite its source tag exactly as given, e.g. [refunds.md]. If the passages do not cover "
    "the question, do not guess or invent policies, numbers or timelines: say that a "
    "teammate will follow up with the customer."
)


#: Appended to the system prompt only when customer memory is given.
MEMORY_SYSTEM = (
    " You may also get background notes about this customer's past tickets. Use them only "
    "as context (e.g. acknowledge a repeat issue); they are not policy and must never be "
    "cited as sources."
)

#: Header of the memory block in the user message; kept apart from the policy passages.
MEMORY_HEADER = "What you already know about this customer (background only, do not cite):"


def stream_reply(
    ticket_text: str,
    on_text: Callable[[str], None] | None = None,
    knowledge: str = "",
    memory: str = "",
) -> str:
    """Stream a reply draft for a ticket, grounded in ``knowledge`` when it is given.

    Args:
        ticket_text: The customer's ticket.
        on_text: Optional callback called with each streamed text chunk.
        knowledge: Formatted ``[source] text`` passages; empty means an ungrounded draft.
        memory: Formatted past-ticket lines for this customer; empty leaves the call as before.

    Returns:
        The full reply text.
    """
    if knowledge:
        system = GROUNDED_DRAFT_SYSTEM
        content = f"Policy passages:\n{knowledge}\n\nCustomer ticket:\n{ticket_text}"
    else:
        system = DRAFT_SYSTEM
        content = ticket_text
    if memory:
        # Background block goes first and separate, so it never reads as a cited passage.
        system += MEMORY_SYSTEM
        if not knowledge:
            content = f"Customer ticket:\n{ticket_text}"
        content = f"{MEMORY_HEADER}\n{memory}\n\n{content}"

    chunks = []
    with llm.get_client().messages.stream(
        model=config.get_model(),
        max_tokens=config.MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": content}],
    ) as stream:
        for text in stream.text_stream:
            chunks.append(text)
            if on_text is not None:
                on_text(text)
    return "".join(chunks)


#: Opening query: turn a ticket into a few search keywords.
QUERY_SYSTEM = (
    "You write search queries for a support policy knowledge base (refunds, billing, "
    "shipping, warranty, accounts). Read the customer's ticket and reply with ONLY a short "
    "search query: 3 to 8 keywords naming the policy topic, no punctuation, no explanation. "
    "Ignore emotion and filler."
)

#: Reword: earlier queries found nothing relevant, so try a different angle.
REQUERY_SYSTEM = (
    "You write search queries for a support policy knowledge base (refunds, billing, "
    "shipping, warranty, accounts). The queries listed below already failed to find a "
    "relevant passage. Write ONE new query that differs from them: try a synonym, a broader "
    "term, or the specific policy area the ticket is about. Reply with ONLY 3 to 8 keywords, "
    "no punctuation, no explanation."
)

#: A query is a handful of keywords, so a tiny output budget is enough.
QUERY_MAX_TOKENS = 64
#: Longer model output is cut to this many words.
QUERY_MAX_WORDS = 10


def _clean_query(text: str) -> str:
    """Reduce model output to one line of plain keywords.

    Args:
        text: Raw model text.

    Returns:
        The first non-empty line without punctuation, at most ``QUERY_MAX_WORDS`` words.
    """
    line = next((ln for ln in text.splitlines() if ln.strip()), "")
    words = re.sub(r"[^\w\s-]", " ", line).split()
    return " ".join(words[:QUERY_MAX_WORDS])


def formulate_query(
    ticket_text: str,
    tried_queries: Sequence[str] = (),
    weak_passages: str = "",
) -> str:
    """Ask the model for a search query; reword it when earlier queries failed.

    Args:
        ticket_text: The customer's ticket.
        tried_queries: Queries already searched; non-empty switches to the reword prompt.
        weak_passages: Formatted passages the failed queries found, to steer away from.

    Returns:
        A short keyword query, or ``ticket_text`` if the model returned nothing usable.
    """
    if tried_queries:
        system = REQUERY_SYSTEM
        failed = "\n".join(f"- {query}" for query in tried_queries)
        content = f"Customer ticket:\n{ticket_text}\n\nQueries that already failed:\n{failed}"
        if weak_passages:
            content += f"\n\nWhat they found (not relevant enough):\n{weak_passages}"
    else:
        system = QUERY_SYSTEM
        content = ticket_text

    response = llm.get_client().messages.create(
        model=config.get_model(),
        max_tokens=QUERY_MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": content}],
    )
    text = " ".join(block.text for block in response.content if block.type == "text")
    return _clean_query(text) or ticket_text


#: Router: pick how hard to search the knowledge base for this ticket.
ROUTER_SYSTEM = (
    "You route customer support tickets for Anchorpoint. Our policy knowledge base covers "
    "refunds, billing, shipping, warranty and accounts. Pick ONE retrieval strategy:\n"
    "direct - the message needs no policy at all (thanks, greetings, small talk, "
    "a plain confirmation).\n"
    "retrieve - one clear policy question that a single search answers "
    "(e.g. 'how long do refunds take?').\n"
    "iterative - anything else: vague, emotional, multi-part or account-specific "
    "questions, or when unsure.\n"
    "Reply with exactly one word: direct, retrieve or iterative."
)

#: One word is the whole answer, so the budget stays in the low teens.
ROUTE_MAX_TOKENS = 10


def parse_route(text: str) -> str:
    """Map a model reply onto a route, falling back to ``iterative``.

    Args:
        text: Raw model text.

    Returns:
        A :class:`~scoutbot.schema.QueryRoute` value; ``"iterative"`` if unrecognisable.
    """
    words = re.findall(r"[a-z]+", text.lower())
    if words and words[0] in QueryRoute._value2member_map_:
        return words[0]
    # Unsure means search harder, never skip retrieval.
    return QueryRoute.iterative.value


def classify_query(ticket_text: str) -> str:
    """Ask the model which retrieval strategy a ticket needs, in one cheap call.

    Args:
        ticket_text: The customer's ticket.

    Returns:
        ``"direct"``, ``"retrieve"`` or ``"iterative"`` (the fallback).
    """
    response = llm.get_client().messages.create(
        model=config.get_model(),
        max_tokens=ROUTE_MAX_TOKENS,
        system=ROUTER_SYSTEM,
        messages=[{"role": "user", "content": ticket_text}],
    )
    text = " ".join(block.text for block in response.content if block.type == "text")
    return parse_route(text)
