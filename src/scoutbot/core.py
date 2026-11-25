"""Reply drafting: one streamed model call, optionally grounded in retrieved policy passages."""
from collections.abc import Callable

from . import config, llm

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


def stream_reply(
    ticket_text: str,
    on_text: Callable[[str], None] | None = None,
    knowledge: str = "",
) -> str:
    """Stream a reply draft for a ticket, grounded in ``knowledge`` when it is given.

    Args:
        ticket_text: The customer's ticket.
        on_text: Optional callback called with each streamed text chunk.
        knowledge: Formatted ``[source] text`` passages; empty means an ungrounded draft.

    Returns:
        The full reply text.
    """
    if knowledge:
        system = GROUNDED_DRAFT_SYSTEM
        content = f"Policy passages:\n{knowledge}\n\nCustomer ticket:\n{ticket_text}"
    else:
        system = DRAFT_SYSTEM
        content = ticket_text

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
