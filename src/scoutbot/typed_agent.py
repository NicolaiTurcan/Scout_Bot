"""Ticket triage as a Pydantic AI agent: the contract is the output type.

Same result as :func:`scoutbot.classifier.triage` (a validated :class:`TicketTriage`), without
the plumbing: the framework derives the schema from the model class, makes the model produce
it, validates the reply and retries on a miss (``retries=1``: retry once, then fail loudly).
Output validators add rules the type cannot express; they raise ``ModelRetry`` to re-prompt.

The agent binds no model at import, so importing this module needs no API key. The real model
is built lazily by :func:`anthropic_model` at call time; tests pass ``TestModel`` /
``FunctionModel`` instead.
"""
import re

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel

from . import config
from .schema import Category, TicketTriage

#: A team handle: lowercase words joined by hyphens, e.g. ``billing-team``.
OWNER_HANDLE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

#: Owners a ticket of a given category must not be routed to.
FORBIDDEN_OWNERS = {Category.billing: {"technical-team"}}

TYPED_TRIAGE_PROMPT = (
    "You triage support tickets for Anchorpoint. Classify the ticket: category (billing, "
    "technical, account or other), priority (low, medium or high) and suggested_owner, a "
    "single team handle such as billing-team, technical-team, account-team or support-team. "
    "Use high priority only for money at risk, data loss or a customer who cannot work."
)

#: The triage agent. No ``model=``: it is passed at call time, which keeps import key-free.
triage_agent = Agent(
    output_type=TicketTriage,
    system_prompt=TYPED_TRIAGE_PROMPT,
    retries=1,
    name="typed_triage",
)


@triage_agent.output_validator
def owner_is_a_team_handle(output: TicketTriage) -> TicketTriage:
    """Require ``suggested_owner`` to be one team handle, not a blank or a sentence.

    Args:
        output: The schema-valid triage.

    Returns:
        The triage unchanged.

    Raises:
        ModelRetry: If the owner is not a handle like ``billing-team``.
    """
    if not OWNER_HANDLE.fullmatch(output.suggested_owner):
        raise ModelRetry(
            f"suggested_owner must be a single lowercase team handle like 'billing-team', "
            f"got {output.suggested_owner!r}."
        )
    return output


@triage_agent.output_validator
def owner_fits_category(output: TicketTriage) -> TicketTriage:
    """Refuse routings domain rules forbid, e.g. a billing ticket to technical-team.

    Args:
        output: The schema-valid triage.

    Returns:
        The triage unchanged.

    Raises:
        ModelRetry: If the owner is forbidden for the category.
    """
    if output.suggested_owner in FORBIDDEN_OWNERS.get(output.category, set()):
        raise ModelRetry(
            f"A {output.category.value} ticket must not go to {output.suggested_owner}; "
            f"pick the team that owns {output.category.value} issues."
        )
    return output


def anthropic_model() -> AnthropicModel:
    """Build the real model. Reads ``ANTHROPIC_API_KEY``, so call it only at call time.

    Returns:
        An Anthropic model for :data:`triage_agent`, named by ``ANTHROPIC_MODEL``.
    """
    return AnthropicModel(config.get_model())


def triage(ticket_text: str, model: Model | None = None) -> TicketTriage:
    """Classify one support ticket with the typed agent.

    Args:
        ticket_text: The ticket text, optionally with context such as the customer record.
        model: Model to run; ``None`` builds the real one with :func:`anthropic_model`.

    Returns:
        The validated triage.

    Raises:
        pydantic_ai.UnexpectedModelBehavior: If the output is still invalid after the retry.
    """
    result = triage_agent.run_sync(ticket_text, model=model or anthropic_model())
    return result.output
