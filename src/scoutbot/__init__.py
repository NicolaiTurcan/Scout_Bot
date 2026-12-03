"""ScoutBot: support-ticket triage and escalation assistant.

Package layout:

- :mod:`scoutbot.config` - model name, token budget and data file paths.
- :mod:`scoutbot.llm` - the single Anthropic SDK boundary (patched in tests).
- :mod:`scoutbot.data` - loaders for the sample customers and tickets.
- :mod:`scoutbot.schema` - the ``TicketTriage`` structured-output contract.
- :mod:`scoutbot.classifier` - one-shot ``triage()`` with retry-once policy.
- :mod:`scoutbot.tools` - client and server tool definitions.
- :mod:`scoutbot.telemetry` - JSONL step logging.
- :mod:`scoutbot.agent` - bounded ReAct agent loop.
- :mod:`scoutbot.graph` - LangGraph workflow with interrupts and checkpoints.
- :mod:`scoutbot.knowledge` - chunking, embeddings, cosine search on SQLite.
- :mod:`scoutbot.duckdb_store` - DuckDB knowledge base used by the graph.
- :mod:`scoutbot.memory` - per-customer DuckDB memory recalled before drafting.
- :mod:`scoutbot.mcp_client` - MCP tools from a separate server, usable by the agent loop.
- :mod:`scoutbot.policy` - refund approval table.
- :mod:`scoutbot.ledger` - DuckDB record of side effects that already happened.
- :mod:`scoutbot.hooks` - pre/post hooks around tool calls; refund guard and audit trail.
- :mod:`scoutbot.subagent` - research subagent returning a validated ``ResearchResult``.
- :mod:`scoutbot.typed_agent` - Pydantic AI triage agent (``typed_triage``).
"""
from .agent import AgentResult, LoopStep, run_agent_loop
from .classifier import TriageError, triage
from .config import DEFAULT_LOG_PATH, get_model
from .data import find_ticket, load_customers, load_tickets
from .graph import (
    STREAM_MODES,
    TicketState,
    auto_resolve_node,
    build_ticket_graph,
    checkpoint_history,
    escalate_ticket_node,
    initial_state,
    look_up_customer_node,
    make_sqlite_saver,
    pending_interrupt,
    route_after_triage,
    run_ticket_graph,
    thread_config,
    triage_ticket_node,
)
from .hooks import Hooks, PostHook, PreHook, audit_hook, refund_guard, run_hooked
from .ledger import Ledger
from .policy import Approval, decide_approval
from .schema import Category, Priority, QueryRoute, TicketTriage
from .subagent import (
    RESEARCH_TOOL,
    ResearchResult,
    ResearchSubagent,
    SubagentContractError,
)
from .telemetry import log_step, read_log
from .tools import (
    CODE_EXECUTION_TOOL,
    ISSUE_REFUND_TOOL,
    STATUS_PAGE_DOMAIN,
    WEB_FETCH_TOOL,
    escalate_to_human,
    issue_refund,
    look_up_customer,
    refund_key,
)
from .typed_agent import anthropic_model, triage_agent
from .typed_agent import triage as typed_triage

__all__ = [
    "CODE_EXECUTION_TOOL",
    "DEFAULT_LOG_PATH",
    "ISSUE_REFUND_TOOL",
    "RESEARCH_TOOL",
    "STATUS_PAGE_DOMAIN",
    "STREAM_MODES",
    "WEB_FETCH_TOOL",
    "AgentResult",
    "Approval",
    "Category",
    "Hooks",
    "Ledger",
    "LoopStep",
    "PostHook",
    "PreHook",
    "Priority",
    "QueryRoute",
    "ResearchResult",
    "ResearchSubagent",
    "SubagentContractError",
    "TicketState",
    "TicketTriage",
    "TriageError",
    "anthropic_model",
    "audit_hook",
    "auto_resolve_node",
    "build_ticket_graph",
    "checkpoint_history",
    "decide_approval",
    "escalate_ticket_node",
    "escalate_to_human",
    "find_ticket",
    "get_model",
    "initial_state",
    "issue_refund",
    "load_customers",
    "load_tickets",
    "log_step",
    "look_up_customer",
    "look_up_customer_node",
    "make_sqlite_saver",
    "pending_interrupt",
    "read_log",
    "refund_guard",
    "refund_key",
    "route_after_triage",
    "run_agent_loop",
    "run_hooked",
    "run_ticket_graph",
    "thread_config",
    "triage",
    "triage_agent",
    "triage_ticket_node",
    "typed_triage",
]
