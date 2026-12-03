# ScoutBot

ScoutBot is a support-ticket assistant for a fictional SaaS company, Anchorpoint. It reads an
incoming customer ticket, looks up the customer's account, classifies the ticket, and either
resolves it automatically or hands it to a human for a decision.

It is built on the [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python)
(every model call goes through the SDK directly) and
[LangGraph](https://github.com/langchain-ai/langgraph) (for the orchestrated workflow).

## What it does

ScoutBot offers two ways to process a ticket:

| | **Ticket workflow** (LangGraph) | **Agent loop** (ReAct) |
|---|---|---|
| Control flow | Fixed, explicit graph | The model decides the next step |
| Model calls | Triage, 1-3 search-query writes, one streamed grounded draft | Up to `max_steps` turns (default 6) |
| Human in the loop | Pauses on `interrupt()` for high-priority tickets and resumes later, even from another process | `escalate_to_human` tool asks for y/n approval |
| Tools | Customer lookup + triage | Customer lookup, triage, escalation, `web_fetch`, `code_execution`, plus optional `issue_refund` (guarded), `research_policy` (subagent) and any tool from a connected MCP server |
| Entry point | `run_graph.py`, `resume_demo.py` | `main.py`, `run_mcp.py`, `run_hooks.py` |

Use case diagram: [docs/use_cases.md](docs/use_cases.md).

### Ticket workflow

```
START → look_up_customer → triage_ticket → formulate_query → retrieve_knowledge → critique_retrieval
                                                 ▲                                       │
                                                 └──── "reformulate" (weak, tries left) ─┤
                                                                                         ▼
                              escalate_ticket ← priority = high ─ draft_reply ─ otherwise → auto_resolve
```

1. **look_up_customer** reads the account (plan, account age, recent refunds) from the mock
   customer database.
2. **triage_ticket** asks the model to classify the ticket together with the customer record.
   The result is validated against a Pydantic schema: `category` (billing / technical /
   account / other), `priority` (low / medium / high) and `suggested_owner`. An invalid reply
   is retried once and then raises `TriageError`, so ScoutBot never silently guesses.
3. **The retrieval loop** (agentic RAG):
   - **formulate_query** asks the model (`core.formulate_query`) for a short keyword query.
     On a retry it is shown the failed queries and their weak passages and asked to reword.
     The query writer is injected (`build_ticket_graph(formulate=...)`).
   - **retrieve_knowledge** searches that query and replaces `retrieved` with the top
     passages. The store is injected (`build_ticket_graph(knowledge_base=...)`); without one,
     a lazily built process-wide DuckDB store is used.
   - **critique_retrieval** is a free, deterministic gate: `retrieval_ok = best score >=
     LOW_CONFIDENCE` (0.7). `route_after_critique` loops back on a weak result until
     `MAX_RETRIEVAL_ATTEMPTS` (3) queries were tried, then drafts a decline. This back-edge is
     the graph's only cycle.
4. **draft_reply** streams a reply with `core.stream_reply(..., knowledge=...)`. With
   passages it answers only from them, cites `[source]`, and says a teammate will follow up
   when they do not cover the question. Each text chunk is emitted as a custom event.
5. **auto_resolve** marks low- and medium-priority tickets as handled.
6. **escalate_ticket** pauses the graph for high-priority tickets and waits for a human
   decision; the interrupt payload includes the draft and the passages it was based on. With
   a checkpointer the paused run is saved, so the decision can arrive later from another
   process. On resume, earlier nodes are **not** re-run (no extra model calls); only
   `escalate_ticket` runs again, and `interrupt()` returns the human's answer.

While running, each node emits a progress event (`stream_mode="custom"`) before its state
update (`stream_mode="updates"`).

### Agent loop

A bounded ReAct loop: the model thinks, calls one tool, sees the result, and repeats until it
gives a final answer. If it hits the step cap, the ticket is escalated automatically.

- **Client tools** (run by ScoutBot): `look_up_customer`, `triage_ticket`,
  `escalate_to_human`. Escalation never takes effect without human approval.
- **Server tools** (run by Anthropic): `web_fetch`, restricted to `status.stripe.com`, for
  checking payment-provider outages, and `code_execution` for real computations over
  attached files, such as counting errors in a log.
- **MCP tools** (run by a separate server, optional): pass `mcp=` an `MCPToolProvider` and the
  server's tools are offered next to the native ones; calls to them are forwarded to the
  server. See [MCP tools](#7-mcp-tools-from-a-separate-server).
- **Hooks** (optional): pass `hooks=` and every client tool call runs through pre-hooks
  (which can veto it) and post-hooks (which record it). With `ledger=` the loop also offers
  `issue_refund`, guarded by `refund_guard`. See
  [Hooks](#8-hooks-a-guarded-refund-and-an-audit-trail).
- **Research subagent** (optional): pass `subagent=` and the loop offers `research_policy`,
  which returns a validated `ResearchResult`. See [Subagent](#9-a-research-subagent).
- **Telemetry** (optional): every step can be appended to a JSONL log (ticket, step number,
  tool, duration, error flag) and analysed afterwards without re-running anything.

Only one client tool call runs per turn. If the model asks for several at once, the others
get a "not executed" tool result and the model calls them again on a later turn.

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- An Anthropic API key, needed only to run the demos. The tests run offline.
- Docker with Compose (optional), to run the local Jaeger trace viewer.

## Installation

```bash
git clone <repo-url>
cd scoutbot-baseline

uv sync                    # creates .venv/ and installs dependencies (incl. pytest)
cp .env.example .env       # Windows PowerShell: Copy-Item .env.example .env
```

Then edit `.env`:

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | yes | Your Anthropic API key. |
| `ANTHROPIC_MODEL` | no | Model id. Defaults to `claude-haiku-4-5`. The agent loop needs a model that supports the `web_fetch` and `code_execution` server tools. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | no | Where workflow traces go: `http://127.0.0.1:4318` (local Jaeger) or empty (print spans to the console). |
| `OTEL_SERVICE_NAME` | no | Service name in the trace viewer. Defaults to `scoutbot`. |
| `TRACE_UI_URL` | no | Jaeger UI/API base URL. Defaults to `http://127.0.0.1:16686`. |

Without uv: `python -m venv .venv`, activate it, then `pip install -e . pytest`, and run the
commands below without the `uv run` prefix.

## Usage

### 1. Stream the workflow over the sample tickets

```bash
uv run python run_graph.py
```

The policy documents are indexed into `knowledge.duckdb` first (only new or changed
documents are embedded), then every ticket in `sample_tickets.json` goes through the graph
with that knowledge base. For each ticket you will see:

- `[custom]` progress events and `[updates]` state changes, in execution order;
- `checkpoint next nodes` — `()` if the ticket finished, `('escalate_ticket',)` if it paused;
- for paused tickets, the interrupt payload: ticket, customer record, triage, and the
  question for the human.

### 2. Pause in one process, resume in another

```bash
# Process 1: run the ticket until it pauses for a human decision, then exit.
uv run python resume_demo.py start T-1001

# Process 2 (any time later): load the checkpoint and finish the run with a decision.
uv run python resume_demo.py resume T-1001 "Approved duplicate charge refund"

# Any time: list the thread's checkpoints and the traces that wrote them.
uv run python resume_demo.py history T-1001
```

The checkpoint is stored in `scoutbot_checkpoints.db` in the project root. The second command
prints the final `outcome`, for example
`escalated_resolved: Approved duplicate charge refund`, and the accumulated `notes`. If the
model rated the ticket below high priority, it finishes in step one and there is nothing to
resume.

### 3. Run the ReAct agent loop

```bash
uv run python main.py
```

For each sample ticket this prints the full Thought → Action → Observation trace and the
final answer. When the model calls `escalate_to_human`, the script **waits for your input**:
type `y` to approve or `n` to reject. Ticket `T-2002` gets `sample_app.log` attached, so
the model can count errors with `code_execution`.

At the end, the script answers questions straight from the telemetry log
(`scoutbot_log.jsonl`, recreated on every run): total steps, errored steps, the slowest step,
and how often each tool was used.

### 4. Use it as a library

```python
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from scoutbot import (
    build_ticket_graph,
    initial_state,
    pending_interrupt,
    run_agent_loop,
    thread_config,
    triage,
)

load_dotenv()

# One-shot classification.
result = triage("I was charged twice this month, please refund me.")
print(result.category.value, result.priority.value, result.suggested_owner)

# Workflow with a human decision.
graph = build_ticket_graph(checkpointer=InMemorySaver())
config = thread_config("T-42")
state = graph.invoke(initial_state("I was charged twice.", "1001", "T-42"), config=config)
if pending_interrupt(graph, config) is not None:
    state = graph.invoke(Command(resume="Refund approved"), config=config)
print(state["outcome"], state["notes"])

# Agent loop with non-interactive approval and telemetry.
agent_result = run_agent_loop(
    "Is Stripe having an outage right now?",
    customer_id="1001",
    ticket_id="T-43",
    approve_fn=lambda reason: True,
    log_path="scoutbot_log.jsonl",
)
print(agent_result.final_answer, agent_result.escalated)
```

### 5. Retrieve policy passages

```bash
uv run python run_retrieve.py
```

Chunks the policy documents in `knowledge_base/`, embeds each chunk with fastembed
(`BAAI/bge-small-en-v1.5`, 384 dimensions), stores the vectors as float32 BLOBs in an ordinary
SQLite file (`knowledge.db`), reopens that file without re-indexing, and prints the top passages
for a few support questions. One of them is worded with no keywords in common with the policy
it should find, and one cannot be answered by the corpus at all, so its best score is visibly
lower. The first run downloads the model (~130MB) once; after that, retrieval is fully offline.

As a library:

```python
from scoutbot.knowledge import KnowledgeBase, fastembed_embedder, load_corpus

with KnowledgeBase(fastembed_embedder(), "knowledge.db") as kb:
    kb.build(load_corpus())
    for source, ordinal, text, score in kb.search("how long do refunds take?", k=3):
        print(f"{score:.3f} {source}#{ordinal}")
```

The store depends only on the embedder function type (`texts -> list of float32 vectors`), so
any embedder, including a fake one in tests, can be passed in. There is no vector database and
no SQLite extension: search is a brute-force cosine over every stored vector.

### 6. Knowledge base on DuckDB

`scoutbot.duckdb_store.DuckDBKnowledgeBase` is the store the ticket graph uses. Vectors live
in a `FLOAT[384]` column and DuckDB ranks them itself with `array_cosine_similarity`.

```python
from scoutbot.duckdb_store import DuckDBKnowledgeBase
from scoutbot.knowledge import fastembed_embedder, load_corpus

with DuckDBKnowledgeBase(fastembed_embedder(), "knowledge.duckdb") as kb:
    print(kb.index(load_corpus()))  # IndexStats(embedded=0, unchanged=5, removed=0) on reruns
    print(kb.search("how long do refunds take?", k=3))
```

**No re-embedding on every start.** The store keeps a sha256 per document and the model name
and chunk settings in a `meta` table. `index()` embeds only new or changed documents and
drops removed ones; a different model or chunk setting rebuilds everything, and `search()`
refuses a store built with another model. First index: ~0.5 s; rerun: ~0.03 s.

Two exploration scripts:

```bash
uv run python compare_chunking.py   # chunk size/overlap vs. retrieval quality
uv run python explore_duckdb.py     # vector types, HNSW index, BM25 and hybrid search
```

Findings (26 chunks, bge-small):

- **Vector types.** `FLOAT[384]` (fixed-size `ARRAY`) works with `array_cosine_similarity`
  and the HNSW index. `FLOAT[]` (`LIST`) needs `list_cosine_similarity` and cannot be indexed.
  `BLOB` is opaque bytes: no SQL function accepts it, so ranking must happen in Python.
- **Binding vectors.** Passing a vector as a Python list parameter costs ~200 ms per call;
  passing it as text and casting in SQL (`?::VARCHAR::FLOAT[384]`) costs ~3 ms.
- **Chunking.** Counting a question as answered when the top chunk contains the answer
  phrase: size 30 → 40–50% at top-1, size 60/overlap 15 → 60% (90% in the top 3), size
  60/overlap 30 → 90%, size 120 → 60–90%. Small chunks cut facts apart; big ones answer more
  often but send half a document to the model.
- **Score gap.** Out-of-corpus questions peak at ~0.44–0.49, real questions start at ~0.64.
  Full support tickets score higher overall (unrelated ones up to ~0.66), hence the 0.7
  threshold in the graph.
- **Other text search.** `fts` extension (BM25 via `match_bm25`), `ILIKE`/regex, and fuzzy
  matching (`jaro_winkler_similarity`, `levenshtein`). BM25 wins on exact terms, vectors on
  paraphrases; a naive reciprocal-rank fusion of both was not better on this small corpus.
- **Approximate search.** The `vss` extension adds an HNSW index on `FLOAT[N]` columns; the
  planner uses it for `ORDER BY array_cosine_distance(...) LIMIT k`.

### 7. MCP tools from a separate server

ScoutBot is a client of the [Model Context Protocol](https://modelcontextprotocol.io). A
server publishes tools; ScoutBot discovers and calls them without importing the server's code.

`order_status_server.py` is an example server: a separate program (not in the `scoutbot`
package) built with FastMCP, publishing one tool, `get_order_status(order_id: str) -> dict`,
backed by `mock_orders.json`. Its JSON schema comes from the type hints. An unknown order is
returned as data: `{"found": false, "order_id": ...}`.

```bash
# stdio: the demo starts the server as a subprocess itself.
uv run python run_mcp.py

# HTTP: start the server, then connect to it from another terminal.
uv run python order_status_server.py --transport http   # http://127.0.0.1:8000/mcp
uv run python run_mcp_http.py --check                    # list tools + call them, no model
uv run python run_mcp_http.py                            # the same two tickets, over HTTP

# Inspect the server in the MCP Inspector (opens a browser UI).
uv run mcp dev order_status_server.py
```

`run_mcp.py` runs two tickets: one about `ORD-1001` (the model calls `get_order_status` and
reports the status) and one about `ORD-9999`, which does not exist (the tool returns
`found: false` and the model says so). Each step is marked `[MCP]` or `[native]`.

`scoutbot.mcp_client.MCPToolProvider` is what the loop talks to:

- `tool_schemas()` translates MCP tools (`name`, `description`, `inputSchema`) into Anthropic
  tools (`name`, `description`, `input_schema`). The tool list is fetched once and cached.
- `has_tool(name)` and `call(name, args)`: the loop's dispatcher checks the provider first,
  then the native tools. A result's JSON text is parsed into a dict; an error from the tool or
  a failed connection comes back as `{"error": ...}`.
- The MCP client is async and the loop is sync: each operation runs with `asyncio.run`
  (connect, list or call, close). A production client would keep one pooled session instead.
- Three constructors, one class: `stdio_provider(command, args)` (subprocess),
  `http_provider(url)` (running server) and `in_memory_provider(server)` (tests).

```python
import sys
from scoutbot import run_agent_loop
from scoutbot.mcp_client import stdio_provider

mcp = stdio_provider(sys.executable, ["order_status_server.py"])
result = run_agent_loop("Where is order ORD-1001?", customer_id="1001", mcp=mcp)
```

Without `mcp`, `run_agent_loop` sends the same tools as before, and an MCP tool name is an
unknown tool.

### 8. Hooks: a guarded refund and an audit trail

`issue_refund` is ScoutBot's first tool with a real-world effect: it moves money. The tool
and its guard have separate jobs:

- **`issue_refund`** (`tools/refund.py`) owns the effect and its idempotency. It records
  `refund_key(customer_id, amount)` in a `Ledger` (`ledger.py`, DuckDB) and a repeat call is a
  no-op that reports `skipped`. It checks no policy, so on its own it is not safe to offer.
- **`refund_guard`** (`hooks.py`) is a pre-hook that owns policy and approval. It ignores every
  other tool. For a refund it reads the customer record, applies the refund table in
  `policy.py` (repeat refunder or EUR 500+ → billing manager, EUR 50+ → support lead) and,
  when a human is needed, calls `approve_fn(reason)`. No approval → the call is blocked with
  `{"blocked": true, "reason": ...}` and the tool never runs. Unknown customers are blocked.
- **`audit_hook`** is a post-hook that appends `{tool, args, observation}` for every call,
  blocked ones included. It only records.
- **`run_hooked(name, args, execute, hooks)`** runs the pre-hooks (the first dict vetoes),
  then the tool, then every post-hook with the final observation.

```bash
uv run python run_hooks.py   # offline, no API key
```

It shows four cases: a small refund that runs untouched, a large refund blocked by the
approver, the same refund approved and paid, and that refund issued again and skipped by the
ledger; then the audit trail and the ledger.

```python
from scoutbot import Hooks, Ledger, audit_hook, look_up_customer, refund_guard, run_agent_loop

trail = []
hooks = Hooks(pre=[refund_guard(look_up_customer, approve_fn=lambda reason: False)],
              post=[audit_hook(trail)])
result = run_agent_loop("Please refund my EUR 900 order", customer_id="1001",
                        hooks=hooks, ledger=Ledger.at("ledger.duckdb"))
```

`issue_refund` is offered only when a `ledger` is passed. Hooks wrap native and MCP tools
alike; server tools (`web_fetch`, `code_execution`) run at Anthropic and cannot be hooked.

### 9. A research subagent

`ResearchSubagent` (`subagent.py`) answers one policy question and returns a
`ResearchResult` (Pydantic: `answer`, `sources`, `confidence` in 0..1). The parent depends on
that shape, never on the steps. The knowledge base and the synthesis step are injected; the
default synthesis is offline. Output that does not validate raises `SubagentContractError`;
inside the loop it becomes an `{"error": ...}` observation, so an off-contract result never
reaches the model.

```bash
uv run python run_subagent.py   # no API key; uses knowledge.duckdb
```

Pass `subagent=ResearchSubagent(kb)` to `run_agent_loop` to offer the `research_policy` tool.

### 10. Type-safe triage with Pydantic AI

`typed_agent.py` produces the same `TicketTriage` as `classifier.triage`, without the
hand-written plumbing: `Agent(output_type=TicketTriage, retries=1)` derives the schema,
makes the model produce it, validates it and retries once.

- **No bound model at import**, so `import scoutbot` needs no API key. The real model is
  built by `anthropic_model()` at call time; `typed_triage(text, model=...)` accepts a fake.
- **Output validators** check what the type cannot: `suggested_owner` must be one team handle
  (`billing-team`, not a sentence), and a billing ticket may not go to `technical-team`.
  A violation raises `ModelRetry`, which re-prompts the model within the same retry budget.

```bash
uv run python run_typed.py   # real API calls: triage every sample ticket
```

## Observability

The ticket workflow (`run_graph.py`, `resume_demo.py`) is traced with
[OpenTelemetry](https://opentelemetry.io/) via
[TraceVerde](https://github.com/Mandark-droid/genai_otel_instrument) (`genai-otel-instrument`).
All setup lives in `src/scoutbot/observability.py`; nodes contain no `print()` or logging.

One ticket run is one trace:

```
scoutbot.ticket_run                    ticket, run mode, user, host, status, total tokens + cost
└─ langgraph.graph.stream              (TraceVerde)
   ├─ scoutbot.node.look_up_customer   ids, state update
   ├─ scoutbot.node.triage_ticket      triage result
   │  └─ anthropic.messages.create     model, tokens, cost (TraceVerde)
   └─ scoutbot.node.escalate_ticket    status ERROR + event while paused on interrupt()
```

- `@traced_node` wraps every node: timing, ticket/customer ids, the state update. A pause on
  `interrupt()` is recorded as an error so paused runs stand out. Only the payload keys and the
  question are recorded, never the ticket text or the customer record.
- `traced_ticket_run` opens the root span and writes `trace_id`, run mode, user, host and pid
  into the metadata of every checkpoint the run creates, so `resume_demo.py history` links
  each checkpoint to its trace.

### Local Jaeger

```bash
docker compose up -d                 # Jaeger v2: OTLP on 4318, UI on 16686
uv run python run_graph.py           # with OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
```

Open http://127.0.0.1:16686, choose service `scoutbot`, and search, for example, by tag
`scoutbot.ticket_id=T-1001` or `error=true`. Traces are stored with Badger in the
`jaeger-data` Docker volume (kept for 7 days), so they survive `docker compose down`;
`docker compose down -v` deletes them. Ports are bound to `127.0.0.1` only.

### Read traces from code

```bash
uv run python read_traces.py                  # runs and span timings, last 24 hours
uv run python read_traces.py --ticket T-2001  # one ticket's runs only
```

`read_traces.py` queries Jaeger's API v3 and prints one line per run (status, duration, model
calls, tokens, cost, trace id) and a timing benchmark per node and model call.

## Sample data

| File | Contents |
|---|---|
| `mock_customers.json` | Three customers standing in for a real database: `1001` (pro, 2 recent refunds), `1002` (free, 12-day-old account), `1003` (pro, long-time customer). |
| `mock_orders.json` | Four orders served by `order_status_server.py`: `ORD-1001` (shipped), `ORD-1002` (delivered), `ORD-2001` (processing), `ORD-3001` (cancelled). |
| `sample_tickets.json` | Five tickets: `T-1001` duplicate charge, `T-1002` stuck CSV export, `T-1003` email change, `T-2001` duplicate charge with a Stripe outage check, `T-2002` error count from today's app log. |
| `sample_app.log` | App log attached to `T-2002`. |
| `knowledge_base/` | Five policy documents (accounts, billing, refunds, shipping, warranty) indexed by `run_retrieve.py` and `run_graph.py`. |

To try your own tickets, add entries with `id`, `customer_id` and `text` to
`sample_tickets.json`, or call the library functions directly.

## Tests

```bash
uv run pytest
```

All tests run offline, with no API key and no network. `tests/conftest.py` replaces the
Anthropic SDK boundary (`scoutbot.llm.get_client`) with a mock (the `messages_create`
fixture) and fails any test that would reach the real API. `tests/fakes.py` builds fake
response blocks.

The retrieval tests (`tests/test_knowledge.py`) use a hand-written keyword embedder instead of
a model. Exactly one test uses the real fastembed model; it is skipped unless you opt in:

```bash
SCOUTBOT_REAL_EMBEDDINGS=1 uv run pytest tests/test_knowledge.py
```

`tests/test_duckdb_store.py` covers the DuckDB store (ranking, incremental re-indexing, model
check) and `tests/test_graph_knowledge.py` the graph with a fake knowledge base.

The MCP tests use the in-memory transport (`in_memory_provider`), so no subprocess or network
is involved: `tests/test_mcp_client.py` covers schema translation, results, not-found as data,
a raising tool and a dead connection as `{"error": ...}`; `tests/test_loop_mcp.py` covers the
loop offering MCP tools, dispatching them to the provider, and treating them as unknown
without one.

`tests/test_hooks.py` covers `run_hooked`, `refund_guard`, `audit_hook`, refund idempotency
with an in-memory ledger, and the loop blocking a refund. `tests/test_subagent.py` covers the
subagent contract and the `research_policy` wiring. `tests/test_typed_agent.py` drives the
Pydantic AI agent only with `TestModel` / `FunctionModel` and sets
`pydantic_ai.models.ALLOW_MODEL_REQUESTS = False`, so a real model request raises.

## Project structure

```
├── main.py                # demo: ReAct agent loop + telemetry summary
├── run_graph.py           # demo: stream the workflow over all sample tickets
├── resume_demo.py         # demo: pause/resume across processes (SQLite) + checkpoint history
├── run_agentic.py         # demo: retrieval loop, one line per pass (reword-then-hit, bounded give-up)
├── run_rag.py             # demo: grounded, cited replies (and a decline) through the graph
├── run_retrieve.py        # demo: index knowledge_base/ into SQLite and retrieve passages
├── compare_chunking.py    # experiment: chunk size/overlap vs. retrieval quality (DuckDB)
├── explore_duckdb.py      # experiment: DuckDB vector types, HNSW, BM25, hybrid search
├── read_traces.py         # report: runs and span timings read back from Jaeger
├── order_status_server.py # separate MCP server: get_order_status over stdio or HTTP
├── run_mcp.py             # demo: the agent loop calling the MCP tool (stdio subprocess)
├── run_mcp_http.py        # demo: the same over HTTP, plus a --check availability test
├── run_hooks.py           # demo: guarded, idempotent refunds + audit trail (offline)
├── run_subagent.py        # demo: research subagent returning ResearchResults (offline)
├── run_typed.py           # demo: Pydantic AI triage over the sample tickets
├── mock_orders.json       # orders served by the MCP server
├── docs/use_cases.md      # use case diagram (Mermaid)
├── docker-compose.yml     # local Jaeger v2 (OTLP in, web UI out)
├── jaeger/config.yaml     # Jaeger config: Badger on-disk storage in a Docker volume
├── knowledge_base/        # policy documents for retrieval
├── src/scoutbot/
│   ├── config.py          # model name (read lazily from ANTHROPIC_MODEL), token budget, data paths
│   ├── llm.py             # get_client(): the single Anthropic SDK boundary
│   ├── data.py            # load_customers / load_tickets / find_ticket
│   ├── schema.py          # TicketTriage, Category, Priority
│   ├── classifier.py      # triage(): one forced tool call, retry once, then TriageError
│   ├── telemetry.py       # JSONL step logger: log_step / read_log
│   ├── observability.py   # OpenTelemetry setup, @traced_node, traced_ticket_run, token totals
│   ├── trace_reader.py    # fetch and summarize traces from Jaeger's API v3
│   ├── knowledge.py       # retrieval: chunking, cosine, embedder factory, SQLite vector store
│   ├── duckdb_store.py    # DuckDB vector store with incremental indexing (used by the graph)
│   ├── mcp_client.py      # MCPToolProvider: MCP tools as Anthropic tools, stdio/HTTP/in-memory
│   ├── policy.py          # refund approval table (who must approve)
│   ├── ledger.py          # DuckDB ledger of side effects already performed
│   ├── hooks.py           # run_hooked, refund_guard (pre-hook), audit_hook (post-hook)
│   ├── subagent.py        # ResearchSubagent + ResearchResult contract
│   ├── typed_agent.py     # Pydantic AI triage agent with output validators
│   ├── tools/             # customer lookup, escalation, triage, refund, server tools
│   ├── agent/             # ReAct loop: models, prompts, dispatch, server results, loop
│   └── graph/             # LangGraph workflow: state, nodes, builder, checkpoint
└── tests/                 # offline pytest suite
```
