# ScoutBot use cases

Who uses ScoutBot and what for, after Week 10 Day 1 (MCP). Arrows go from an actor to the use
case it starts, from a use case to the use cases it includes, and from a use case to the actor
it hands work to.

```mermaid
usecase-beta
actor User("Customer")
actor CService("Customer Service")
actor Maintainer("Maintainer")
actor Sys("ScoutBot")
actor Orders("Order Service (MCP server)")

A("submit ticket")
B("triage ticket")
C("look up customer")
D("route query")
K("retrieve knowledge (agentic RAG)")
M("recall customer memory")
E("draft cited reply")
O("check order status")
F("escalate to human")
G("approve / reject escalation")
R("auto-resolve ticket")
S("remember ticket")
H("store checkpoints")
I("collect telemetry and traces")

User --> A
A --> Sys
Sys --> B
B --> C
B --> D
D --> K
D --> M
Sys --> O
O --> Orders
E --> K
E --> M
B --> E
E --> F
E --> R
F --> G
G --> CService
R --> S
G --> S
E --> H
E --> I
I --> Maintainer
```

| Use case | Where it lives |
|---|---|
| triage ticket | `classifier.py`, `graph/nodes.py`, `triage_ticket` tool |
| look up customer | `tools/customer.py` |
| route query | `core.classify_query`, graph router |
| retrieve knowledge | `duckdb_store.py`, `knowledge.py`, retrieval loop in the graph |
| recall / remember customer memory | `memory.py` (DuckDB) |
| draft cited reply | `core.stream_reply` |
| check order status | `order_status_server.py` (separate process), reached through `mcp_client.py` |
| escalate / approve | `escalate_to_human` tool, `interrupt()` in the graph |
| store checkpoints | `graph/checkpoint.py` (SQLite) |
| telemetry and traces | `telemetry.py`, `observability.py`, Jaeger |
