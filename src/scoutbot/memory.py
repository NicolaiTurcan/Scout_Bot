"""Per-customer memory on DuckDB: one short line per finished ticket, recalled as background.

Same embedder and cosine ranking as the knowledge base; two differences: every row is scoped
by ``customer_id`` (recall never reads another customer's rows) and writes are idempotent on
``(customer_id, ticket_id)``, so a resumed or replayed run never stores a duplicate.
"""
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

import duckdb
import numpy as np

from .knowledge import Embedder, cosine_scores

if TYPE_CHECKING:
    from typing_extensions import Self

#: Cosine floor for recall, deliberately below ``LOW_CONFIDENCE``: a weak retrieval would
#: ground a wrong fact, so it errs toward silence; a weak recall only adds background the
#: draft may ignore, so it errs toward remembering. bge-small: related past tickets score
#: 0.65+, unrelated ones peak at ~0.56.
MEMORY_RELEVANCE = 0.6

#: Memories recalled per ticket.
MEMORY_K = 3


class Memory(NamedTuple):
    """A recalled memory: the ticket it came from, its line, and its cosine score."""

    ticket_id: str
    text: str
    score: float


class MemoryBackend(Protocol):
    """What the graph needs from a memory store."""

    def write(self, customer_id: str, ticket_id: str, text: str) -> bool: ...

    def recall(
        self, customer_id: str, query: str, k: int = MEMORY_K, min_score: float = MEMORY_RELEVANCE
    ) -> list[Memory]: ...


def format_memories(memories: Iterable[Memory | dict]) -> str:
    """Render memories as ``- (ticket T-1) text`` background lines, never as ``[source]``.

    Args:
        memories: ``Memory`` objects or dicts with ``ticket_id`` and ``text`` keys.

    Returns:
        One line per memory joined by newlines; ``""`` when there are none.
    """
    lines = []
    for memory in memories:
        # State keeps memories as dicts (checkpointer-friendly); recall returns Memory.
        item = memory if isinstance(memory, dict) else memory._asdict()
        lines.append(f"- (ticket {item['ticket_id']}) {item['text']}")
    return "\n".join(lines)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    customer_id VARCHAR   NOT NULL,
    ticket_id   VARCHAR   NOT NULL,
    text        VARCHAR   NOT NULL,
    embedding   FLOAT[]   NOT NULL,
    ts          TIMESTAMP NOT NULL DEFAULT current_timestamp,
    PRIMARY KEY (customer_id, ticket_id)
)
"""


class MemoryStore:
    """Per-customer vector memory on DuckDB, ranked with :func:`knowledge.cosine_scores`."""

    def __init__(self, embedder: Embedder, path: str | Path = ":memory:") -> None:
        """Open or create the store.

        Args:
            embedder: Function that embeds memory lines and queries.
            path: DuckDB file, or ``":memory:"``.
        """
        self._embed = embedder
        self.path = str(path)
        self._conn = duckdb.connect(self.path)
        # Graph nodes run on worker threads; one DuckDB connection must not be shared at once.
        self._lock = threading.Lock()
        self._conn.execute(_SCHEMA)

    def __enter__(self) -> "Self":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __len__(self) -> int:
        """Return the number of stored memories (all customers)."""
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def close(self) -> None:
        """Close the DuckDB connection."""
        self._conn.close()

    def write(self, customer_id: str, ticket_id: str, text: str) -> bool:
        """Store one memory line, at most once per ``(customer_id, ticket_id)``.

        Args:
            customer_id: Customer the memory belongs to.
            ticket_id: Ticket it describes; the idempotency key.
            text: The memory line.

        Returns:
            ``True`` if written, ``False`` if this ticket was already remembered.
        """
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM memories WHERE customer_id = ? AND ticket_id = ?",
                [customer_id, ticket_id],
            ).fetchone()
            if exists:
                return False  # Checked before embedding: a replay costs no model call.
            vector = np.asarray(self._embed([text])[0], dtype=np.float32).tolist()
            self._conn.execute(
                "INSERT INTO memories (customer_id, ticket_id, text, embedding) "
                "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                [customer_id, ticket_id, text, vector],
            )
            return True

    def recall(
        self, customer_id: str, query: str, k: int = MEMORY_K, min_score: float = MEMORY_RELEVANCE
    ) -> list[Memory]:
        """Find this customer's memories closest in meaning to ``query``.

        Args:
            customer_id: Only this customer's rows are read.
            query: Text to compare against (usually the new ticket).
            k: Maximum number of memories.
            min_score: Memories scoring below this are dropped.

        Returns:
            Up to ``k`` memories, best first; ``[]`` for no history or nothing relevant.
        """
        if k <= 0:
            return []
        with self._lock:
            # The WHERE clause is the privacy boundary: never rank other customers' rows.
            rows = self._conn.execute(
                "SELECT ticket_id, text, embedding FROM memories WHERE customer_id = ? "
                "ORDER BY ts DESC, ticket_id",
                [customer_id],
            ).fetchall()
        if not rows:
            return []
        matrix = np.array([row[2] for row in rows], dtype=np.float32)
        scores = cosine_scores(matrix, self._embed([query])[0])
        top = np.argsort(-scores, kind="stable")[:k]  # Stable: ties keep newest first.
        return [
            Memory(rows[i][0], rows[i][1], float(scores[i])) for i in top if scores[i] >= min_score
        ]
