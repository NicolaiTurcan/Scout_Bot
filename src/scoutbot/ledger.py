"""Side-effect ledger on DuckDB: a durable record of actions that already happened.

An irreversible action (a refund, an email) must happen at most once per logical action, even
when the code that performs it runs again (a retry, a resumed node, the model calling the same
tool twice). The record of "already done" therefore lives outside the run, keyed by a stable,
caller-derived key, and the database's primary key refuses a duplicate.

Order inside a side-effecting function: check, act, record immediately. A crash between the
act and the record can still repeat the action, so this gives at-least-once plus deduplication,
not exactly-once. Ported from the course's Week 8 ``notify.Ledger`` onto the project's DuckDB.
"""
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

if TYPE_CHECKING:
    from typing_extensions import Self

_SCHEMA = """
CREATE TABLE IF NOT EXISTS side_effects (
    key        VARCHAR   PRIMARY KEY,
    detail     VARCHAR   NOT NULL DEFAULT '',
    created_at TIMESTAMP NOT NULL DEFAULT current_timestamp
)
"""


class Ledger:
    """Keys of side effects already performed, on DuckDB."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        """Open or create a ledger.

        Args:
            path: DuckDB file, or ``":memory:"`` for a ledger that lives as long as the process.
        """
        self.path = str(path)
        self._conn = duckdb.connect(self.path)
        # The loop and graph nodes may run on worker threads; serialise connection access.
        self._lock = threading.Lock()
        self._conn.execute(_SCHEMA)

    @classmethod
    def in_memory(cls) -> "Self":
        """Return a process-lifetime ledger, for tests and demos."""
        return cls(":memory:")

    @classmethod
    def at(cls, path: str | Path) -> "Self":
        """Return a durable ledger stored in the DuckDB file at ``path``."""
        return cls(path)

    def __enter__(self) -> "Self":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        """Close the DuckDB connection."""
        self._conn.close()

    def already_done(self, key: str) -> bool:
        """Return whether a side effect with this key was recorded."""
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM side_effects WHERE key = ?", [key]).fetchone()
        return row is not None

    def record(self, key: str, detail: str = "") -> None:
        """Record a side effect; recording the same key again is a no-op.

        Args:
            key: Idempotency key of the action.
            detail: Human-readable note for the audit view.
        """
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO side_effects (key, detail) VALUES (?, ?)", [key, detail]
            )

    def entries(self) -> list[tuple[str, str]]:
        """Return every ``(key, detail)`` recorded, oldest first."""
        with self._lock:
            return self._conn.execute(
                "SELECT key, detail FROM side_effects ORDER BY created_at, key"
            ).fetchall()
