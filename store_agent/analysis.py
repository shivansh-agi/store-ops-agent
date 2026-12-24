"""Read-only SQL over a snapshot of the store, so the model never does arithmetic itself.

Guarantees (enforced by SQLite itself, not by inspecting the query text):
- only SELECT / recursive CTEs: the authorizer denies writes, DDL, PRAGMA and ATTACH
- one statement per call, caps on rows, on the size of a result, on strings and on LIKE
  patterns, and a time limit checked every 1,000 VM instructions (the string caps bound what one
  instruction can cost)

Not protected against:
- a query that hard-codes a value next to a table read, which then looks like any other cell.
  Every cited query is shown to the reviewer for that reason.
- memory or CPU spikes inside the limits. It runs in the agent process; hostile multi-tenant
  use would need a separate process with cgroup limits.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from store_agent.store import StoreReader
from store_api.models import Product

TABLES: dict[str, tuple[str, ...]] = {
    "products": (
        "id TEXT PRIMARY KEY",
        "name TEXT",
        "category TEXT",
        "price REAL",
        "unit_cost REAL",
        "stock INTEGER",
        "status TEXT",
        "supplier_max_restock INTEGER",
    ),
    "metrics": (
        "date TEXT",
        "product_id TEXT",
        "page_views INTEGER",
        "add_to_carts INTEGER",
        "orders INTEGER",
        "revenue REAL",
    ),
    "change_history": (
        "id TEXT",
        "timestamp TEXT",
        "product_id TEXT",
        "actor TEXT",
        "field TEXT",
        "old_value TEXT",
        "new_value TEXT",
        "note TEXT",
    ),
    "restock_orders": (
        "id TEXT",
        "product_id TEXT",
        "quantity INTEGER",
        "unit_cost REAL",
        "total_cost REAL",
        "status TEXT",
        "created_at TEXT",
        "reason TEXT",
    ),
}

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_MAX_CELL_CHARS = 300
_MAX_RESULT_CHARS = 40_000  # rows and columns multiply; this bounds what reaches the model
_MAX_STORED_CHARS = 2_000  # store text is clipped on load so it cannot exceed SQLite's cap
_MAX_STRING_BYTES = 10_000
_MAX_PATTERN_BYTES = 100


class QueryError(Exception):
    """The query was rejected or failed; the message is safe to show the model."""


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool


class AnalysisDB:
    def __init__(
        self,
        tables: dict[str, Sequence[BaseModel]],
        *,
        timeout_s: float = 2.0,
        max_rows: int = 60,
    ) -> None:
        self._timeout_s = timeout_s
        self._max_rows = max_rows
        self.products: list[Product] = list(tables.get("products", ()))  # type: ignore[arg-type]
        # No statement cache: the authorizer only runs when a statement is prepared.
        conn = sqlite3.connect(
            ":memory:", isolation_level=None, check_same_thread=False, cached_statements=0
        )
        for name, columns in TABLES.items():
            conn.execute(f"CREATE TABLE {name} ({', '.join(columns)})")
            names = [column.split()[0] for column in columns]
            placeholders = ", ".join("?" * len(names))
            rows = [[_stored(getattr(item, col)) for col in names] for item in tables.get(name, ())]
            conn.executemany(f"INSERT INTO {name} VALUES ({placeholders})", rows)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_STRING_BYTES)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, _MAX_PATTERN_BYTES)
        conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 5_000)
        conn.set_authorizer(self._authorize)
        self._conn = conn
        self._tables_read = 0

    @classmethod
    def from_store(cls, store: StoreReader) -> AnalysisDB:
        return cls(
            {
                "products": store.products(),
                "metrics": store.metrics(),
                "change_history": store.change_history(),
                "restock_orders": store.restock_orders(),
            }
        )

    def date_range(self) -> tuple[str, str]:
        row = self._conn.execute("SELECT MIN(date), MAX(date) FROM metrics").fetchone()
        return row[0], row[1]

    def avg_daily_orders(self, product_id: str, days: int = 7) -> float:
        """Recent sales rate, used to tell the reviewer how many days of stock are left."""
        sql = (
            "SELECT SUM(orders) * 1.0 / ? FROM metrics WHERE product_id = ? "
            "AND date > date((SELECT MAX(date) FROM metrics), ?)"
        )
        row = self._conn.execute(sql, (days, product_id, f"-{days} day")).fetchone()
        return float(row[0] or 0.0)

    def query(self, sql: str) -> QueryResult:
        self._tables_read = 0
        deadline = time.monotonic() + self._timeout_s
        self._conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1_000)
        try:
            cursor = self._conn.execute(sql)
            rows = cursor.fetchmany(self._max_rows + 1)
        except (sqlite3.Error, ValueError) as exc:
            if time.monotonic() > deadline:
                raise QueryError(f"query exceeded the {self._timeout_s:g}s time limit") from exc
            hint = (
                " (only read-only SELECT queries are allowed)" if "authorized" in str(exc) else ""
            )
            raise QueryError(f"{exc}{hint}") from exc
        finally:
            self._conn.set_progress_handler(None, 0)
        if not self._tables_read:
            # Stops the plainest way to mint a citable figure ("SELECT 42 AS drop_pct"). It is
            # not proof against a hard-coded value in a query that also reads a table.
            raise QueryError("a query must read from one of the store tables")
        columns = [d[0] for d in cursor.description or []]
        if len(set(columns)) != len(columns):
            raise QueryError("give every column a distinct name with AS")
        kept = [[_clip(value) for value in row] for row in rows[: self._max_rows]]
        size = len(json.dumps([dict(zip(columns, row, strict=True)) for row in kept]))
        if size > _MAX_RESULT_CHARS:
            raise QueryError("the result is too large: select fewer columns or aggregate")
        return QueryResult(columns=columns, rows=kept, truncated=len(rows) > self._max_rows)

    def _authorize(self, action: int, table: str | None, function: str | None, *_: Any) -> int:
        if action not in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and function == "load_extension":
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and table in TABLES:
            self._tables_read += 1
        return sqlite3.SQLITE_OK


def schema_description() -> str:
    return "\n".join(f"- {name}({', '.join(cols)})" for name, cols in TABLES.items())


def _stored(value: Any) -> Any:
    return value[:_MAX_STORED_CHARS] if isinstance(value, str) else value


def _clip(value: Any) -> Any:
    if isinstance(value, bytes):
        return "<binary>"
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # JSON, and so the API, cannot carry an infinity
    if isinstance(value, str) and len(value) > _MAX_CELL_CHARS:
        return value[:_MAX_CELL_CHARS] + "...[clipped]"
    return value
