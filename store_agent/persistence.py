"""Durable state in SQLite: one JSON document per run plus an append-only event log."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from store_agent.models import Run, RunStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, status TEXT NOT NULL, created_at TEXT NOT NULL, state TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL, seq INTEGER NOT NULL, ts TEXT NOT NULL, type TEXT NOT NULL,
    data TEXT NOT NULL, PRIMARY KEY (run_id, seq)
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _lock_database(path: str) -> sqlite3.Connection:
    """Held while the service lives. A second service on the same database would "recover" the
    first one's live runs, so it must fail to start instead."""
    lock = sqlite3.connect(f"{path}.lock", timeout=0, check_same_thread=False, isolation_level=None)
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError as exc:
        lock.close()
        raise RuntimeError(f"another agent service is already using {path}") from exc
    return lock


class RunStore:
    def __init__(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._process_lock = _lock_database(path)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.RLock()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
            self._process_lock.close()

    def create(self, run: Run) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?)",
                (run.id, run.status, run.created_at, run.model_dump_json()),
            )

    def save(self, run: Run) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET status = ?, state = ? WHERE id = ?",
                (run.status, run.model_dump_json(), run.id),
            )

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            row = self._conn.execute("SELECT state FROM runs WHERE id = ?", (run_id,)).fetchone()
        return Run.model_validate_json(row[0]) if row else None

    def update(self, run_id: str, change: Callable[[Run], None]) -> Run:
        """Read, modify and write one run atomically; ``change`` raising rolls everything back."""
        with self._lock, self._transaction():
            run = self.get(run_id)
            if run is None:
                raise KeyError(run_id)
            change(run)
            self.save(run)
            return run

    def ids(self) -> list[str]:
        with self._lock:
            return [row[0] for row in self._conn.execute("SELECT id FROM runs ORDER BY created_at")]

    def ids_with_status(self, *statuses: RunStatus) -> list[str]:
        marks = ", ".join("?" * len(statuses))
        query = f"SELECT id FROM runs WHERE status IN ({marks}) ORDER BY created_at"
        with self._lock:
            return [row[0] for row in self._conn.execute(query, statuses)]

    def log(self, run_id: str, type_: str, data: dict[str, Any]) -> None:
        with self._lock, self._transaction():
            query = "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id = ?"
            seq = self._conn.execute(query, (run_id,)).fetchone()[0]
            self._conn.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                (run_id, seq, now(), type_, json.dumps(data, default=str)),
            )

    def events(self, run_id: str) -> list[dict[str, Any]]:
        query = "SELECT seq, ts, type, data FROM events WHERE run_id = ? ORDER BY seq"
        with self._lock:
            rows = self._conn.execute(query, (run_id,)).fetchall()
        return [
            {"seq": seq, "ts": ts, "type": type_, "data": json.loads(data)}
            for seq, ts, type_, data in rows
        ]

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        # IMMEDIATE takes the write lock up front, so two processes cannot both read-then-write.
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")
