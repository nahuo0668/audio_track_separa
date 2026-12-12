"""SQLite backed job store (thread safe, tiny dependency-free persistence)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import get_settings

__all__ = ["JobStore", "get_store", "new_job_id"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    created     REAL NOT NULL,
    updated     REAL NOT NULL,
    status      TEXT NOT NULL,        -- queued | running | done | failed | cancelled
    stage       TEXT DEFAULT '',
    progress    REAL DEFAULT 0,
    input_name  TEXT DEFAULT '',
    input_path  TEXT DEFAULT '',
    output_dir  TEXT DEFAULT '',
    engine      TEXT DEFAULT '',
    model       TEXT DEFAULT '',
    duration    REAL DEFAULT 0,
    params      TEXT DEFAULT '{}',
    result      TEXT DEFAULT '{}',
    error       TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created DESC);
"""


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


class JobStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self._path = Path(db_path or settings.db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:
                pass
            self._conn.commit()

    # ------------------------------------------------------------------ #
    def create(self, input_path: str, input_name: str, output_dir: str, params: Dict,
               job_id: Optional[str] = None) -> str:
        job_id = job_id or new_job_id()
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO jobs (id, created, updated, status, stage, progress,"
                " input_name, input_path, output_dir, params)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (job_id, now, now, "queued", "排队中", 0.0,
                 input_name, input_path, output_dir, json.dumps(params, ensure_ascii=False)),
            )
            self._conn.commit()
        return job_id

    def update(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated"] = time.time()
        for key in ("params", "result"):
            if key in fields and not isinstance(fields[key], str):
                fields[key] = json.dumps(fields[key], ensure_ascii=False)
        cols = ", ".join(f"{k}=?" for k in fields)
        values = list(fields.values()) + [job_id]
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {cols} WHERE id=?", values)
            self._conn.commit()

    def get(self, job_id: str) -> Optional[Dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list(self, limit: int = 50) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            self._conn.commit()

    def reset_interrupted(self) -> int:
        """Mark jobs left in ``running`` (e.g. after a crash) as failed."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET status='failed', error='服务重启，任务中断', stage='中断', updated=?"
                " WHERE status IN ('running')",
                (time.time(),),
            )
            self._conn.commit()
            return cur.rowcount

    # ------------------------------------------------------------------ #
    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict:
        data = dict(row)
        for key in ("params", "result"):
            try:
                data[key] = json.loads(data.get(key) or "{}")
            except Exception:
                data[key] = {}
        return data


_STORE: Optional[JobStore] = None
_STORE_LOCK = threading.Lock()


def get_store() -> JobStore:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = JobStore()
        return _STORE
