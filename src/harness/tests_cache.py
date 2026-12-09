"""Content-addressed test throttle.

The only sanctioned way to run tests. Keys on the exact inputs that can change a
result so that an unchanged re-run is refused instead of executed.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .config import TestPolicy
from .vcs import GitRepo

_SCHEMA = """
CREATE TABLE IF NOT EXISTS test_runs(
  key TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  exit_code INTEGER,
  log_path TEXT,
  started REAL,
  finished REAL
);
CREATE TABLE IF NOT EXISTS test_events(
  key TEXT, ts REAL, action TEXT
);
"""


@dataclass
class TestDecision:
    action: str  # run | cached_pass | cached_fail | throttled
    reason: str
    key: str
    log_path: str | None = None


class TestCache:
    __test__ = False  # not a pytest class

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)

    def input_digest(
        self,
        repo: GitRepo,
        paths: list[str],
        argv: list[str],
        env_keys: list[str],
        toolchain_id: str = "",
    ) -> str:
        h = hashlib.blake2b(digest_size=32)
        h.update(repo.tree_hash(paths).encode())
        h.update(json.dumps(argv).encode())
        h.update(
            json.dumps({k: os.environ.get(k) for k in env_keys}, sort_keys=True).encode()
        )
        h.update(toolchain_id.encode())
        return h.hexdigest()

    def decide(self, key: str, policy: TestPolicy, *, force: bool = False) -> TestDecision:
        if force:
            return TestDecision("run", "forced", key)
        row = self.conn.execute(
            "SELECT * FROM test_runs WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return TestDecision("run", "no prior result for these inputs", key)
        if row["status"] == "fail":
            return TestDecision("run", "last run for these inputs failed", key, row["log_path"])
        if policy.require_change:
            return TestDecision("cached_pass", "identical inputs already passed", key, row["log_path"])
        age = time.time() - (row["finished"] or 0)
        if age < policy.cooldown_s:
            return TestDecision("throttled", f"passed {age:.0f}s ago", key, row["log_path"])
        return TestDecision("run", "cooldown elapsed", key)

    def record(self, key: str, status: str, exit_code: int, log_path: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO test_runs(key,status,exit_code,log_path,started,finished)"
            " VALUES(?,?,?,?,?,?)",
            (key, status, exit_code, log_path, time.time(), time.time()),
        )
        self.conn.commit()

    def note(self, key: str, action: str) -> None:
        self.conn.execute(
            "INSERT INTO test_events(key, ts, action) VALUES(?,?,?)",
            (key, time.time(), action),
        )
        self.conn.commit()

    def runs_in_task(self, task_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM test_events WHERE action='run'"
        ).fetchone()
        return int(row["n"]) if row else 0
