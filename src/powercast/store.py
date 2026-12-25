"""Local durable content-addressed metadata and atomic active-model pointers."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path


def canonical(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: dict) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Conflict(RuntimeError):
    pass


class Store:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(path, timeout=10)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS artifact (
                id TEXT PRIMARY KEY, body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS active (
                series TEXT PRIMARY KEY, artifact_id TEXT NOT NULL REFERENCES artifact(id),
                generation INTEGER NOT NULL
            );
        """)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def put(self, value: dict) -> str:
        key, body = digest(value), canonical(value)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO artifact VALUES (?, ?)", (key, body))
        return key

    def get(self, key: str) -> dict:
        row = self.db.execute("SELECT body FROM artifact WHERE id=?", (key,)).fetchone()
        if not row:
            raise KeyError(key)
        value = json.loads(row[0])
        if digest(value) != key:
            raise ValueError("artifact content hash mismatch")
        return value

    def active(self, series: dict) -> tuple[str | None, int]:
        row = self.db.execute("SELECT artifact_id,generation FROM active WHERE series=?",
                              (canonical(series),)).fetchone()
        return (row[0], row[1]) if row else (None, 0)

    def activate(self, series: dict, artifact_id: str, *, expected_generation: int,
                 allow_older: bool = False) -> int:
        """Compare-and-swap even on rollback, preventing stale concurrent publication."""
        item = self.get(artifact_id)
        if item.get("kind") != "training" or item.get("series") != series:
            raise ValueError("activation requires a training artifact for this series")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            previous, generation = self.active(series)
            if generation != expected_generation:
                raise Conflict(f"active generation changed: {generation}")
            if previous and not allow_older:
                from .contracts import parse
                if parse(item["cutoff"]) < parse(self.get(previous)["cutoff"]):
                    raise Conflict("older training cutoff requires explicit rollback")
            next_generation = generation + 1
            self.db.execute("INSERT INTO active VALUES (?, ?, ?) ON CONFLICT(series) "
                            "DO UPDATE SET artifact_id=excluded.artifact_id,generation=excluded.generation",
                            (canonical(series), artifact_id, next_generation))
            self.db.commit()
            return next_generation
        except BaseException:
            self.db.rollback()
            raise
