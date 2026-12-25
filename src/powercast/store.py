"""Local durable content-addressed metadata and atomic active-model pointers."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from .contracts import Series, iso, parse, utc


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
            CREATE TABLE IF NOT EXISTS blob (
                id TEXT PRIMARY KEY, payload BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS active (
                series TEXT PRIMARY KEY, artifact_id TEXT NOT NULL REFERENCES artifact(id),
                generation INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS activation_history (
                series TEXT NOT NULL, generation INTEGER NOT NULL, artifact_id TEXT NOT NULL REFERENCES artifact(id),
                previous_id TEXT, changed_at TEXT NOT NULL, rollback INTEGER NOT NULL,
                PRIMARY KEY(series,generation)
            );
            CREATE TABLE IF NOT EXISTS published (
                series TEXT PRIMARY KEY, artifact_id TEXT NOT NULL REFERENCES artifact(id),
                generation INTEGER NOT NULL, published_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS publication_history (
                series TEXT NOT NULL, generation INTEGER NOT NULL, artifact_id TEXT NOT NULL REFERENCES artifact(id),
                published_at TEXT NOT NULL, PRIMARY KEY(series,generation)
            );
        """)
        # Preserve the current pointer when opening a database from v0.1.
        # Historical generations not previously recorded cannot be reconstructed.
        with self.db:
            self.db.execute("""INSERT OR IGNORE INTO activation_history(series,generation,artifact_id,previous_id,changed_at,rollback)
                               SELECT series,generation,artifact_id,NULL,?,0 FROM active""",
                            (iso(datetime.now(timezone.utc)),))
            self.db.execute("""INSERT OR IGNORE INTO publication_history
                               SELECT series,generation,artifact_id,published_at FROM published""")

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

    def put_bytes(self, data: bytes) -> str:
        """Store explicitly encoded trusted model weights; never unpickle them."""
        if not isinstance(data, bytes) or len(data)>16*1024*1024:
            raise ValueError("blob must be bytes of at most 16 MiB")
        key=hashlib.sha256(data).hexdigest()
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO blob VALUES(?,?)",(key,sqlite3.Binary(data)))
        return key

    def get_bytes(self, key: str) -> bytes:
        row=self.db.execute("SELECT payload FROM blob WHERE id=?",(key,)).fetchone()
        if row is None:
            raise KeyError(key)
        data=bytes(row[0])
        if hashlib.sha256(data).hexdigest()!=key:
            raise ValueError("model blob hash mismatch")
        return data

    def active(self, series: dict) -> tuple[str | None, int]:
        row = self.db.execute("SELECT artifact_id,generation FROM active WHERE series=?",
                              (canonical(series),)).fetchone()
        return (row[0], row[1]) if row else (None, 0)

    def activate(self, series: dict, artifact_id: str, *, expected_generation: int,
                 allow_older: bool = False) -> int:
        """Compare-and-swap even on rollback, preventing stale concurrent publication."""
        if type(expected_generation) is not int or expected_generation < 0 or type(allow_older) is not bool:
            raise ValueError("invalid generation or rollback flag")
        item = self.get(artifact_id)
        if item.get("kind") != "training" or item.get("series") != series:
            raise ValueError("activation requires a training artifact for this series")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            previous, generation = self.active(series)
            if generation != expected_generation:
                raise Conflict(f"active generation changed: {generation}")
            if allow_older and not self.db.execute(
                    "SELECT 1 FROM activation_history WHERE series=? AND artifact_id=?",
                    (canonical(series), artifact_id)).fetchone():
                raise Conflict("rollback target was not previously active")
            if previous and not allow_older:
                from .contracts import parse
                if parse(item["cutoff"]) < parse(self.get(previous)["cutoff"]):
                    raise Conflict("older training cutoff requires explicit rollback")
            next_generation = generation + 1
            self.db.execute("INSERT INTO active VALUES (?, ?, ?) ON CONFLICT(series) "
                            "DO UPDATE SET artifact_id=excluded.artifact_id,generation=excluded.generation",
                            (canonical(series), artifact_id, next_generation))
            self.db.execute("INSERT INTO activation_history VALUES(?,?,?,?,?,?)",
                            (canonical(series),next_generation,artifact_id,previous,
                             iso(datetime.now(timezone.utc)),int(allow_older)))
            self.db.commit()
            return next_generation
        except BaseException:
            self.db.rollback()
            raise

    def publish(self, forecast_id: str, *, now: datetime) -> int:
        """Atomically reject out-of-order or superseded-model forecasts.

        An explicit forecast with no active generation cannot be published. Older
        results remain inspectable. A retry of the current artifact is idempotent.
        """
        artifact = self.get(forecast_id)
        if artifact.get("kind") != "forecast":
            raise ValueError("publication requires a forecast artifact")
        series = artifact["request"]["series"]
        origin = parse(artifact["request"]["as_of"])
        now = utc(now)
        if origin > now:
            raise ValueError("cannot publish future-origin forecast")
        if parse(artifact["request"]["targets"][-1]) + Series.from_dict(series).step <= now:
            raise ValueError("forecast target grid is already past")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            active_id, active_generation = self.active(series)
            if (artifact["training"], artifact["active_generation"]) != (active_id, active_generation):
                raise Conflict("forecast model generation is not active")
            row = self.db.execute("SELECT artifact_id,generation FROM published WHERE series=?",
                                  (canonical(series),)).fetchone()
            if row:
                previous_id, previous_generation = row
                if previous_id == forecast_id:
                    self.db.commit()
                    return previous_generation
                previous = self.get(previous_id)
                previous_origin = parse(previous["request"]["as_of"])
                if origin < previous_origin or (
                        origin == previous_origin and
                        active_generation <= previous["active_generation"]):
                    raise Conflict("non-increasing forecast publication")
                publication_generation = previous_generation + 1
            else:
                publication_generation = 1
            self.db.execute("INSERT INTO published VALUES (?, ?, ?, ?) ON CONFLICT(series) "
                            "DO UPDATE SET artifact_id=excluded.artifact_id,generation=excluded.generation,"
                            "published_at=excluded.published_at",
                            (canonical(series), forecast_id, publication_generation, iso(now)))
            self.db.execute("INSERT INTO publication_history VALUES(?,?,?,?)",
                            (canonical(series),publication_generation,forecast_id,iso(now)))
            self.db.commit()
            return publication_generation
        except BaseException:
            self.db.rollback()
            raise

    def latest(self, series: dict, *, now: datetime, max_age_seconds: int) -> dict | None:
        """Return a pinned publication with explicit freshness and generation status."""
        if type(max_age_seconds) is not int or max_age_seconds < 0:
            raise ValueError("nonnegative integer max age required")
        now = utc(now)
        # Read pointer, artifact and active generation in one SQLite snapshot.
        self.db.execute("BEGIN")
        try:
            row = self.db.execute("SELECT artifact_id,generation,published_at FROM published WHERE series=?",
                                  (canonical(series),)).fetchone()
            if row is None:
                return None
            artifact_id, generation, published_at = row
            artifact = self.get(artifact_id)
            active_id, active_generation = self.active(series)
            age = (now - parse(artifact["request"]["as_of"])).total_seconds()
            expired = parse(artifact["request"]["targets"][-1]) + Series.from_dict(series).step <= now
            stale_model = (artifact["training"], artifact["active_generation"]) != (active_id, active_generation)
            return dict(artifact_id=artifact_id, publication_generation=generation, published_at=published_at,
                        age_seconds=age, expired_grid=expired, superseded_model=stale_model,
                        stale=age < 0 or age > max_age_seconds or expired or stale_model,
                        forecast=artifact)
        finally:
            self.db.rollback()

    def history(self, series: dict) -> dict:
        def rows(query):
            cur=self.db.execute(query,(canonical(series),))
            return [dict(zip((c[0] for c in cur.description),row)) for row in cur.fetchall()]
        return {"activations": rows("SELECT generation,artifact_id,previous_id,changed_at,rollback "
                                    "FROM activation_history WHERE series=? ORDER BY generation"),
                "publications": rows("SELECT generation,artifact_id,published_at "
                                     "FROM publication_history WHERE series=? ORDER BY generation")}
