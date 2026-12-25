"""Durable jobs, immutable dataset inputs, bounded retries and fenced leases.

Workers execute trusted recipes; publication and promotion are separate operations.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import sqlite3
import uuid

from .contracts import ForecastRequest, Series, iso, utc, parse, number
from .datasets import source_from_dataset
from .runtime import Runtime, Fold
from .store import Store, Conflict, canonical

OPS = {"train", "forecast", "evaluate", "backtest", "retrain"}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def request_from_dict(raw: dict) -> ForecastRequest:
    return ForecastRequest(Series.from_dict(raw["series"]), parse(raw["as_of"]),
                           tuple(parse(t) for t in raw["targets"]), tuple(raw.get("quantiles", (0.5,))))


def folds_from_dict(raw: list) -> tuple[Fold, ...]:
    return tuple(Fold(request_from_dict(f["request"]), parse(f["truth_as_of"])) for f in raw)


def _validate(spec: dict) -> None:
    if not isinstance(spec, dict) or spec.get("operation") not in OPS:
        raise ValueError("unknown operation")
    op = spec["operation"]
    common = {"operation", "dataset_id"}
    required = {
        "train": {"series", "cutoff", "name", "version"},
        "forecast": {"request"},
        "evaluate": {"forecast_id", "truth_as_of"},
        "backtest": {"series", "folds", "name", "version"},
        "retrain": {"series", "cutoff", "folds", "name", "version"},
    }[op] | common
    optional = {"minimum_improvement"} if op == "retrain" else ({"training_id"} if op == "forecast" else set())
    if not required <= set(spec) or set(spec) - required - optional:
        raise ValueError("unexpected or missing job fields")
    if not isinstance(spec["dataset_id"], str):
        raise ValueError("dataset ID required")
    if "series" in spec:
        Series.from_dict(spec["series"])
    if "request" in spec:
        request_from_dict(spec["request"])
    if "cutoff" in spec:
        parse(spec["cutoff"])
    if "truth_as_of" in spec:
        parse(spec["truth_as_of"])
    if "folds" in spec:
        if not isinstance(spec["folds"], list) or not 1 <= len(spec["folds"]) <= 1000:
            raise ValueError("1 to 1000 folds required")
        folds_from_dict(spec["folds"])
    if "minimum_improvement" in spec and not 0 <= number(spec["minimum_improvement"]) <= 1:
        raise ValueError("invalid improvement requirement")
    for field in ("name", "version", "forecast_id", "training_id"):
        if field in spec and (not isinstance(spec[field], str) or not spec[field]):
            raise ValueError(f"invalid {field}")


@dataclass(frozen=True)
class Lease:
    job_id: str
    token: str
    spec: dict
    attempt: int


class RetryableError(RuntimeError):
    """An adapter may explicitly declare a transient failure."""


class JobQueue:
    def __init__(self, store: Store):
        self.store = store
        self.db = store.db
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS job (
            id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL, request TEXT NOT NULL,
            spec TEXT NOT NULL, state TEXT NOT NULL, attempt INTEGER NOT NULL,
            max_attempts INTEGER NOT NULL, next_attempt TEXT NOT NULL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, lease_token TEXT, lease_until TEXT,
            result_id TEXT REFERENCES artifact(id), error TEXT
          );
          CREATE INDEX IF NOT EXISTS job_claim ON job(state, next_attempt, created_at);
          CREATE TABLE IF NOT EXISTS job_event(
            event_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL REFERENCES job(id),
            at TEXT NOT NULL, state TEXT NOT NULL, attempt INTEGER NOT NULL, detail TEXT
          );
        """)

    def _event(self, job_id: str, stamp: str, state: str, attempt: int, detail: str | None = None):
        self.db.execute("INSERT INTO job_event(job_id,at,state,attempt,detail) VALUES(?,?,?,?,?)",
                        (job_id, stamp, state, attempt, detail))

    def events(self, job_id: str) -> list[dict]:
        self.get(job_id)
        cur = self.db.execute("SELECT at,state,attempt,detail FROM job_event WHERE job_id=? ORDER BY event_id",
                              (job_id,))
        return [dict(zip((c[0] for c in cur.description), row)) for row in cur.fetchall()]

    def submit(self, spec: dict, key: str, *, max_attempts: int = 3,
               now: datetime | None = None) -> str:
        _validate(spec)
        if not isinstance(key, str) or not 1 <= len(key) <= 200:
            raise ValueError("idempotency key required (max 200 characters)")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be 1..10")
        timestamp = iso(now or now_utc())
        raw = canonical({"job": spec, "max_attempts": max_attempts})
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT id, request FROM job WHERE request_key=?", (key,)).fetchone()
            if row is not None:
                if row[1] != raw:
                    raise Conflict("idempotency key already used for a different request")
                self.db.commit()
                return row[0]
            data = self.store.get(spec["dataset_id"])
            if data.get("kind") != "dataset" or data.get("schema") != 1:
                raise ValueError("job requires immutable dataset artifact")
            pinned = dict(spec)
            op = spec["operation"]
            if op == "forecast" and "training_id" not in spec:
                series = request_from_dict(spec["request"]).series
                training, generation = self.store.active(series.to_dict())
                if training is None:
                    raise ValueError("no active model for series")
                pinned.update(training_id=training, pinned_generation=generation)
            elif op == "retrain":
                series = Series.from_dict(spec["series"])
                training, generation = self.store.active(series.to_dict())
                if training is None:
                    raise ValueError("no active model for series")
                pinned.update(pinned_training=training, pinned_generation=generation)
            job_id = uuid.uuid4().hex
            self.db.execute("""INSERT INTO job
                (id,request_key,request,spec,state,attempt,max_attempts,next_attempt,created_at,updated_at)
                VALUES(?,?,?,?, 'queued',0,?,?,?,?)""",
                (job_id, key, raw, canonical(pinned), max_attempts, timestamp, timestamp, timestamp))
            self._event(job_id, timestamp, "queued", 0)
            self.db.commit()
            return job_id
        except BaseException:
            self.db.rollback()
            raise

    def get(self, job_id: str) -> dict:
        cur = self.db.execute("SELECT id,state,attempt,max_attempts,created_at,updated_at,result_id,error,spec "
                              "FROM job WHERE id=?", (job_id,))
        row = cur.fetchone()
        if row is None:
            raise KeyError(job_id)
        item = dict(zip((x[0] for x in cur.description), row))
        item["spec"] = json.loads(item["spec"])
        return item

    def cancel(self, job_id: str, *, now: datetime | None = None) -> dict:
        stamp=iso(now or now_utc())
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row=self.get(job_id)
            if row["state"]=="cancelled":
                self.db.commit()
                return row
            if row["state"] not in {"queued","running"}:
                raise Conflict("only queued or running jobs may be cancelled")
            self.db.execute("""UPDATE job SET state='cancelled',updated_at=?,lease_token=NULL,
                               lease_until=NULL,error=NULL WHERE id=?""",(stamp,job_id))
            self._event(job_id,stamp,"cancelled",row["attempt"])
            self.db.commit()
            return self.get(job_id)
        except BaseException:
            self.db.rollback()
            raise

    def counts(self) -> dict:
        return dict(self.db.execute("SELECT state,COUNT(*) FROM job GROUP BY state").fetchall())

    def claim(self, *, lease_seconds: int = 300, now: datetime | None = None) -> Lease | None:
        if type(lease_seconds) is not int or lease_seconds < 1:
            raise ValueError("positive lease required")
        current = utc(now or now_utc())
        stamp, expiry = iso(current), iso(current + timedelta(seconds=lease_seconds))
        self.db.execute("BEGIN IMMEDIATE")
        try:
            # Limit expired jobs even if no worker successfully reported an error.
            exhausted = self.db.execute("SELECT id,attempt FROM job WHERE state='running' AND lease_until<=? AND attempt>=max_attempts", (stamp,)).fetchall()
            self.db.execute("""UPDATE job SET state='failed',error='attempts exhausted after lease expiry',
                               updated_at=?,lease_token=NULL,lease_until=NULL
                               WHERE state='running' AND lease_until<=? AND attempt>=max_attempts""", (stamp, stamp))
            for jid, tries in exhausted:
                self._event(jid, stamp, "failed", tries, "lease expired")
            row = self.db.execute("""SELECT id,spec,attempt FROM job
                 WHERE attempt<max_attempts AND
                 ((state='queued' AND next_attempt<=?) OR (state='running' AND lease_until<=?))
                 ORDER BY created_at,id LIMIT 1""", (stamp, stamp)).fetchone()
            if not row:
                self.db.commit()
                return None
            job_id, body, attempt = row
            token = uuid.uuid4().hex
            self.db.execute("""UPDATE job SET state='running',attempt=?,lease_token=?,lease_until=?,
                               updated_at=?,error=NULL WHERE id=?""", (attempt+1, token, expiry, stamp, job_id))
            self._event(job_id, stamp, "running", attempt+1)
            self.db.commit()
            return Lease(job_id, token, json.loads(body), attempt+1)
        except BaseException:
            self.db.rollback()
            raise

    def renew(self, lease: Lease, *, lease_seconds: int, now: datetime | None = None) -> None:
        if type(lease_seconds) is not int or lease_seconds < 1:
            raise ValueError("positive lease required")
        current = utc(now or now_utc())
        with self.db:
            change = self.db.execute("""UPDATE job SET lease_until=?,updated_at=?
                WHERE id=? AND state='running' AND lease_token=? AND lease_until>?""",
                (iso(current+timedelta(seconds=lease_seconds)), iso(current),
                 lease.job_id, lease.token, iso(current)))
            if change.rowcount != 1:
                raise Conflict("expired or superseded worker lease")

    def complete(self, lease: Lease, result_id: str, *, now: datetime | None = None) -> None:
        self.store.get(result_id)
        stamp = iso(now or now_utc())
        with self.db:
            change = self.db.execute("""UPDATE job SET state='succeeded',result_id=?,updated_at=?,
                lease_token=NULL,lease_until=NULL,error=NULL
                WHERE id=? AND state='running' AND lease_token=? AND lease_until>?""",
                (result_id, stamp, lease.job_id, lease.token, stamp))
            if change.rowcount != 1:
                raise Conflict("expired or superseded worker lease")
            self._event(lease.job_id, stamp, "succeeded", lease.attempt)

    def fail(self, lease: Lease, message: str, *, retryable: bool, now: datetime | None = None) -> None:
        current = utc(now or now_utc())
        stamp = iso(current)
        delay = min(300, 2 ** lease.attempt)
        with self.db:
            change = self.db.execute("""UPDATE job SET
                state=CASE WHEN ? AND attempt<max_attempts THEN 'queued' ELSE 'failed' END,
                error=?,next_attempt=?,updated_at=?,lease_token=NULL,lease_until=NULL
                WHERE id=? AND state='running' AND lease_token=? AND lease_until>?""",
                (bool(retryable), message[:1000], iso(current+timedelta(seconds=delay)), stamp,
                 lease.job_id, lease.token, stamp))
            if change.rowcount != 1:
                raise Conflict("expired or superseded worker lease")
            self._event(lease.job_id, stamp, self.get(lease.job_id)["state"], lease.attempt, message[:1000])


def execute(store: Store, models, spec: dict) -> str:
    runtime = Runtime(store, source_from_dataset(store, spec["dataset_id"]), models)
    op = spec["operation"]
    if op == "forecast":
        return runtime.forecast(request_from_dict(spec["request"]), training_id=spec.get("training_id"),
                                pinned_generation=spec.get("pinned_generation"))
    if op == "evaluate":
        return runtime.evaluate(spec["forecast_id"], parse(spec["truth_as_of"]))
    series = Series.from_dict(spec["series"])
    name, version = spec["name"], spec["version"]
    if op == "train":
        return runtime.train(series, parse(spec["cutoff"]), name, version)
    folds = folds_from_dict(spec["folds"])
    if op == "backtest":
        return runtime.backtest(series, folds, name, version)
    if op == "retrain":
        return runtime.retrain(series, parse(spec["cutoff"]), name, version, folds,
                               minimum_improvement=spec.get("minimum_improvement", 0.0),
                               pinned_training=spec["pinned_training"],
                               pinned_generation=spec["pinned_generation"])
    raise ValueError("unknown operation")


def process(queue: JobQueue, lease: Lease, models) -> None:
    try:
        result = execute(queue.store, models, lease.spec)
    except RetryableError as e:
        queue.fail(lease, str(e), retryable=True)
    except sqlite3.OperationalError as e:
        queue.fail(lease, str(e), retryable="locked" in str(e).lower())
    except Exception as e:
        # Do not leak filesystem paths or input content through the job API.
        if isinstance(e, (ValueError, KeyError, Conflict)):
            queue.fail(lease, f"{type(e).__name__}: {e}", retryable=False)
        else:
            queue.fail(lease, type(e).__name__, retryable=False)
    else:
        queue.complete(lease, result)
