"""Local JSON service API. Uses only the standard library.

The boundary is deliberately loopback-only, with an optional explicit dev mode.
A production reverse proxy, authorization policy and TLS are not included.
"""
from __future__ import annotations

import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
import sqlite3

from .catalog import describe
from .contracts import Series, parse
from .jobs import JobQueue, now_utc
from .runtime import Runtime
from .data import MemorySource
from .store import Store, Conflict

MAX_BODY = 2 * 1024 * 1024


def unique_json(pairs):
    out = {}
    for k,v in pairs:
        if k in out:
            raise ValueError("duplicate JSON key")
        out[k] = v
    return out


def bad_constant(_):
    raise ValueError("nonfinite JSON number")


def create_server(db_path: str, models, *, host: str = "127.0.0.1", port: int = 8080,
                  token: str | None = None, allow_unauthenticated: bool = False) -> ThreadingHTTPServer:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("reference service listens only on loopback")
    if not token and not allow_unauthenticated:
        raise ValueError("set POWERCAST_TOKEN or explicitly enable local dev mode")
    models = tuple(models)

    class Handler(BaseHTTPRequestHandler):
        server_version = "Powercast/1"

        def log_message(self, *args):
            pass

        def _json(self, status, value):
            body = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            return not token or hmac.compare_digest(self.headers.get("Authorization","").encode(),
                                                    ("Bearer "+token).encode())

        def _body(self):
            if self.headers.get("Content-Type","").split(";")[0].strip() != "application/json":
                raise ValueError("application/json required")
            try:
                size = int(self.headers.get("Content-Length","0"))
            except ValueError:
                raise ValueError("invalid content length")
            if size < 1 or size > MAX_BODY:
                raise ValueError("invalid body size")
            raw = self.rfile.read(size)
            data = json.loads(raw, object_pairs_hook=unique_json, parse_constant=bad_constant)
            if not isinstance(data, dict):
                raise ValueError("JSON object required")
            return data

        def _dispatch(self, method):
            path = urlsplit(self.path)
            parts = path.path.strip("/").split("/")
            if method == "GET" and parts == ["health"]:
                return self._json(200,{"status":"ok"})
            if not self._authorized():
                return self._json(401,{"error":"unauthorized"})
            with Store(db_path) as store:
                queue = JobQueue(store)
                if method == "GET":
                    if parts == ["v1","models"]:
                        return self._json(200,describe(models))
                    if parts == ["v1","metrics"]:
                        return self._json(200,{"jobs":queue.counts()})
                    if len(parts)==3 and parts[:2]==["v1","jobs"]:
                        return self._json(200,queue.get(parts[2]))
                    if len(parts)==4 and parts[:2]==["v1","jobs"] and parts[3]=="events":
                        return self._json(200,queue.events(parts[2]))
                    if len(parts)==3 and parts[:2]==["v1","artifacts"]:
                        return self._json(200,store.get(parts[2]))
                    if parts in (["v1","latest"],["v1","active"],["v1","history"]):
                        q = parse_qs(path.query, strict_parsing=True)
                        permitted = {"market","location","product","unit","max_age_seconds"}
                        if set(q)-permitted or any(len(v)!=1 for v in q.values()) or not {"market","location"} <= set(q):
                            raise ValueError("invalid series query")
                        series=Series.from_dict(dict(market=q["market"][0],location=q["location"][0],
                                                     product=q.get("product",["energy"])[0],
                                                     unit=q.get("unit",["USD/MWh"])[0]))
                        if parts[-1]=="history":
                            return self._json(200,store.history(series.to_dict()))
                        if parts[-1]=="active":
                            active,generation=store.active(series.to_dict())
                            return self._json(200,{"training_id":active,"generation":generation})
                        result=store.latest(series.to_dict(),now=now_utc(),
                                            max_age_seconds=int(q.get("max_age_seconds",["3600"])[0]))
                        if result is None:
                            raise KeyError("no publication")
                        return self._json(200,result)
                elif method == "POST":
                    if len(parts)==4 and parts[:2]==["v1","jobs"] and parts[3]=="cancel":
                        if self._body():
                            raise ValueError("cancel body must be empty object")
                        return self._json(200,queue.cancel(parts[2]))
                    if parts == ["v1","jobs"]:
                        b = self._body()
                        if set(b)-{"spec","key","max_attempts"} or not {"spec","key"} <= set(b):
                            raise ValueError("job requires spec and key")
                        job_id = queue.submit(b["spec"],b["key"],max_attempts=b.get("max_attempts",3))
                        return self._json(202,queue.get(job_id))
                    if parts == ["v1","activate"]:
                        b=self._body()
                        if not {"training_id","expected_generation"}<=set(b) or set(b)-{"training_id","expected_generation","rollback"}:
                            raise ValueError("activation requires training ID and generation")
                        expected=b["expected_generation"]
                        rollback=b.get("rollback",False)
                        if type(expected) is not int or expected<0 or type(rollback) is not bool:
                            raise ValueError("invalid generation or rollback")
                        # Manual endpoint is restricted to bootstrap or explicit rollback.
                        if expected != 0 and not rollback:
                            raise ValueError("use passing retraining gate for promotion")
                        training=store.get(b["training_id"])
                        if training.get("kind")!="training":
                            raise ValueError("training artifact required")
                        if rollback:
                            prior_id, prior_generation=store.active(training["series"])
                            if prior_id is None or prior_generation!=expected:
                                raise Conflict("active generation changed")
                            if parse(training["cutoff"])>parse(store.get(prior_id)["cutoff"]):
                                raise ValueError("rollback cannot activate newer training")
                        gen=store.activate(training["series"],b["training_id"],
                                           expected_generation=expected,allow_older=rollback)
                        return self._json(200,{"generation":gen})
                    if parts == ["v1","promote"]:
                        b=self._body()
                        if set(b)!={"gate_id"}:
                            raise ValueError("gate ID required")
                        gen=Runtime(store,MemorySource([]),models).promote(b["gate_id"])
                        return self._json(200,{"generation":gen})
                    if parts == ["v1","publish"]:
                        b=self._body()
                        if set(b)!={"forecast_id"}:
                            raise ValueError("forecast ID required")
                        gen=store.publish(b["forecast_id"],now=now_utc())
                        return self._json(200,{"publication_generation":gen})
                return self._json(404,{"error":"not found"})

        def _handle(self, method):
            try:
                self.connection.settimeout(10)
                self._dispatch(method)
            except Conflict as e:
                self._json(409,{"error":str(e)})
            except KeyError:
                self._json(404,{"error":"missing artifact, field or job"})
            except (ValueError,TypeError,AttributeError,OverflowError) as e:
                self._json(400,{"error":str(e)[:500]})
            except sqlite3.OperationalError:
                self._json(503,{"error":"storage unavailable"})
            except (BrokenPipeError,ConnectionResetError,TimeoutError):
                pass
            except Exception:
                self._json(500,{"error":"internal error"})

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    # Initialize before concurrent request threads connect.
    with Store(db_path) as store:
        JobQueue(store)
    return ThreadingHTTPServer((host,port), Handler)
