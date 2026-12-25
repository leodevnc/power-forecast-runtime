"""Runnable, synthetic end-to-end workflow. No live market or external API calls."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path

from . import Fold, ForecastRequest, LastValue, Market, MemorySource, Observation, Runtime, Series, Store, TrailingMean


def demo(db_path: str) -> dict:
    series = Series(Market.DAM, "SYNTHETIC_HUB")
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # Periodic prices, containing a negative price and an isolated late correction.
    values = [-10, 10, 10, 50] * 8
    rows = [Observation(series, start + i * series.step, start + (i + 1) * series.step, x)
            for i, x in enumerate(values)]
    rows.append(Observation(series, start, start + timedelta(hours=100), 999.0))
    source = MemorySource(rows)
    baseline, challenger = LastValue(), TrailingMean(4)
    with Store(db_path) as store:
        runtime = Runtime(store, source, [baseline, challenger])
        cutoff = start + timedelta(hours=8)
        existing, generation = store.active(series.to_dict())
        if existing is None:
            first = runtime.train(series, cutoff, baseline.name, baseline.version)
            generation = store.activate(series.to_dict(), first, expected_generation=generation)
        else:
            raise ValueError("demo requires a new database")
        folds = []
        for i in (8, 12, 16):
            origin = start + timedelta(hours=i)
            request = ForecastRequest(series, origin, tuple(origin + j * series.step for j in range(4)))
            folds.append(Fold(request, origin + 4 * series.step))
        gate_id = runtime.retrain(series, start + timedelta(hours=24),
                                  challenger.name, challenger.version, folds)
        gate = store.get(gate_id)
        if gate["passed"]:
            generation = runtime.promote(gate_id)
        origin = start + timedelta(hours=24)
        request = ForecastRequest(series, origin, tuple(origin + i * series.step for i in range(4)))
        forecast_id = runtime.forecast(request)
        result = store.get(forecast_id)
        return {"synthetic": True, "generation": generation, "gate_id": gate_id,
                "baseline_mae": gate["baseline_mae"], "candidate_mae": gate["candidate_mae"],
                "passed": gate["passed"], "forecast_id": forecast_id,
                "training_id": result["training"], "forecast": result["forecasts"]}


def main() -> int:
    from .catalog import catalog, describe
    from .contracts import parse
    from .datasets import import_csv
    from .jobs import JobQueue
    from .service import create_server
    from .scheduler import tick, rules_from_file
    from .worker import run as run_worker
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("demo", help="run a complete synthetic workflow")
    run.add_argument("--db", help="new local SQLite database; default temporary")
    inspect = commands.add_parser("inspect", help="read an immutable artifact by ID")
    inspect.add_argument("--db", required=True)
    inspect.add_argument("artifact_id")
    ingest = commands.add_parser("import", help="import normalized price and feature CSV dataset")
    ingest.add_argument("--db", required=True)
    ingest.add_argument("--prices", required=True)
    ingest.add_argument("--features")
    submit = commands.add_parser("submit", help="submit durable job JSON")
    submit.add_argument("--db", required=True)
    submit.add_argument("--spec", required=True)
    submit.add_argument("--key", required=True)
    submit.add_argument("--max-attempts", type=int, default=3)
    job = commands.add_parser("job", help="show job result and audit events")
    job.add_argument("--db", required=True)
    job.add_argument("job_id")
    cancel = commands.add_parser("cancel", help="cancel queued or running job")
    cancel.add_argument("--db", required=True)
    cancel.add_argument("job_id")
    counts = commands.add_parser("metrics", help="show job counts")
    counts.add_argument("--db", required=True)
    for command in ("latest","history"):
        view = commands.add_parser(command, help="query published forecast or activation/publication history")
        view.add_argument("--db", required=True)
        view.add_argument("--market", choices=("DAM","RTM"), required=True)
        view.add_argument("--location", required=True)
        view.add_argument("--product", default="energy")
        view.add_argument("--unit", default="USD/MWh")
        if command=="latest":
            view.add_argument("--max-age-seconds",type=int,default=3600)
            view.add_argument("--at",help="explicit clock for historical simulation only")
    worker = commands.add_parser("worker", help="execute durable jobs")
    worker.add_argument("--db", required=True)
    worker.add_argument("--model-config")
    mode = worker.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--drain", action="store_true")
    worker.add_argument("--lease-seconds", type=int, default=300)
    serve = commands.add_parser("serve", help="start loopback JSON API (no worker)")
    serve.add_argument("--db", required=True)
    serve.add_argument("--model-config")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--allow-unauthenticated", action="store_true")
    models = commands.add_parser("models", help="list trusted catalog")
    models.add_argument("--model-config")
    schedule = commands.add_parser("tick", help="enqueue latest due schedule slots once")
    schedule.add_argument("--db", required=True)
    schedule.add_argument("--rules", required=True)
    schedule.add_argument("--at", help="explicit tick time; default current UTC")
    activate = commands.add_parser("activate", help="bootstrap or explicitly roll back model")
    activate.add_argument("--db", required=True)
    activate.add_argument("--expected-generation", type=int, required=True)
    activate.add_argument("--rollback", action="store_true")
    activate.add_argument("training_id")
    promote = commands.add_parser("promote", help="activate candidate with passing gate")
    promote.add_argument("--db", required=True)
    promote.add_argument("gate_id")
    publish = commands.add_parser("publish", help="publish forecast for current active model")
    publish.add_argument("--db", required=True)
    publish.add_argument("forecast_id")
    publish.add_argument("--at", help="explicit clock for historical simulation only")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            if args.db:
                result = demo(args.db)
            else:
                with TemporaryDirectory() as directory:
                    result = demo(str(Path(directory) / "run.sqlite"))
        elif args.command == "worker":
            if args.lease_seconds < 1:
                raise ValueError("positive lease required")
            result = {"processed":run_worker(args.db,catalog(args.model_config),once=args.once,
                                              drain=args.drain,lease_seconds=args.lease_seconds)}
        elif args.command == "serve":
            server = create_server(args.db,catalog(args.model_config),port=args.port,
                                   token=os.environ.get("POWERCAST_TOKEN"),
                                   allow_unauthenticated=args.allow_unauthenticated)
            try:
                print(f"Listening on http://127.0.0.1:{server.server_port}",file=__import__("sys").stderr,flush=True)
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
        elif args.command == "models":
            result = describe(catalog(args.model_config))
        elif args.command == "import":
            with Store(args.db) as store:
                result = {"dataset_id":import_csv(store,args.prices,args.features)}
        else:
            if not Path(args.db).is_file():
                raise ValueError("database does not exist")
            with Store(args.db) as store:
                if args.command == "inspect":
                    result = store.get(args.artifact_id)
                elif args.command == "submit":
                    result = {"job_id":JobQueue(store).submit(json.loads(Path(args.spec).read_text()),
                                                              args.key,max_attempts=args.max_attempts)}
                elif args.command == "job":
                    queue=JobQueue(store)
                    result = {"job":queue.get(args.job_id),"events":queue.events(args.job_id)}
                elif args.command == "cancel":
                    result=JobQueue(store).cancel(args.job_id)
                elif args.command == "metrics":
                    result={"jobs":JobQueue(store).counts()}
                elif args.command in ("latest","history"):
                    series=Series(Market(args.market),args.location,args.product,args.unit).to_dict()
                    result=(store.history(series) if args.command=="history" else store.latest(series,
                        now=parse(args.at) if args.at else datetime.now(timezone.utc),
                        max_age_seconds=args.max_age_seconds))
                elif args.command == "tick":
                    result = tick(JobQueue(store),rules_from_file(args.rules),
                                  now=parse(args.at) if args.at else None)
                elif args.command == "activate":
                    training=store.get(args.training_id)
                    if args.expected_generation != 0 and not args.rollback:
                        raise ValueError("use passing retraining gate for promotion")
                    if args.rollback:
                        old_id,old_generation=store.active(training["series"])
                        if old_id is None or old_generation!=args.expected_generation:
                            raise ValueError("active generation changed")
                        if parse(training["cutoff"])>parse(store.get(old_id)["cutoff"]):
                            raise ValueError("rollback cannot activate newer training")
                    result={"generation":store.activate(training["series"],args.training_id,
                                                        expected_generation=args.expected_generation,
                                                        allow_older=args.rollback)}
                elif args.command == "promote":
                    result={"generation":Runtime(store,MemorySource([]),[]).promote(args.gate_id)}
                elif args.command == "publish":
                    result={"publication_generation":store.publish(args.forecast_id,
                               now=parse(args.at) if args.at else datetime.now(timezone.utc))}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, RuntimeError, TypeError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
