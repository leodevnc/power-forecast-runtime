"""Runnable, synthetic end-to-end workflow. No live market or external API calls."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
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
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("demo", help="run a complete synthetic workflow")
    run.add_argument("--db", help="new local SQLite database; default temporary")
    inspect = commands.add_parser("inspect", help="read an immutable artifact by ID")
    inspect.add_argument("--db", required=True)
    inspect.add_argument("artifact_id")
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            if not Path(args.db).is_file():
                raise ValueError("database does not exist")
            with Store(args.db) as store:
                result = store.get(args.artifact_id)
        elif args.db:
            result = demo(args.db)
        else:
            with TemporaryDirectory() as directory:
                result = demo(str(Path(directory) / "run.sqlite"))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
