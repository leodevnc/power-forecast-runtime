# Power Forecast Runtime

Model-agnostic execution framework for electricity-price forecasting services.
It is the infrastructure around forecasting models: data contracts, model SDK,
training, inference, evaluation, walk-forward backtesting, retraining,
activation, durable jobs, scheduling and safe forecast publication.

**Release 1.0:** complete local reference runtime. Python 3.11+,
standard-library runtime, SQLite, normalized CSV data import, extensible model
adapters, command-line interface and loopback HTTP API. It does not require
cloud services, API keys for market data, or a live trading account.

## Quick start

```sh
python -m pip install .
powercast demo
python -m unittest discover -s tests -v
```

Run the complete durable lifecycle without installing anything (Linux/macOS):

```sh
PYTHONPATH=src python examples/lifecycle.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

The example imports an immutable synthetic dataset containing signed energy
prices and versioned temperature forecasts. A last-value baseline is activated,
a fitted ridge model is assessed using three historical folds, the passing model
is promoted, and a later forecast is published and evaluated through durable jobs.

Example output (the case is deliberately constructed, not an accuracy claim
about actual electricity markets):

```json
{
  "synthetic": true,
  "baseline_mae": 19.666666666666668,
  "challenger_mae": 0.00342274943121749,
  "holdout_mae": 0.0014927445671046868,
  "publication_generation": 1,
  "job_counts": {"succeeded": 4},
  "fresh": true
}
```

Read the [operator guide](docs/operations.md) to import data, submit jobs, run
workers, configure schedules, inspect/activate models, publish forecasts and
query the HTTP API. The [SDK guide](docs/sdk.md) shows model and feature
adapter contracts. [Architecture](docs/architecture.md) explains domain
requirements, invariants and design decisions.

## Architecture

```mermaid
flowchart LR
  App[Trading application / CLI] --> API[Execution API]
  Tick[Schedule tick] --> Queue[(Durable job queue)]
  API --> Queue
  CSV[Normalized price / feature CSV] --> Data[(Immutable datasets)]
  Queue --> W[Local worker processes]
  Data --> W
  W --> R[Core runtime]
  R --> M[Model SDK adapters]
  R --> E[Evaluator and challenger gate]
  R --> A[(Content-addressed artifacts)]
  E --> A
  API --> P[Activation and publication]
  P --> A
  P --> V[(Atomic active/publication pointers)]
  V --> API
```

| Layer | Implemented capability |
|---|---|
| Domain contracts | DAM hourly, RTM 15-minute, location/product/unit, UTC grids, local-day DST |
| Data | Price and feature CSV adapters, immutable dataset versions, revision selection by availability |
| Model SDK | Point and quantile contract, known-future feature adapter, JSON state and checksum-addressed binary weights |
| Models | Last value, trailing mean, seasonal naive, empirical quantile, regularized linear regression |
| Runtime | Train, forecast, evaluate, backtest, retrain, explicit promotion and rollback |
| Job control | Persistent states, idempotency keys, pinned inputs, leases, heartbeat, retry, cancellation and event history |
| Schedule | Deterministic UTC ticks for training, rolling/day-ahead forecasts and retraining folds |
| Forecast serving | Monotonic publication, active-model fencing, freshness/expiry/supersession status |
| API/CLI | Local REST endpoints, catalog discovery, job and registry history, metrics, artifact inspection |
| Validation | Exact coverage, MAE, RMSE, bias, pinball loss, empirical calibration, interval coverage |

## Python SDK

```python
from datetime import datetime, timedelta, timezone
from powercast import (
    LastValue, Market, MemorySource, Observation, Series,
    Runtime, Store, ForecastRequest,
)

series = Series(Market.RTM, "SYNTHETIC_HUB")
start = datetime(2026, 1, 1, tzinfo=timezone.utc)
cutoff = start + timedelta(hours=1)
source = MemorySource(
    Observation(series, start+i*series.step, start+(i+1)*series.step, 10+i)
    for i in range(4)
)

with Store(":memory:") as store:
    runtime = Runtime(store, source, [LastValue()])
    model_id = runtime.train(series, cutoff, "last-value", "1")
    store.activate(series.to_dict(), model_id, expected_generation=0)
    request = ForecastRequest(series, cutoff,
                              tuple(cutoff+i*series.step for i in range(4)))
    result = store.get(runtime.forecast(request))
    assert result["forecasts"][0]["values"] == [13.0]
```

Adapters supply model logic; the runtime supplies execution and lifecycle
semantics. The library can host trusted custom adapters that use a separate
ML library or manage their own model weight format. It does not assume a
specific algorithm or deep-learning framework. Point models reject
multi-quantile requests; the empirical-quantile model supplies an explicit,
unconditional historical distribution baseline.

## Scope and production boundary

The implementation supports actual normalized data import and executable
model adapters; the included demonstrations and CI use synthetic data only.
It is not an official ERCOT report parser, model performance benchmark, order
execution engine or battery optimizer. No continuously running service is
started unless an operator explicitly runs one.

The local reference uses one SQLite file and multiple worker processes on
one host. It does not claim multi-host high availability, live market feed
integration, distributed GPU execution, cloud infrastructure, calibrated
market predictions, external authentication/TLS, or production capacity
validation. Those are deployment and integration concerns described in the
architecture and operations guides.

## License

The original project code is licensed under the [MIT License](LICENSE). Third-party model adapters, data sources, and dependencies supplied by users remain subject to their own terms.
