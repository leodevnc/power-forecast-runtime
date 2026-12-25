# Power Forecast Runtime

A model-agnostic execution framework for electricity-price forecasting.
It supplies the common machinery around a forecasting model (data selection,
training, inference, historical evaluation, retraining, model activation and
lineage) rather than defining a new neural-network architecture.

**Status:** v0.1 reference implementation. Python 3.11+, standard-library
runtime, local SQLite, synthetic demonstration. No cloud service, external
API keys, real market data or live trading required.

## Quick start

On a machine with Python 3.11+ and setuptools:

```sh
python -m pip install .
powercast demo
python -m unittest discover -s tests -v
```

Without installing anything (Linux/macOS):

```sh
PYTHONPATH=src python -m powercast.cli demo --db demo.sqlite
PYTHONPATH=src python -m unittest discover -s tests -v
```

The demo creates periodic synthetic hourly prices, including negative prices
and a late revision. It trains a last-value model, evaluates both model recipes
on three disjoint four-hour holdout windows, trains a four-hour trailing-mean
challenger, explicitly promotes it if the gate passes, and forecasts the next
four hours. Output includes immutable artifact IDs:

```json
{
  "synthetic": true,
  "generation": 2,
  "baseline_mae": 35.0,
  "candidate_mae": 17.5,
  "passed": true
}
```

The four forecasts are 15 USD/MWh each. These numbers are intentionally
constructed to exercise the lifecycle, not an accuracy claim about actual
electricity markets. Inspect any artifact using
`powercast inspect --db demo.sqlite <artifact-id>`.
The demo requires a new database; repeating it against an existing active
series exits with error 2 instead of replacing the active model.

## Architecture

```mermaid
flowchart LR
  C[Application / CLI] --> R[Execution runtime]
  S[Versioned observation source] --> D[Point-in-time snapshot]
  D --> R
  R --> M[Model adapter: fit / predict]
  R --> E[Walk-forward evaluator]
  E --> G[Challenger gate]
  R --> A[(Immutable artifacts)]
  G --> A
  G --> P[Explicit activation]
  P --> B[(Atomic active pointer)]
  B --> R
```

| Layer | Responsibility |
|---|---|
| Contracts | Market, series, delivery grid, as-of cutoff, quantiles |
| Data | Select only available revisions and completed history |
| Model SDK | Supply trusted model adapters with a versioned identity and JSON state |
| Runtime | Orchestrate training, inference, historical backtesting and retraining |
| Evaluation | Exact target-grid coverage, MAE, bias, quantile pinball loss |
| Registry | Immutable lineage, activation generation, compare-and-swap, rollback |
| CLI | Run end-to-end synthetic lifecycle and inspect artifacts |

## Public Python API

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
    Observation(series, start + i * series.step,
                start + (i + 1) * series.step, 10 + i)
    for i in range(4)
)

with Store(":memory:") as store:
    runtime = Runtime(store, source, [LastValue()])
    model_id = runtime.train(series, cutoff, "last-value", "1")
    store.activate(series.to_dict(), model_id, expected_generation=0)
    request = ForecastRequest(
        series, cutoff, tuple(cutoff + i * series.step for i in range(4))
    )
    result = store.get(runtime.forecast(request))
    assert result["forecasts"][0]["values"] == [13.0]
```

Model adapters implement `fit(Snapshot) -> dict` and
`predict(state, ForecastRequest) -> tuple[Forecast, ...]`. The runtime does
not assume PyTorch, scikit-learn or a particular model family. The included
point baselines only accept a median/point request; they do not manufacture
probabilistic uncertainty. A quantile-capable adapter may return ordered
quantiles, which are checked against the requested grid and scored separately.

## Domain context and scope

Electricity markets have multiple time horizons, locations and product
definitions. A day-ahead hourly price and a real-time quarter-hour price are
not interchangeable. Data may be corrected after initial publication, so
delivery time alone is insufficient for a historical replay.

The initial contract supports DAM (60 minutes) and RTM (15 minutes) at
arbitrary named locations. A series also has a product and unit; the
synthetic examples use energy prices in USD/MWh. Use UTC internally and an
IANA market timezone for local market days. The Chicago spring/fall transition
can contain 92/100 rather than 96 real-time quarters.

See [Architecture and design decisions](docs/architecture.md) for domain
requirements, invariants, failure semantics and planned extension points.

## Development roadmap

- **v0.1 (implemented):** local synchronous lifecycle, versioned observation
  source port, point and quantile contracts, replay and challenger gate,
  durable SQLite artifacts and model pointer.
- **Next:** historical/known-future covariate contracts, CSV and public market
  data adapters, seasonal and external ML model adapters, runtime request
  validation and richer evaluation slices.
- **Later:** persistent job orchestration, retry/idempotency policies for
  distributed workers, artifact/object storage, model binary digests,
  operational monitoring, read-only forecast serving API and service
  integration. These are not implemented in v0.1.

The framework does not place orders, optimize a battery schedule, reconstruct
settlement invoices, provide a live data feed, or claim production availability.
