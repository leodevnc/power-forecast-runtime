# Architecture and design decisions

## Domain and business requirements

Electricity-price forecasts are inputs to bidding, dispatch, planning and
risk decisions. A forecasting service needs more than a prediction function:
it must run models on the data actually available for a decision, validate
results, replace models safely and make outputs traceable.

Public ERCOT documentation establishes the initial market constraints:

- [DAM Settlement Point Prices (NP4-190-CD)](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-190-CD)
  covers resource nodes, hubs and load zones.
- [RT Settlement Point Prices (NP6-905-CD)](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-905-CD)
  is a 15-minute settlement-price report derived from SCED prices.
- [Market prices and corrections](https://www.ercot.com/mktinfo/prices/)
  distinguish daily DAM and interval-based RT prices and describe corrections.
- [Nodal Protocols, Section 4.1](https://www.ercot.com/files/docs/2025/07/31/August-1-2025-Nodal-Protocols.pdf#page=567)
  documents hourly DAM and quarter-hour RT energy settlement intervals.

These sources motivate the contracts. The library does not reproduce every
market rule, official report format, or settlement calculation. The calling
application chooses the decision cutoff, product and targets.

| Domain/business need | Mechanism |
|---|---|
| Decision before bidding/dispatch deadline | Explicit request cutoff, future aligned grid |
| Markets, locations and distinct products | Typed series ID; independent activation and publication |
| Negative, high and corrected prices | Finite signed values; availability-vintage selection |
| Weather or other known-future inputs | Separate valid/available timestamps; historical origin selection |
| Reproducible historical testing | Walk-forward refit, frozen datasets, pinned truth |
| Replace model family without service redesign | Versioned Model and FeatureModel adapter SDK |
| Manage execution independently of callers | Durable asynchronous jobs, leases and bounded retries |
| Prevent stale or superseded publication | Active generation fencing, monotonic origin, explicit staleness |
| Audit and recovery | Immutable artifacts and job, activation, publication histories |

## System context and containers

```mermaid
flowchart TB
  Trader[Trading application]
  Analyst[Research / operations user]
  External[Price and weather data providers]
  subgraph RuntimeSystem[Power Forecast Runtime]
    Ingest[Normalized import and SDK]
    API[Local REST / CLI]
    Scheduler[Deterministic schedule tick]
    DB[(Shared SQLite)]
    Worker[Worker process pool]
    Engine[Execution library]
    Models[Trusted model adapters]
  end
  External --> Ingest
  Ingest --> DB
  Trader --> API
  Analyst --> API
  API --> DB
  Scheduler --> DB
  Worker --> DB
  Worker --> Engine
  Engine --> Models
  Engine --> DB
```

The library is a synchronous in-process execution engine and SDK; the job
queue and API wrap it in an asynchronous service boundary. A worker uses a
frozen input dataset and the model catalog; fitting code executes inside the
worker. Model code is trusted in-process Python, not untrusted request-side
plugins. The data source and model interfaces do not depend on the transport.
SQLite is a single-host implementation; the API and workers share a file.

## Data contracts and temporal correctness

A target-price observation has series, delivery, available_at and value.
A known-future feature adds a feature name, valid_at, available_at and value.
The provider must supply the earliest time the consuming system could have
used that exact vintage, not a backfill's current download time.

For training cutoff C, eligible targets must satisfy:

1. available_at <= C
2. delivery + interval <= C (conservative completed-history contract)
3. requested series matches

Choose the greatest eligible availability per delivery. Equal-time
conflicting revisions are rejected; identical duplicates collapse. There is
no implicit filling. Price data may be negative or zero.

Feature-aware training constructs examples from historical labels and
specified lead steps. For label delivery t and lead h, the historical origin
is t minus h times the series interval. Each feature uses the greatest
availability at or before that origin, even if training occurs much later.
Future realized weather is excluded unless it was actually available by
that historical origin. Missing examples are omitted; the regression adapter
fails when any configured lead lacks sufficient examples. Prediction fails
if a required contemporaneously available feature or lead is missing.

All delivery keys are normalized to UTC. Local market-day grids enumerate
between consecutive local midnights in UTC (not a constant 24-hour count).
Chicago spring/autumn transition days contain 92/100 real-time quarters
rather than 96. Repeated local hour labels remain distinct.

## Execution lifecycle

```mermaid
sequenceDiagram
    participant Client
    participant Q as Queue
    participant W as Worker
    participant R as Runtime
    participant D as Store
    Client->>Q: Submit operation, dataset ID, idempotency key
    Q->>D: Pin model generation where necessary
    Q-->>Client: Job ID
    W->>Q: Claim lease and attempt
    W->>R: Execute pinned spec
    R->>D: Immutable inputs, state and results
    W->>Q: Fenced completion with result ID
    Client->>D: Explicit promote or publish
    D-->>Client: New generation or conflict
```

Train, forecast, evaluate, backtest and retrain may be called directly or
submitted as durable jobs. The job idempotency key is bound to the exact
request and retry budget. Same request/key returns the original ID; a
different payload with the same key conflicts. Forecast jobs pin the active
model and generation at submission, and retraining jobs pin the baseline
recipe generation. Input dataset IDs are immutable, insulating a job from
later source replacement.

Workers claim a transactional lease, renew it through a separate connection,
and fence success/failure updates by lease token and expiry. An expired lease
can be reclaimed; the attempt budget limits repeated crashes. Explicit
transient errors can retry with bounded exponential delay; validation and
unrecognized model errors are terminal. Running cancellation fences
completion but is cooperative, not forced process termination. A stale
worker can leave immutable artifacts but cannot complete a new worker's job
or publish a forecast. Promotion and publication are distinct commands and
are never implicit side effects of a job.

## Walk-forward evaluation and retraining

For each fold with decision cutoff C_i, targets T_i, scoring cutoff L_i:

1. Select history at C_i and independently fit the configured recipe.
2. Predict exact T_i using the trained artifact and feature vintages at C_i.
3. Retrieve only truth revisions known at L_i, after delivery completes.
4. Reject incomplete truth and score the exact target grid.

Increasing origins and non-overlapping targets avoid overlap in aggregate
scores; folds must share series and quantiles. The same frozen source is
used for the baseline and challenger in a retraining decision.

For error e = actual minus forecast, quantile pinball loss is
max(q*e,(q-1)*e). Calibration is the observed fraction of labels at or
below each predicted quantile. Outer interval coverage counts labels inside
the lowest/highest requested quantiles and reports mean width. Point metrics
for the median are MAE, RMSE and signed forecast-minus-actual bias. Aggregates
weight by target count (RMSE aggregates squared errors before taking root).
These pointwise quantiles do not represent joint trajectories or portfolio
risk scenarios.

Retraining compares **recipes refit historically**, not the currently fitted
champion artifact against future data. The simple gate requires strict MAE
improvement and a configured minimum fractional improvement, then trains
the final challenger after truth cutoff. A zero-error baseline cannot pass
the improvement test. A gate is not a statistical or operational production
certificate; real acceptance needs untouched holdouts, calibration, spike
slices, drift and operational validation.

## Registry, publication and failure semantics

Immutable canonical JSON and raw binary payloads are SHA-256 addressed.
The binary store never deserializes arbitrary executable objects. Artifact
references are explicit:

```text
dataset        -> normalized price/feature vintages
training       -> snapshot + optional feature examples + adapter state
forecast       -> training + optional feature inputs + active generation
evaluation     -> forecast + truth + metrics
backtest       -> fold training, forecast, truth, evaluation + metrics
retraining     -> baseline/candidate backtests + new training + prior generation
job            -> pinned dataset/spec + result ID + execution events
active         -> training ID + generation + activation history
published      -> forecast ID + generation + publication history
```

Activation is compare-and-swap on generation; earlier cutoff replacement
requires explicit rollback to a previously activated artifact. Existing
v0.1 databases can record the current active pointer as a migration record,
but do not reconstruct history that was never stored.

Publication checks that the forecast used the current active artifact and
generation, that origin is not in the future, and that the delivery grid has
not wholly expired. Older origins cannot replace newer ones even with a new
model. Same-origin replacement requires a newer active generation; identical
artifact retries are idempotent. This prevents out-of-order worker completion
from overwriting newer output. Each publication is a complete one-series grid,
not a mixture of generations. Serving returns explicit age, expired-grid and
superseded-model flags. A stale result is inspectable, not silently advertised
as current; the trading application decides whether to abstain or use an
independently approved fallback. No silent automatic fallback is implemented.

## Scheduling and operational scope

A deterministic scheduler tick maps current UTC time to the latest due slot
at or after an anchor. A schedule/slot key prevents duplicate queued work.
Rolling targets use aligned UTC grids; next-day targets use an IANA market
timezone and day offset. Retraining rules derive ordered recent historical
folds and a truth-latency allowance. Each rule specifies an immutable dataset
ID; a data integration process imports a new version and updates rule
configuration. The tick does not catch up older slots and does not itself
start a daemon, deploy anything or automatically activate candidates.

The implementation is a local reference service. SQLite is not a multi-host
coordination backend. Real deployment requires a durable distributed
queue/orchestrator, object storage for large model binaries, a transactional
registry, authenticating gateway/TLS, authorization and secret management,
operational metrics/alerts, model code/environment digests and performance
and recovery testing. The market data adapter assumes a normalized CSV with
truthful source vintages, not direct market credentials. Model code, data
imports and rule files are trusted operator-controlled inputs.
