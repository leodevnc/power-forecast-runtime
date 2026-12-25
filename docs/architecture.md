# Architecture and design decisions

## Purpose and domain evidence

A trading service consumes forecasts as decision inputs; the execution
framework controls how those forecasts are produced and validated. Market
data reports establish the first domain constraints:

- [ERCOT DAM Settlement Point Prices (NP4-190-CD)](https://www.ercot.com/mp/data-products/data-product-details?id=NP4-190-CD)
  covers resource nodes, hubs and load zones.
- [ERCOT RT Settlement Point Prices (NP6-905-CD)](https://www.ercot.com/mp/data-products/data-product-details?id=NP6-905-CD)
  is a 15-minute settlement-price report derived from SCED prices.
- [ERCOT market prices and correction notices](https://www.ercot.com/mktinfo/prices/)
  distinguish the daily DAM and interval-based RT market and describe the
  correction process.
- [ERCOT Nodal Protocols, Section 4.1](https://www.ercot.com/files/docs/2025/07/31/August-1-2025-Nodal-Protocols.pdf#page=567)
  documents hourly DAM and quarter-hour RT energy settlement intervals.

These references motivate the contracts; the implementation is not a full
representation of ERCOT rules, an official parser or a source of settlement
values. It intentionally does not hard-code actual bid closure times. The
caller provides its decision cutoff and forecast target grid.

| Domain need | Framework mechanism |
|---|---|
| Forecast before a bidding or dispatch decision | Explicit request cutoff, future aligned grid |
| More than one market/location/product | Typed series ID and independent active model per series |
| Negative, high and corrected prices | Finite signed numeric values and revision-aware snapshots |
| Backtesting that does not see the future | Refit each fold on rows available at origin |
| Reproducible output and evaluation | Immutable content hashes, lineage and truth-vintage IDs |
| Avoid publishing an obsolete model | Atomic generation-based compare-and-swap; cutoff guard |
| Replace model implementations | Stable adapter contract; versioned model identity |
| Reliable evaluation | Reject incomplete target grids; pinball and median MAE |

## Component boundary

The library is a synchronous, in-process model execution runtime plus an SDK.
It is not the market data platform or trading application.

```mermaid
sequenceDiagram
    participant App
    participant R as Runtime
    participant S as Source / Snapshot
    participant M as Model adapter
    participant DB as Store
    App->>R: train(series, cutoff, model identity)
    R->>S: select available completed history
    R->>M: fit(snapshot)
    M-->>R: JSON-safe state
    R->>DB: persist snapshot + training artifact
    App->>DB: activate(expected generation)
    App->>R: forecast(request)
    R->>DB: pin active artifact and generation
    R->>M: predict(state, request)
    R->>DB: persist validated forecast
    R-->>App: immutable forecast ID
```

Dependencies point toward contracts: the runtime calls a data source and
model interface; built-in implementations may be replaced. SQLite is a
local reference store rather than a distributed registry implementation.
Model code is trusted in-process Python. No plugin discovery, code sandbox
or untrusted serialized executable loading is implemented.

## Temporal correctness

A price record contains `series`, `delivery`, `available_at`, and
`value`. The source must supply a truthful historical availability timestamp
(the earliest time the consuming system could have used that exact revision,
not its current download time). For training cutoff C, eligible observations
must satisfy:

1. `available_at <= C`
2. `delivery + interval <= C` (conservative completed-history contract)
3. the requested series matches

Select the revision with greatest eligible availability per delivery key.
Conflicting values at equal availability fail; identical duplicates collapse.
No forward filling is performed. A training adapter may require additional
history or continuity; the trailing-mean adapter rejects gaps in its window.

The conservative v0.1 history rule intentionally excludes known future
delivery prices. An extension should represent independent known-future
features (e.g. a weather forecast issued before C) with their own availability
and valid-time fields. Do not use future realized weather as model input.

The UTC timeline disambiguates repeated local times during DST. A daily
market grid is enumerated between consecutive local midnights in UTC; it
does not assume 24 hours. Target grids must be consecutive and unique.

## Walk-forward backtest and retraining

For fold i with decision cutoff C_i, targets T_i and scoring cutoff L_i:

1. Fit the specified recipe on its snapshot at C_i.
2. Predict T_i using that training ID, never the currently active model.
3. Retrieve truth known at L_i, after the final delivery interval completes.
4. Reject incomplete truth; calculate metrics over exactly T_i.

Folds must have increasing origins, non-overlapping targets and identical
series/quantile contracts. Each backtest materializes a source read once.
During a retraining decision the runtime uses one frozen read for both
recipes, scores both on the same folds, and persists the same truth IDs.

For errors e = actual - forecast, pinball loss is max(q*e, (q-1)*e).
The median's MAE averages absolute errors and bias averages
forecast minus actual. Fold metrics are weighted by target count.
Pointwise quantiles do not describe a joint trajectory or storage-dispatch
risk distribution.

Retraining requires an active artifact and a cutoff no earlier than the
folds' truth cutoffs and the active training cutoff. The gate compares
**recipes refit historically**, not a previously fitted artifact against
future data. Candidate MAE must be strictly smaller and satisfy the
configured fractional improvement. A zero-MAE baseline cannot be improved
by this criterion. The final candidate is fitted at the new cutoff; the
gate records the original active generation and candidate training ID.
Promotion is a separate explicit call, and an expired generation fails.
This is a narrow deterministic gate; meaningful real-world acceptance
requires untouched holdouts, calibration, extreme-price slices, operational
constraints and independent validation.

## Artifact and activation semantics

Canonical, non-NaN JSON bodies are SHA-256 addressed; identical bodies
deduplicate. Artifacts form the following reference graph:

```text
training  -> snapshot
forecast  -> training + active generation (when applicable)
evaluation -> forecast + truth ID + metrics
backtest  -> fold training + forecast + evaluation + truth IDs + metrics
retraining -> baseline/candidate backtests + candidate training + prior generation
active    -> training ID + generation
```

SQLite stores artifacts and active pointers. Pointer updates use a write
transaction and compare-and-swap generation (including explicit rollback).
The cutoff guard rejects moving backwards unless rollback was requested.
A forecast pins one ID and generation at entry; a later pointer change
cannot silently substitute a different artifact. A normal retry with
identical inputs and deterministic adapter state yields the same ID.

The store is trusted local metadata, not an authorization boundary. A
caller with direct database or Store access can bypass the higher-level
promotion gate. Production must enforce approval and access control at
the service boundary. This runtime persists successful stage outputs;
it does not yet persist a separate job-state machine or failed attempt
records. It intentionally raises errors instead of silently serving a
fallback. Scheduler-level recovery, freshness policies, atomic publication
of forecast generations, feature/binary version digests and distributed
execution are future work.

## Extension plan

| Port or layer | Next capability |
|---|---|
| Observation/feature source | CSV adapter; versioned historical and known-future covariates |
| Model SDK | Seasonal baselines and ML adapters; model artifact URI/checksum and execution environment manifest |
| Evaluation | Per-horizon/location/spike slices, calibration, independent holdout policies |
| Execution | Durable jobs, queue, lease and retry coordinator; resource limits |
| Store / serving | Portable object-store/SQL adapters, forecast publication generations and query API |
| Operations | Observability, data freshness, failure recovery, shadow deployment and approval |

Validate each capability with a deterministic local fixture before
introducing live feeds, managed compute, or trading integration.
