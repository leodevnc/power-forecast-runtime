# Local operator guide

## Install and verify

```sh
python -m pip install .
powercast models
powercast demo
python -m unittest discover -s tests -v
```

Or use `PYTHONPATH=src python -m powercast.cli` in place of `powercast`.
The standard-library executable has no external market data or runtime
dependency. The installed package uses setuptools at build time.

## Import market observations and features

Normalize data providers into these exact CSV column sets (order is flexible).
Prices file:

```csv
market,location,product,unit,delivery,available_at,value
DAM,SYNTHETIC_HUB,energy,USD/MWh,2026-01-01T00:00:00+00:00,2026-01-01T01:00:00+00:00,-5
DAM,SYNTHETIC_HUB,energy,USD/MWh,2026-01-01T01:00:00+00:00,2026-01-01T02:00:00+00:00,10
DAM,SYNTHETIC_HUB,energy,USD/MWh,2026-01-01T00:00:00+00:00,2026-01-02T00:00:00+00:00,-4
```

Features file:

```csv
market,location,product,unit,name,valid_at,available_at,value
DAM,SYNTHETIC_HUB,energy,USD/MWh,temperature,2026-01-01T00:00:00+00:00,2025-12-31T22:00:00+00:00,10.5
```

These are synthetic formatting examples, not ERCOT records.
For actual ERCOT files, normalize the settlement point and market-specific
delivery interval and retain the source revision's true availability.
Resolve duplicate fall-back local hours before import using UTC offsets;
do not derive historical availability from today's download timestamp.
Report completeness and data access are responsibilities of the upstream
adapter. Market price and feature unit/schema normalization is performed
by the caller. Do not combine incompatible units or products in a series.

```sh
powercast import --db work.sqlite --prices prices.csv --features features.csv
```

Output contains a dataset ID. Importing identical content (even in a different
row order) returns the same ID. A corrected/imported dataset is a new version;
old jobs still refer to the original. All imported data is local to the DB,
not placed in the source repository. Only small local datasets are intended.

## Durable CLI lifecycle

Construct `train.json`, replacing the dataset ID with the import result.
The series must match the CSV:

```json
{
  "operation":"train",
  "dataset_id":"DATASET_ID",
  "series":{"market":"DAM","location":"SYNTHETIC_HUB","product":"energy","unit":"USD/MWh"},
  "cutoff":"2026-01-01T02:00:00+00:00",
  "name":"last-value",
  "version":"1"
}
```

```sh
powercast submit --db work.sqlite --key initial-train --spec train.json
powercast worker --db work.sqlite --once
powercast job --db work.sqlite JOB_ID
powercast activate --db work.sqlite --expected-generation 0 TRAINING_RESULT_ID
```

Queue a forecast in `forecast.json`, using an available dataset and an
active model. The example uses two hourly deliveries; requests for RTM
must be aligned to quarter hours.

```json
{
  "operation":"forecast","dataset_id":"DATASET_ID",
  "request":{
    "series":{"market":"DAM","location":"SYNTHETIC_HUB","product":"energy","unit":"USD/MWh"},
    "as_of":"2026-01-01T02:00:00+00:00",
    "targets":["2026-01-01T03:00:00+00:00","2026-01-01T04:00:00+00:00"],
    "quantiles":[0.5]
  }
}
```

```sh
powercast submit --db work.sqlite --key forecast-20260101 --spec forecast.json
powercast worker --db work.sqlite --drain
powercast job --db work.sqlite JOB_ID
powercast inspect --db work.sqlite FORECAST_RESULT_ID
# --at is for explicit historical simulation, not normal live publication.
powercast publish --db work.sqlite --at 2026-01-01T02:00:00+00:00 FORECAST_RESULT_ID
powercast latest --db work.sqlite --market DAM --location SYNTHETIC_HUB --at 2026-01-01T02:00:00+00:00
```

The normal live publication command omits --at so the actual UTC clock is
used. An explicit training_id in the forecast job requests an offline
artifact-only forecast, not a publishable active-model result.

Evaluation job:

```json
{"operation":"evaluate","dataset_id":"DATASET_WITH_ACTUALS_ID",
 "forecast_id":"FORECAST_RESULT_ID","truth_as_of":"2026-01-01T05:00:00+00:00"}
```

Backtest/retrain jobs use a list of folds, each
`{"request": <forecast request>, "truth_as_of": <timestamp>}`.
Backtest requires series, name, version, folds and dataset_id.
Retrain additionally requires cutoff and optionally minimum_improvement.
Use enough history/actuals for all windows. Run a worker, inspect the
retraining result, then explicitly promote:

```sh
powercast promote --db work.sqlite RETRAINING_RESULT_ID
powercast history --db work.sqlite --market DAM --location SYNTHETIC_HUB
powercast metrics --db work.sqlite
powercast cancel --db work.sqlite JOB_ID
```

The complete synthetic example `examples/lifecycle.py` exercises all
required inputs, real model fitting, historical comparison, durable jobs,
publication and scoring. A failed gate leaves the active generation intact.
For rollback, choose a previously active training ID from history and use
`activate --rollback --expected-generation CURRENT_GENERATION`. A stale
generation is rejected.

## Schedule config and worker pool

Rules are local operator-controlled JSON files. An external scheduler or
manual command runs one tick; the application never starts a schedule on
import. Each rule has an ID, UTC anchor, interval in seconds, series,
immutable dataset ID and operation. Example:

```json
[
  {
    "id":"dam-hourly-train","anchor":"2026-01-01T00:00:00+00:00",
    "interval_seconds":3600,"operation":"train","dataset_id":"DATASET_ID",
    "series":{"market":"DAM","location":"SYNTHETIC_HUB","product":"energy","unit":"USD/MWh"},
    "name":"last-value","version":"1"
  },
  {
    "id":"dam-next-day","anchor":"2026-01-01T12:00:00+00:00",
    "interval_seconds":86400,"operation":"forecast","dataset_id":"DATASET_ID",
    "series":{"market":"DAM","location":"SYNTHETIC_HUB","product":"energy","unit":"USD/MWh"},
    "market_day_offset":1,"timezone":"America/Chicago","quantiles":[0.5]
  }
]
```

The UTC anchor shown is illustrative; it is **not** an official bidding
deadline. For a rolling request instead of a local market day, replace the
day-offset/timezone with horizon_steps and lead_steps. For retrain use
name/version, fold_count, fold_steps, stride_steps, lead_steps,
truth_delay_steps and minimum_improvement. The rule uses the most recent
eligible complete folds and a separate scoring cutoff. Update dataset IDs
as real source vintages arrive. If a rule changes its payload within the same
slot, choose a fresh rule ID/version; idempotency intentionally rejects
conflicting use of the same key.

```sh
powercast tick --db work.sqlite --rules schedules.json
powercast worker --db work.sqlite --drain
```

Run separate long-lived workers using `powercast worker --db work.sqlite`
only when desired. Each worker renews its lease in a separate connection.
Workers can share the same local DB; SQLite is not safe as a shared
multi-host queue. `--once` handles one available job; `--drain` returns
when no job is currently due (including deferred retry jobs). A recurring
external tick is deliberately not installed by the package. Monitor the
job queue and explicitly publish/activate successful results.

## Local HTTP service

```sh
export POWERCAST_TOKEN="replace-with-a-local-secret"
powercast serve --db work.sqlite --port 8080
# In a separate terminal:
powercast worker --db work.sqlite
```

The API binds to loopback only. Set a private token in the environment; it is
not written to the repository. For isolated local development there is an
explicit `--allow-unauthenticated` option. Do not expose the reference API
directly to the internet. No TLS, multi-tenant authorization or public
deployment is included.

Use `Authorization: Bearer <token>` for all endpoints except health.
JSON POST requests require content type application/json, unique object
keys and bounded body size.

| Method | Path | Result |
|---|---|---|
| GET | /health | Liveness |
| GET | /v1/models | Available model names and versions |
| POST | /v1/jobs | Submit {"spec": job JSON, "key": idempotency key, "max_attempts": 3} |
| GET | /v1/jobs/{id} | State, result ID and error |
| GET | /v1/jobs/{id}/events | Attempt and state-transition audit |
| POST | /v1/jobs/{id}/cancel | Cancel; body {} |
| GET | /v1/artifacts/{id} | Immutable JSON artifact |
| POST | /v1/activate | Bootstrap or rollback; training_id, expected_generation, optional rollback |
| POST | /v1/promote | gate_id |
| POST | /v1/publish | forecast_id, uses server clock |
| GET | /v1/active?market=DAM&location=SYNTHETIC_HUB | Active model and generation |
| GET | /v1/latest?market=DAM&location=SYNTHETIC_HUB&max_age_seconds=3600 | Publication and staleness |
| GET | /v1/history?market=DAM&location=SYNTHETIC_HUB | Activation/publication history |
| GET | /v1/metrics | Job state counts |

Series query parameters may include product and unit. A valid job submission
returns 202; worker errors are visible in job state rather than blocking the
HTTP request. Generation and idempotency conflicts return 409. Local
validation errors return 400 and missing resources 404. If the API returns a
stale publication, it must not be interpreted as a current prediction.

## Recovery and acceptance

- Failed validation: inspect the input and event history; correct the input
  and submit with a new key. Transient retries are bounded.
- Worker crash: the next worker reclaims the expired lease. An old worker
  cannot complete the reclaimed job. Cancellation does not kill model code.
- Model degradation: assess a challenger on fixed folds; a failed gate does
  not change activation. Roll back to a recorded prior model when appropriate.
- Delayed result: a superseded model or older origin cannot replace current
  publication. Read the stale flag and decide whether to abstain.
- Database: retain backups before deploying or upgrading; this reference
  has no managed backup/restore service or high-availability guarantee.
- Production acceptance: separately validate representative historical
  market data, adapter accuracy, availability vintages, feature coverage,
  load/concurrency, p95 latency, resource constraints, authentication,
  immutable deployment identity, operational recovery and cost limits.

No third-party compute, cloud storage, secret, scheduled automation or live
market order is created by installing or testing the package.
