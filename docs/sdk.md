# SDK and adapter guide

A forecasting model library is responsible for estimators and training
algorithms. Power Forecast Runtime is responsible for the service execution
contract: when data is eligible, how the model is invoked, what is stored,
and how an operator can run and replace it. A model implementation need not
know whether it is called from Python, CLI or the job API.

## Point or quantile adapter

```python
from powercast import Forecast

class ConstantModel:
    name = "constant-mean"
    version = "1"

    def fit(self, dataset):
        if not dataset.rows:
            raise ValueError("no training rows")
        return {"value": sum(r.value for r in dataset.rows)/len(dataset.rows)}

    def predict(self, state, request):
        if request.quantiles != (0.5,):
            raise ValueError("point forecasts only")
        return tuple(Forecast(t, (state["value"],)) for t in request.targets)
```

Register the adapter via `Runtime(store, source, [ConstantModel()])`.
The version must change whenever the model code, configuration or state
semantics change. Use deterministic seeds and capture the framework/runtime
version and dependency manifest for reproducibility in a deployed system.

A quantile-capable adapter returns one value per requested probability in
increasing order, with exactly one forecast per target. Crossing quantiles,
non-finite values and wrong delivery grids are rejected. The included
empirical-quantile baseline takes linear interpolated sample quantiles over
its contiguous history window. It is not guaranteed to be calibrated.

## Feature-aware model

Implement the FeatureModel protocol instead of the point model contract:
`feature_names: tuple[str, ...]`, `lead_steps: tuple[int, ...]`,
`fit_examples(tuple[Example, ...]) -> dict`, and
`predict_features(state, request, tuple[FeatureVector, ...]) -> tuple[Forecast, ...]`.
Each Example contains its historical origin, target delivery, versioned
feature observations and label. Predict receives feature vectors selected at
the request cutoff. Include lead and feature schema in adapter versioning.

See [Ridge](../src/powercast/linear.py) for a fitted standardized
lead-specific ridge regression that estimates coefficients without any
external runtime dependency. For more sophisticated models, adapters can
invoke their installed ML library and return numeric parameters or model
asset identifiers.

## Model binaries

JSON state is the portable envelope. A trusted external adapter can receive
a Store in its constructor and store explicitly encoded model weights using
`store.put_bytes(payload)` (up to 16 MiB for this reference backend).
Return the SHA-256 identifier and format/version in the JSON state. At
inference, use `store.get_bytes(identifier)`, verify the expected format and
decode using a safe loader. The store verifies bytes against the content
hash and does not deserialize code. Do not load arbitrary untrusted pickle
or executable model assets. For larger weights, implement a trusted
object-store port with immutable object versions and checksums.

## Worker catalog

The default CLI catalog contains last-value, trailing-mean, seasonal-naive,
empirical-quantile and ridge adapters. Use `powercast models` to list exact
version IDs. Supply the same trusted model recipe file to every API/worker
process using `--model-config`:

```json
[
  {"type":"last-value","params":{}},
  {"type":"trailing-mean","params":{"window":12}},
  {"type":"ridge","params":{"feature_names":["temperature","load"],"lead_steps":[1,2,3,4],"alpha":0.1}}
]
```

The config loader only allows built-in adapter types and known parameters.
For a trusted custom adapter call `Runtime`, `worker.run`, or
`service.create_server` with your adapter objects from Python. Persist or
reconstruct its identity and any asset references so a restarted worker can
load the same recipe. The HTTP API does not accept arbitrary Python modules,
file paths, shell commands, or serialized executable models.
