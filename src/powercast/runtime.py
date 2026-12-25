"""Execution API. Model code, data providers and persistence are explicit ports."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import fsum, sqrt
from typing import Iterable

from .contracts import Forecast, ForecastRequest, Series, iso, parse, utc, number
from .data import Source, snapshot
from .features import FeatureModel, training_examples, forecast_vectors, frozen_source
from .metrics import score
from .models import Model
from .store import Store, Conflict


@dataclass(frozen=True)
class Fold:
    request: ForecastRequest
    truth_as_of: datetime

    def __post_init__(self):
        cutoff = utc(self.truth_as_of)
        if cutoff < self.request.targets[-1] + self.request.series.step:
            raise ValueError("truth cutoff must follow delivery completion")
        object.__setattr__(self, "truth_as_of", cutoff)


class Runtime:
    def __init__(self, store: Store, source: Source, models: Iterable[Model | FeatureModel]):
        self.store = store
        self.source = source
        self.models: dict[tuple[str, str], Model | FeatureModel] = {}
        for model in models:
            key = (model.name, model.version)
            if key in self.models:
                raise ValueError("duplicate model identity")
            self.models[key] = model

    def _adapter(self, name: str, version: str) -> Model | FeatureModel:
        return self.models[(name, version)]

    def train(self, series: Series, cutoff: datetime, name: str, version: str) -> str:
        data = snapshot(self.source, series, cutoff, history=True)
        if not data.rows:
            raise ValueError("no eligible observations")
        model = self._adapter(name, version)
        feature_id = None
        if hasattr(model, "fit_examples"):
            examples = training_examples(self.source, data, model)
            feature_id = self.store.put(dict(kind="training_features", series=series.to_dict(),
                                             cutoff=iso(cutoff), examples=[e.to_dict() for e in examples]))
            state = model.fit_examples(examples)
        else:
            state = model.fit(data)
        if not isinstance(state, dict):
            raise ValueError("model state must be a JSON object")
        data_id = self.store.put({"kind": "snapshot", **data.to_dict()})
        artifact = dict(kind="training", series=series.to_dict(), cutoff=iso(cutoff),
                        model=name, version=version, snapshot=data_id, state=state)
        if feature_id is not None:
            artifact["features"] = feature_id
        return self.store.put(artifact)

    def forecast(self, request: ForecastRequest, *, training_id: str | None = None,
                 pinned_generation: int | None = None) -> str:
        """Pin exactly one artifact and generation at start; no model hot swapping."""
        generation = pinned_generation
        if pinned_generation is not None and (training_id is None or type(pinned_generation) is not int or pinned_generation < 1):
            raise ValueError("valid explicit training/generation pin required")
        if training_id is None:
            training_id, generation = self.store.active(request.series.to_dict())
            if training_id is None:
                raise ValueError("no active model for series")
        trained = self.store.get(training_id)
        if trained.get("kind") != "training" or trained.get("series") != request.series.to_dict():
            raise ValueError("training artifact does not match requested series")
        if parse(trained["cutoff"]) > request.as_of:
            raise ValueError("training artifact from the future")
        model = self._adapter(trained["model"], trained["version"])
        feature_id = None
        if hasattr(model, "predict_features"):
            vectors = forecast_vectors(self.source, request, model)
            feature_id = self.store.put(dict(kind="forecast_features", request=request.to_dict(),
                                             vectors=[v.to_dict() for v in vectors]))
            predictions = tuple(model.predict_features(trained["state"], request, vectors))
        else:
            predictions = tuple(model.predict(trained["state"], request))
        if tuple(f.delivery for f in predictions) != request.targets or any(
                len(f.values) != len(request.quantiles) for f in predictions):
            raise ValueError("model output does not match request")
        artifact = dict(kind="forecast", request=request.to_dict(), training=training_id,
                        active_generation=generation, forecasts=[f.to_dict() for f in predictions])
        if feature_id is not None:
            artifact["features"] = feature_id
        return self.store.put(artifact)

    def evaluate(self, forecast_id: str, truth_as_of: datetime) -> str:
        """Evaluate a stored forecast independently of the active model."""
        artifact = self.store.get(forecast_id)
        if artifact.get("kind") != "forecast":
            raise ValueError("evaluation requires a forecast artifact")
        raw = artifact["request"]
        series = Series.from_dict(raw["series"])
        req = ForecastRequest(series, parse(raw["as_of"]),
                              tuple(parse(t) for t in raw["targets"]), tuple(raw["quantiles"]))
        # Reuse the fold timing guard even for single forecast evaluation.
        fold = Fold(req, truth_as_of)
        predictions = tuple(Forecast(parse(p["delivery"]), tuple(p["values"]))
                            for p in artifact["forecasts"])
        truth = snapshot(self.source, series, fold.truth_as_of, history=False)
        target_set = set(req.targets)
        truth_rows = tuple(row for row in truth.rows if row.delivery in target_set)
        truth_id = self.store.put(dict(kind="truth", series=series.to_dict(),
                                       cutoff=iso(fold.truth_as_of),
                                       rows=[row.to_dict() for row in truth_rows]))
        metrics = score(req, predictions, {row.delivery: row.value for row in truth_rows})
        return self.store.put(dict(kind="evaluation", forecast=forecast_id, truth=truth_id,
                                   metrics=metrics))

    def _folds(self, series: Series, folds: Iterable[Fold]) -> tuple[Fold, ...]:
        folds = tuple(folds)
        if not folds:
            raise ValueError("at least one backtest fold required")
        if any(f.request.series != series for f in folds):
            raise ValueError("folds must use the same series")
        if any(a.request.targets[-1] >= b.request.targets[0] or
               a.request.as_of >= b.request.as_of for a, b in zip(folds, folds[1:])):
            raise ValueError("folds must have increasing origins and nonoverlapping targets")
        if any(f.request.quantiles != folds[0].request.quantiles for f in folds):
            raise ValueError("fold quantiles must match")
        return folds

    def backtest(self, series: Series, folds: Iterable[Fold], name: str, version: str) -> str:
        """Refit per fold using only observations known at its decision cutoff."""
        folds = self._folds(series, folds)
        stable = Runtime(self.store, frozen_source(self.source, series), self.models.values())
        return stable._backtest(series, folds, name, version)

    def _backtest(self, series: Series, folds: tuple[Fold, ...], name: str, version: str) -> str:
        records = []
        for fold in folds:
            req = fold.request
            fit_id = self.train(series, req.as_of, name, version)
            forecast_id = self.forecast(req, training_id=fit_id)
            evaluation_id = self.evaluate(forecast_id, fold.truth_as_of)
            evaluated = self.store.get(evaluation_id)
            records.append(dict(training=fit_id, forecast=forecast_id, truth=evaluated["truth"],
                                evaluation=evaluation_id, metrics=evaluated["metrics"]))
        n = sum(r["metrics"]["count"] for r in records)
        overall = {"count": n, "pinball": {
            str(q): fsum(r["metrics"]["pinball"][str(q)] * r["metrics"]["count"]
                         for r in records) / n for q in folds[0].request.quantiles}}
        overall["calibration"] = {str(q): fsum(r["metrics"]["calibration"][str(q)] * r["metrics"]["count"]
                                                  for r in records)/n for q in folds[0].request.quantiles}
        if len(folds[0].request.quantiles)>1:
            overall["outer_interval"]={"nominal": folds[0].request.quantiles[-1]-folds[0].request.quantiles[0]}
            for k in ("coverage","mean_width"):
                overall["outer_interval"][k]=fsum(r["metrics"]["outer_interval"][k]*r["metrics"]["count"]
                                                    for r in records)/n
        if 0.5 in folds[0].request.quantiles:
            overall["rmse"]=sqrt(fsum(r["metrics"]["rmse"]**2*r["metrics"]["count"] for r in records)/n)
            for k in ("mae", "bias"):
                overall[k] = fsum(r["metrics"][k] * r["metrics"]["count"] for r in records) / n
        return self.store.put(dict(kind="backtest", series=series.to_dict(), model=name,
                                   version=version, folds=records, metrics=overall))

    def retrain(self, series: Series, cutoff: datetime, name: str, version: str,
                folds: Iterable[Fold], *, minimum_improvement: float = 0.0,
                pinned_training: str | None = None, pinned_generation: int | None = None) -> str:
        """Assess a challenger recipe against the active recipe, then train.

        Both recipes refit on identical vintage-aware folds. Promotion is separate.
        The gate evaluates historic recipe performance, not the final fitted artifact
        on unseen future data; it is not a production-readiness certificate.
        """
        cutoff = utc(cutoff)
        folds = self._folds(series, folds)
        improvement = number(minimum_improvement)
        if not 0 <= improvement <= 1:
            raise ValueError("minimum improvement must be in [0,1]")
        if 0.5 not in folds[0].request.quantiles:
            raise ValueError("MAE gate requires median forecasts")
        if cutoff < max(f.truth_as_of for f in folds):
            raise ValueError("retraining cutoff precedes evaluation truth")
        if (pinned_training is None) != (pinned_generation is None):
            raise ValueError("both active model pins are required")
        if pinned_training is None:
            current_id, generation = self.store.active(series.to_dict())
        else:
            current_id, generation = pinned_training, pinned_generation
        if current_id is None:
            raise ValueError("bootstrap an active model before retraining")
        current = self.store.get(current_id)
        if current.get("kind") != "training" or current.get("series") != series.to_dict():
            raise ValueError("baseline does not belong to series")
        if cutoff < parse(current["cutoff"]):
            raise ValueError("retraining cutoff precedes active model")
        stable = Runtime(self.store, frozen_source(self.source, series), self.models.values())
        baseline_id = stable._backtest(series, folds, current["model"], current["version"])
        candidate_id = stable._backtest(series, folds, name, version)
        base = self.store.get(baseline_id)["metrics"]["mae"]
        candidate = self.store.get(candidate_id)["metrics"]["mae"]
        # A zero-error baseline cannot be strictly improved.
        passed = base > 0 and candidate < base and candidate <= base * (1 - improvement)
        training_id = stable.train(series, cutoff, name, version)
        return self.store.put(dict(kind="retraining", series=series.to_dict(),
                                   expected_generation=generation, prior_training=current_id,
                                   candidate_training=training_id, baseline_backtest=baseline_id,
                                   candidate_backtest=candidate_id, minimum_improvement=improvement,
                                   baseline_mae=base, candidate_mae=candidate, passed=passed))

    def promote(self, gate_id: str) -> int:
        gate = self.store.get(gate_id)
        if gate.get("kind") != "retraining" or gate.get("passed") is not True:
            raise ValueError("promotion requires a passing retraining gate")
        if self.store.active(gate["series"]) != (gate["prior_training"], gate["expected_generation"]):
            raise Conflict("active model changed since assessment")
        return self.store.activate(gate["series"], gate["candidate_training"],
                                   expected_generation=gate["expected_generation"])
