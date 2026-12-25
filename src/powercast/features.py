"""Known-future covariates with historical issue-time selection."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Protocol

from .contracts import Series, ForecastRequest, Forecast, iso, utc, number
from .data import MemorySource, Snapshot


@dataclass(frozen=True)
class FeatureObservation:
    series: Series
    name: str
    valid_at: datetime
    available_at: datetime
    value: float

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("feature name required")
        object.__setattr__(self, "valid_at", self.series.check_grid(self.valid_at))
        object.__setattr__(self, "available_at", utc(self.available_at))
        object.__setattr__(self, "value", number(self.value))

    def to_dict(self) -> dict:
        return dict(series=self.series.to_dict(), name=self.name, valid_at=iso(self.valid_at),
                    available_at=iso(self.available_at), value=self.value)


class BundleSource(MemorySource):
    def __init__(self, rows, features: Iterable[FeatureObservation] = ()):
        super().__init__(rows)
        self._features = tuple(features)

    def features(self, series: Series) -> Iterable[FeatureObservation]:
        return (row for row in self._features if row.series == series)


@dataclass(frozen=True)
class FeatureVector:
    delivery: datetime
    as_of: datetime
    values: tuple[FeatureObservation, ...]

    def to_dict(self) -> dict:
        return dict(delivery=iso(self.delivery), as_of=iso(self.as_of),
                    values=[v.to_dict() for v in self.values])


@dataclass(frozen=True)
class Example:
    inputs: FeatureVector
    label: float

    def to_dict(self) -> dict:
        return dict(inputs=self.inputs.to_dict(), label=self.label)


class FeatureModel(Protocol):
    name: str
    version: str
    feature_names: tuple[str, ...]
    lead_steps: tuple[int, ...]

    def fit_examples(self, examples: tuple[Example, ...]) -> dict: ...
    def predict_features(self, state: dict, request: ForecastRequest,
                         vectors: tuple[FeatureVector, ...]) -> tuple[Forecast, ...]: ...


class FeatureIndex:
    def __init__(self, source, series: Series):
        self._rows: dict[tuple[str, datetime], dict[datetime, FeatureObservation]] = {}
        if not hasattr(source, "features"):
            return
        for row in source.features(series):
            if row.series != series:
                raise ValueError("feature source returned wrong series")
            versions = self._rows.setdefault((row.name, row.valid_at), {})
            prior = versions.get(row.available_at)
            if prior and prior != row:
                raise ValueError("conflicting feature revisions")
            versions[row.available_at] = row

    def vector(self, delivery: datetime, cutoff: datetime, names: tuple[str, ...]) -> FeatureVector | None:
        values = []
        for name in names:
            versions = self._rows.get((name, delivery), {})
            eligible = [issued for issued in versions if issued <= cutoff]
            if not eligible:
                return None
            values.append(versions[max(eligible)])
        return FeatureVector(delivery, cutoff, tuple(values))


def training_examples(source, dataset: Snapshot, model: FeatureModel) -> tuple[Example, ...]:
    """Use features available at historical forecast origin, not training time."""
    if not model.feature_names or len(set(model.feature_names)) != len(model.feature_names):
        raise ValueError("feature names must be nonempty and unique")
    if not model.lead_steps or any(type(i) is not int or i < 0 for i in model.lead_steps):
        raise ValueError("nonnegative integer lead steps required")
    if len(set(model.lead_steps)) != len(model.lead_steps):
        raise ValueError("lead steps must be unique")
    index = FeatureIndex(source, dataset.series)
    out = []
    for row in dataset.rows:
        for lead in model.lead_steps:
            origin = row.delivery - lead * dataset.series.step
            inputs = index.vector(row.delivery, origin, model.feature_names)
            if inputs is not None:
                out.append(Example(inputs, row.value))
    if not out:
        raise ValueError("no eligible supervised examples")
    return tuple(out)


def forecast_vectors(source, request: ForecastRequest, model: FeatureModel) -> tuple[FeatureVector, ...]:
    index = FeatureIndex(source, request.series)
    out = []
    for delivery in request.targets:
        lead = delivery - request.as_of
        if lead % request.series.step or lead // request.series.step not in model.lead_steps:
            raise ValueError("forecast lead outside trained feature-model contract")
        inputs = index.vector(delivery, request.as_of, model.feature_names)
        if inputs is None:
            raise ValueError("missing eligible forecast feature")
        out.append(inputs)
    return tuple(out)


def frozen_source(source, series: Series) -> BundleSource:
    return BundleSource(tuple(source.observations(series)),
                        tuple(source.features(series)) if hasattr(source, "features") else ())
