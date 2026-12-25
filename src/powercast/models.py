"""SDK contract: adapters own fitting, state encoding and estimation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from math import fsum

from .contracts import Forecast, ForecastRequest, number
from .data import Snapshot


class Model(Protocol):
    """JSON-safe state; identity must change when execution semantics change."""
    name: str
    version: str

    def fit(self, dataset: Snapshot) -> dict: ...
    def predict(self, state: dict, request: ForecastRequest) -> tuple[Forecast, ...]: ...


@dataclass(frozen=True)
class LastValue:
    name: str = "last-value"
    version: str = "1"

    def fit(self, dataset: Snapshot) -> dict:
        if not dataset.rows:
            raise ValueError("no training observations")
        return {"last": dataset.rows[-1].value}

    def predict(self, state: dict, request: ForecastRequest) -> tuple[Forecast, ...]:
        if request.quantiles != (0.5,):
            raise ValueError("last-value baseline supports point forecasts only")
        return tuple(Forecast(t, (number(state["last"]),)) for t in request.targets)


@dataclass(frozen=True)
class TrailingMean:
    window: int = 4
    name: str = "trailing-mean"

    def __post_init__(self):
        if isinstance(self.window, bool) or not isinstance(self.window, int) or self.window <= 0:
            raise ValueError("positive integer window required")

    @property
    def version(self) -> str:
        return f"1-window-{self.window}"

    def fit(self, dataset: Snapshot) -> dict:
        rows = dataset.rows[-self.window:]
        if len(rows) < self.window:
            raise ValueError("insufficient observations")
        if any(b.delivery - a.delivery != dataset.series.step for a, b in zip(rows, rows[1:])):
            raise ValueError("trailing window contains a delivery gap")
        return {"mean": fsum(r.value for r in rows) / len(rows)}

    def predict(self, state: dict, request: ForecastRequest) -> tuple[Forecast, ...]:
        if request.quantiles != (0.5,):
            raise ValueError("trailing-mean baseline supports point forecasts only")
        return tuple(Forecast(t, (number(state["mean"]),)) for t in request.targets)
