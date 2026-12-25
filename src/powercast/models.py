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


@dataclass(frozen=True)
class SeasonalNaive:
    period: int = 24
    name: str = "seasonal-naive"

    def __post_init__(self):
        if type(self.period) is not int or self.period < 1:
            raise ValueError("positive integer period required")

    @property
    def version(self) -> str:
        return f"1-period-{self.period}"

    def fit(self, dataset: Snapshot) -> dict:
        from .contracts import iso
        rows = dataset.rows[-self.period:]
        if len(rows) != self.period or any(b.delivery-a.delivery != dataset.series.step
                                            for a, b in zip(rows, rows[1:])):
            raise ValueError("incomplete seasonal history")
        return {"start": iso(rows[0].delivery), "values": [r.value for r in rows]}

    def predict(self, state: dict, request: ForecastRequest) -> tuple[Forecast, ...]:
        from .contracts import parse
        if request.quantiles != (0.5,):
            raise ValueError("seasonal baseline supports point forecasts only")
        start = parse(state["start"])
        return tuple(Forecast(t, (state["values"][((t-start)//request.series.step) % self.period],))
                     for t in request.targets)


@dataclass(frozen=True)
class EmpiricalQuantile:
    """Unconditional historical distribution, an explicit probabilistic baseline."""
    window: int = 48
    name: str = "empirical-quantile"

    def __post_init__(self):
        if type(self.window) is not int or self.window < 2:
            raise ValueError("quantile window must be at least two")

    @property
    def version(self) -> str:
        return f"1-window-{self.window}"

    def fit(self, dataset: Snapshot) -> dict:
        rows=dataset.rows[-self.window:]
        if len(rows)!=self.window or any(b.delivery-a.delivery != dataset.series.step
                                          for a,b in zip(rows,rows[1:])):
            raise ValueError("incomplete quantile history")
        return {"sorted_prices":sorted(row.value for row in rows)}

    def predict(self, state: dict, request: ForecastRequest) -> tuple[Forecast, ...]:
        from math import floor, ceil
        values=state["sorted_prices"]
        n=len(values)
        result=[]
        for q in request.quantiles:
            index=(n-1)*q
            lo,hi=floor(index),ceil(index)
            fraction=index-lo
            result.append((1-fraction)*values[lo]+fraction*values[hi])
        return tuple(Forecast(t,tuple(result)) for t in request.targets)
