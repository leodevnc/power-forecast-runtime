"""Market-neutral contracts. Delivery and availability are separate clocks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from enum import Enum
from math import isfinite
from zoneinfo import ZoneInfo

UTC = timezone.utc


def utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware datetime required")
    return value.astimezone(UTC)


def iso(value: datetime) -> str:
    return utc(value).isoformat()


def parse(value: str) -> datetime:
    return utc(datetime.fromisoformat(value))


def number(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value):
        raise ValueError("finite numeric value required")
    return float(value)


class Market(str, Enum):
    DAM = "DAM"
    RTM = "RTM"

    @property
    def minutes(self) -> int:
        return 60 if self is Market.DAM else 15


@dataclass(frozen=True)
class Series:
    market: Market
    location: str
    product: str = "energy"
    unit: str = "USD/MWh"

    def __post_init__(self):
        if not isinstance(self.market, Market):
            raise ValueError("market must be DAM or RTM")
        if not all(isinstance(x, str) and x.strip() for x in (self.location, self.product, self.unit)):
            raise ValueError("nonempty series fields required")

    @property
    def step(self) -> timedelta:
        return timedelta(minutes=self.market.minutes)

    def to_dict(self) -> dict:
        return dict(market=self.market.value, location=self.location, product=self.product, unit=self.unit)

    @classmethod
    def from_dict(cls, data: dict) -> Series:
        return cls(Market(data["market"]), data["location"], data["product"], data["unit"])

    def check_grid(self, value: datetime) -> datetime:
        value = utc(value)
        if value.minute % self.market.minutes or value.second or value.microsecond:
            raise ValueError("delivery must be aligned to market interval")
        return value


def market_day(series: Series, day: date, zone: str) -> tuple[datetime, ...]:
    """Enumerate in UTC between consecutive local midnights, including DST folds."""
    tz = ZoneInfo(zone)
    start = datetime.combine(day, time.min, tz).astimezone(UTC)
    stop = datetime.combine(day + timedelta(days=1), time.min, tz).astimezone(UTC)
    if (stop - start) % series.step:
        raise ValueError("local day is not divisible by market resolution")
    return tuple(start + i * series.step for i in range((stop - start) // series.step))


@dataclass(frozen=True)
class Observation:
    series: Series
    delivery: datetime
    available_at: datetime
    value: float

    def __post_init__(self):
        object.__setattr__(self, "delivery", self.series.check_grid(self.delivery))
        object.__setattr__(self, "available_at", utc(self.available_at))
        object.__setattr__(self, "value", number(self.value))

    def to_dict(self) -> dict:
        return dict(series=self.series.to_dict(), delivery=iso(self.delivery),
                    available_at=iso(self.available_at), value=self.value)


@dataclass(frozen=True)
class ForecastRequest:
    series: Series
    as_of: datetime
    targets: tuple[datetime, ...]
    quantiles: tuple[float, ...] = (0.5,)

    def __post_init__(self):
        cutoff = utc(self.as_of)
        targets = tuple(self.series.check_grid(t) for t in self.targets)
        q = tuple(number(x) for x in self.quantiles)
        if not targets or len(targets) > 10000 or targets[0] < cutoff:
            raise ValueError("nonempty future target grid required")
        if any(b - a != self.series.step for a, b in zip(targets, targets[1:])):
            raise ValueError("targets must be consecutive and unique")
        if not q or any(not 0 < x < 1 for x in q) or sorted(set(q)) != list(q):
            raise ValueError("quantiles must be unique, increasing and within (0,1)")
        object.__setattr__(self, "as_of", cutoff)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "quantiles", q)

    def to_dict(self) -> dict:
        return dict(series=self.series.to_dict(), as_of=iso(self.as_of),
                    targets=[iso(x) for x in self.targets], quantiles=list(self.quantiles))


@dataclass(frozen=True)
class Forecast:
    delivery: datetime
    values: tuple[float, ...]

    def __post_init__(self):
        values = tuple(number(x) for x in self.values)
        if not values or sorted(values) != list(values):
            raise ValueError("forecast quantiles must not cross")
        object.__setattr__(self, "delivery", utc(self.delivery))
        object.__setattr__(self, "values", values)

    def to_dict(self) -> dict:
        return dict(delivery=iso(self.delivery), values=list(self.values))
