"""Point-in-time revision selection. Adapters implement a read-only source port."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Protocol

from .contracts import Observation, Series, utc, iso


class Source(Protocol):
    def observations(self, series: Series) -> Iterable[Observation]: ...


@dataclass(frozen=True)
class Snapshot:
    series: Series
    cutoff: datetime
    rows: tuple[Observation, ...]

    def to_dict(self) -> dict:
        return dict(series=self.series.to_dict(), cutoff=iso(self.cutoff),
                    rows=[row.to_dict() for row in self.rows])


class MemorySource:
    def __init__(self, rows: Iterable[Observation]):
        self._rows = tuple(rows)

    def observations(self, series: Series) -> Iterable[Observation]:
        return (row for row in self._rows if row.series == series)


def snapshot(source: Source, series: Series, cutoff: datetime, *, history: bool) -> Snapshot:
    """Cutoff is inclusive. Training uses completed delivery intervals only.

    For scoring, use history=False and select an explicit evaluation grid later.
    Equal availability timestamps with conflicting prices are ambiguous and rejected.
    """
    cutoff = utc(cutoff)
    accepted: dict[tuple[datetime, datetime], Observation] = {}
    for row in source.observations(series):
        if row.series != series:
            raise ValueError("source returned wrong series")
        if row.available_at > cutoff or (history and row.delivery + series.step > cutoff):
            continue
        key = (row.delivery, row.available_at)
        if key in accepted and accepted[key] != row:
            raise ValueError("conflicting revisions at identical availability")
        accepted[key] = row
    latest: dict[datetime, Observation] = {}
    for row in accepted.values():
        prior = latest.get(row.delivery)
        if prior is None or prior.available_at < row.available_at:
            latest[row.delivery] = row
    return Snapshot(series, cutoff, tuple(latest[t] for t in sorted(latest)))
