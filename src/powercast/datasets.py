"""Explicit normalized CSV adapter and immutable imported datasets.

CSV is a transport contract, not an ERCOT report parser. Source-provided
availability timestamps are required; the adapter never invents vintages.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Iterable

from .contracts import Observation, Series, parse
from .features import FeatureObservation, BundleSource
from .store import Store, canonical

PRICE_COLUMNS = {"market", "location", "product", "unit", "delivery", "available_at", "value"}
FEATURE_COLUMNS = {"market", "location", "product", "unit", "name", "valid_at", "available_at", "value"}


def _series(row: dict) -> Series:
    return Series.from_dict({k: row[k] for k in ("market", "location", "product", "unit")})


def _price(row: dict) -> Observation:
    series = Series.from_dict(row["series"]) if "series" in row else _series(row)
    return Observation(series, parse(row["delivery"]), parse(row["available_at"]), float(row["value"]))


def _feature(row: dict) -> FeatureObservation:
    series = Series.from_dict(row["series"]) if "series" in row else _series(row)
    return FeatureObservation(series, row["name"], parse(row["valid_at"]), parse(row["available_at"]),
                              float(row["value"]))


def _read_csv(path: str | Path, columns: set[str], convert: Callable) -> list:
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(reader.fieldnames) != len(columns) or set(reader.fieldnames) != columns:
            raise ValueError("unexpected CSV schema")
        out = []
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("wrong column count")
                out.append(convert(row))
            except (ValueError, KeyError, TypeError, OverflowError) as e:
                raise ValueError(f"invalid CSV row {reader.line_num}: {e}") from e
        return out


def _unique(values: Iterable, key) -> list[dict]:
    records = {}
    for value in values:
        identity = key(value)
        if identity in records and records[identity] != value:
            raise ValueError("conflicting rows at same vintage")
        records[identity] = value
    return sorted((row.to_dict() for row in records.values()), key=canonical)


def import_rows(store: Store, rows: Iterable[Observation],
                features: Iterable[FeatureObservation] = ()) -> str:
    prices = _unique(rows, lambda r: (r.series, r.delivery, r.available_at))
    if not prices:
        raise ValueError("price dataset must not be empty")
    covariates = _unique(features, lambda r: (r.series, r.name, r.valid_at, r.available_at))
    return store.put(dict(kind="dataset", schema=1, prices=prices, features=covariates))


def import_csv(store: Store, prices: str | Path, features: str | Path | None = None) -> str:
    return import_rows(store, _read_csv(prices, PRICE_COLUMNS, _price),
                       _read_csv(features, FEATURE_COLUMNS, _feature) if features else ())


def source_from_dataset(store: Store, dataset_id: str) -> BundleSource:
    data = store.get(dataset_id)
    if data.get("kind") != "dataset" or data.get("schema") != 1:
        raise ValueError("expected dataset v1 artifact")
    return BundleSource((_price(row) for row in data["prices"]),
                        (_feature(row) for row in data["features"]))
