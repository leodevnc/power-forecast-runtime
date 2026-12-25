"""Trusted startup configuration for model adapters; no request-side imports."""
from pathlib import Path
import json

from .models import LastValue, TrailingMean, SeasonalNaive, EmpiricalQuantile
from .linear import Ridge


def catalog(path: str | None = None) -> tuple:
    if path is None:
        return (LastValue(), TrailingMean(), SeasonalNaive(24), SeasonalNaive(96), EmpiricalQuantile(), Ridge())
    specs = json.loads(Path(path).read_text())
    if not isinstance(specs, list) or not specs:
        raise ValueError("model config must be a nonempty list")
    factories = {"last-value": LastValue, "trailing-mean": TrailingMean,
                 "seasonal-naive": SeasonalNaive, "empirical-quantile": EmpiricalQuantile, "ridge": Ridge}
    models = []
    for spec in specs:
        if not isinstance(spec, dict) or set(spec) != {"type", "params"} or not isinstance(spec["params"], dict):
            raise ValueError("model spec requires type and params")
        params = spec["params"]
        allowed = {"last-value": set(), "trailing-mean": {"window"}, "seasonal-naive": {"period"}, "empirical-quantile": {"window"},
                   "ridge": {"alpha", "feature_names", "lead_steps"}}
        if spec["type"] not in factories or set(params) - allowed[spec["type"]]:
            raise ValueError("unknown model type or parameter")
        models.append(factories[spec["type"]](**params))
    if len({(m.name, m.version) for m in models}) != len(models):
        raise ValueError("duplicate model identity")
    return tuple(models)


def describe(models) -> list[dict]:
    return [dict(name=m.name, version=m.version,
                 features=list(getattr(m, "feature_names", ())),
                 lead_steps=list(getattr(m, "lead_steps", ()))) for m in models]
