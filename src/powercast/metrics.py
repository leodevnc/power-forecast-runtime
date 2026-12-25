"""Exact-grid point and quantile metrics. Incomplete truth is not scored."""
from math import fsum

from .contracts import Forecast, ForecastRequest, number


def score(request: ForecastRequest, forecasts: tuple[Forecast, ...], truth: dict) -> dict:
    if tuple(f.delivery for f in forecasts) != request.targets or any(
            len(f.values) != len(request.quantiles) for f in forecasts):
        raise ValueError("forecast output does not match requested grid/quantiles")
    if any(t not in truth for t in request.targets):
        raise ValueError("incomplete truth grid")
    actual = [number(truth[t]) for t in request.targets]
    n = len(actual)
    losses = {}
    for i, q in enumerate(request.quantiles):
        errors = [y - f.values[i] for y, f in zip(actual, forecasts)]
        losses[str(q)] = fsum(max(q * e, (q - 1) * e) for e in errors) / n
    result = {"count": n, "pinball": losses}
    if 0.5 in request.quantiles:
        i = request.quantiles.index(0.5)
        errors = [f.values[i] - y for y, f in zip(actual, forecasts)]
        result["mae"] = fsum(abs(e) for e in errors) / n
        result["bias"] = fsum(errors) / n
    return result
