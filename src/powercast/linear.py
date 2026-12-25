"""A dependency-free regularized linear adapter for known-future covariates.

This is a real fitted regression model, not a claim of market forecasting skill.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import fsum, sqrt

from .contracts import Forecast, ForecastRequest, number
from .features import Example, FeatureVector
from .store import digest


def solve(matrix: list[list[float]], target: list[float]) -> list[float]:
    """Pivoted elimination for a small, regularized dense linear system."""
    n = len(target)
    a = [list(row) + [y] for row, y in zip(matrix, target)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(a[i][col]))
        a[col], a[pivot] = a[pivot], a[col]
        d = a[col][col]
        if abs(d) < 1e-12:
            raise ValueError("singular linear system")
        a[col] = [x/d for x in a[col]]
        for row in range(n):
            if row != col:
                m = a[row][col]
                a[row] = [x-m*y for x, y in zip(a[row], a[col])]
    return [number(row[-1]) for row in a]


@dataclass(frozen=True)
class Ridge:
    feature_names: tuple[str, ...] = ("temperature",)
    lead_steps: tuple[int, ...] = (1, 2, 3, 4)
    alpha: float = 0.01
    name: str = "ridge"

    def __post_init__(self):
        names = tuple(self.feature_names)
        leads = tuple(self.lead_steps)
        alpha = number(self.alpha)
        if not names or len(names) > 32 or len(set(names)) != len(names) or any(
                not isinstance(x, str) or not x for x in names):
            raise ValueError("1 to 32 unique feature names required")
        if not leads or len(set(leads)) != len(leads) or any(type(x) is not int or x < 0 for x in leads):
            raise ValueError("unique nonnegative lead steps required")
        if alpha <= 0:
            raise ValueError("positive alpha required")
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "lead_steps", leads)
        object.__setattr__(self, "alpha", alpha)

    @property
    def version(self) -> str:
        return "1-" + digest(dict(features=self.feature_names, leads=self.lead_steps, alpha=self.alpha))

    def fit_examples(self, examples: tuple[Example, ...]) -> dict:
        # Each lead has its own training set and fit, so forecast horizons do not silently mix.
        by_lead = {}
        for ex in examples:
            seconds = int((ex.inputs.delivery-ex.inputs.as_of).total_seconds())
            by_lead.setdefault(seconds, []).append(ex)
        states = {}
        for lead, group in by_lead.items():
            p = len(self.feature_names)
            if len(group) < p + 2:
                continue
            x = [[v.value for v in ex.inputs.values] for ex in group]
            y = [ex.label for ex in group]
            means = [fsum(row[i] for row in x)/len(x) for i in range(p)]
            scales = [sqrt(fsum((row[i]-means[i])**2 for row in x)/len(x)) or 1.0
                      for i in range(p)]
            y_mean = fsum(y)/len(y)
            z = [[(v-m)/s for v, m, s in zip(row, means, scales)] for row in x]
            gram = [[fsum(row[i]*row[j] for row in z) + (self.alpha if i == j else 0)
                     for j in range(p)] for i in range(p)]
            rhs = [fsum(row[i]*(v-y_mean) for row, v in zip(z, y)) for i in range(p)]
            states[str(lead)] = dict(means=means, scales=scales, coef=solve(gram, rhs),
                                     intercept=y_mean, count=len(group))
        if len(states) != len(self.lead_steps):
            raise ValueError("insufficient feature training examples for every configured lead")
        return {"by_lead_seconds": states}

    def predict_features(self, state: dict, request: ForecastRequest,
                         vectors: tuple[FeatureVector, ...]) -> tuple[Forecast, ...]:
        if request.quantiles != (0.5,):
            raise ValueError("ridge supports point forecasts only")
        out = []
        for vector in vectors:
            lead = str(int((vector.delivery-vector.as_of).total_seconds()))
            if lead not in state["by_lead_seconds"]:
                raise ValueError("insufficient training coverage for requested lead")
            fit = state["by_lead_seconds"][lead]
            value = fit["intercept"] + fsum(c*(v.value-m)/s for c,v,m,s in
                                           zip(fit["coef"],vector.values,fit["means"],fit["scales"]))
            out.append(Forecast(vector.delivery,(value,)))
        return tuple(out)
