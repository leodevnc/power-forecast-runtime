"""Deterministic UTC schedule ticks with idempotent submission.

No background process is started implicitly. An operator runs tick periodically.
The latest due slot is selected; missed older slots are not silently replayed.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path

from .contracts import ForecastRequest, Series, iso, market_day, parse, utc
from .jobs import JobQueue, now_utc


def ceil_grid(series: Series, value: datetime) -> datetime:
    value = utc(value)
    floor = value.replace(minute=value.minute - value.minute % series.market.minutes,
                          second=0, microsecond=0)
    return floor if floor == value else floor + series.step


def tick(queue: JobQueue, rules: list[dict], *, now: datetime | None = None) -> list[dict]:
    current = utc(now or now_utc())
    result = []
    seen = set()
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("schedule rule object required")
        rule_id = rule["id"]
        interval = rule["interval_seconds"]
        if not isinstance(rule_id, str) or not rule_id or rule_id in seen or len(rule_id) > 80:
            raise ValueError("unique schedule IDs required")
        seen.add(rule_id)
        if type(interval) is not int or interval < 60:
            raise ValueError("schedule interval must be at least 60 seconds")
        anchor = parse(rule["anchor"])
        if current < anchor:
            continue
        slot = anchor + ((current-anchor)//timedelta(seconds=interval))*timedelta(seconds=interval)
        op = rule["operation"]
        series = Series.from_dict(rule["series"])
        spec = {"operation": op, "dataset_id": rule["dataset_id"]}
        if op == "train":
            spec.update(series=series.to_dict(), cutoff=iso(slot), name=rule["name"], version=rule["version"])
        elif op == "forecast":
            if "market_day_offset" in rule:
                from zoneinfo import ZoneInfo
                day = slot.astimezone(ZoneInfo(rule["timezone"])).date()
                offset = rule["market_day_offset"]
                if type(offset) is not int or not 0 <= offset <= 7:
                    raise ValueError("market day offset must be 0..7")
                targets = market_day(series, day + timedelta(days=offset), rule["timezone"])
            else:
                horizon, lead = rule["horizon_steps"], rule.get("lead_steps", 0)
                if type(horizon) is not int or not 1 <= horizon <= 10000 or type(lead) is not int or lead < 0:
                    raise ValueError("invalid forecast horizon/lead")
                start = ceil_grid(series, slot) + lead*series.step
                targets = tuple(start + i*series.step for i in range(horizon))
            req = ForecastRequest(series, slot, targets, tuple(rule.get("quantiles",(0.5,))))
            spec["request"] = req.to_dict()
        elif op == "retrain":
            count = rule["fold_count"]
            steps = rule["fold_steps"]
            stride = rule.get("stride_steps", steps)
            lead = rule.get("lead_steps", 0)
            delay = rule.get("truth_delay_steps", 0)
            if any(type(x) is not int for x in (count,steps,stride,lead,delay)) or not (
                    1 <= count <= 1000 and 1 <= steps <= 10000 and stride >= steps and lead >= 0 and delay >= 0):
                raise ValueError("invalid retraining fold schedule")
            end = ceil_grid(series, slot)
            if end > slot:
                end -= series.step
            end -= delay * series.step
            fold_specs = []
            for index in reversed(range(count)):
                stop = end - index*stride*series.step
                start = stop - steps*series.step
                origin = start - lead*series.step
                req = ForecastRequest(series, origin, tuple(start+i*series.step for i in range(steps)),
                                      tuple(rule.get("quantiles",(0.5,))))
                fold_specs.append({"request":req.to_dict(),"truth_as_of":iso(stop+delay*series.step)})
            spec.update(series=series.to_dict(), cutoff=iso(slot), name=rule["name"],
                        version=rule["version"], folds=fold_specs,
                        minimum_improvement=rule.get("minimum_improvement",0.0))
        else:
            raise ValueError("schedule operation must be train, forecast or retrain")
        job_id = queue.submit(spec, f"schedule:{rule_id}:{iso(slot)}", now=current)
        result.append(dict(schedule_id=rule_id, slot=iso(slot), job_id=job_id))
    return result


def rules_from_file(path: str) -> list[dict]:
    rules = json.loads(Path(path).read_text())
    if not isinstance(rules, list):
        raise ValueError("schedule configuration must be a list")
    return rules
