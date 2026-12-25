import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass

from powercast import (Conflict, Fold, Forecast, ForecastRequest, LastValue, Market,
                       MemorySource, Observation, Runtime, Series, Store, TrailingMean, market_day)
from powercast.data import snapshot
from powercast.metrics import score

UTC = timezone.utc
START = datetime(2026, 1, 1, tzinfo=UTC)
SERIES = Series(Market.DAM, "HUB")
RT = Series(Market.RTM, "HUB")


def hour(i):
    return START + timedelta(hours=i)


def rows():
    return [Observation(SERIES, hour(i), hour(i+1), v)
            for i, v in enumerate([-10, 10, 10, 50] * 8)]


def req(i, n=4, quantiles=(0.5,), series=SERIES):
    return ForecastRequest(series, hour(i), tuple(hour(i)+j*series.step for j in range(n)), quantiles)


def folds():
    return [Fold(req(i), hour(i+4)) for i in (8, 12, 16)]


@dataclass(frozen=True)
class QuantileDemo:
    name: str = "quantile-example"
    version: str = "1"

    def fit(self, dataset):
        return {"center": dataset.rows[-1].value}

    def predict(self, state, request):
        return tuple(Forecast(t, tuple(state["center"] + 10*(q-0.5) for q in request.quantiles))
                     for t in request.targets)


class ContractTests(unittest.TestCase):
    def test_dst_counts_and_fold(self):
        self.assertEqual(len(market_day(SERIES, date(2026, 3, 8), "America/Chicago")), 23)
        self.assertEqual(len(market_day(RT, date(2026, 3, 8), "America/Chicago")), 92)
        self.assertEqual(len(market_day(RT, date(2026, 1, 25), "America/Chicago")), 96)
        fall = market_day(RT, date(2026, 11, 1), "America/Chicago")
        self.assertEqual(len(fall), 100)
        self.assertEqual(len(set(fall)), 100)

    def test_utc_normalization(self):
        self.assertEqual(Observation(SERIES, hour(1).astimezone(timezone(timedelta(hours=-6))),
                                     hour(2), 0).delivery, hour(1))

    def test_reject_naive_misaligned_and_boolean(self):
        with self.assertRaises(ValueError):
            Observation(SERIES, datetime(2026, 1, 1), hour(1), 2)
        with self.assertRaises(ValueError):
            Observation(SERIES, START + timedelta(minutes=15), hour(1), 2)
        for bad in (True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Observation(SERIES, START, hour(1), bad)

    def test_request_rejects_bad_grids(self):
        for target in ((hour(8), hour(8)), (hour(8), hour(10)), (hour(7),), ()):
            with self.assertRaises(ValueError):
                ForecastRequest(SERIES, hour(8), target)

    def test_request_rejects_bad_quantiles(self):
        for q in ((0.5, 0.5), (0, 0.5), (0.9, 0.1), (True,)):
            with self.assertRaises(ValueError):
                req(8, quantiles=q)

    def test_quantile_crossing_rejected(self):
        with self.assertRaises(ValueError):
            Forecast(hour(8), (30, 20))

    def test_rt_quarter_grid(self):
        self.assertEqual(req(8, series=RT).targets[3], hour(8) + timedelta(minutes=45))

    def test_metric_coverage_and_values(self):
        r = req(8, n=2, quantiles=(0.1, 0.5, 0.9))
        p = (Forecast(hour(8), (-20, 0, 20)), Forecast(hour(9), (-20, 0, 20)))
        result = score(r, p, {hour(8): -10, hour(9): 10})
        self.assertEqual(result["mae"], 10)
        self.assertEqual(result["bias"], 0)
        self.assertAlmostEqual(result["pinball"]["0.1"], 2)
        self.assertAlmostEqual(result["pinball"]["0.9"], 2)
        with self.assertRaises(ValueError):
            score(r, p, {hour(8): -10})


class SnapshotTests(unittest.TestCase):
    def test_revision_boundary_and_completed_delivery(self):
        source = MemorySource(rows() + [
            Observation(SERIES, hour(0), hour(8), 100),
            Observation(SERIES, hour(0), hour(9), 999),
            Observation(SERIES, hour(12), hour(2), 200),
        ])
        a = snapshot(source, SERIES, hour(7), history=True)
        b = snapshot(source, SERIES, hour(8), history=True)
        self.assertEqual(a.rows[0].value, -10)
        self.assertEqual(b.rows[0].value, 100)
        self.assertEqual(len(b.rows), 8)

    def test_unavailable_label_rejected_by_snapshot(self):
        data = snapshot(MemorySource(rows()), SERIES, hour(7), history=False)
        self.assertNotIn(hour(7), [r.delivery for r in data.rows])

    def test_conflicting_revisions_rejected(self):
        source = MemorySource(rows() + [Observation(SERIES, START, hour(1), 12)])
        with self.assertRaises(ValueError):
            snapshot(source, SERIES, hour(8), history=True)

    def test_exact_duplicates_deduplicate(self):
        data = snapshot(MemorySource(rows()+rows()), SERIES, hour(8), history=True)
        self.assertEqual(len(data.rows), 8)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.source = MemorySource(rows())
        self.runtime = Runtime(self.store, self.source, [LastValue(), TrailingMean(), QuantileDemo()])

    def tearDown(self):
        self.store.close()

    def activate_baseline(self):
        fit = self.runtime.train(SERIES, hour(8), "last-value", "1")
        self.store.activate(SERIES.to_dict(), fit, expected_generation=0)
        return fit

    def test_idempotent_training_and_snapshot_lineage(self):
        a = self.runtime.train(SERIES, hour(8), "last-value", "1")
        b = self.runtime.train(SERIES, hour(8), "last-value", "1")
        self.assertEqual(a, b)
        data = self.store.get(self.store.get(a)["snapshot"])
        self.assertEqual(len(data["rows"]), 8)

    def test_no_active_and_future_training(self):
        with self.assertRaises(ValueError):
            self.runtime.forecast(req(8))
        a = self.runtime.train(SERIES, hour(9), "last-value", "1")
        with self.assertRaises(ValueError):
            self.runtime.forecast(req(8), training_id=a)

    def test_predict_uses_pinned_generation(self):
        a = self.activate_baseline()
        out = self.store.get(self.runtime.forecast(req(8)))
        self.assertEqual(out["training"], a)
        self.assertEqual(out["active_generation"], 1)
        self.assertEqual(out["forecasts"][0]["values"], [50.0])

    def test_quantiles_adapter_contract(self):
        a = self.runtime.train(SERIES, hour(8), "quantile-example", "1")
        forecast = self.store.get(self.runtime.forecast(req(8, quantiles=(0.1, 0.5, 0.9)), training_id=a))
        self.assertEqual(forecast["forecasts"][0]["values"], [46, 50, 54])

    def test_point_baseline_rejects_uncertainty_request(self):
        a = self.activate_baseline()
        with self.assertRaises(ValueError):
            self.runtime.forecast(req(8, quantiles=(0.1, 0.5, 0.9)), training_id=a)

    def test_wrong_series_prediction(self):
        a = self.activate_baseline()
        with self.assertRaises(ValueError):
            self.runtime.forecast(req(8, series=RT), training_id=a)

    def test_no_training_and_noncontiguous_window(self):
        with self.assertRaises(ValueError):
            self.runtime.train(SERIES, START, "last-value", "1")
        partial = Runtime(self.store, MemorySource([x for x in rows() if x.delivery != hour(6)]),
                          [TrailingMean()])
        with self.assertRaises(ValueError):
            partial.train(SERIES, hour(8), "trailing-mean", "1-window-4")

    def test_evaluate_pinned_forecast_after_activation_changes(self):
        first = self.activate_baseline()
        forecast_id = self.runtime.forecast(req(8))
        new = self.runtime.train(SERIES, hour(12), "trailing-mean", "1-window-4")
        self.store.activate(SERIES.to_dict(), new, expected_generation=1)
        evaluation = self.store.get(self.runtime.evaluate(forecast_id, hour(12)))
        self.assertEqual(evaluation["metrics"]["mae"], 35)
        self.assertEqual(self.store.get(evaluation["forecast"])["training"], first)
        with self.assertRaises(ValueError):
            self.runtime.evaluate(forecast_id, hour(11))

    def test_walkforward_comparison_known_values(self):
        a = self.store.get(self.runtime.backtest(SERIES, folds(), "last-value", "1"))
        b = self.store.get(self.runtime.backtest(SERIES, folds(), "trailing-mean", "1-window-4"))
        self.assertEqual(a["metrics"]["mae"], 35)
        self.assertEqual(b["metrics"]["mae"], 17.5)
        self.assertEqual(b["metrics"]["count"], 12)
        self.assertEqual([x["truth"] for x in a["folds"]], [x["truth"] for x in b["folds"]])

    def test_late_revision_does_not_change_historical_forecast_or_truth(self):
        before = self.runtime.backtest(SERIES, folds(), "last-value", "1")
        revised = Runtime(self.store, MemorySource(rows()+[
            Observation(SERIES, hour(7), hour(100), 999),
            Observation(SERIES, hour(11), hour(100), 999),
        ]), [LastValue()])
        self.assertEqual(before, revised.backtest(SERIES, folds(), "last-value", "1"))

    def test_incomplete_truth_is_not_scored(self):
        data = [x for x in rows() if x.delivery != hour(9)]
        partial = Runtime(self.store, MemorySource(data), [LastValue()])
        with self.assertRaisesRegex(ValueError, "incomplete truth"):
            partial.backtest(SERIES, folds(), "last-value", "1")

    def test_fold_overlap_and_truth_cutoff(self):
        with self.assertRaises(ValueError):
            Fold(req(8), hour(11))
        with self.assertRaises(ValueError):
            self.runtime.backtest(SERIES, [Fold(req(8), hour(12)), Fold(req(9), hour(13))],
                                  "last-value", "1")

    def test_retrain_promote_and_reject_replay(self):
        a = self.activate_baseline()
        gate = self.runtime.retrain(SERIES, hour(24), "trailing-mean", "1-window-4",
                                    folds(), minimum_improvement=0.4)
        data = self.store.get(gate)
        self.assertTrue(data["passed"])
        self.assertEqual(self.store.active(SERIES.to_dict()), (a, 1))
        self.assertEqual(self.runtime.promote(gate), 2)
        self.assertEqual(self.store.active(SERIES.to_dict()), (data["candidate_training"], 2))
        with self.assertRaises(Conflict):
            self.runtime.promote(gate)

    def test_failed_gate_cannot_promote(self):
        a = self.activate_baseline()
        gate = self.runtime.retrain(SERIES, hour(24), "trailing-mean", "1-window-4",
                                    folds(), minimum_improvement=0.9)
        self.assertFalse(self.store.get(gate)["passed"])
        with self.assertRaises(ValueError):
            self.runtime.promote(gate)
        self.assertEqual(self.store.active(SERIES.to_dict()), (a, 1))

    def test_stale_activation_and_explicit_rollback(self):
        old = self.activate_baseline()
        new = self.runtime.train(SERIES, hour(24), "last-value", "1")
        self.store.activate(SERIES.to_dict(), new, expected_generation=1)
        with self.assertRaises(Conflict):
            self.store.activate(SERIES.to_dict(), old, expected_generation=1)
        with self.assertRaises(Conflict):
            self.store.activate(SERIES.to_dict(), old, expected_generation=2)
        self.assertEqual(self.store.activate(SERIES.to_dict(), old, expected_generation=2,
                                             allow_older=True), 3)

    def test_retrain_cutoff_guard(self):
        self.activate_baseline()
        with self.assertRaises(ValueError):
            self.runtime.retrain(SERIES, hour(19), "trailing-mean", "1-window-4", folds())

    def test_cas_shared_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db.sqlite"
            with Store(path) as s1, Store(path) as s2:
                runtime = Runtime(s1, self.source, [LastValue()])
                a = runtime.train(SERIES, hour(8), "last-value", "1")
                b = runtime.train(SERIES, hour(9), "last-value", "1")
                self.assertEqual(s2.active(SERIES.to_dict()), (None, 0))
                s1.activate(SERIES.to_dict(), a, expected_generation=0)
                with self.assertRaises(Conflict):
                    s2.activate(SERIES.to_dict(), b, expected_generation=0)
                self.assertEqual(s2.active(SERIES.to_dict()), (a, 1))


class CliTest(unittest.TestCase):
    def test_demo_and_inspect_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "run.sqlite")
            cmd = [sys.executable, "-m", "powercast.cli"]
            run = subprocess.run(cmd + ["demo", "--db", path], capture_output=True, text=True, check=True)
            output = json.loads(run.stdout)
            self.assertEqual(output["baseline_mae"], 35)
            self.assertEqual(output["candidate_mae"], 17.5)
            self.assertTrue(output["passed"])
            self.assertEqual(output["generation"], 2)
            result = subprocess.run(cmd + ["inspect", "--db", path, output["forecast_id"]],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["forecasts"], output["forecast"])
            repeat = subprocess.run(cmd + ["demo", "--db", path], capture_output=True, text=True)
            self.assertEqual(repeat.returncode, 2)
            self.assertEqual(repeat.stdout, "")


if __name__ == "__main__":
    unittest.main()
