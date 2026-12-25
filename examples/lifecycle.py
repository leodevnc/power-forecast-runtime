"""Full local service lifecycle using a synthesized data bundle.

Run: PYTHONPATH=src python examples/lifecycle.py
"""
from datetime import datetime, timedelta, timezone
import json
from tempfile import TemporaryDirectory
from pathlib import Path

from powercast import (Market, Series, Observation, FeatureObservation, Ridge, LastValue,
                       ForecastRequest, Store, JobQueue, Runtime, import_rows)
from powercast.worker import run


def main():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    series = Series(Market.DAM,"SYNTHETIC_HUB")
    prices, features = [], []
    for i in range(80):
        delivery = start + i*series.step
        temp = 10 + (i % 11)
        prices.append(Observation(series,delivery,delivery+series.step,4*temp-50))
        features.append(FeatureObservation(series,"temperature",delivery,delivery-5*series.step,temp))
        # This realized value is never eligible at historical forecast issue time.
        features.append(FeatureObservation(series,"temperature",delivery,delivery+series.step,999))
    baseline, candidate = LastValue(), Ridge()
    models = (baseline,candidate)
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp)/"runtime.sqlite")
        with Store(path) as store:
            dataset = import_rows(store,prices,features)
            queue = JobQueue(store)

            def job(spec,key):
                jid = queue.submit(dict(dataset_id=dataset,**spec),key)
                run(path,models,once=True)
                result = queue.get(jid)
                if result["state"]!="succeeded":
                    raise RuntimeError(result["error"])
                return result["result_id"]

            training=job(dict(operation="train",series=series.to_dict(),
                              cutoff=(start+24*series.step).isoformat(),
                              name=baseline.name,version=baseline.version),"train-baseline")
            store.activate(series.to_dict(),training,expected_generation=0)
            folds=[]
            for i in (24,32,40):
                origin=start+i*series.step
                req=ForecastRequest(series,origin,tuple(origin+j*series.step for j in range(1,5)))
                folds.append(dict(request=req.to_dict(),truth_as_of=(origin+5*series.step).isoformat()))
            gate=job(dict(operation="retrain",series=series.to_dict(),cutoff=(start+48*series.step).isoformat(),
                          name=candidate.name,version=candidate.version,folds=folds,
                          minimum_improvement=0.1),"retrain-ridge")
            result=store.get(gate)
            assert result["passed"]
            Runtime(store,None,models).promote(gate)
            origin=start+48*series.step
            req=ForecastRequest(series,origin,tuple(origin+j*series.step for j in range(1,5)))
            forecast=job(dict(operation="forecast",request=req.to_dict()),"next-forecast")
            generation=store.publish(forecast,now=origin)
            evaluation=job(dict(operation="evaluate",forecast_id=forecast,
                                truth_as_of=(origin+5*series.step).isoformat()),"next-evaluation")
            latest=store.latest(series.to_dict(),now=origin,max_age_seconds=3600)
            assert latest and not latest["stale"]
            print(json.dumps(dict(synthetic=True, baseline_mae=result["baseline_mae"],
                                  challenger_mae=result["candidate_mae"],
                                  holdout_mae=store.get(evaluation)["metrics"]["mae"],
                                  publication_generation=generation, job_counts=queue.counts(),
                                  fresh=not latest["stale"]),indent=2))


if __name__=="__main__":
    main()
