import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from powercast import (BundleSource, Conflict, FeatureObservation, ForecastRequest, JobQueue,
                       Market, Observation, Ridge, Runtime, Series, Store, LastValue,
                       TrailingMean, SeasonalNaive, EmpiricalQuantile, import_rows, import_csv, source_from_dataset)
from powercast.catalog import catalog
from powercast.contracts import iso
from powercast.features import training_examples
from powercast.data import snapshot
from powercast.jobs import execute, process
from powercast.scheduler import tick
from powercast.service import create_server
from powercast.worker import run

START = datetime(2026,1,1,tzinfo=timezone.utc)
SERIES = Series(Market.DAM,"HUB")


def hour(i):
    return START+timedelta(hours=i)


def rows():
    return [Observation(SERIES,hour(i),hour(i+1),float(4*(10+i%11)-50)) for i in range(80)]


def features():
    out=[]
    for i in range(80):
        out.extend((FeatureObservation(SERIES,"temperature",hour(i),hour(i-5),10+i%11),
                    FeatureObservation(SERIES,"temperature",hour(i),hour(i+1),999)))
    return out


def request(i, n=4, lead=1):
    return ForecastRequest(SERIES,hour(i),tuple(hour(i+j+lead) for j in range(n)))


def train_spec(dataset_id, i=24):
    return dict(operation="train",dataset_id=dataset_id,series=SERIES.to_dict(),
                cutoff=iso(hour(i)),name="last-value",version="1")


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.store=Store(":memory:")
        self.addCleanup(self.store.close)
        self.model=Ridge()
        self.source=BundleSource(rows(),features())
        self.runtime=Runtime(self.store,self.source,[self.model])

    def test_historical_origin_not_training_cutoff(self):
        examples=training_examples(self.source,snapshot(self.source,SERIES,hour(24),history=True),self.model)
        self.assertTrue(examples)
        self.assertTrue(all(e.inputs.values[0].value!=999 and
                            e.inputs.values[0].available_at<=e.inputs.as_of for e in examples))

    def test_real_regression_accuracy_on_synthetic_relation_and_provenance(self):
        train=self.runtime.train(SERIES,hour(24),self.model.name,self.model.version)
        fit=self.store.get(train)
        self.assertEqual(self.store.get(fit["features"])["kind"],"training_features")
        req=request(24)
        f=self.store.get(self.runtime.forecast(req,training_id=train))
        self.assertEqual(self.store.get(f["features"])["kind"],"forecast_features")
        for p,t in zip(f["forecasts"],req.targets):
            i=(t-START)//SERIES.step
            self.assertAlmostEqual(p["values"][0],4*(10+i%11)-50,delta=0.05)

    def test_later_realized_feature_revision_does_not_change_forecast(self):
        train=self.runtime.train(SERIES,hour(24),self.model.name,self.model.version)
        first=self.runtime.forecast(request(24),training_id=train)
        # A later issue time is excluded at forecast origin.
        newer=BundleSource(rows(),features()+[
            FeatureObservation(SERIES,"temperature",hour(25),hour(27),12345)
        ])
        other=Runtime(self.store,newer,[self.model])
        self.assertEqual(first,other.forecast(request(24),training_id=train))

    def test_inclusive_feature_revision_at_origin(self):
        train=self.runtime.train(SERIES,hour(24),self.model.name,self.model.version)
        new=BundleSource(rows(),features()+[
            FeatureObservation(SERIES,"temperature",hour(25),hour(24),99)
        ])
        r=Runtime(self.store,new,[self.model])
        f=self.store.get(r.forecast(request(24),training_id=train))
        values=self.store.get(f["features"])["vectors"][0]["values"]
        self.assertEqual(values[0]["value"],99)

    def test_missing_feature_and_unsupported_lead(self):
        train=self.runtime.train(SERIES,hour(24),self.model.name,self.model.version)
        r=Runtime(self.store,BundleSource(rows(),[]),[self.model])
        with self.assertRaisesRegex(ValueError,"missing eligible"):
            r.forecast(request(24),training_id=train)
        with self.assertRaisesRegex(ValueError,"lead outside"):
            self.runtime.forecast(request(24,lead=5),training_id=train)

    def test_empirical_quantiles_and_backtest_calibration(self):
        model=EmpiricalQuantile(11)
        r=Runtime(self.store,self.source,[model])
        req=ForecastRequest(SERIES,hour(24),tuple(hour(24+i) for i in range(4)),(0.1,0.5,0.9))
        from powercast import Fold
        b=self.store.get(r.backtest(SERIES,[Fold(req,hour(28))],model.name,model.version))
        self.assertIn("0.1",b["metrics"]["calibration"])
        self.assertAlmostEqual(b["metrics"]["outer_interval"]["nominal"],.8)
        self.assertGreaterEqual(b["metrics"]["rmse"],b["metrics"]["mae"])
        f=self.store.get(self.store.get(b["folds"][0]["evaluation"])["forecast"])
        self.assertEqual(f["forecasts"][0]["values"],[-6.0,10.0,26.0])

    def test_model_config_identity(self):
        self.assertNotEqual(Ridge(alpha=.1).version,self.model.version)
        self.assertEqual(Ridge().version,self.model.version)
        with self.assertRaises(ValueError):
            Ridge(feature_names=("x","x"))

    def test_seasonal_naive_unbroken_grid(self):
        model=SeasonalNaive(11)
        r=Runtime(self.store,self.source,[model])
        fit=r.train(SERIES,hour(24),model.name,model.version)
        out=self.store.get(r.forecast(request(24),training_id=fit))
        self.assertEqual(out["forecasts"][0]["values"],[4*(10+25%11)-50])


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.store=Store(":memory:")
        self.addCleanup(self.store.close)

    def test_blob_round_trip_and_tamper_detection(self):
        key=self.store.put_bytes(b"weights")
        self.assertEqual(self.store.put_bytes(b"weights"),key)
        self.assertEqual(self.store.get_bytes(key),b"weights")
        with self.store.db:
            self.store.db.execute("UPDATE blob SET payload=? WHERE id=?",(b"corrupt",key))
        with self.assertRaises(ValueError):
            self.store.get_bytes(key)

    def test_bundle_deterministic_import_and_restore(self):
        a=import_rows(self.store,rows(),features())
        b=import_rows(self.store,reversed(rows()),reversed(features()))
        self.assertEqual(a,b)
        source=source_from_dataset(self.store,a)
        self.assertEqual(len(list(source.observations(SERIES))),80)
        self.assertEqual(len(list(source.features(SERIES))),160)

    def test_conflicting_revision_and_empty_data(self):
        with self.assertRaises(ValueError):
            import_rows(self.store,[])
        with self.assertRaises(ValueError):
            import_rows(self.store,rows()+[Observation(SERIES,hour(0),hour(1),120)])

    def test_csv_exact_schema_and_parse(self):
        with tempfile.TemporaryDirectory() as path:
            p=Path(path)/"prices.csv"
            p.write_text("market,location,product,unit,delivery,available_at,value\n"
                         f"DAM,HUB,energy,USD/MWh,{iso(hour(0))},{iso(hour(1))},-5\n")
            f=Path(path)/"features.csv"
            f.write_text("market,location,product,unit,name,valid_at,available_at,value\n"
                         f"DAM,HUB,energy,USD/MWh,temperature,{iso(hour(0))},{iso(hour(-1))},10\n")
            dataset=import_csv(self.store,p,f)
            source=source_from_dataset(self.store,dataset)
            self.assertEqual(next(iter(source.observations(SERIES))).value,-5.0)
            self.assertEqual(next(iter(source.features(SERIES))).value,10.0)
            p.write_text("market,price\nDAM,999\n")
            with self.assertRaises(ValueError):
                import_csv(self.store,p)


class JobTests(unittest.TestCase):
    def setUp(self):
        self.store=Store(":memory:")
        self.addCleanup(self.store.close)
        self.dataset=import_rows(self.store,rows(),features())
        self.queue=JobQueue(self.store)
        self.spec=train_spec(self.dataset)

    def test_idempotency_and_conflict(self):
        a=self.queue.submit(self.spec,"request",now=START)
        self.assertEqual(a,self.queue.submit(self.spec,"request",now=hour(1)))
        with self.assertRaises(Conflict):
            self.queue.submit(train_spec(self.dataset,25),"request")
        self.assertEqual(self.queue.get(a)["state"],"queued")
        self.assertEqual(len(self.queue.events(a)),1)

    def test_lease_fencing_and_recovery(self):
        jid=self.queue.submit(self.spec,"request",now=START,max_attempts=2)
        first=self.queue.claim(now=START,lease_seconds=10)
        self.assertIsNone(self.queue.claim(now=START+timedelta(seconds=9)))
        second=self.queue.claim(now=START+timedelta(seconds=10),lease_seconds=10)
        result=execute(self.store,[LastValue()],second.spec)
        with self.assertRaises(Conflict):
            self.queue.complete(first,result,now=START+timedelta(seconds=11))
        self.queue.complete(second,result,now=START+timedelta(seconds=11))
        self.assertEqual(self.queue.get(jid)["state"],"succeeded")
        self.assertEqual([e["state"] for e in self.queue.events(jid)],
                         ["queued","running","running","succeeded"])

    def test_cancel_fences_running_attempt_and_is_idempotent(self):
        jid=self.queue.submit(self.spec,"cancel",now=START)
        lease=self.queue.claim(now=START,lease_seconds=100)
        result=execute(self.store,[LastValue()],lease.spec)
        self.assertEqual(self.queue.cancel(jid,now=START)["state"],"cancelled")
        self.assertEqual(self.queue.cancel(jid,now=START)["state"],"cancelled")
        with self.assertRaises(Conflict):
            self.queue.complete(lease,result,now=START)
        self.assertIsNone(self.queue.claim(now=START))

    def test_retry_delay_and_exhaustion(self):
        jid=self.queue.submit(self.spec,"request",max_attempts=2,now=START)
        first=self.queue.claim(now=START,lease_seconds=100)
        self.queue.fail(first,"transient",retryable=True,now=START)
        self.assertEqual(self.queue.get(jid)["state"],"queued")
        self.assertIsNone(self.queue.claim(now=START+timedelta(seconds=1)))
        second=self.queue.claim(now=START+timedelta(seconds=2),lease_seconds=100)
        self.assertEqual(second.attempt,2)
        self.queue.fail(second,"still failing",retryable=True,now=START+timedelta(seconds=3))
        self.assertEqual(self.queue.get(jid)["state"],"failed")

    def test_expired_final_attempt_and_renew(self):
        jid=self.queue.submit(self.spec,"request",max_attempts=1,now=START)
        lease=self.queue.claim(now=START,lease_seconds=2)
        self.queue.renew(lease,lease_seconds=10,now=START+timedelta(seconds=1))
        self.assertIsNone(self.queue.claim(now=START+timedelta(seconds=3)))
        self.assertIsNone(self.queue.claim(now=START+timedelta(seconds=11)))
        self.assertEqual(self.queue.get(jid)["state"],"failed")

    def test_submit_pins_active_model_across_activation(self):
        r=Runtime(self.store,source_from_dataset(self.store,self.dataset),[LastValue()])
        old=r.train(SERIES,hour(24),"last-value","1")
        self.store.activate(SERIES.to_dict(),old,expected_generation=0)
        spec=dict(operation="forecast",dataset_id=self.dataset,request=request(25).to_dict())
        jid=self.queue.submit(spec,"forecast",now=START)
        new=r.train(SERIES,hour(25),"last-value","1")
        self.store.activate(SERIES.to_dict(),new,expected_generation=1)
        self.assertEqual(self.queue.submit(spec,"forecast"),jid)
        pinned=self.queue.get(jid)["spec"]
        self.assertEqual(pinned["training_id"],old)
        f=execute(self.store,[LastValue()],pinned)
        self.assertEqual(self.store.get(f)["active_generation"],1)
        with self.assertRaises(Conflict):
            self.store.publish(f,now=hour(25))

    def test_retrain_queue_pins_baseline(self):
        r=Runtime(self.store,source_from_dataset(self.store,self.dataset),[LastValue(),TrailingMean()])
        old=r.train(SERIES,hour(24),"last-value","1")
        self.store.activate(SERIES.to_dict(),old,expected_generation=0)
        fold=dict(request=request(24).to_dict(),truth_as_of=iso(hour(29)))
        spec=dict(operation="retrain",dataset_id=self.dataset,series=SERIES.to_dict(),
                  cutoff=iso(hour(48)),name="trailing-mean",version="1-window-4",folds=[fold])
        jid=self.queue.submit(spec,"retrain")
        new=r.train(SERIES,hour(25),"last-value","1")
        self.store.activate(SERIES.to_dict(),new,expected_generation=1)
        gate=self.store.get(execute(self.store,[LastValue(),TrailingMean()],self.queue.get(jid)["spec"]))
        self.assertEqual(gate["prior_training"],old)
        self.assertEqual(gate["expected_generation"],1)

    def test_invalid_job_and_terminal_failure(self):
        with self.assertRaises(ValueError):
            self.queue.submit(dict(operation="exec",dataset_id=self.dataset),"bad")
        spec=dict(self.spec,version="unknown")
        jid=self.queue.submit(spec,"bad-model")
        lease=self.queue.claim()
        process(self.queue,lease,[LastValue()])
        self.assertEqual(self.queue.get(jid)["state"],"failed")
        self.assertEqual(self.queue.get(jid)["attempt"],1)

    def test_two_connections_single_claim(self):
        with tempfile.TemporaryDirectory() as path:
            db=str(Path(path)/"db.sqlite")
            with Store(db) as s1, Store(db) as s2:
                data=import_rows(s1,rows())
                q1,q2=JobQueue(s1),JobQueue(s2)
                q1.submit(train_spec(data),"a",now=START)
                self.assertIsNotNone(q1.claim(now=START))
                self.assertIsNone(q2.claim(now=START))

    def test_worker_persists_result_across_connections(self):
        with tempfile.TemporaryDirectory() as path:
            db=str(Path(path)/"db.sqlite")
            with Store(db) as store:
                data=import_rows(store,rows())
                jid=JobQueue(store).submit(train_spec(data),"a")
            self.assertEqual(run(db,[LastValue()],once=True),1)
            with Store(db) as store:
                item=JobQueue(store).get(jid)
                self.assertEqual(item["state"],"succeeded")
                self.assertEqual(store.get(item["result_id"])["model"],"last-value")


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.store=Store(":memory:")
        self.addCleanup(self.store.close)
        self.r=Runtime(self.store,BundleSource(rows(),features()),[LastValue()])
        self.training=self.r.train(SERIES,hour(24),"last-value","1")
        self.store.activate(SERIES.to_dict(),self.training,expected_generation=0)

    def test_newer_forecast_wins_and_idempotency(self):
        older=self.r.forecast(request(24))
        newer=self.r.forecast(request(25))
        self.assertEqual(self.store.publish(newer,now=hour(25)),1)
        self.assertEqual(self.store.publish(newer,now=hour(25)),1)
        with self.assertRaises(Conflict):
            self.store.publish(older,now=hour(25))
        latest=self.store.latest(SERIES.to_dict(),now=hour(25),max_age_seconds=3600)
        self.assertEqual(latest["artifact_id"],newer)
        self.assertFalse(latest["stale"])

    def test_stale_and_superseded_results_explicitly_labeled(self):
        f=self.r.forecast(request(24))
        self.store.publish(f,now=hour(24))
        self.assertTrue(self.store.latest(SERIES.to_dict(),now=hour(26),max_age_seconds=3600)["stale"])
        newer=self.r.train(SERIES,hour(25),"last-value","1")
        self.store.activate(SERIES.to_dict(),newer,expected_generation=1)
        self.assertTrue(self.store.latest(SERIES.to_dict(),now=hour(25),max_age_seconds=3600)["superseded_model"])

    def test_expired_grid_not_publishable(self):
        f=self.r.forecast(request(24))
        with self.assertRaises(ValueError):
            self.store.publish(f,now=hour(29))

    def test_explicit_unpinned_forecast_not_publishable(self):
        f=self.r.forecast(request(24),training_id=self.training)
        with self.assertRaises(Conflict):
            self.store.publish(f,now=hour(24))

    def test_activation_and_publication_history_and_rollback_validation(self):
        f=self.r.forecast(request(24))
        self.store.publish(f,now=hour(24))
        new=self.r.train(SERIES,hour(25),"last-value","1")
        self.store.activate(SERIES.to_dict(),new,expected_generation=1)
        unexpected=self.r.train(SERIES,hour(20),"last-value","1")
        with self.assertRaises(Conflict):
            self.store.activate(SERIES.to_dict(),unexpected,expected_generation=2,allow_older=True)
        self.store.activate(SERIES.to_dict(),self.training,expected_generation=2,allow_older=True)
        history=self.store.history(SERIES.to_dict())
        self.assertEqual([e["generation"] for e in history["activations"]],[1,2,3])
        self.assertEqual(history["activations"][-1]["rollback"],1)
        self.assertEqual(history["publications"][0]["artifact_id"],f)

    def test_future_origin_not_publishable(self):
        f=self.r.forecast(request(25))
        with self.assertRaises(ValueError):
            self.store.publish(f,now=hour(24))

    def test_equal_origin_new_active_generation_permitted(self):
        f=self.r.forecast(request(24))
        self.store.publish(f,now=hour(24))
        self.store.activate(SERIES.to_dict(),self.training,expected_generation=1)
        f2=self.r.forecast(request(24))
        self.assertEqual(self.store.publish(f2,now=hour(24)),2)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.store=Store(":memory:")
        self.addCleanup(self.store.close)
        self.data=import_rows(self.store,rows())
        self.q=JobQueue(self.store)
        self.rule=dict(id="train-hourly",interval_seconds=3600,anchor=iso(START),operation="train",
                       series=SERIES.to_dict(),dataset_id=self.data,name="last-value",version="1")

    def test_latest_slot_idempotency_and_no_catchup(self):
        a=tick(self.q,[self.rule],now=hour(3)+timedelta(minutes=12))
        b=tick(self.q,[self.rule],now=hour(3)+timedelta(minutes=20))
        self.assertEqual(a,b)
        self.assertEqual(a[0]["slot"],iso(hour(3)))
        self.assertEqual(self.q.counts(),{"queued":1})
        c=tick(self.q,[self.rule],now=hour(4))
        self.assertNotEqual(a,c)

    def test_forecast_schedule_grid(self):
        r=Runtime(self.store,source_from_dataset(self.store,self.data),[LastValue()])
        fit=r.train(SERIES,hour(8),"last-value","1")
        self.store.activate(SERIES.to_dict(),fit,expected_generation=0)
        rule=dict(self.rule,id="forecast",operation="forecast",horizon_steps=4,lead_steps=1)
        job_id=tick(self.q,[rule],now=hour(8))[0]["job_id"]
        req=self.q.get(job_id)["spec"]["request"]
        self.assertEqual(req["targets"][0],iso(hour(9)))

    def test_retrain_schedule_fold_boundaries(self):
        r=Runtime(self.store,source_from_dataset(self.store,self.data),[LastValue()])
        fit=r.train(SERIES,hour(8),"last-value","1")
        self.store.activate(SERIES.to_dict(),fit,expected_generation=0)
        rule=dict(self.rule,id="retrain",operation="retrain",fold_count=2,fold_steps=4,
                  stride_steps=4,lead_steps=1,truth_delay_steps=1)
        job_id=tick(self.q,[rule],now=hour(24))[0]["job_id"]
        fs=self.q.get(job_id)["spec"]["folds"]
        self.assertEqual(fs[-1]["truth_as_of"],iso(hour(24)))
        self.assertEqual(fs[-1]["request"]["targets"][-1],iso(hour(22)))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=str(Path(self.tmp.name)/"db.sqlite")
        with Store(self.path) as store:
            self.data=import_rows(store,rows())
        self.server=create_server(self.path,[LastValue()],port=0,token="test-token")
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.url=f"http://127.0.0.1:{self.server.server_port}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def call(self,path,body=None,token=True):
        data=json.dumps(body).encode() if body is not None else None
        headers={"Content-Type":"application/json"}
        if token:
            headers["Authorization"]="Bearer test-token"
        req=Request(self.url+path,data=data,headers=headers)
        with urlopen(req,timeout=3) as response:
            return response.status,json.load(response)

    def test_health_and_auth(self):
        self.assertEqual(self.call("/health",token=False)[0],200)
        with self.assertRaises(HTTPError) as err:
            self.call("/v1/models",token=False)
        self.assertEqual(err.exception.code,401)

    def test_api_submit_worker_activate_forecast(self):
        _,item=self.call("/v1/jobs",{"spec":train_spec(self.data),"key":"train"})
        jid=item["id"]
        self.assertEqual(item["state"],"queued")
        run(self.path,[LastValue()],once=True)
        _,job=self.call("/v1/jobs/"+jid)
        self.assertEqual(job["state"],"succeeded")
        _,res=self.call("/v1/activate",{"training_id":job["result_id"],"expected_generation":0})
        self.assertEqual(res["generation"],1)
        spec=dict(operation="forecast",dataset_id=self.data,request=request(24).to_dict())
        _,forecast_job=self.call("/v1/jobs",{"spec":spec,"key":"forecast"})
        run(self.path,[LastValue()],once=True)
        _,forecast=self.call("/v1/jobs/"+forecast_job["id"])
        self.assertEqual(forecast["state"],"succeeded")
        _,artifact=self.call("/v1/artifacts/"+forecast["result_id"])
        self.assertEqual(len(artifact["forecasts"]),4)
        _,events=self.call("/v1/jobs/"+forecast_job["id"]+"/events")
        self.assertEqual([x["state"] for x in events],["queued","running","succeeded"])
        _,metrics=self.call("/v1/metrics")
        self.assertEqual(metrics["jobs"],{"succeeded":2})

    def test_api_publish_live_window_and_latest(self):
        origin=datetime.now(timezone.utc).replace(minute=0,second=0,microsecond=0)
        actual=Observation(SERIES,origin-SERIES.step,origin,12)
        with Store(self.path) as store:
            dataset=import_rows(store,[actual])
        series=SERIES.to_dict()
        spec=dict(operation="train",dataset_id=dataset,series=series,cutoff=iso(origin),
                  name="last-value",version="1")
        _,item=self.call("/v1/jobs",{"spec":spec,"key":"live-train"})
        run(self.path,[LastValue()],once=True)
        _,trained=self.call("/v1/jobs/"+item["id"])
        self.call("/v1/activate",{"training_id":trained["result_id"],"expected_generation":0})
        req=ForecastRequest(SERIES,origin,(origin+SERIES.step,origin+2*SERIES.step))
        _,item=self.call("/v1/jobs",{"spec":dict(operation="forecast",dataset_id=dataset,
                                                request=req.to_dict()),"key":"live-forecast"})
        run(self.path,[LastValue()],once=True)
        _,forecast=self.call("/v1/jobs/"+item["id"])
        self.assertEqual(self.call("/v1/publish",{"forecast_id":forecast["result_id"]})[1],
                         {"publication_generation":1})
        latest=self.call("/v1/latest?market=DAM&location=HUB&max_age_seconds=7200")[1]
        self.assertEqual(latest["artifact_id"],forecast["result_id"])
        self.assertFalse(latest["stale"])
        self.assertEqual(self.call("/v1/history?market=DAM&location=HUB")[1]["publications"][0]["generation"],1)

    def test_api_cancel_and_history(self):
        _,item=self.call("/v1/jobs",{"spec":train_spec(self.data),"key":"cancelled"})
        self.assertEqual(self.call("/v1/jobs/"+item["id"]+"/cancel",{})[1]["state"],"cancelled")
        self.assertEqual(self.call("/v1/history?market=DAM&location=HUB")[1],
                         {"activations":[],"publications":[]})

    def test_bad_body_and_duplicate_key(self):
        req=Request(self.url+"/v1/jobs",data=b'{"spec":{},"spec":{},"key":"x"}',
                    headers={"Content-Type":"application/json","Authorization":"Bearer test-token"})
        with self.assertRaises(HTTPError) as err:
            urlopen(req,timeout=3)
        self.assertEqual(err.exception.code,400)

    def test_bind_guard(self):
        with self.assertRaises(ValueError):
            create_server(self.path,[LastValue()],host="0.0.0.0",port=0,token="x")
        with self.assertRaises(ValueError):
            create_server(self.path,[LastValue()],port=0)


class CliLifecycleTests(unittest.TestCase):
    def test_cli_import_submit_worker_and_inspect(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            db=str(root/"runtime.sqlite")
            csv_path=root/"prices.csv"
            with open(csv_path,"w",newline="") as file:
                writer=csv.writer(file)
                writer.writerow(["market","location","product","unit","delivery","available_at","value"])
                for row in rows():
                    writer.writerow(["DAM","HUB","energy","USD/MWh",iso(row.delivery),iso(row.available_at),row.value])
            def cli(*args):
                run_result=subprocess.run([sys.executable,"-m","powercast.cli",*args],capture_output=True,
                                          text=True,check=True)
                return json.loads(run_result.stdout)
            data=cli("import","--db",db,"--prices",str(csv_path))["dataset_id"]
            spec=root/"job.json"
            spec.write_text(json.dumps(train_spec(data)))
            jid=cli("submit","--db",db,"--key","train","--spec",str(spec))["job_id"]
            self.assertEqual(cli("worker","--db",db,"--once")["processed"],1)
            job=cli("job","--db",db,jid)["job"]
            self.assertEqual(job["state"],"succeeded")
            self.assertEqual(cli("inspect","--db",db,job["result_id"])["model"],"last-value")
            self.assertEqual(cli("activate","--db",db,"--expected-generation","0",job["result_id"]),
                             {"generation":1})


if __name__=="__main__":
    unittest.main()
