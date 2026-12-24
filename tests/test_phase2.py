import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from src.config import load_config
from src.data.channels import CHANNEL_NAMES
from src.evaluation.metrics import regression_metrics, storm_summary, storm_bootstrap, category_summary, CATEGORIES
from src.evaluation.runner import cohort, longitude_normalize, validate_predictions
from src.inference.registry import Registry
from src.inference.engine import BaselinePreprocessor, InferenceEngine
from src.inference.api import create_app, MAX_BODY_BYTES
from src.inference.api_example import request_payload
from src.models.classifier import vmax_to_category


def test_registry_and_alignment():
    r=Registry();assert len(r.verify_all())==24
    c=cohort(r,load_config().metadata_dir/"tcir_merged_index_v2.csv")
    assert len(c)==4480 and c.ID.nunique()==92
    assert not c.duplicated(["source_file","source_row_idx"]).any()
    assert longitude_normalize(243.8)==pytest.approx(-116.2)
    assert all("path" not in key for key in r.get("efficientnet_b0").public())


def test_historical_preprocessing():
    r=Registry();prep=BaselinePreprocessor(r.stats)
    frame=np.full((201,201,4),50,np.float32);frame[0,0,2]=np.nan;frame[0,1,2]=1e20;frame[0,2,3]=1e20
    tensor,q=prep.prepare(frame,compare_repaired=True)
    assert tensor.shape==(3,201,201) and torch.isfinite(tensor).all()
    assert tensor[2,0,0]==0 and tensor[2,0,1]==0
    assert q["historical_vis_sentinel_pixels"]==1 and not q["phase1_preprocessing_equal"]
    assert q["vis_group"]=="partially_missing"
    with pytest.raises(ValueError):prep.prepare(frame,channels=["VIS","IR1","WV","PMW"])
    assert torch.equal(tensor,prep.prepare(frame[...,:3],channels=CHANNEL_NAMES[:3])[0])


def test_metrics_and_storm_balance():
    y=[10,10,10,20];p=[10,10,10,30]
    result=regression_metrics(y,p)
    assert result["mae"]==2.5 and result["rmse"]==5 and result["bias"]==2.5
    data=pd.DataFrame(dict(storm_id=["A","A","A","B"],actual_vmax=y,predicted_vmax=p))
    storms=storm_summary(data)
    assert storms.mae.mean()==5
    assert storm_bootstrap(storms,repeats=20)==storm_bootstrap(storms,repeats=20)
    data["actual_category"]=[vmax_to_category(x) for x in y];data["predicted_category"]=[vmax_to_category(x) for x in p]
    scores,rows=category_summary(data);assert len(rows)==8 and scores["accuracy"]==.75


@pytest.mark.parametrize("threshold",[17,28,34,48,64,90,120])
def test_category_bounds(threshold):
    assert vmax_to_category(threshold-.001)!=vmax_to_category(threshold)
    assert vmax_to_category(threshold)==vmax_to_category(threshold+.001)


@pytest.mark.parametrize("value",[float("nan"),float("inf"),-1,"invalid"])
def test_invalid_wind(value):
    with pytest.raises(ValueError):vmax_to_category(value)


def test_prediction_cache():
    expected=pd.DataFrame({"source_file":["a","a"],"source_row_idx":[0,1]})
    got=expected.assign(model_id="x",predicted_vmax=[1.,2.]);validate_predictions(got,expected,["x"])
    with pytest.raises(ValueError):validate_predictions(got.iloc[:1],expected,["x"])
    with pytest.raises(ValueError):validate_predictions(pd.concat([got,got]),expected,["x"])


@pytest.fixture(scope="module")
def engine():
    torch.set_num_threads(2)
    return InferenceEngine(device="cpu")


def test_batch_and_api(engine):
    frame=np.zeros((201,201,4),np.float32);frame[...,:2]=250;frame[...,2]=np.nan
    one=engine.predict("mobilenetv2",frame)[0]
    batch=engine.predict("mobilenetv2",np.stack([frame,frame]))
    assert all(abs(p["vmax_knots"]-one["vmax_knots"])<.005 for p in batch)
    assert one["data_quality"]["vis_group"]=="fully_missing"
    client=TestClient(create_app(engine))
    assert client.get("/health").status_code==200
    assert len(client.get("/models").json()["models"])==3
    assert client.get("/models/unknown").status_code==404
    response=client.post("/predict",json=request_payload(frame,"mobilenetv2"))
    assert response.status_code==200
    assert response.json()["predictions"][0]["vmax_knots"]==pytest.approx(one["vmax_knots"],abs=.005)
    bad=request_payload(frame,"mobilenetv2");bad["channels"].reverse();assert client.post("/predict",json=bad).status_code==422
    assert client.post("/predict",json={"path":"bogus"}).status_code==422
    assert client.post("/predict",content=b"x"*(MAX_BODY_BYTES+1),headers={"Content-Type":"application/json"}).status_code==413
    assert client.post("/predict",content=b"x").status_code==415


def test_tracking_missing_optional(tmp_path, monkeypatch):
    import sys
    from src.evaluation.tracking import track
    monkeypatch.setitem(sys.modules,"mlflow",None)
    (tmp_path/"run_manifest.json").write_text(json.dumps({"status":"complete"}))
    assert track(tmp_path)["status"]=="unavailable"
