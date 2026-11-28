"""Deploy the trained pipeline to IBM Watson Machine Learning (watsonx.ai runtime) with the official SDK.

STATUS: written against the `ibm-watsonx-ai` SDK but NOT executed by the author (no IBM Cloud credentials were
available while building this project). Run it yourself with your credentials and verify each step.

Steps (each one is a subcommand):
  1. space       create (or reuse) a Deployment Space           needs WML_COS_CRN and WML_INSTANCE_CRN
  2. model       persist/serialise the pipeline into the WML repo
  3. online      create an ONLINE deployment (REST endpoint)
  4. batch       create a BATCH deployment
  5. score       online scoring test
  6. batch-job   submit a batch scoring job (inline payload)
  all            = space -> model -> online -> score

Usage:  python -m ibm_watson.deployment all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from ibm_watson import watson_config as wc
from src import config

STATE_FILE = config.MODELS_DIR / "watson_state.json"   # ids of space / model / deployments (not secrets)


def _state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def _save(**kw):
    s = _state(); s.update(kw); STATE_FILE.write_text(json.dumps(s, indent=2))


def client():
    from ibm_watsonx_ai import APIClient
    c = APIClient(wc.credentials())
    sid = _state().get("space_id") or wc.os.getenv("WML_SPACE_ID")
    if sid:
        c.set.default_space(sid)
    return c


def create_space() -> str:
    """Deployment Space = isolated container for models + deployments (dev / staging / prod)."""
    c = client()
    existing = wc.os.getenv("WML_SPACE_ID")
    if existing:
        c.set.default_space(existing); _save(space_id=existing); return existing
    meta = {
        c.spaces.ConfigurationMetaNames.NAME: wc.SPACE_NAME,
        c.spaces.ConfigurationMetaNames.DESCRIPTION: "Employee attrition model deployments",
        c.spaces.ConfigurationMetaNames.STORAGE: {"type": "bmcos_object_storage", "resource_crn": wc.require("WML_COS_CRN")},
        c.spaces.ConfigurationMetaNames.COMPUTE: {"name": "existing_instance_id", "crn": wc.require("WML_INSTANCE_CRN")},
    }
    space = c.spaces.store(meta_props=meta)          # waits until the space is active
    sid = c.spaces.get_id(space)
    c.set.default_space(sid); _save(space_id=sid)
    print("Deployment space:", sid)
    return sid


def store_model() -> str:
    """Serialise the fitted sklearn Pipeline (preprocessing + classifier) into the WML repository."""
    import joblib
    c = client()
    pipe = joblib.load(config.MODEL_PATH)
    meta = json.loads(config.META_PATH.read_text())
    X_ref = pd.read_csv(config.DATA_PROCESSED / "train_reference.csv")
    sw_id = c.software_specifications.get_id_by_name(wc.SOFTWARE_SPEC)
    props = {
        c.repository.ModelMetaNames.NAME: wc.MODEL_NAME,
        c.repository.ModelMetaNames.TYPE: wc.MODEL_TYPE,
        c.repository.ModelMetaNames.SOFTWARE_SPEC_ID: sw_id,
        c.repository.ModelMetaNames.DESCRIPTION: f"{meta['best_model']} trained {meta['trained_at']}",
    }
    details = c.repository.store_model(model=pipe, meta_props=props, training_data=X_ref.head(200))
    mid = c.repository.get_model_id(details)
    _save(model_id=mid, feature_columns=meta["feature_columns"])
    print("Model stored:", mid)
    return mid


def deploy(kind: str = "online") -> str:
    c = client()
    mid = _state().get("model_id") or wc.require("WML_MODEL_ID")
    cm = c.deployments.ConfigurationMetaNames
    if kind == "online":
        props = {cm.NAME: wc.DEPLOYMENT_NAME, cm.ONLINE: {}}
    else:
        props = {cm.NAME: wc.DEPLOYMENT_NAME + "-batch", cm.BATCH: {}, cm.HARDWARE_SPEC: {"name": "S", "num_nodes": 1}}
    d = c.deployments.create(mid, meta_props=props)
    did = c.deployments.get_id(d)
    _save(**{f"{kind}_deployment_id": did})
    print(f"{kind} deployment:", did)
    print("Scoring endpoint:", c.deployments.get_scoring_href(d))
    return did


def _payload(records: list[dict]) -> dict:
    from src.predict import AttritionPredictor
    p = AttritionPredictor()
    frame = p.build_frame(records)                 # fills defaults + exact training column order
    return {"input_data": [{"fields": list(frame.columns), "values": frame.values.tolist()}]}


def score_online(records: list[dict]) -> dict:
    c = client()
    did = _state().get("online_deployment_id") or wc.require("WML_DEPLOYMENT_ID")
    res = c.deployments.score(did, _payload(records))
    return res   # {"predictions":[{"fields":["prediction","probability"],"values":[[0,[p0,p1]]]}]}


def submit_batch_job(records: list[dict]) -> str:
    c = client()
    did = _state().get("batch_deployment_id") or wc.require("WML_BATCH_DEPLOYMENT_ID")
    job = c.deployments.create_job(did, meta_props={c.deployments.ScoringMetaNames.INPUT_DATA: _payload(records)["input_data"]})
    jid = c.deployments.get_job_uid(job)
    print("Batch job submitted:", jid, "| status:", c.deployments.get_job_status(jid))
    return jid


SAMPLE = [dict(Age=29, Department="Sales", JobRole="Sales Executive", MonthlyIncome=2500, JobSatisfaction=1,
               YearsAtCompany=1, WorkLifeBalance=2, OverTime="Yes", JobInvolvement=2, EnvironmentSatisfaction=1,
               TotalWorkingYears=4, YearsSinceLastPromotion=1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["space", "model", "online", "batch", "score", "batch-job", "all"])
    a = ap.parse_args()
    steps = {"space": create_space, "model": store_model, "online": lambda: deploy("online"), "batch": lambda: deploy("batch"),
             "score": lambda: print(json.dumps(score_online(SAMPLE), indent=2)),
             "batch-job": lambda: submit_batch_job(SAMPLE)}
    if a.step == "all":
        for s in ["space", "model", "online", "score"]:
            steps[s]()
    else:
        steps[a.step]()


if __name__ == "__main__":
    main()
