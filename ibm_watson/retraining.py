"""Automated retraining workflow - designed to run as a Watson Studio JOB (or locally).

Stages:  1 ingest -> 2 drift check -> 3 preprocess+train+evaluate -> 4 champion/challenger gate
         -> 5 version (models/model_registry.json) -> 6 register + redeploy in WML (optional)

IMPLEMENTED & tested locally: stages 1-5.   NOT executed (needs IBM credentials): stage 6.
Usage:  python -m ibm_watson.retraining --data data/raw/new_snapshot.csv [--deploy] [--min-gain 0.0]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config, drift, train
from src.preprocessing import clean, load_raw

REGISTRY = config.MODELS_DIR / "model_registry.json"


def _registry() -> list:
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else []


def run(data_path=None, deploy=False, min_gain=0.0, quick=False) -> dict:
    out = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    # 1) ingest
    raw = load_raw(data_path); out["rows_ingested"] = len(raw)

    # 2) drift vs. the previous training reference
    ref_path = config.DATA_PROCESSED / "train_reference.csv"
    if ref_path.exists():
        _, Xn, _ = clean(raw)
        out["drift"] = drift.compute_drift(pd.read_csv(ref_path), Xn)
        print("Drift - significant columns:", out["drift"]["significant_columns"])

    # champion = currently saved model
    champ = json.loads(config.METRICS_PATH.read_text()) if config.METRICS_PATH.exists() else None
    champ_score = champ["models"][champ["best_model"]]["cv"]["f2"] if champ else -1
    backup = {p: p.with_suffix(p.suffix + ".bak") for p in (config.MODEL_PATH, config.META_PATH, config.METRICS_PATH)}
    for src, dst in backup.items():
        if src.exists():
            shutil.copy(src, dst)

    # 3) train + evaluate challenger (overwrites models/*)
    res = train.run_training(data_path, quick=quick, verbose=False)
    new_best = res["metrics"]["best_model"]
    new_score = res["metrics"]["models"][new_best]["cv"]["f2"]
    out.update(champion_cv_f2=champ_score, challenger_cv_f2=new_score, challenger=new_best)

    # 4) gate: promote only if the challenger is at least as good (+ min_gain)
    promote = new_score >= champ_score + min_gain
    out["promoted"] = promote
    if not promote:
        for src, dst in backup.items():
            if dst.exists():
                shutil.copy(dst, src)
        print("Challenger NOT promoted - previous champion restored.")
    else:
        # 5) version
        reg = _registry()
        version = len(reg) + 1
        reg.append({"version": version, "model": new_best, "trained_at": res["metadata"]["trained_at"],
                    "cv_f2": new_score, "test_recall": res["metrics"]["models"][new_best]["test"]["recall"],
                    "test_roc_auc": res["metrics"]["models"][new_best]["test"]["roc_auc"]})
        REGISTRY.write_text(json.dumps(reg, indent=2))
        shutil.copy(config.MODEL_PATH, config.MODELS_DIR / f"best_model_v{version}.joblib")
        out["version"] = version
        print(f"Promoted as version {version}")
        # 6) register + redeploy in WML (requires credentials)
        if deploy:
            from ibm_watson import deployment as d
            mid = d.store_model()
            did = d._state().get("online_deployment_id")
            if did:
                c = d.client()
                cm = c.deployments.ConfigurationMetaNames
                c.deployments.update(did, changes={cm.ASSET: {"id": mid}})   # point existing endpoint at new model
                print("Online deployment updated to new model asset", mid)
            else:
                d.deploy("online")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--deploy", action="store_true", help="also register + redeploy in Watson ML")
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    res = run(a.data, a.deploy, a.min_gain, a.quick)
    if "drift" in res:  # keep the console summary short; full per-column PSI is returned by run()
        res["drift"] = {k: v for k, v in res["drift"].items() if k != "columns"}
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
