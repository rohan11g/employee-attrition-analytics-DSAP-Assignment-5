"""Train + compare all models, select the best, persist artifacts.

Usage:  python -m src.train [--data PATH] [--quick]

Leakage control: all fitting (imputer, scaler, encoder, classifier) happens inside a Pipeline;
model selection uses cross-validated out-of-fold predictions on the TRAIN split only. The
test split is touched once, for reporting.
"""
from __future__ import annotations

import argparse
import json
import platform
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from . import config, evaluate, explain
from .models import MODEL_FAMILY, get_models
from .preprocessing import build_preprocessor, data_quality_report, feature_metadata, load_raw, clean

warnings.filterwarnings("ignore")


def make_pipeline(estimator, numeric, categorical) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(numeric, categorical)), ("clf", clone(estimator))])


def run_training(data_path=None, quick=False, verbose=True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    raw = load_raw(data_path)
    quality = data_quality_report(raw)
    df, X, y = clean(raw)
    meta = feature_metadata(X)
    numeric, categorical = meta["numeric_cols"], meta["categorical_cols"]
    log(f"Data: {X.shape[0]} rows, {X.shape[1]} features, attrition rate {y.mean():.3f}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    skf = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    results, fitted = {}, {}
    for name, est in get_models(spw, quick).items():
        log(f"  training {name} ...")
        pipe = make_pipeline(est, numeric, categorical)
        try:
            oof = cross_val_predict(pipe, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
            thr = evaluate.best_f2_threshold(y_tr, oof)
            cv = evaluate.metrics_at_threshold(y_tr, oof, thr)
            pipe.fit(X_tr, y_tr)
            p_te = pipe.predict_proba(X_te)[:, 1]
            test = evaluate.metrics_at_threshold(y_te, p_te, thr)
        except Exception as e:
            log(f"  [skip] {name} failed: {e}")
            continue
        report = classification_report(y_te, (p_te >= thr).astype(int), target_names=["Stay", "Leave"], output_dict=True, zero_division=0)
        results[name] = {"family": MODEL_FAMILY[name], "cv": cv, "test": test,
                         "roc": evaluate.roc_points(y_te, p_te), "classification_report": report}
        fitted[name] = pipe

    # Best model: highest cross-validated F2 (recall-weighted) on TRAIN folds; ROC-AUC breaks ties.
    best = max(results, key=lambda n: (round(results[n]["cv"]["f2"], 4), results[n]["cv"]["roc_auc"]))
    best_pipe, thr = fitted[best], results[best]["test"]["threshold"]
    log(f"Best model (CV F2): {best}  | test recall={results[best]['test']['recall']:.3f} AUC={results[best]['test']['roc_auc']:.3f}")

    # Out-of-fold scores for EVERY employee (dashboard) - no row is scored by a model that saw it.
    oof_all = cross_val_predict(make_pipeline(get_models(spw, quick)[best], numeric, categorical), X, y, cv=skf, method="predict_proba")[:, 1]
    high_thr, med_thr = thr, thr / 2
    scored = df.copy()
    scored["AttritionProbability"] = oof_all
    scored["RiskCategory"] = np.where(oof_all >= high_thr, "High", np.where(oof_all >= med_thr, "Medium", "Low"))

    # Explainability
    imp = explain.permutation_table(best_pipe, X_te, y_te, n_repeats=5 if quick else 10)
    explain.plot_importance(imp)
    shap_ok = explain.shap_summary(best_pipe, X_tr, X_te) if not quick else False

    # Persist
    config.MODELS_DIR.mkdir(exist_ok=True); config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, config.MODEL_PATH)
    scored.to_csv(config.SCORED_PATH, index=False)
    X_tr.to_csv(config.DATA_PROCESSED / "train_reference.csv", index=False)  # reference for drift checks
    imp.to_csv(config.DATA_PROCESSED / "feature_importance.csv", index=False)

    metadata = {
        **meta,
        "best_model": best, "family": MODEL_FAMILY[best],
        "thresholds": {"high": high_thr, "medium": med_thr},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "python_version": platform.python_version(),
        "n_rows": int(len(X)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "attrition_rate": float(y.mean()), "random_state": config.RANDOM_STATE,
        "selection_metric": "5-fold CV F2 on training split",
        "shap_available": shap_ok,
        "data_file": config.find_dataset(data_path).name,
    }
    metrics = {"models": results, "best_model": best, "data_quality": quality, "class_balance_train": {
        "stay": int((y_tr == 0).sum()), "leave": int((y_tr == 1).sum())}, "top_features": imp.head(10).to_dict("records")}
    config.META_PATH.write_text(json.dumps(metadata, indent=2))
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    evaluate.make_figures(metrics)
    log("Artifacts saved to models/ and data/processed/")
    return {"metadata": metadata, "metrics": metrics}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="Path to the attrition CSV")
    ap.add_argument("--quick", action="store_true", help="Smaller models, faster (for smoke tests)")
    a = ap.parse_args()
    run_training(a.data, a.quick)


if __name__ == "__main__":
    main()
