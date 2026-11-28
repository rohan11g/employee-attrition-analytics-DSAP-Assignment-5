"""Data-drift monitoring with the Population Stability Index (PSI).

PSI = sum_i (a_i - e_i) * ln(a_i / e_i)   (e = reference share, a = new-data share per bin)
Rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant shift.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config
from .preprocessing import clean, load_raw

EPS = 1e-4


def psi_numeric(ref: pd.Series, new: pd.Series, bins=10) -> float:
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref.dropna(), edges)[0] / max(ref.notna().sum(), 1)
    a = np.histogram(new.dropna(), edges)[0] / max(new.notna().sum(), 1)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(ref: pd.Series, new: pd.Series) -> float:
    cats = sorted(set(ref.dropna().astype(str)) | set(new.dropna().astype(str)))
    e = ref.astype(str).value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=EPS)
    a = new.astype(str).value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def status(v: float) -> str:
    return "stable" if v < 0.10 else "moderate" if v < 0.25 else "significant"


def compute_drift(ref: pd.DataFrame, new: pd.DataFrame) -> dict:
    rows = {}
    for c in ref.columns:
        if c not in new.columns:
            continue
        v = psi_numeric(ref[c], new[c]) if pd.api.types.is_numeric_dtype(ref[c]) else psi_categorical(ref[c], new[c])
        rows[c] = {"psi": round(v, 4), "status": status(v)}
    flagged = [c for c, r in rows.items() if r["status"] == "significant"]
    return {"columns": rows, "n_significant": len(flagged), "significant_columns": flagged,
            "retrain_recommended": len(flagged) >= 3}


def main():
    ap = argparse.ArgumentParser(description="PSI drift check of a new CSV vs. the training reference")
    ap.add_argument("--new", required=True, help="CSV with new employee records (same schema as training data)")
    a = ap.parse_args()
    ref = pd.read_csv(config.DATA_PROCESSED / "train_reference.csv")
    _, X_new, _ = clean(load_raw(a.new))
    res = compute_drift(ref, X_new)
    out = config.MODELS_DIR / "drift_report.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"{res['n_significant']} column(s) with significant drift: {res['significant_columns']}")
    print("Retrain recommended:", res["retrain_recommended"], "| report:", out)


if __name__ == "__main__":
    main()
