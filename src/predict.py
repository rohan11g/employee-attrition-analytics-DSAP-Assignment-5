"""Single prediction entry point shared by the API, the dashboard and the IBM Watson scripts.

The saved Pipeline already contains preprocessing, so raw feature values go straight in.
Fields the user does not supply are filled with the training median / mode.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from . import config


class AttritionPredictor:
    def __init__(self, model_path=None, meta_path=None):
        model_path, meta_path = Path(model_path or config.MODEL_PATH), Path(meta_path or config.META_PATH)
        if not model_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError("Model artifacts not found. Run `python -m src.train` first.")
        self.pipe = joblib.load(model_path)
        self.meta = json.loads(meta_path.read_text())
        self.columns = self.meta["feature_columns"]
        self.thr = self.meta["thresholds"]

    # ---- validation / frame building -------------------------------------------------
    def build_frame(self, records: list[dict]) -> pd.DataFrame:
        rows = []
        for rec in records:
            unknown = set(rec) - set(self.columns)
            if unknown:
                raise ValueError(f"Unknown field(s): {sorted(unknown)}")
            missing_key = [f for f in config.KEY_INPUT_FIELDS if rec.get(f) is None]
            if missing_key:
                raise ValueError(f"Missing required field(s): {missing_key}")
            row = dict(self.meta["defaults"])
            row.update({k: v for k, v in rec.items() if v is not None})
            for c in self.meta["categorical_cols"]:
                if str(row[c]) not in self.meta["categories"][c]:
                    raise ValueError(f"Invalid value '{row[c]}' for {c}. Allowed: {self.meta['categories'][c]}")
                row[c] = str(row[c])
            for c in self.meta["numeric_cols"]:
                try:
                    row[c] = float(row[c])
                except (TypeError, ValueError):
                    raise ValueError(f"Field {c} must be numeric, got '{row[c]}'")
            rows.append(row)
        return pd.DataFrame(rows)[self.columns]

    def risk_category(self, p: float) -> str:
        return "High" if p >= self.thr["high"] else "Medium" if p >= self.thr["medium"] else "Low"

    def predict_proba(self, records: list[dict]) -> list[float]:
        return self.pipe.predict_proba(self.build_frame(records))[:, 1].tolist()

    # ---- explanation -----------------------------------------------------------------
    def explain(self, record: dict, top_k: int = 5) -> list[dict]:
        """Occlusion explanation: reset each supplied field to the training default and measure
        the change in probability. Positive impact = this value pushes risk UP."""
        base = self.build_frame([record])
        p0 = float(self.pipe.predict_proba(base)[:, 1][0])
        fields = [f for f in record if f in self.columns and record[f] is not None]
        variants = []
        for f in fields:
            v = base.copy()
            v.at[0, f] = self.meta["defaults"][f]
            variants.append(v)
        if not variants:
            return []
        p_alt = self.pipe.predict_proba(pd.concat(variants, ignore_index=True))[:, 1]
        out = [{"feature": f, "value": record[f], "impact": round(p0 - float(pa), 4),
                "direction": "increases risk" if p0 - pa > 0 else "decreases risk"}
               for f, pa in zip(fields, p_alt)]
        out.sort(key=lambda d: abs(d["impact"]), reverse=True)
        return out[:top_k]

    def predict(self, record: dict, explain: bool = True) -> dict:
        p = self.predict_proba([record])[0]
        res = {
            "attrition_probability": round(p, 4),
            "prediction": "Likely to leave" if p >= self.thr["high"] else "Likely to stay",
            "risk_category": self.risk_category(p),
            "model": self.meta["best_model"],
            "thresholds": self.thr,
        }
        if explain:
            res["top_factors"] = self.explain(record)
        return res
