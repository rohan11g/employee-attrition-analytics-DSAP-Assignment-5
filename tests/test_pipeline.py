"""Smoke / consistency tests. Run:  python -m pytest -q   (or: python -m unittest discover tests)
They use SYNTHETIC data purely to verify the code paths - not to produce results."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pandas as pd

import synthetic_data
from src import config, drift, train
from src.predict import AttritionPredictor

REC = dict(Age=29, Department="Sales", JobRole="Sales Executive", MonthlyIncome=2500, JobSatisfaction=1,
           YearsAtCompany=1, WorkLifeBalance=2, OverTime="Yes", JobInvolvement=2, EnvironmentSatisfaction=1,
           TotalWorkingYears=4, YearsSinceLastPromotion=1)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # redirect every artifact path to a temp dir so real models are never overwritten
        cls.tmp = Path(tempfile.mkdtemp())
        for name in ("MODELS_DIR", "DATA_PROCESSED", "FIGURES_DIR"):
            (cls.tmp / name).mkdir()
            setattr(config, name, cls.tmp / name)
        config.MODEL_PATH = config.MODELS_DIR / "best_model.joblib"
        config.META_PATH = config.MODELS_DIR / "metadata.json"
        config.METRICS_PATH = config.MODELS_DIR / "metrics.json"
        config.SCORED_PATH = config.DATA_PROCESSED / "scored_employees.csv"
        csv = cls.tmp / "synth.csv"
        synthetic_data.make().to_csv(csv, index=False)
        cls.csv = csv
        cls.result = train.run_training(csv, quick=True, verbose=False)
        cls.pred = AttritionPredictor(config.MODEL_PATH, config.META_PATH)

    def test_all_required_model_families_trained(self):
        names = set(self.result["metrics"]["models"])
        for n in ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF)", "KNN", "ANN (MLP)", "Naive Bayes", "LDA"]:
            self.assertIn(n, names)

    def test_metrics_present(self):
        m = next(iter(self.result["metrics"]["models"].values()))["test"]
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"]:
            self.assertIn(k, m)

    def test_prediction_shape(self):
        r = self.pred.predict(REC)
        self.assertTrue(0 <= r["attrition_probability"] <= 1)
        self.assertIn(r["risk_category"], {"Low", "Medium", "High"})
        self.assertTrue(r["top_factors"])

    def test_prediction_matches_training_pipeline(self):
        """Predictor must give the same probability as calling the saved pipeline on a full row."""
        scored = pd.read_csv(config.SCORED_PATH)
        row = scored.iloc[0][self.pred.columns].to_dict()
        p1 = self.pred.predict_proba([row | {}])  # all columns supplied -> no defaults needed
        p2 = self.pred.pipe.predict_proba(pd.DataFrame([row])[self.pred.columns])[:, 1].tolist()
        self.assertAlmostEqual(p1[0], p2[0], places=9)

    def test_validation_errors(self):
        for bad in [dict(REC, Department="Nope"), {k: v for k, v in REC.items() if k != "Age"}, dict(REC, Foo=1), dict(REC, Age="x")]:
            with self.assertRaises(ValueError):
                self.pred.predict(bad)

    def test_drift_detects_shift(self):
        ref = pd.read_csv(config.DATA_PROCESSED / "train_reference.csv")
        shifted = ref.copy(); shifted["Age"] = shifted["Age"] + 20
        res = drift.compute_drift(ref, shifted)
        self.assertIn("Age", res["significant_columns"])
        self.assertEqual(drift.compute_drift(ref, ref)["n_significant"], 0)

    def test_dashboard_helpers(self):
        from dashboard import data_utils as du
        d = du.add_bands(pd.read_csv(config.SCORED_PATH))
        k = du.kpis(d)
        self.assertAlmostEqual(k["attrition_rate"] + k["retention_rate"], 100.0)
        self.assertEqual(du.risk_mix(d)["Employees"].sum(), len(d))


if __name__ == "__main__":
    unittest.main()
