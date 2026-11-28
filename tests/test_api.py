"""API tests (need fastapi + httpx and trained artifacts in models/). Skipped automatically otherwise."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from fastapi.testclient import TestClient
    from api.main import app
    HAVE = (ROOT / "models" / "best_model.joblib").exists()
except Exception:  # fastapi/httpx missing
    HAVE = False

REC = {"Age": 29, "Department": "Sales", "JobRole": "Sales Executive", "MonthlyIncome": 2500, "JobSatisfaction": 1,
       "YearsAtCompany": 1, "WorkLifeBalance": 2, "OverTime": "Yes", "JobInvolvement": 2,
       "EnvironmentSatisfaction": 1, "TotalWorkingYears": 4, "YearsSinceLastPromotion": 1}


@unittest.skipUnless(HAVE, "fastapi/httpx not installed or model not trained")
class TestAPI(unittest.TestCase):
    def test_health_predict_errors(self):
        with TestClient(app) as c:
            self.assertEqual(c.get("/health").status_code, 200)
            r = c.post("/predict", json=REC); self.assertEqual(r.status_code, 200)
            self.assertIn(r.json()["risk_category"], {"Low", "Medium", "High"})
            self.assertEqual(c.post("/predict", json={**REC, "Age": 5}).status_code, 422)      # schema violation
            self.assertEqual(c.post("/predict", json={**REC, "Department": "X"}).status_code, 422)  # unknown category
            self.assertEqual(c.post("/predict/batch", json={"employees": [REC, REC]}).json()["count"], 2)


if __name__ == "__main__":
    unittest.main()
