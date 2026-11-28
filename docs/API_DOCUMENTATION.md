# REST API documentation (local FastAPI service)

Start: `uvicorn api.main:app --reload --port 8000` · Interactive docs: `/docs` (Swagger) and `/redoc`.
This API is **separate** from the IBM Watson ML endpoint (see `docs/IBM_WATSON_GUIDE.md`).

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + model info |
| POST | `/predict` | one employee → probability, risk, top factors |
| POST | `/predict/batch` | up to 1000 employees (no explanations) |

### Required fields (`POST /predict`)
`Age` (18-70), `Department`, `JobRole`, `MonthlyIncome` (>0), `JobSatisfaction` (1-4), `YearsAtCompany` (≥0), `WorkLifeBalance` (1-4),
`OverTime` (Yes/No), `JobInvolvement` (1-4), `EnvironmentSatisfaction` (1-4), `TotalWorkingYears` (≥0), `YearsSinceLastPromotion` (≥0).
Optional: Gender, MaritalStatus, EducationField, BusinessTravel, Education, JobLevel, DistanceFromHome, DailyRate, HourlyRate, MonthlyRate,
NumCompaniesWorked, PercentSalaryHike, PerformanceRating, RelationshipSatisfaction, StockOptionLevel, TrainingTimesLastYear,
YearsInCurrentRole, YearsWithCurrManager. Missing optional fields are filled with the training median/mode. Unknown fields are rejected (422).
Categorical values must be ones seen in training (e.g. Department ∈ {Sales, Research & Development, Human Resources}).

### Example request
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
 "Age": 29, "Department": "Sales", "JobRole": "Sales Executive", "MonthlyIncome": 2500,
 "JobSatisfaction": 1, "YearsAtCompany": 1, "WorkLifeBalance": 2, "OverTime": "Yes",
 "JobInvolvement": 2, "EnvironmentSatisfaction": 1, "TotalWorkingYears": 4, "YearsSinceLastPromotion": 1}'
```
### Response shape (values below are placeholders - they depend on your trained model)
```json
{
  "attrition_probability": 0.0,
  "prediction": "Likely to stay | Likely to leave",
  "risk_category": "Low | Medium | High",
  "model": "<best model name>",
  "thresholds": {"high": 0.0, "medium": 0.0},
  "top_factors": [{"feature": "OverTime", "value": "Yes", "impact": 0.0, "direction": "increases risk"}]
}
```
`impact` = change in probability when that field is reset to the training median/mode (positive ⇒ raises risk).

### Status codes
| Code | Meaning |
|---|---|
| 200 | success |
| 422 | validation error (out-of-range number, missing/unknown field, category not seen in training) |
| 500 | unexpected server error (details are logged, not returned) |
| 503 | model artifacts not loaded (run training) - `/health` also returns 503 |

(400/401 apply to the **IBM Watson** endpoint: 400 malformed payload, 401 invalid/expired IAM token.)

### Python client
```python
import requests
r = requests.post("http://127.0.0.1:8000/predict", json={...}, timeout=15); r.raise_for_status(); print(r.json())
```
### Connecting the dashboard
Set `API_URL=http://127.0.0.1:8000` before `streamlit run dashboard/app.py`; the Individual Prediction tab then POSTs to `/predict`
(if unset it loads the saved model directly). Run the API tests with `python -m pytest tests/test_api.py -q`.
