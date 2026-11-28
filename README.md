# Employee Attrition Analytics Platform

ADSP Assignment 5 - end-to-end HR analytics: EDA → 10 ML models (classical, ANN, Naive Bayes, LDA, QDA) → best-model selection →
prediction system → FastAPI REST API → Streamlit dashboard → IBM Watson ML deployment code + retraining workflow → report + PPT.

> **Honesty notes**
> * The IBM HR dataset is **not bundled** (download it from Kaggle, step 4). All metrics/figures/report/PPT are generated **from your run on the real data**; nothing is hard-coded.
> * The IBM Watson scripts are written against the official SDK but were **not executed** by the author (no IBM Cloud credentials). Do not claim a deployment until you have run them and verified the endpoint (see `docs/IBM_WATSON_GUIDE.md`).
> * `tests/synthetic_data.py` is a random stand-in used only to smoke-test the code. Never report results from it.

## Folder structure
```
employee-attrition-analytics/
├── data/raw/            <- put the Kaggle CSV here      data/processed/  <- generated
├── notebooks/           employee_attrition_analysis.ipynb
├── models/              best_model.joblib, metadata.json, metrics.json (generated)
├── src/                 config, preprocessing, models, train, evaluate, explain, predict, eda, bayesian, drift
├── api/                 main.py (FastAPI), schemas.py
├── dashboard/           app.py (Streamlit), data_utils.py
├── ibm_watson/          deployment.py, scoring.py, retraining.py, retraining_job_notebook.py
├── reports/             build_report.py -> technical_report.md, figures/
├── presentation/        build_presentation.py -> .pptx
├── tests/  docs/  run_all.py  requirements*.txt  .env.example  .gitignore
```

## Run it - step by step (Windows / macOS / Linux)

**0. Prerequisites:** Python 3.10-3.12 (`python --version`), pip, optionally Git and VS Code.

**1. Unzip** the project and open a terminal *inside* the `employee-attrition-analytics` folder
(VS Code: File → Open Folder → Terminal → New Terminal).

**2. Create a virtual environment**
```bash
# Windows (PowerShell)                    # macOS / Linux
python -m venv .venv                      python3 -m venv .venv
.venv\Scripts\Activate.ps1                source .venv/bin/activate
```
(PowerShell blocked? run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` in cmd.)

**3. Install dependencies**
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If `xgboost` or `shap` fail to install, delete those two lines - the code skips them automatically.

**4. Get the dataset** - Kaggle → "IBM HR Analytics Employee Attrition & Performance" (user `pavansubhasht`).
Download and place `WA_Fn-UseC_-HR-Employee-Attrition.csv` in `data/raw/`.

**5. Build everything (EDA, training, report, PPT)**
```bash
python run_all.py --name "Your Name" --roll "Your Roll No" --institute "Your College"
```
Takes a few minutes (`--quick` for a fast trial). Creates: `models/*`, `data/processed/*`, `reports/figures/*.png`,
`reports/technical_report.md`, `presentation/Employee_Attrition_Executive_Presentation.pptx`.

**6. Dashboard**
```bash
streamlit run dashboard/app.py          # opens http://localhost:8501
```

**7. REST API** (second terminal, venv activated)
```bash
uvicorn api.main:app --reload --port 8000     # docs: http://127.0.0.1:8000/docs
```
Make the dashboard's *Individual Prediction* tab use the API:
`set API_URL=http://127.0.0.1:8000` (PowerShell: `$env:API_URL="http://127.0.0.1:8000"`; macOS/Linux: `export API_URL=...`) before step 6.
Details & payloads: `docs/API_DOCUMENTATION.md`.

**8. Tests**
```bash
python -m pytest -q
```

**9. Word/PDF report (optional)** - `pandoc reports/technical_report.md -o reports/technical_report.docx --resource-path=reports`
(install Pandoc first), or open the `.md` in VS Code and print to PDF. Add your own screenshots of the dashboard to
`presentation/screenshots/dashboard.png` and re-run `python presentation/build_presentation.py --name "Your Name"`.

**10. IBM Watson** - follow `docs/IBM_WATSON_GUIDE.md`.

**11. GitHub** - follow `docs/GITHUB_UPLOAD.md`.

## Design decisions (short)
* One scikit-learn `Pipeline` (impute → scale → one-hot → classifier) is saved; API, dashboard and Watson all call the same object → no train/serve skew.
* Imbalance: class weights + threshold tuned for **F2** on out-of-fold training predictions (missed leavers are costlier than false alarms). Best model = highest 5-fold CV F2 on the train split; test split used once.
* Risk tiers: High ≥ tuned threshold, Medium ≥ half of it, else Low. Probabilities are model scores (not calibrated).
* Dashboard risk scores are **out-of-fold**, so no employee is scored by a model that trained on them.
* Per-employee explanation = occlusion (reset each field to training median/mode, measure probability change). Global = permutation importance (+ SHAP if installed).

## Troubleshooting
| Problem | Fix |
|---|---|
| `Dataset not found` | CSV must be in `data/raw/` |
| `Model artifacts not found` | run `python run_all.py` (or `python -m src.train`) first |
| `streamlit`/`uvicorn` not recognised | venv not activated; or use `python -m streamlit run ...` / `python -m uvicorn ...` |
| Port in use | `--port 8001` / `streamlit run dashboard/app.py --server.port 8502` |
| Training slow | `python run_all.py --quick` |
