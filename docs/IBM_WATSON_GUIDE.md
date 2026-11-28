# IBM Watson Studio + Watson Machine Learning deployment guide

**Status:** code in `ibm_watson/` is written for the `ibm-watsonx-ai` SDK but was **not executed** by the author (no credentials).
Run it, check each step in the IBM Cloud console, and only then write "deployed" in your report/PPT (re-run
`python reports/build_report.py` afterwards - it records `models/watson_state.json` IDs automatically).

## A. One-time IBM Cloud setup
1. Create a free IBM Cloud account → https://cloud.ibm.com.
2. Catalog → create **Watson Studio** and **Watson Machine Learning** (Lite plan) in the same region (e.g. Dallas = `us-south`).
3. Create **Cloud Object Storage** (Lite) - a Deployment Space needs it.
4. Create an **API key**: Manage → Access (IAM) → API keys → Create. Copy it once.
5. Copy the CRNs: Resource list → your WML instance → CRN; same for COS.
6. `cp .env.example .env` and fill `IBM_CLOUD_API_KEY`, `WML_URL` (region URL), `WML_COS_CRN`, `WML_INSTANCE_CRN`. **Never commit `.env`.**

## B. Match the runtime (important)
The pickled sklearn Pipeline must load in the Watson runtime. Check IBM docs "Supported software specifications" and pick a spec whose
scikit-learn version you can install locally. Default here: `runtime-24.1-py3.11` ↔ `scikit-learn_1.3`. Easiest path:
```bash
python3.11 -m venv .venv-watson && source .venv-watson/bin/activate   # Windows: .venv-watson\Scripts\activate
pip install -r requirements-watson.txt pytest python-pptx streamlit plotly fastapi uvicorn httpx
python run_all.py ...        # retrain in this env, then deploy
```
(`xgboost` would need to exist in the runtime - if XGBoost is your best model, choose a runtime that includes it or deploy the best sklearn-native model.)

## C. Deploy (each step is idempotent enough to re-run)
```bash
python -m ibm_watson.deployment space      # 1. Deployment Space (dev/staging/prod = one space each; set WML_SPACE_NAME)
python -m ibm_watson.deployment model      # 2. serialise + store Pipeline in WML repository
python -m ibm_watson.deployment online     # 3. online deployment -> prints scoring endpoint
python -m ibm_watson.deployment score      # 4. online scoring test
python -m ibm_watson.deployment batch      # 5. batch deployment
python -m ibm_watson.deployment batch-job  # 6. submit a batch scoring job
```
or `python -m ibm_watson.deployment all` for 1-4. IDs are saved in `models/watson_state.json` (not secrets, but git-ignored).
Alternative: create the space in the UI (Deployments → New space), put its ID in `WML_SPACE_ID`.

## D. Authentication & REST scoring
IAM flow: API key → `POST https://iam.cloud.ibm.com/identity/token` (grant_type apikey) → bearer token (≈1 h) →
`POST {WML_URL}/ml/v4/deployments/{deployment_id}/predictions?version=2021-05-01` with
```json
{"input_data": [{"fields": ["Age", "..."], "values": [[29, "..."]]}]}
```
`python -m ibm_watson.scoring` does exactly this using plain `requests` (set `WML_DEPLOYMENT_ID`). The payload must contain **all training
columns in training order** - `AttritionPredictor.build_frame()` guarantees this by filling defaults. Status codes: 200, 400 (bad payload),
401 (bad/expired token), 500. The response holds `prediction` and `probability` `[p_stay, p_leave]`.

Online scoring = low-latency requests (web form, HR portal). Batch scoring = scheduled scoring of the whole workforce (inputs/outputs can be COS files).

## E. Automated workflow with Watson Studio Jobs
`ibm_watson/retraining.py` implements: ingest → PSI drift check → train + evaluate → champion/challenger gate → local versioning
(`models/model_registry.json`) → optional WML redeploy (`--deploy`). Test locally:
```bash
python -m ibm_watson.retraining --data data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv --quick
```
To run it as a Job: Watson Studio project → add the project files (upload zip or Git integration) → run
`python ibm_watson/retraining_job_notebook.py` to create `retraining_job.ipynb`, upload it as a notebook → notebook → **Jobs → Create job →
schedule** (e.g. weekly) → add `IBM_CLOUD_API_KEY`, `WML_SPACE_ID`, `REPO_DIR` as job environment variables.

| Capability | Status |
|---|---|
| Drift (PSI), retraining, gating, versioning | implemented + smoke-tested locally |
| WML store/redeploy, Jobs scheduling | code/instructions provided, **not executed** |
| Managed drift/fairness monitoring (Watson OpenScale / watsonx.governance) | proposed future enhancement |
