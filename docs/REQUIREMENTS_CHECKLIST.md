# Requirement checklist (Assignment_5.docx = primary source; Assignment_5_Solution.docx adapted from insurance → HR)

Legend: ✅ implemented and smoke-tested · 🟡 code provided but needs your credentials/real run · 📝 you must add (personal info/screenshots)

| # | Requirement (source) | Where | Status |
|---|---|---|---|
| 1 | Compare Neural Networks with classical ML | `src/models.py`, `src/train.py`, report §11 | ✅ (run on real data to get numbers) |
| 2 | Bayesian classification concepts | `src/bayesian.py`, Gaussian NB in suite, report §12 | ✅ |
| 3 | Discriminant Analysis (LDA/QDA) | `src/models.py`, report §13 | ✅ (QDA is skipped with a message if it cannot fit) |
| 4 | Deploy best model with Watson Studio + WML | `ibm_watson/deployment.py`, guide | 🟡 not executed |
| 5 | REST API / scoring endpoint + documentation | `api/`, `docs/API_DOCUMENTATION.md`, `ibm_watson/scoring.py` | ✅ local (code verified by tests when FastAPI installed) · 🟡 Watson endpoint |
| 6 | Automated retraining/deployment with Watson Studio Jobs | `ibm_watson/retraining.py`, job notebook | ✅ local stages · 🟡 Jobs scheduling |
| 7 | Dashboard: attrition prediction, by department, risk categories, demographics, model metrics, HR KPIs | `dashboard/app.py` | ✅ helpers tested; run it once to confirm UI in your browser |
| 8 | Executive presentation (problem, workflow, insights, recommendations, impact, future) | `presentation/build_presentation.py` | ✅ generated from your results · 📝 add dashboard screenshot |
| 9 | Technical report (24 sections) | `reports/build_report.py` | ✅ generated from your results · 📝 name/roll/institute |
| 10 | End-to-end platform, notebook | `run_all.py`, `notebooks/` | ✅ |
| 11 | Git repository with complete project history | `docs/GITHUB_UPLOAD.md` | 📝 you push |
| 12 | Solution-guide items adapted: SHAP/explainability, ROC-AUC, latency, online vs batch, IAM, drift, ROI | `src/explain.py`, guide, report §20 | ✅ (SHAP needs `pip install shap`; latency benchmark not implemented; ROI is an assumption-based scenario) |

Insurance-specific items in the guide (claim cost, loss ratio, CLV, telematics, clustering) were intentionally **not** implemented; HR analogues
(attrition rate, retention rate, replacement-cost scenario, risk tiers) were used instead.
