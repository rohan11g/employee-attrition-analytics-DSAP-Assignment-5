"""Generate reports/technical_report.md from the REAL artifacts produced by training.

Every number in the report is read from models/*.json or data/processed/*.csv - nothing is typed in by hand.
Usage:  python reports/build_report.py --name "Your Name" --roll "Your Roll No" --course "ADSP" --institute "Your College"
Then (optional):  pandoc reports/technical_report.md -o reports/technical_report.docx --resource-path=reports
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src import config


def load(p, required=True):
    p = Path(p)
    if not p.exists():
        if required:
            sys.exit(f"Missing {p}. Run `python run_all.py` (or `python -m src.train`) first.")
        return None
    return json.loads(p.read_text())


def pct(x): return f"{x * 100:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="[Student Name]"); ap.add_argument("--roll", default="[Roll No.]")
    ap.add_argument("--course", default="Advanced Data Science and Programming (ADSP)")
    ap.add_argument("--institute", default="[Institute]")
    a = ap.parse_args()

    M = load(config.METRICS_PATH); META = load(config.META_PATH); EDA = load(config.MODELS_DIR / "eda_summary.json")
    BAY = load(config.MODELS_DIR / "bayesian_demo.json", False); WS = load(config.MODELS_DIR / "watson_state.json", False)
    scored = pd.read_csv(config.SCORED_PATH)
    models, best = M["models"], M["best_model"]; B = models[best]
    skipped = [n for n in ["XGBoost", "QDA"] if n not in models]

    # ---- tables
    rows = ["| Model | Family | Threshold | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | CV F2 (train) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in sorted(models.items(), key=lambda kv: -kv[1]["cv"]["f2"]):
        t = m["test"]
        rows.append(f"| {n}{' **(selected)**' if n == best else ''} | {m['family']} | {t['threshold']:.2f} | {t['accuracy']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | {t['f2']:.3f} | {t['roc_auc']:.3f} | {m['cv']['f2']:.3f} |")
    cmp_table = "\n".join(rows)
    (tn, fp), (fn, tp) = B["test"]["confusion_matrix"]

    fam_best = {}
    for n, m in models.items():  # best model per family by CV F2
        if m["family"] not in fam_best or m["cv"]["f2"] > fam_best[m["family"]][1]["cv"]["f2"]:
            fam_best[m["family"]] = (n, m)
    fam_rows = "\n".join(f"| {f} | {n} | {m['test']['recall']:.3f} | {m['test']['roc_auc']:.3f} | {m['test']['f1']:.3f} |" for f, (n, m) in fam_best.items())

    imp = pd.DataFrame(M["top_features"])
    imp_md = "\n".join(f"| {r.feature} | {r.importance:.4f} |" for r in imp.itertuples())
    top3 = ", ".join(imp["feature"].head(3))

    dept = EDA["rate_by_department"]; hi_dept = max(dept, key=dept.get) if dept else None
    ot = EDA["rate_by_overtime"]
    corr_md = "\n".join(f"| {k} | {v:+.3f} |" for k, v in EDA["top_numeric_correlations_with_attrition"].items())
    q = EDA["data_quality"]

    bay_md = "_Bayesian demo not generated._"
    if BAY:
        bay_md = f"Prior P(Leave) = {BAY['prior_leave']:.4f}, P(Stay) = {BAY['prior_stay']:.4f} (training split).\n\n| Evidence observed | Likelihood P(x\\|Leave) | Likelihood P(x\\|Stay) | Evidence P(x) | Posterior P(Leave\\|x) |\n|---|---|---|---|---|\n"
        for e in BAY["examples"]:
            bay_md += f"| {' AND '.join(e['conditions'])} | {e['likelihood_given_leave']:.4f} | {e['likelihood_given_stay']:.4f} | {e['evidence']:.4f} | {e['posterior_leave']:.4f} |\n"
        if BAY["examples"] and "empirical_check" in BAY["examples"][0]:
            bay_md += f"\nFor the single-feature case the directly observed frequency of attrition among overtime workers is {BAY['examples'][0]['empirical_check']:.4f}; the small difference from the posterior is due to Laplace smoothing."

    # business scenario (assumptions are config values, clearly labelled)
    leavers = scored[scored["Attrition"] == 1]
    avg_cost = leavers["MonthlyIncome"].mean() * 12 * config.REPLACEMENT_COST_PCT_OF_ANNUAL_SALARY
    scen = tp * config.INTERVENTION_SUCCESS_RATE * avg_cost

    deploy_status = ("**Deployment status:** the deployment scripts were run and the following IDs were recorded in `models/watson_state.json`: "
                     f"`{json.dumps({k: v for k, v in WS.items() if k.endswith('_id')})}`. Verify these in the IBM Cloud console before submission."
                     if WS else
                     "**Deployment status: NOT deployed at the time this report was generated.** The deployment-ready code (`ibm_watson/deployment.py`) "
                     "and exact setup steps (`docs/IBM_WATSON_GUIDE.md`) are provided; no claim is made that a Watson deployment exists. "
                     "After running the deployment, regenerate this report to record the deployment IDs.")

    md = f"""---
title: "Employee Attrition Analytics Platform"
---

# 1. Cover Page

**Employee Attrition Analytics Platform**
*An end-to-end machine-learning, deployment and dashboard solution for HR analytics*

| | |
|---|---|
| Course | {a.course} |
| Assignment | 5 - Deployment and Enterprise Delivery |
| Student | {a.name} ({a.roll}) |
| Institute | {a.institute} |
| Date | {date.today():%d %B %Y} |

# 2. Abstract

Employee attrition imposes recruitment, training and productivity costs on organisations. This project builds an end-to-end analytics platform that predicts which employees are likely to leave, explains the drivers, and exposes the results through a REST API and an interactive dashboard. Using the IBM HR Analytics dataset ({EDA['n_rows_clean']} employees after cleaning, attrition rate {EDA['attrition_rate_pct']}%), ten classifiers were compared: classical machine learning, an artificial neural network, Naive Bayes, LDA and QDA. Models were selected by 5-fold cross-validated F2 on the training split to favour recall, and evaluated once on a stratified hold-out test set. The selected model is **{best}**, which obtained recall {B['test']['recall']:.3f}, precision {B['test']['precision']:.3f} and ROC-AUC {B['test']['roc_auc']:.3f} on the test set. The pipeline is packaged for IBM Watson Machine Learning, served locally through FastAPI and visualised in Streamlit.

# 3. Introduction

Human-resource analytics applies statistical and machine-learning methods to workforce data so that retention decisions are evidence-based. Voluntary turnover is costly because replacing an employee involves recruitment, onboarding and lost productivity. A predictive model that ranks employees by risk lets HR focus limited retention effort (e.g. career conversations, workload changes) where it matters most.

# 4. Problem Statement

Given employee attributes (demographics, role, compensation, satisfaction, tenure, overtime), predict the binary outcome *Attrition* (Yes/No), output a probability with a Low/Medium/High risk category, and explain the main contributing factors. The task is imbalanced (only {EDA['attrition_rate_pct']}% leavers), and the costs of errors are asymmetric: failing to flag an employee who leaves (false negative) is more costly than a false alarm.

# 5. Project Objectives

1. Build a reproducible pipeline for cleaning, EDA, preprocessing and leakage-free modelling.
2. Compare classical ML, an ANN, Naive Bayes, LDA and QDA with a common evaluation protocol.
3. Select the model using a metric that reflects the cost of missed leavers.
4. Provide a prediction system, a validated REST API and a deployment path to IBM Watson Machine Learning.
5. Deliver an interactive HR dashboard and an executive presentation.

# 6. Literature Review / Background

- **Logistic regression** models the log-odds as a linear function of features and remains a strong, interpretable baseline for tabular HR data.
- **Tree ensembles** (Breiman, 2001; Chen & Guestrin, 2016) capture non-linear interactions and usually perform very well on small tabular datasets.
- **Artificial neural networks** learn hierarchical non-linear representations; on small tabular data they tend to need strong regularisation and often do not outperform tree ensembles.
- **Naive Bayes** applies Bayes' theorem with a conditional-independence assumption; **LDA/QDA** (Fisher, 1936) model class-conditional Gaussian distributions with shared (LDA) or class-specific (QDA) covariance.
- **Explainability**: permutation importance and SHAP (Lundberg & Lee, 2017) attribute predictions to features.

# 7. Dataset Description

The IBM HR Analytics Employee Attrition & Performance dataset (a fictional dataset created by IBM data scientists and distributed on Kaggle) contains {q['rows']} rows and {q['columns']} columns. The target is `Attrition`. Features cover demographics (Age, Gender, MaritalStatus), job (Department, JobRole, JobLevel, OverTime, BusinessTravel), compensation (MonthlyIncome, PercentSalaryHike, StockOptionLevel), satisfaction scores (JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance, ...) and tenure (YearsAtCompany, YearsSinceLastPromotion, TotalWorkingYears, ...). Data file used: `{META.get('data_file', 'data/raw CSV')}`.

# 8. Data Preprocessing

| Check | Result |
|---|---|
| Rows / columns (raw) | {q['rows']} / {q['columns']} |
| Duplicate rows | {q['duplicate_rows']} |
| Missing values (total) | {q['missing_values_total']} |
| Constant columns | {', '.join(q['constant_columns']) or 'none'} |

Steps: (i) constant/identifier columns (`EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`) removed from the feature set; (ii) target mapped Yes→1, No→0; (iii) numeric features median-imputed and standardised, categorical features mode-imputed and one-hot encoded (`handle_unknown='ignore'`); (iv) a stratified {int((1-config.TEST_SIZE)*100)}/{int(config.TEST_SIZE*100)} train-test split (random_state={config.RANDOM_STATE}).
**Leakage prevention:** all transformers are inside a scikit-learn `Pipeline`, fitted on training folds only; the threshold and the model are selected on out-of-fold training predictions; the test set is used once for reporting.
**Class imbalance:** imbalance ratio (stay : leave) = {EDA['imbalance_ratio_stay_to_leave']} : 1. It is treated with class weights where the estimator supports them (`class_weight='balanced'`, `scale_pos_weight` for XGBoost) and, for all models, by tuning the decision threshold on out-of-fold predictions to maximise F2. SMOTE was not used.

![Class distribution](figures/class_balance.png)

# 9. Exploratory Data Analysis

- Overall attrition rate: **{EDA['attrition_rate_pct']}%**; average age {EDA['avg_age']}; average monthly income {EDA['avg_monthly_income']:.0f}.
- Attrition by department (%): {json.dumps(dept)}{f"; highest: **{hi_dept}**" if hi_dept else ''}.
- Attrition by overtime (%): {json.dumps(ot)}.
- Median monthly income - leavers: {EDA['median_income_left_vs_stayed'].get('left')}, stayers: {EDA['median_income_left_vs_stayed'].get('stayed')}.

Top numeric correlations with attrition (Pearson, binary target):

| Feature | r |
|---|---|
{corr_md}

![Attrition by department](figures/attr_department.png)
![Attrition by overtime](figures/attr_overtime.png)
![Attrition by age group](figures/attr_agegroup.png)
![Attrition by income band](figures/attr_income.png)
![Correlation matrix](figures/correlation.png)

# 10. Machine Learning Methodology

All models share the same preprocessing pipeline. Hyper-parameters are fixed, sensible defaults (see `src/models.py`); an extensive grid search was not performed (see Limitations). Procedure for each model:

1. 5-fold stratified cross-validation on the training split → out-of-fold probabilities.
2. Decision threshold $t^*$ = argmax of $F_2$ over out-of-fold predictions, where
   $$F_\\beta = (1+\\beta^2)\\frac{{P\\cdot R}}{{\\beta^2 P + R}},\\quad \\beta = 2.$$
3. Refit on the full training split; evaluate once on the test split at $t^*$.

Metrics: Accuracy $=\\frac{{TP+TN}}{{N}}$, Precision $=\\frac{{TP}}{{TP+FP}}$, Recall $=\\frac{{TP}}{{TP+FN}}$, F1 $=2\\frac{{PR}}{{P+R}}$, ROC-AUC (threshold-independent).
Models: {', '.join(models)}.{' Not available in this run: ' + ', '.join(skipped) + '.' if skipped else ''}

# 11. Classical ML vs Neural Network Comparison

**ANN architecture:** input layer = all one-hot/standardised features; hidden layer 1 = 64 ReLU units; hidden layer 2 = 32 ReLU units; output layer = 1 sigmoid unit giving P(leave). ReLU $f(z)=\\max(0,z)$ avoids vanishing gradients; sigmoid $\\sigma(z)=1/(1+e^{{-z}})$ maps the output to a probability. Regularisation: L2 weight penalty (`alpha=0.01`) and early stopping (15 epochs patience on a 15% validation split). The scikit-learn MLP does not support dropout; this is a documented limitation.

Best model per family (test set):

| Family | Best model | Recall | ROC-AUC | F1 |
|---|---|---|---|---|
{fam_rows}

ANN (MLP): recall {models.get('ANN (MLP)', {}).get('test', {}).get('recall', float('nan')):.3f}, ROC-AUC {models.get('ANN (MLP)', {}).get('test', {}).get('roc_auc', float('nan')):.3f}. With ~{META['n_train']} training rows, neural networks have limited data to learn from; the comparison above shows empirically how it ranks against the classical models on this dataset.

# 12. Bayesian Classification

Bayes' theorem: $$P(\\text{{Leave}}\\mid x)=\\frac{{P(x\\mid \\text{{Leave}})\\,P(\\text{{Leave}})}}{{P(x)}},\\qquad P(x)=\\sum_c P(x\\mid c)P(c).$$
*Prior* = base rate of attrition; *likelihood* = how common the observed evidence is among leavers; *evidence* = how common it is overall; *posterior* = updated probability after seeing the evidence. Naive Bayes assumes $P(x_1,\\dots,x_n\\mid c)=\\prod_i P(x_i\\mid c)$. Worked example on the training split (Laplace-smoothed):

{bay_md}

Gaussian Naive Bayes (in the model suite): recall {models.get('Naive Bayes', {}).get('test', {}).get('recall', float('nan')):.3f}, ROC-AUC {models.get('Naive Bayes', {}).get('test', {}).get('roc_auc', float('nan')):.3f}. Because one-hot encoded features are strongly dependent, the independence assumption is violated, which typically limits its ranking quality.

# 13. LDA and QDA

LDA assumes each class is multivariate-Gaussian with a **common** covariance $\\Sigma$, giving the linear discriminant $\\delta_k(x)=x^T\\Sigma^{{-1}}\\mu_k-\\tfrac12\\mu_k^T\\Sigma^{{-1}}\\mu_k+\\ln\\pi_k$ and linear decision boundaries. QDA allows class-specific $\\Sigma_k$, giving quadratic boundaries but needing many more parameters; it requires more samples per class than features, so a regularisation parameter (`reg_param=0.5`) is used. LDA uses automatic shrinkage. Assumptions (Gaussianity, equal covariance for LDA) are only approximately met because many features are binary/ordinal; results should be interpreted accordingly.

| | Recall | ROC-AUC | F1 |
|---|---|---|---|
| LDA | {models.get('LDA', {}).get('test', {}).get('recall', float('nan')):.3f} | {models.get('LDA', {}).get('test', {}).get('roc_auc', float('nan')):.3f} | {models.get('LDA', {}).get('test', {}).get('f1', float('nan')):.3f} |
| QDA | {models.get('QDA', {}).get('test', {}).get('recall', float('nan')):.3f} | {models.get('QDA', {}).get('test', {}).get('roc_auc', float('nan')):.3f} | {models.get('QDA', {}).get('test', {}).get('f1', float('nan')):.3f} |

# 14. Model Evaluation and Comparison

Test-set results (n = {META['n_test']}), each model at its own cross-validated F2-optimal threshold:

{cmp_table}

![Model comparison](figures/model_comparison.png)
![ROC curves](figures/roc_curves.png)
![Confusion matrices](figures/confusion_matrices.png)

# 15. Best Model Selection

The selected model is **{best}** ({B['family']}), chosen for the highest 5-fold cross-validated F2 on the training split (ROC-AUC as tie-breaker). Using the training folds for selection avoids optimistic bias from the test set. Test confusion matrix at threshold {B['test']['threshold']:.2f}: TN={tn}, FP={fp}, FN={fn}, TP={tp} — i.e. {tp} of {tp+fn} leavers were identified at the cost of {fp} false alarms. Differences between top models may be within sampling noise given the small number of positive test cases ({tp+fn}).

Permutation importance (drop in ROC-AUC, test set) — top features: {top3}.

| Feature | Importance |
|---|---|
{imp_md}

![Feature importance](figures/feature_importance.png)
{'![SHAP summary](figures/shap_summary.png)' if META.get('shap_available') else '_SHAP was not available in this run (install `shap` and re-run training)._'}

# 16. IBM Watson Deployment Architecture

```
 Data (COS / CSV) -> Watson Studio project (notebook / Job) -> train + evaluate -> model.joblib (sklearn Pipeline)
        -> Watson Machine Learning repository -> Deployment Space -> Online deployment (REST)  /  Batch deployment (Jobs)
        -> IAM-token-secured scoring endpoint -> Dashboard / client apps          Drift monitor (PSI) -> retraining Job
```

Steps implemented as code in `ibm_watson/deployment.py`: Deployment Space creation, model persistence (`store_model`), online deployment, batch deployment, online scoring, batch job submission; IAM authentication through the API key (`ibm_watson/scoring.py`); automated retraining/versioning/drift logic in `ibm_watson/retraining.py` (local stages tested; Watson stage requires credentials). The serialised object is a single scikit-learn Pipeline made only of scikit-learn classes so that the Watson runtime can unpickle it without custom code.

{deploy_status}

# 17. REST API Implementation

FastAPI service (`api/main.py`): `GET /health`, `POST /predict`, `POST /predict/batch`; Pydantic validation (422 on invalid input), 503 if the model is not loaded, 500 on unexpected errors. Interactive docs at `/docs`. Full payload examples and status codes: `docs/API_DOCUMENTATION.md`. The local API is independent of the Watson endpoint; the dashboard can call either the local API (`API_URL`) or the model directly.

# 18. Dashboard Design and Functionality

Streamlit + Plotly with sidebar filters (department, role, gender, overtime, age). Tabs: Executive Overview, Attrition Analysis, Risk Analysis, Workforce Demographics, Model Performance, HR KPIs, Individual Prediction. All values are computed from the dataset and from **out-of-fold** model scores (each employee is scored by a model that never saw that employee), so risk categories are not inflated by memorisation. The dataset is a single snapshot, so "risk trends" are shown across tenure and age bands, not over time.

# 19. Results and Key Findings

1. Overall attrition rate {EDA['attrition_rate_pct']}% with imbalance ratio {EDA['imbalance_ratio_stay_to_leave']}:1.
2. Best model: {best} — recall {B['test']['recall']:.3f}, precision {B['test']['precision']:.3f}, F1 {B['test']['f1']:.3f}, ROC-AUC {B['test']['roc_auc']:.3f}.
3. Most influential features: {top3}.
{f"4. Highest-attrition department: {hi_dept} ({dept[hi_dept]}%)." if hi_dept else ''}
5. Share of employees in each risk tier (out-of-fold): {scored['RiskCategory'].value_counts(normalize=True).round(3).to_dict()}.

# 20. Business Recommendations

Recommendations follow from the data above and should be validated with HR before acting:

1. **Review overtime practices** where overtime workers show a markedly higher attrition rate ({json.dumps(ot)} %).
2. **Target retention reviews** at employees in the High-risk tier, prioritising roles/departments with the highest observed attrition{f' (e.g. {hi_dept})' if hi_dept else ''}.
3. **Address the top model drivers** ({top3}) through compensation benchmarking, promotion-path discussions and workload review.
4. **Use the model as a prioritisation aid, not an automatic decision-maker**; keep a human in the loop.
5. **Scenario estimate (assumption-based, not a result):** if replacing an employee costs {config.REPLACEMENT_COST_PCT_OF_ANNUAL_SALARY*100:.0f}% of annual salary (average for leavers in this data ≈ {avg_cost:,.0f} per leaver) and {config.INTERVENTION_SUCCESS_RATE*100:.0f}% of correctly flagged leavers could be retained, the {tp} leavers correctly flagged in the test cohort would represent ≈ {scen:,.0f} in avoided replacement cost. Both percentages are editable assumptions (`src/config.py`), and intervention costs are not included.

# 21. Limitations

- Small dataset (~{META['n_rows']} rows), synthetic origin (the IBM dataset is fictional) → results may not transfer to a real company.
- Hyper-parameters were not exhaustively tuned; model differences may be within noise.
- Probabilities from class-weighted models are not calibrated; risk tiers are defined relative to the decision threshold (High ≥ {META['thresholds']['high']:.2f}, Medium ≥ {META['thresholds']['medium']:.2f}). Because the F2 threshold favours recall, a large share of employees can fall in the High tier.
- Single snapshot: no time dimension, so no true trend or temporal validation.
- scikit-learn MLP lacks dropout; QDA/Naive Bayes assumptions are violated by categorical features.
- Fairness (e.g. Gender, Age, MaritalStatus as features) is not audited; using such attributes in HR decisions has legal/ethical implications.
- Watson deployment status is as stated in Section 16.

# 22. Future Scope

Hyper-parameter optimisation and calibration; SMOTE/cost-sensitive comparison; fairness audit; Watson OpenScale / watsonx.governance for managed drift and fairness monitoring; scheduled retraining Jobs on fresh HRIS data; survival analysis for time-to-exit; richer explanation (SHAP force plots in the dashboard).

# 23. Conclusion

An end-to-end, reproducible attrition-analytics platform was built and evaluated. {best} was selected by cross-validated F2 and achieved recall {B['test']['recall']:.3f} and ROC-AUC {B['test']['roc_auc']:.3f} on held-out data. The solution is exposed through a validated REST API and a Streamlit dashboard and is packaged for IBM Watson Machine Learning deployment.

# 24. References

1. IBM HR Analytics Employee Attrition & Performance dataset, Kaggle (pavansubhasht/ibm-hr-analytics-attrition-dataset).
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
3. Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
4. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7, 179–188.
5. Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
6. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
7. IBM. watsonx.ai / Watson Machine Learning documentation (ibm-watsonx-ai Python SDK).
8. Siddiqi, N. (2006). *Credit Risk Scorecards* (Population Stability Index).
"""
    out = ROOT / "reports" / "technical_report.md"
    out.write_text(md, encoding="utf-8")
    print("Report written:", out)


if __name__ == "__main__":
    main()
