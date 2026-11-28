---
title: "Employee Attrition Analytics Platform"
---

# 1. Cover Page

**Employee Attrition Analytics Platform**
*An end-to-end machine-learning, deployment and dashboard solution for HR analytics*

| | |
|---|---|
| Course | Advanced Data Science and Programming (ADSP) |
| Assignment | 5 - Deployment and Enterprise Delivery |
| Student | Rohan Gaikwad (2042) |
| Institute | Sanjivani University |
| Date | 28 November 2026 |

# 2. Abstract

Employee attrition imposes recruitment, training and productivity costs on organisations. This project builds an end-to-end analytics platform that predicts which employees are likely to leave, explains the drivers, and exposes the results through a REST API and an interactive dashboard. Using the IBM HR Analytics dataset (1470 employees after cleaning, attrition rate 16.12%), ten classifiers were compared: classical machine learning, an artificial neural network, Naive Bayes, LDA and QDA. Models were selected by 5-fold cross-validated F2 on the training split to favour recall, and evaluated once on a stratified hold-out test set. The selected model is **LDA**, which obtained recall 0.702, precision 0.384 and ROC-AUC 0.802 on the test set. The pipeline is packaged for IBM Watson Machine Learning, served locally through FastAPI and visualised in Streamlit.

# 3. Introduction

Human-resource analytics applies statistical and machine-learning methods to workforce data so that retention decisions are evidence-based. Voluntary turnover is costly because replacing an employee involves recruitment, onboarding and lost productivity. A predictive model that ranks employees by risk lets HR focus limited retention effort (e.g. career conversations, workload changes) where it matters most.

# 4. Problem Statement

Given employee attributes (demographics, role, compensation, satisfaction, tenure, overtime), predict the binary outcome *Attrition* (Yes/No), output a probability with a Low/Medium/High risk category, and explain the main contributing factors. The task is imbalanced (only 16.12% leavers), and the costs of errors are asymmetric: failing to flag an employee who leaves (false negative) is more costly than a false alarm.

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

The IBM HR Analytics Employee Attrition & Performance dataset (a fictional dataset created by IBM data scientists and distributed on Kaggle) contains 1470 rows and 35 columns. The target is `Attrition`. Features cover demographics (Age, Gender, MaritalStatus), job (Department, JobRole, JobLevel, OverTime, BusinessTravel), compensation (MonthlyIncome, PercentSalaryHike, StockOptionLevel), satisfaction scores (JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance, ...) and tenure (YearsAtCompany, YearsSinceLastPromotion, TotalWorkingYears, ...). Data file used: `WA_Fn-UseC_-HR-Employee-Attrition.csv`.

# 8. Data Preprocessing

| Check | Result |
|---|---|
| Rows / columns (raw) | 1470 / 35 |
| Duplicate rows | 0 |
| Missing values (total) | 0 |
| Constant columns | EmployeeCount, Over18, StandardHours |

Steps: (i) constant/identifier columns (`EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`) removed from the feature set; (ii) target mapped Yes→1, No→0; (iii) numeric features median-imputed and standardised, categorical features mode-imputed and one-hot encoded (`handle_unknown='ignore'`); (iv) a stratified 80/20 train-test split (random_state=42).
**Leakage prevention:** all transformers are inside a scikit-learn `Pipeline`, fitted on training folds only; the threshold and the model are selected on out-of-fold training predictions; the test set is used once for reporting.
**Class imbalance:** imbalance ratio (stay : leave) = 5.2 : 1. It is treated with class weights where the estimator supports them (`class_weight='balanced'`, `scale_pos_weight` for XGBoost) and, for all models, by tuning the decision threshold on out-of-fold predictions to maximise F2. SMOTE was not used.

![Class distribution](figures/class_balance.png)

# 9. Exploratory Data Analysis

- Overall attrition rate: **16.12%**; average age 36.9; average monthly income 6503.
- Attrition by department (%): {"Human Resources": 19.05, "Research & Development": 13.84, "Sales": 20.63}; highest: **Sales**.
- Attrition by overtime (%): {"No": 10.44, "Yes": 30.53}.
- Median monthly income - leavers: 3202.0, stayers: 5204.0.

Top numeric correlations with attrition (Pearson, binary target):

| Feature | r |
|---|---|
| TotalWorkingYears | -0.171 |
| JobLevel | -0.169 |
| YearsInCurrentRole | -0.161 |
| MonthlyIncome | -0.160 |
| Age | -0.159 |
| YearsWithCurrManager | -0.156 |
| StockOptionLevel | -0.137 |
| YearsAtCompany | -0.134 |
| JobInvolvement | -0.130 |
| JobSatisfaction | -0.103 |

![Attrition by department](figures/attr_department.png)
![Attrition by overtime](figures/attr_overtime.png)
![Attrition by age group](figures/attr_agegroup.png)
![Attrition by income band](figures/attr_income.png)
![Correlation matrix](figures/correlation.png)

# 10. Machine Learning Methodology

All models share the same preprocessing pipeline. Hyper-parameters are fixed, sensible defaults (see `src/models.py`); an extensive grid search was not performed (see Limitations). Procedure for each model:

1. 5-fold stratified cross-validation on the training split → out-of-fold probabilities.
2. Decision threshold $t^*$ = argmax of $F_2$ over out-of-fold predictions, where
   $$F_\beta = (1+\beta^2)\frac{P\cdot R}{\beta^2 P + R},\quad \beta = 2.$$
3. Refit on the full training split; evaluate once on the test split at $t^*$.

Metrics: Accuracy $=\frac{TP+TN}{N}$, Precision $=\frac{TP}{TP+FP}$, Recall $=\frac{TP}{TP+FN}$, F1 $=2\frac{PR}{P+R}$, ROC-AUC (threshold-independent).
Models: Logistic Regression, Decision Tree, Random Forest, SVM (RBF), KNN, ANN (MLP), Naive Bayes, LDA, QDA, XGBoost.

# 11. Classical ML vs Neural Network Comparison

**ANN architecture:** input layer = all one-hot/standardised features; hidden layer 1 = 64 ReLU units; hidden layer 2 = 32 ReLU units; output layer = 1 sigmoid unit giving P(leave). ReLU $f(z)=\max(0,z)$ avoids vanishing gradients; sigmoid $\sigma(z)=1/(1+e^{-z})$ maps the output to a probability. Regularisation: L2 weight penalty (`alpha=0.01`) and early stopping (15 epochs patience on a 15% validation split). The scikit-learn MLP does not support dropout; this is a documented limitation.

Best model per family (test set):

| Family | Best model | Recall | ROC-AUC | F1 |
|---|---|---|---|---|
| Classical ML | SVM (RBF) | 0.660 | 0.816 | 0.484 |
| Neural Network | ANN (MLP) | 0.617 | 0.792 | 0.487 |
| Bayesian | Naive Bayes | 0.660 | 0.703 | 0.373 |
| Discriminant Analysis | LDA | 0.702 | 0.802 | 0.496 |

ANN (MLP): recall 0.617, ROC-AUC 0.792. With ~1176 training rows, neural networks have limited data to learn from; the comparison above shows empirically how it ranks against the classical models on this dataset.

# 12. Bayesian Classification

Bayes' theorem: $$P(\text{Leave}\mid x)=\frac{P(x\mid \text{Leave})\,P(\text{Leave})}{P(x)},\qquad P(x)=\sum_c P(x\mid c)P(c).$$
*Prior* = base rate of attrition; *likelihood* = how common the observed evidence is among leavers; *evidence* = how common it is overall; *posterior* = updated probability after seeing the evidence. Naive Bayes assumes $P(x_1,\dots,x_n\mid c)=\prod_i P(x_i\mid c)$. Worked example on the training split (Laplace-smoothed):

Prior P(Leave) = 0.1616, P(Stay) = 0.8384 (training split).

| Evidence observed | Likelihood P(x\|Leave) | Likelihood P(x\|Stay) | Evidence P(x) | Posterior P(Leave\|x) |
|---|---|---|---|---|
| OverTime = Yes | 0.5104 | 0.2470 | 0.2895 | 0.2848 |
| OverTime = Yes AND JobSatisfaction <= 2 | 0.2446 | 0.0915 | 0.1162 | 0.3400 |
| OverTime = Yes AND JobSatisfaction <= 2 AND MaritalStatus = Single | 0.1223 | 0.0258 | 0.0414 | 0.4770 |

For the single-feature case the directly observed frequency of attrition among overtime workers is 0.2853; the small difference from the posterior is due to Laplace smoothing.

Gaussian Naive Bayes (in the model suite): recall 0.660, ROC-AUC 0.703. Because one-hot encoded features are strongly dependent, the independence assumption is violated, which typically limits its ranking quality.

# 13. LDA and QDA

LDA assumes each class is multivariate-Gaussian with a **common** covariance $\Sigma$, giving the linear discriminant $\delta_k(x)=x^T\Sigma^{-1}\mu_k-\tfrac12\mu_k^T\Sigma^{-1}\mu_k+\ln\pi_k$ and linear decision boundaries. QDA allows class-specific $\Sigma_k$, giving quadratic boundaries but needing many more parameters; it requires more samples per class than features, so a regularisation parameter (`reg_param=0.5`) is used. LDA uses automatic shrinkage. Assumptions (Gaussianity, equal covariance for LDA) are only approximately met because many features are binary/ordinal; results should be interpreted accordingly.

| | Recall | ROC-AUC | F1 |
|---|---|---|---|
| LDA | 0.702 | 0.802 | 0.496 |
| QDA | 0.617 | 0.759 | 0.426 |

# 14. Model Evaluation and Comparison

Test-set results (n = 294), each model at its own cross-validated F2-optimal threshold:

| Model | Family | Threshold | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | CV F2 (train) |
|---|---|---|---|---|---|---|---|---|---|
| LDA **(selected)** | Discriminant Analysis | 0.15 | 0.772 | 0.384 | 0.702 | 0.496 | 0.602 | 0.802 | 0.641 |
| SVM (RBF) | Classical ML | 0.19 | 0.776 | 0.383 | 0.660 | 0.484 | 0.576 | 0.816 | 0.638 |
| Random Forest | Classical ML | 0.24 | 0.745 | 0.360 | 0.766 | 0.490 | 0.625 | 0.796 | 0.624 |
| Logistic Regression | Classical ML | 0.56 | 0.779 | 0.378 | 0.596 | 0.463 | 0.534 | 0.803 | 0.619 |
| XGBoost | Classical ML | 0.24 | 0.724 | 0.337 | 0.745 | 0.464 | 0.599 | 0.788 | 0.612 |
| QDA | Discriminant Analysis | 0.22 | 0.735 | 0.326 | 0.617 | 0.426 | 0.523 | 0.759 | 0.596 |
| Naive Bayes | Bayesian | 0.51 | 0.646 | 0.261 | 0.660 | 0.373 | 0.505 | 0.703 | 0.583 |
| ANN (MLP) | Neural Network | 0.17 | 0.793 | 0.403 | 0.617 | 0.487 | 0.558 | 0.792 | 0.575 |
| KNN | Classical ML | 0.10 | 0.592 | 0.226 | 0.638 | 0.333 | 0.467 | 0.662 | 0.562 |
| Decision Tree | Classical ML | 0.18 | 0.265 | 0.169 | 0.915 | 0.285 | 0.485 | 0.702 | 0.513 |

![Model comparison](figures/model_comparison.png)
![ROC curves](figures/roc_curves.png)
![Confusion matrices](figures/confusion_matrices.png)

# 15. Best Model Selection

The selected model is **LDA** (Discriminant Analysis), chosen for the highest 5-fold cross-validated F2 on the training split (ROC-AUC as tie-breaker). Using the training folds for selection avoids optimistic bias from the test set. Test confusion matrix at threshold 0.15: TN=194, FP=53, FN=14, TP=33 — i.e. 33 of 47 leavers were identified at the cost of 53 false alarms. Differences between top models may be within sampling noise given the small number of positive test cases (47).

Permutation importance (drop in ROC-AUC, test set) — top features: OverTime, MaritalStatus, BusinessTravel.

| Feature | Importance |
|---|---|
| OverTime | 0.1139 |
| MaritalStatus | 0.0224 |
| BusinessTravel | 0.0212 |
| NumCompaniesWorked | 0.0207 |
| JobInvolvement | 0.0135 |
| JobSatisfaction | 0.0128 |
| EnvironmentSatisfaction | 0.0101 |
| YearsInCurrentRole | 0.0083 |
| YearsSinceLastPromotion | 0.0083 |
| TrainingTimesLastYear | 0.0078 |

![Feature importance](figures/feature_importance.png)
_SHAP was not available in this run (install `shap` and re-run training)._

# 16. IBM Watson Deployment Architecture

```
 Data (COS / CSV) -> Watson Studio project (notebook / Job) -> train + evaluate -> model.joblib (sklearn Pipeline)
        -> Watson Machine Learning repository -> Deployment Space -> Online deployment (REST)  /  Batch deployment (Jobs)
        -> IAM-token-secured scoring endpoint -> Dashboard / client apps          Drift monitor (PSI) -> retraining Job
```

Steps implemented as code in `ibm_watson/deployment.py`: Deployment Space creation, model persistence (`store_model`), online deployment, batch deployment, online scoring, batch job submission; IAM authentication through the API key (`ibm_watson/scoring.py`); automated retraining/versioning/drift logic in `ibm_watson/retraining.py` (local stages tested; Watson stage requires credentials). The serialised object is a single scikit-learn Pipeline made only of scikit-learn classes so that the Watson runtime can unpickle it without custom code.

**Deployment status: NOT deployed at the time this report was generated.** The deployment-ready code (`ibm_watson/deployment.py`) and exact setup steps (`docs/IBM_WATSON_GUIDE.md`) are provided; no claim is made that a Watson deployment exists. After running the deployment, regenerate this report to record the deployment IDs.

# 17. REST API Implementation

FastAPI service (`api/main.py`): `GET /health`, `POST /predict`, `POST /predict/batch`; Pydantic validation (422 on invalid input), 503 if the model is not loaded, 500 on unexpected errors. Interactive docs at `/docs`. Full payload examples and status codes: `docs/API_DOCUMENTATION.md`. The local API is independent of the Watson endpoint; the dashboard can call either the local API (`API_URL`) or the model directly.

# 18. Dashboard Design and Functionality

Streamlit + Plotly with sidebar filters (department, role, gender, overtime, age). Tabs: Executive Overview, Attrition Analysis, Risk Analysis, Workforce Demographics, Model Performance, HR KPIs, Individual Prediction. All values are computed from the dataset and from **out-of-fold** model scores (each employee is scored by a model that never saw that employee), so risk categories are not inflated by memorisation. The dataset is a single snapshot, so "risk trends" are shown across tenure and age bands, not over time.

# 19. Results and Key Findings

1. Overall attrition rate 16.12% with imbalance ratio 5.2:1.
2. Best model: LDA — recall 0.702, precision 0.384, F1 0.496, ROC-AUC 0.802.
3. Most influential features: OverTime, MaritalStatus, BusinessTravel.
4. Highest-attrition department: Sales (20.63%).
5. Share of employees in each risk tier (out-of-fold): {'Low': 0.523, 'High': 0.319, 'Medium': 0.158}.

# 20. Business Recommendations

Recommendations follow from the data above and should be validated with HR before acting:

1. **Review overtime practices** where overtime workers show a markedly higher attrition rate ({"No": 10.44, "Yes": 30.53} %).
2. **Target retention reviews** at employees in the High-risk tier, prioritising roles/departments with the highest observed attrition (e.g. Sales).
3. **Address the top model drivers** (OverTime, MaritalStatus, BusinessTravel) through compensation benchmarking, promotion-path discussions and workload review.
4. **Use the model as a prioritisation aid, not an automatic decision-maker**; keep a human in the loop.
5. **Scenario estimate (assumption-based, not a result):** if replacing an employee costs 50% of annual salary (average for leavers in this data ≈ 28,723 per leaver) and 20% of correctly flagged leavers could be retained, the 33 leavers correctly flagged in the test cohort would represent ≈ 189,569 in avoided replacement cost. Both percentages are editable assumptions (`src/config.py`), and intervention costs are not included.

# 21. Limitations

- Small dataset (~1470 rows), synthetic origin (the IBM dataset is fictional) → results may not transfer to a real company.
- Hyper-parameters were not exhaustively tuned; model differences may be within noise.
- Probabilities from class-weighted models are not calibrated; risk tiers are defined relative to the decision threshold (High ≥ 0.15, Medium ≥ 0.08). Because the F2 threshold favours recall, a large share of employees can fall in the High tier.
- Single snapshot: no time dimension, so no true trend or temporal validation.
- scikit-learn MLP lacks dropout; QDA/Naive Bayes assumptions are violated by categorical features.
- Fairness (e.g. Gender, Age, MaritalStatus as features) is not audited; using such attributes in HR decisions has legal/ethical implications.
- Watson deployment status is as stated in Section 16.

# 22. Future Scope

Hyper-parameter optimisation and calibration; SMOTE/cost-sensitive comparison; fairness audit; Watson OpenScale / watsonx.governance for managed drift and fairness monitoring; scheduled retraining Jobs on fresh HRIS data; survival analysis for time-to-exit; richer explanation (SHAP force plots in the dashboard).

# 23. Conclusion

An end-to-end, reproducible attrition-analytics platform was built and evaluated. LDA was selected by cross-validated F2 and achieved recall 0.702 and ROC-AUC 0.802 on held-out data. The solution is exposed through a validated REST API and a Streamlit dashboard and is packaged for IBM Watson Machine Learning deployment.

# 24. References

1. IBM HR Analytics Employee Attrition & Performance dataset, Kaggle (pavansubhasht/ibm-hr-analytics-attrition-dataset).
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
3. Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
4. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7, 179–188.
5. Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
6. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
7. IBM. watsonx.ai / Watson Machine Learning documentation (ibm-watsonx-ai Python SDK).
8. Siddiqi, N. (2006). *Credit Risk Scorecards* (Population Stability Index).
