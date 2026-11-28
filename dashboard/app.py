"""HR Analytics Dashboard (Streamlit + Plotly).

Run from project root:  streamlit run dashboard/app.py
Optional: set API_URL=http://127.0.0.1:8000 to send the Individual Prediction form to the FastAPI service
(otherwise the saved model is loaded directly).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from dashboard import data_utils as du
from src import config

st.set_page_config(page_title="HR Attrition Analytics", page_icon="📊", layout="wide")
NAVY, RISK_COLORS = "#1f4e79", {"Low": "#2e8b57", "Medium": "#f0a500", "High": "#c0392b"}
RISK_ORDER = {"RiskCategory": ["Low", "Medium", "High"]}

st.markdown("""
<style>
 [data-testid="stMetric"]{background:#f4f7fb;border:1px solid #dbe4ef;border-radius:10px;padding:12px 16px}
 h1,h2,h3{color:#1f4e79}
 .block-container{padding-top:1.5rem}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    return du.add_bands(pd.read_csv(config.SCORED_PATH))


@st.cache_data
def load_json(path):
    return json.loads(Path(path).read_text())


@st.cache_resource
def load_predictor():
    from src.predict import AttritionPredictor
    return AttritionPredictor()


if not (config.SCORED_PATH.exists() and config.METRICS_PATH.exists() and config.META_PATH.exists()):
    st.error("Model artifacts not found. Place the dataset in data/raw/ and run `python -m src.train` "
             "(or `python run_all.py`) first.")
    st.stop()

df, metrics, meta = load_data(), load_json(config.METRICS_PATH), load_json(config.META_PATH)

# ------------------------------ sidebar filters ------------------------------
st.sidebar.title("Filters")
sel_dept = st.sidebar.multiselect("Department", sorted(df["Department"].unique()))
sel_role = st.sidebar.multiselect("Job role", sorted(df["JobRole"].unique()))
sel_gender = st.sidebar.multiselect("Gender", sorted(df["Gender"].unique())) if "Gender" in df else []
sel_ot = st.sidebar.multiselect("OverTime", sorted(df["OverTime"].unique()))
age_lo, age_hi = st.sidebar.slider("Age range", int(df["Age"].min()), int(df["Age"].max()),
                                   (int(df["Age"].min()), int(df["Age"].max())))
f = df[df["Age"].between(age_lo, age_hi)]
for col, sel in [("Department", sel_dept), ("JobRole", sel_role), ("Gender", sel_gender), ("OverTime", sel_ot)]:
    if sel:
        f = f[f[col].isin(sel)]
st.sidebar.caption(f"{len(f):,} of {len(df):,} employees selected")
st.sidebar.caption(f"Risk model: **{meta['best_model']}** · trained {meta['trained_at'][:10]}")

st.title("📊 Employee Attrition Analytics Platform")
if f.empty:
    st.warning("No employees match the current filters.")
    st.stop()

tabs = st.tabs(["Executive Overview", "Attrition Analysis", "Risk Analysis", "Workforce Demographics",
                "Model Performance", "HR KPIs", "Individual Prediction"])

# ------------------------------ A. Executive overview ------------------------------
with tabs[0]:
    k = du.kpis(f)
    c = st.columns(6)
    c[0].metric("Total employees", f"{k['total']:,}")
    c[1].metric("Total attrition", f"{k['attrition']:,}")
    c[2].metric("Attrition rate", f"{k['attrition_rate']:.1f}%")
    c[3].metric("Retention rate", f"{k['retention_rate']:.1f}%")
    c[4].metric("High-risk employees", f"{k['high_risk']:,}")
    c[5].metric("Average age", f"{k['avg_age']:.1f}")
    st.caption("High-risk = out-of-fold model probability ≥ the F2-optimised decision threshold "
               f"({meta['thresholds']['high']:.2f}). Probabilities are model scores, not calibrated frequencies.")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(du.rate_by(f, "Department"), x="Department", y="AttritionRate", text_auto=".1f",
                          color_discrete_sequence=[NAVY], title="Attrition rate by department (%)"), use_container_width=True)
    b.plotly_chart(px.pie(du.risk_mix(f), names="RiskCategory", values="Employees", hole=0.5,
                          color="RiskCategory", color_discrete_map=RISK_COLORS, title="Risk category mix"), use_container_width=True)

# ------------------------------ B. Attrition analysis ------------------------------
with tabs[1]:
    dims = [("Department", "Department"), ("JobRole", "Job role"), ("Gender", "Gender"), ("AgeGroup", "Age group"),
            ("IncomeBand", "Monthly income band"), ("TenureBand", "Years at company"), ("OverTime", "OverTime")]
    cols = st.columns(2)
    for i, (col, label) in enumerate(dims):
        if col not in f:
            continue
        g = du.rate_by(f, col)
        fig = px.bar(g, x=col, y="AttritionRate", text_auto=".1f", hover_data=["Leavers", "Headcount"],
                     color_discrete_sequence=[NAVY], title=f"Attrition rate by {label.lower()} (%)")
        fig.update_xaxes(title=None)
        cols[i % 2].plotly_chart(fig, use_container_width=True)

# ------------------------------ C. Risk analysis ------------------------------
with tabs[2]:
    mix = du.risk_mix(f).set_index("RiskCategory")["Employees"]
    c = st.columns(3)
    for col, name in zip(c, ["Low", "Medium", "High"]):
        col.metric(f"{name}-risk employees", f"{int(mix.get(name, 0)):,}")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(du.risk_mix(f, "Department"), x="Department", y="Employees", color="RiskCategory",
                          color_discrete_map=RISK_COLORS, category_orders=RISK_ORDER, barmode="stack",
                          title="Risk categories by department"), use_container_width=True)
    b.plotly_chart(px.histogram(f, x="AttritionProbability", nbins=30, color_discrete_sequence=[NAVY],
                                title="Distribution of predicted attrition probability"), use_container_width=True)
    st.subheader("Employee-level predictions (out-of-fold)")
    show = [c for c in ["EmployeeNumber", "Department", "JobRole", "Age", "MonthlyIncome", "OverTime",
                        "AttritionProbability", "RiskCategory", "Attrition"] if c in f]
    tbl = f[show].sort_values("AttritionProbability", ascending=False).rename(columns={"Attrition": "ActuallyLeft(1=yes)"})
    st.dataframe(tbl, use_container_width=True, hide_index=True, height=380)
    st.download_button("Download table (CSV)", tbl.to_csv(index=False), "employee_risk_scores.csv", "text/csv")

# ------------------------------ D. Demographics ------------------------------
with tabs[3]:
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(f, x="Age", nbins=20, color_discrete_sequence=[NAVY], title="Age distribution"), use_container_width=True)
    if "Gender" in f:
        b.plotly_chart(px.pie(f, names="Gender", hole=0.5, title="Gender distribution"), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(px.pie(f, names="Department", hole=0.5, title="Department distribution"), use_container_width=True)
    js = f["JobSatisfaction"].value_counts().sort_index().reset_index()
    js.columns = ["JobSatisfaction", "Employees"]
    b.plotly_chart(px.bar(js, x="JobSatisfaction", y="Employees", color_discrete_sequence=[NAVY],
                          title="Job satisfaction (1=Low … 4=Very high)"), use_container_width=True)
    a, b = st.columns(2)
    if "EducationField" in f:
        a.plotly_chart(px.histogram(f, y="EducationField", color_discrete_sequence=[NAVY], title="Education field"), use_container_width=True)
    b.plotly_chart(px.scatter(f, x="TotalWorkingYears", y="MonthlyIncome", color=f["Attrition"].map({0: "Stayed", 1: "Left"}),
                              opacity=0.6, title="Experience vs. income", labels={"color": "Outcome"},
                              color_discrete_map={"Stayed": NAVY, "Left": "#c0392b"}), use_container_width=True)

# ------------------------------ E. Model performance ------------------------------
with tabs[4]:
    rows = [{"Model": n, "Family": m["family"], "Threshold": m["test"]["threshold"], "Accuracy": m["test"]["accuracy"],
             "Precision": m["test"]["precision"], "Recall": m["test"]["recall"], "F1": m["test"]["f1"],
             "F2": m["test"]["f2"], "ROC-AUC": m["test"]["roc_auc"], "CV F2 (train)": m["cv"]["f2"]}
            for n, m in metrics["models"].items()]
    mt = pd.DataFrame(rows).sort_values("CV F2 (train)", ascending=False)
    st.success(f"Selected model: **{metrics['best_model']}** (highest 5-fold CV F2 on the training split; "
               "F2 weights recall higher because missing a leaver costs more than a false alarm). "
               "Test-set metrics below are at each model's CV-tuned threshold.")
    st.dataframe(mt.style.format({c: "{:.3f}" for c in mt.columns if c not in ("Model", "Family")}), use_container_width=True, hide_index=True)
    long = mt.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    st.plotly_chart(px.bar(long, x="Model", y="value", color="variable", barmode="group", title="Algorithm comparison (test set)"),
                    use_container_width=True)
    a, b = st.columns(2)
    chosen = a.selectbox("Confusion matrix for", list(metrics["models"]), index=list(metrics["models"]).index(metrics["best_model"]))
    cm = metrics["models"][chosen]["test"]["confusion_matrix"]
    a.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred: Stay", "Pred: Leave"], y=["Actual: Stay", "Actual: Leave"],
                             color_continuous_scale="Blues", title=f"Confusion matrix - {chosen}"), use_container_width=True)
    roc = go.Figure()
    for n, m in metrics["models"].items():
        roc.add_scatter(x=m["roc"]["fpr"], y=m["roc"]["tpr"], mode="lines", name=f"{n} ({m['test']['roc_auc']:.2f})")
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), showlegend=False)
    roc.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate", yaxis_title="True positive rate")
    b.plotly_chart(roc, use_container_width=True)
    imp = pd.DataFrame(metrics["top_features"])
    st.plotly_chart(px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h", color_discrete_sequence=[NAVY],
                           title="Top permutation importances (drop in ROC-AUC, test set)"), use_container_width=True)

# ------------------------------ F. HR KPIs ------------------------------
with tabs[5]:
    k = du.kpis(f)
    c = st.columns(2)
    c[0].metric("Attrition rate", f"{k['attrition_rate']:.1f}%")
    c[1].metric("Retention rate", f"{k['retention_rate']:.1f}%")
    dept = du.rate_by(f, "Department")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(dept, x="Department", y=["Headcount", "Leavers"], barmode="group", title="Department-wise headcount vs. leavers"),
                   use_container_width=True)
    a.dataframe(dept.assign(AttritionRate=dept["AttritionRate"].round(1)), hide_index=True, use_container_width=True)
    t = du.avg_risk_by(f, "TenureBand")
    b.plotly_chart(px.line(t, x="TenureBand", y="AttritionProbability", markers=True,
                           title="Average predicted attrition risk by tenure (%)"), use_container_width=True)
    st.caption("The dataset is a single snapshot with no calendar dimension, so 'risk trends' are shown across tenure and "
               "age bands rather than over time. Monitoring over time requires scoring new snapshots (see drift monitoring).")
    st.plotly_chart(px.bar(du.avg_risk_by(f, "AgeGroup"), x="AgeGroup", y="AttritionProbability", color_discrete_sequence=[NAVY],
                           title="Average predicted attrition risk by age group (%)"), use_container_width=True)

# ------------------------------ G. Individual prediction ------------------------------
with tabs[6]:
    st.subheader("Predict attrition risk for one employee")
    cats, rng, dflt = meta["categories"], meta["numeric_ranges"], meta["defaults"]
    with st.form("predict"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 18, 70, int(dflt["Age"]))
        dept = c1.selectbox("Department", cats["Department"])
        role = c1.selectbox("Job role", cats["JobRole"])
        inc = c2.number_input("Monthly income", 1000, 200000, int(dflt["MonthlyIncome"]), step=100)
        yac = c2.number_input("Years at company", 0, 60, int(dflt["YearsAtCompany"]))
        twy = c2.number_input("Total working years", 0, 60, int(dflt["TotalWorkingYears"]))
        ysp = c2.number_input("Years since last promotion", 0, 60, int(dflt["YearsSinceLastPromotion"]))
        ot = c3.selectbox("OverTime", cats["OverTime"])
        js = c3.slider("Job satisfaction", 1, 4, 3)
        wlb = c3.slider("Work-life balance", 1, 4, 3)
        ji = c3.slider("Job involvement", 1, 4, 3)
        es = c3.slider("Environment satisfaction", 1, 4, 3)
        go_btn = st.form_submit_button("Predict", type="primary")
    if go_btn:
        rec = dict(Age=int(age), Department=dept, JobRole=role, MonthlyIncome=float(inc), JobSatisfaction=js,
                   YearsAtCompany=float(yac), WorkLifeBalance=wlb, OverTime=ot, JobInvolvement=ji,
                   EnvironmentSatisfaction=es, TotalWorkingYears=float(twy), YearsSinceLastPromotion=float(ysp))
        try:
            api = os.getenv("API_URL")
            if api:
                r = requests.post(f"{api.rstrip('/')}/predict", json=rec, timeout=15)
                r.raise_for_status()
                res = r.json()
            else:
                res = load_predictor().predict(rec)
            p, risk = res["attrition_probability"], res["risk_category"]
            a, b = st.columns([1, 2])
            a.metric("Attrition probability", f"{p * 100:.1f}%")
            a.markdown(f"### Risk: <span style='color:{RISK_COLORS[risk]}'>{risk}</span>", unsafe_allow_html=True)
            a.caption(res["prediction"] + f" · model: {res['model']}")
            gauge = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": RISK_COLORS[risk]},
                       "steps": [{"range": [0, meta["thresholds"]["medium"] * 100], "color": "#e6f4ea"},
                                 {"range": [meta["thresholds"]["medium"] * 100, meta["thresholds"]["high"] * 100], "color": "#fff4d6"},
                                 {"range": [meta["thresholds"]["high"] * 100, 100], "color": "#fde3e0"}]}))
            gauge.update_layout(height=230, margin=dict(t=10, b=0))
            a.plotly_chart(gauge, use_container_width=True)
            tf = pd.DataFrame(res.get("top_factors", []))
            if not tf.empty:
                tf["impact_pp"] = tf["impact"] * 100
                b.plotly_chart(px.bar(tf.iloc[::-1], x="impact_pp", y="feature", orientation="h", color="direction",
                                      color_discrete_map={"increases risk": "#c0392b", "decreases risk": "#2e8b57"},
                                      hover_data=["value"], title="Main factors (change in probability, percentage points)",
                                      labels={"impact_pp": "Δ probability (pp)"}), use_container_width=True)
                b.caption("Explanation = occlusion: each field is reset to the training median/mode and the drop in probability is measured.")
        except requests.RequestException as e:
            st.error(f"API call failed: {e}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
