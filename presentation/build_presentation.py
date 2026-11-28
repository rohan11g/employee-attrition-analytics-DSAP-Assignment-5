"""Build the 12-slide executive deck (python-pptx) from the REAL training artifacts.
Usage: python presentation/build_presentation.py --name "Your Name"
Optional: put a screenshot of your running dashboard at presentation/screenshots/dashboard.png - it is added to slide 9."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from src import config

NAVY, TEAL, RED, GREY, LIGHT = RGBColor(0x1F, 0x4E, 0x79), RGBColor(0x2A, 0x9D, 0x8F), RGBColor(0xC0, 0x39, 0x2B), RGBColor(0x55, 0x5F, 0x6B), RGBColor(0xF1, 0xF5, 0xF9)
FIG = config.FIGURES_DIR


def fmt(d):
    return ", ".join(f"{k}: {v}%" for k, v in d.items())


def J(p, req=True):
    p = Path(p)
    if not p.exists():
        if req: sys.exit(f"Missing {p}. Run `python run_all.py` first.")
        return None
    return json.loads(p.read_text())


class Deck:
    def __init__(self):
        self.prs = Presentation(); self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.n = 0

    def slide(self, title, notes=None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6]); self.n += 1
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, self.prs.slide_width, Inches(1.0)); bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
        self.text(s, title, 0.5, 0.12, 12.3, 0.8, 28, True, RGBColor(255, 255, 255))
        self.text(s, str(self.n), 12.3, 7.0, 0.8, 0.4, 11, False, GREY, PP_ALIGN.RIGHT)
        if notes: s.notes_slide.notes_text_frame.text = notes
        return s

    def text(self, s, txt, x, y, w, h, size=16, bold=False, color=GREY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
        p = tf.paragraphs[0]; p.alignment = align; r = p.add_run(); r.text = txt; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
        return tb

    def bullets(self, s, items, x, y, w, h, size=18):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(8)
            r = p.add_run(); r.text = "•  " + it; r.font.size = Pt(size); r.font.color.rgb = GREY
        return tb

    def card(self, s, label, value, x, y, w=2.9, h=1.3, color=NAVY):
        b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); b.fill.solid(); b.fill.fore_color.rgb = LIGHT; b.line.color.rgb = RGBColor(0xDB, 0xE4, 0xEF)
        self.text(s, value, x, y + 0.1, w, 0.7, 30, True, color, PP_ALIGN.CENTER); self.text(s, label, x, y + 0.8, w, 0.4, 13, False, GREY, PP_ALIGN.CENTER)

    def box(self, s, txt, x, y, w, h, fill=NAVY, size=13):
        b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.fill.background()
        tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for i, line in enumerate(txt.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = line; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)

    def arrow(self, s, x, y, w=0.4):
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(0.35)); a.fill.solid(); a.fill.fore_color.rgb = GREY; a.line.fill.background()

    def flow(self, s, labels, y, fills=None, w=1.75, gap=0.35, x0=0.5):
        for i, l in enumerate(labels):
            x = x0 + i * (w + gap)
            self.box(s, l, x, y, w, 1.0, (fills or [NAVY] * len(labels))[i])
            if i < len(labels) - 1: self.arrow(s, x + w + 0.02, y + 0.33, gap - 0.04)

    def img(self, s, name, x, y, w=None, h=None):
        p = FIG / name
        if p.exists():
            s.shapes.add_picture(str(p), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="[Student Name]"); a = ap.parse_args()
    M, META, EDA = J(config.METRICS_PATH), J(config.META_PATH), J(config.MODELS_DIR / "eda_summary.json")
    WS = J(config.MODELS_DIR / "watson_state.json", False)
    scored = pd.read_csv(config.SCORED_PATH)
    models, best = M["models"], M["best_model"]; B = models[best]["test"]
    (tn, fp), (fn, tp) = B["confusion_matrix"]
    dept, ot = EDA["rate_by_department"], EDA["rate_by_overtime"]
    hi_dept = max(dept, key=dept.get) if dept else "-"
    top = [f["feature"] for f in M["top_features"][:5]]
    d = Deck()

    # 1 Title
    s = d.slide("Employee Attrition Analytics Platform")
    d.text(s, "Predicting who might leave, why - and what HR can do about it", 0.8, 2.0, 11.5, 0.8, 26, True, NAVY)
    d.text(s, f"ADSP Assignment 5 · Deployment & Enterprise Delivery\nPresented by {a.name}", 0.8, 3.2, 11, 1.2, 18)
    d.flow(s, ["HR data", "ML models", "REST API", "Dashboard"], 5.0, [NAVY, TEAL, NAVY, TEAL], w=2.3, gap=0.5, x0=1.3)

    # 2 Business problem
    s = d.slide("Business problem")
    d.bullets(s, ["Voluntary attrition drives recruiting, onboarding and lost-productivity costs",
                  "HR sees resignations after the fact - retention actions come too late",
                  f"In this dataset {EDA['attrition_rate_pct']}% of employees left; roughly 1 in {round(100 / EDA['attrition_rate_pct'])} - a class-imbalanced problem",
                  "Missing a future leaver is costlier than a false alarm → recall-oriented evaluation"], 0.7, 1.4, 7.4, 5)
    d.card(s, "attrition rate", f"{EDA['attrition_rate_pct']}%", 8.7, 1.8, color=RED); d.card(s, "employees analysed", f"{EDA['n_rows_clean']:,}", 8.7, 3.4)

    # 3 Objectives
    s = d.slide("Project objectives")
    d.bullets(s, ["Predict attrition and assign Low / Medium / High risk to each employee",
                  "Compare classical ML, ANN, Naive Bayes, LDA and QDA on equal terms",
                  "Explain predictions (feature importance, per-employee factors)",
                  "Serve the model through a validated REST API (local FastAPI + IBM Watson ML path)",
                  "Deliver an interactive HR dashboard with KPIs and drill-downs",
                  "Automate retraining, versioning and drift monitoring"], 0.8, 1.4, 11.5, 5.3, 20)

    # 4 Dataset & EDA
    s = d.slide("Dataset and exploratory analysis")
    d.bullets(s, [f"IBM HR Analytics dataset: {EDA['data_quality']['rows']:,} rows × {EDA['data_quality']['columns']} columns",
                  f"Missing values: {EDA['data_quality']['missing_values_total']} · duplicates: {EDA['data_quality']['duplicate_rows']}",
                  f"Highest-attrition department: {hi_dept} ({dept.get(hi_dept, 0)}%)",
                  f"Overtime effect on attrition (%): {fmt(ot)}",
                  "Imbalance handled with class weights + F2-tuned threshold"], 0.5, 1.3, 5.6, 5.5, 16)
    d.img(s, "attr_overtime.png", 6.3, 1.2, w=3.4); d.img(s, "attr_department.png", 9.7, 1.2, w=3.4)
    d.img(s, "class_balance.png", 6.3, 4.1, w=2.6); d.img(s, "attr_agegroup.png", 9.7, 4.0, w=3.4)

    # 5 Architecture
    s = d.slide("Machine-learning architecture")
    d.flow(s, ["Raw CSV", "Clean + split\n(stratified)", "Pipeline:\nimpute·scale·\none-hot", "10 models\n5-fold CV", "F2 threshold\n+ selection", "Test once\n+ explain"], 1.7, w=1.8, gap=0.3)
    d.bullets(s, ["Classical: LogReg, Decision Tree, Random Forest, SVM, KNN" + (", XGBoost" if "XGBoost" in models else ""),
                  "ANN: 64-32 ReLU hidden layers, sigmoid output, L2 + early stopping",
                  "Bayesian: Gaussian Naive Bayes; Discriminant: LDA, QDA",
                  "One sklearn Pipeline object ⇒ identical preprocessing in training, API, dashboard and Watson",
                  "No leakage: transformers fit on training folds only"], 0.8, 3.3, 11.8, 3.5, 17)

    # 6 Model comparison (native chart)
    s = d.slide("Model comparison (test set)")
    order = sorted(models, key=lambda n: -models[n]["cv"]["f2"])
    cd = CategoryChartData(); cd.categories = order
    for k, lab in [("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]:
        cd.add_series(lab, [round(models[n]["test"][k], 3) for n in order])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.2), Inches(12.3), Inches(4.6), cd)
    ch = gf.chart; ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
    ch.value_axis.maximum_scale = 1.0; ch.category_axis.tick_labels.font.size = Pt(11)
    for ser, c in zip(ch.plots[0].series, [RED, TEAL, NAVY]):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = c
    d.text(s, "Models ordered by cross-validated F2 on the training split. Metrics at each model's CV-tuned threshold; recall prioritised because missed leavers are costlier.", 0.6, 6.0, 12, 0.8, 14)

    # 7 Best model
    s = d.slide(f"Best model: {best}")
    for i, (lab, v) in enumerate([("Recall", B["recall"]), ("Precision", B["precision"]), ("F1", B["f1"]), ("ROC-AUC", B["roc_auc"])]):
        d.card(s, lab, f"{v:.2f}", 0.6 + i * 3.1, 1.3)
    d.bullets(s, [f"Selected by highest 5-fold CV F2 on training data ({B['threshold']:.2f} decision threshold)",
                  f"Test cohort: {tp} of {tp + fn} leavers identified; {fp} false alarms; {tn} correct stays",
                  f"Top drivers (permutation importance): {', '.join(top[:3])}",
                  "Small test set → differences between top models may be within noise"], 0.7, 3.0, 7.6, 3.8, 16)
    d.img(s, "feature_importance.png", 8.5, 2.9, w=4.5)
    try:  # example prediction produced by the real saved model
        from src.predict import AttritionPredictor
        ex = AttritionPredictor().predict(dict(Age=29, Department=list(dept)[0] if dept else "Sales", JobRole=scored["JobRole"].mode()[0], MonthlyIncome=2500,
              JobSatisfaction=1, YearsAtCompany=1, WorkLifeBalance=2, OverTime="Yes", JobInvolvement=2, EnvironmentSatisfaction=1,
              TotalWorkingYears=4, YearsSinceLastPromotion=1), explain=False)
        d.text(s, f"Example profile (age 29, monthly income 2,500, overtime, job satisfaction 1): probability {ex['attrition_probability']:.2f} → {ex['risk_category']} risk", 0.7, 6.5, 12, 0.5, 13, True, NAVY)
    except Exception as e:
        print("[warn] example prediction skipped:", e)

    # 8 Watson architecture
    s = d.slide("IBM Watson deployment architecture")
    d.flow(s, ["Watson Studio\nproject / Job", "Train +\nevaluate", "Watson ML\nrepository", "Deployment\nSpace", "Online / Batch\ndeployment", "IAM-secured\nREST endpoint"], 1.6, [NAVY, NAVY, TEAL, TEAL, NAVY, NAVY], w=1.8, gap=0.3)
    d.flow(s, ["Drift check\n(PSI)", "Retrain Job\n(scheduled)", "Champion vs\nchallenger", "New version\n+ redeploy"], 3.3, [GREY] * 4, w=2.5, gap=0.4, x0=1.0)
    status = ("Deployment executed - IDs recorded in models/watson_state.json" if WS else
              "Status: deployment-ready code + setup guide provided; NOT deployed (no IBM Cloud credentials used while building)")
    d.text(s, status, 0.6, 4.9, 12.2, 0.8, 15, True, RED if not WS else TEAL)
    d.bullets(s, ["Implemented & tested locally: drift (PSI), retraining, gating, versioning", "Needs IBM credentials: space, model store, deployments, scoring, Jobs scheduling"], 0.6, 5.6, 12, 1.4, 14)

    # 9 Dashboard
    s = d.slide("Dashboard demonstration")
    d.bullets(s, ["Executive Overview - headcount, attrition, retention, high-risk, avg age", "Attrition Analysis - department, role, gender, age, salary, tenure, overtime",
                  "Risk Analysis - Low/Medium/High mix + employee-level scores", "Workforce Demographics", "Model Performance - metrics, confusion matrix, ROC",
                  "HR KPIs · Individual Prediction with explanation", "Sidebar filters apply to every tab"], 0.6, 1.3, 5.6, 5.5, 15)
    shot = ROOT / "presentation" / "screenshots" / "dashboard.png"
    if shot.exists(): s.shapes.add_picture(str(shot), Inches(6.4), Inches(1.3), width=Inches(6.6))
    else: d.img(s, "roc_curves.png", 6.6, 1.3, w=6.2)

    # 10 Insights
    s = d.slide("Business insights and recommendations")
    d.bullets(s, [f"Overtime: attrition (%) by overtime status = {fmt(ot)} → review workload and overtime policy",
                  f"{hi_dept} shows the highest departmental attrition ({dept.get(hi_dept, 0)}%) → prioritise retention reviews there",
                  f"Model drivers: {', '.join(top)} → check pay competitiveness, promotion paths, satisfaction",
                  f"Use the High-risk list ({int((scored['RiskCategory'] == 'High').sum())} employees, out-of-fold) to prioritise stay-interviews - human decision, not automation",
                  "Validate findings with HR before acting; audit fairness of features"], 0.7, 1.3, 12, 5.5, 17)

    # 11 Impact scenario
    s = d.slide("Expected organisational impact (scenario)")
    leavers = scored[scored["Attrition"] == 1]
    cost = leavers["MonthlyIncome"].mean() * 12 * config.REPLACEMENT_COST_PCT_OF_ANNUAL_SALARY
    scen = tp * config.INTERVENTION_SUCCESS_RATE * cost
    d.card(s, "leavers flagged in test cohort", f"{tp}/{tp + fn}", 0.7, 1.4, color=TEAL)
    d.card(s, "assumed replacement cost / leaver", f"{cost:,.0f}", 3.9, 1.4); d.card(s, "assumed retention success", f"{config.INTERVENTION_SUCCESS_RATE * 100:.0f}%", 7.1, 1.4); d.card(s, "illustrative avoided cost", f"{scen:,.0f}", 10.3, 1.4, w=2.6, color=RED)
    d.bullets(s, [f"ASSUMPTIONS, not results: replacement cost = {config.REPLACEMENT_COST_PCT_OF_ANNUAL_SALARY * 100:.0f}% of annual salary; {config.INTERVENTION_SUCCESS_RATE * 100:.0f}% of flagged leavers retained (editable in src/config.py)",
                  "Intervention costs and false-alarm effort are not netted out", "Real impact must be measured with a pilot / A-B comparison"], 0.7, 3.3, 12, 3, 16)

    # 12 Future + conclusion
    s = d.slide("Future enhancements and conclusion")
    d.bullets(s, ["Hyper-parameter tuning, probability calibration, SMOTE comparison", "Fairness audit; Watson OpenScale / watsonx.governance monitoring",
                  "Scheduled retraining Jobs on fresh HRIS snapshots; survival analysis for time-to-exit"], 0.7, 1.3, 6, 4, 16)
    d.box(s, f"Conclusion: {best} gives recall {B['recall']:.2f} and ROC-AUC {B['roc_auc']:.2f} on held-out data; the platform covers data → model → API → dashboard → Watson-ready deployment.", 7.0, 1.5, 5.8, 2.6, NAVY, 16)

    out = ROOT / "presentation" / "Employee_Attrition_Executive_Presentation.pptx"
    d.prs.save(out); print("Saved", out, "slides:", len(d.prs.slides))


if __name__ == "__main__":
    main()
