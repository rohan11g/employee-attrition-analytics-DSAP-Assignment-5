"""Exploratory data analysis: figures + a JSON summary of REAL numbers used by the report."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .preprocessing import clean, data_quality_report, load_raw

BLUE, RED = "#1f4e79", "#c0392b"


def _rate_bar(df, col, fname, title, rot=0, bins=None):
    s = df[col] if bins is None else pd.cut(df[col], bins=bins)
    r = (df.groupby(s, observed=True)[config.TARGET].mean() * 100).sort_values(ascending=False) if bins is None \
        else df.groupby(s, observed=True)[config.TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(r.index.astype(str), r.values, color=BLUE)
    ax.axhline(df[config.TARGET].mean() * 100, color=RED, ls="--", label="Overall rate")
    ax.set_ylabel("Attrition rate (%)"); ax.set_title(title); ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=rot, ha="right" if rot else "center")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / fname, dpi=150); plt.close(fig)


def run_eda(data_path=None) -> dict:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw(data_path)
    quality = data_quality_report(raw)
    df, X, y = clean(raw)

    # class balance
    fig, ax = plt.subplots(figsize=(4.5, 4))
    counts = y.value_counts().sort_index()
    ax.bar(["Stayed", "Left"], counts.values, color=[BLUE, RED])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / len(y) * 100:.1f}%)", ha="center", va="bottom")
    ax.set_title("Class distribution (Attrition)")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "class_balance.png", dpi=150); plt.close(fig)

    if "Department" in df: _rate_bar(df, "Department", "attr_department.png", "Attrition rate by Department", rot=15)
    if "JobRole" in df: _rate_bar(df, "JobRole", "attr_jobrole.png", "Attrition rate by Job Role", rot=40)
    if "OverTime" in df: _rate_bar(df, "OverTime", "attr_overtime.png", "Attrition rate by OverTime")
    if "Age" in df: _rate_bar(df, "Age", "attr_agegroup.png", "Attrition rate by Age group", bins=[17, 25, 35, 45, 55, 100])
    if "MonthlyIncome" in df: _rate_bar(df, "MonthlyIncome", "attr_income.png", "Attrition rate by Monthly Income band", bins=[0, 3000, 5000, 8000, 12000, 1e9])
    if "YearsAtCompany" in df: _rate_bar(df, "YearsAtCompany", "attr_tenure.png", "Attrition rate by Years at Company", bins=[-1, 1, 3, 5, 10, 100])

    # correlation heatmap (numeric)
    num = df.select_dtypes("number").drop(columns=[c for c in config.DROP_COLS if c in df], errors="ignore")
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=6); ax.set_yticklabels(corr.columns, fontsize=6)
    fig.colorbar(im, shrink=0.7); ax.set_title("Correlation matrix (numeric features + Attrition)")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "correlation.png", dpi=150); plt.close(fig)

    target_corr = corr[config.TARGET].drop(config.TARGET).sort_values(key=np.abs, ascending=False).head(10)

    def rates(col, bins=None):
        s = df[col] if bins is None else pd.cut(df[col], bins=bins)
        return {str(k): round(float(v) * 100, 2) for k, v in df.groupby(s, observed=True)[config.TARGET].mean().items()}

    summary = {
        "data_quality": quality,
        "n_rows_clean": int(len(df)),
        "attrition_rate_pct": round(float(y.mean()) * 100, 2),
        "imbalance_ratio_stay_to_leave": round(float((y == 0).sum() / max((y == 1).sum(), 1)), 2),
        "top_numeric_correlations_with_attrition": {k: round(float(v), 3) for k, v in target_corr.items()},
        "rate_by_department": rates("Department") if "Department" in df else {},
        "rate_by_overtime": rates("OverTime") if "OverTime" in df else {},
        "rate_by_jobrole": rates("JobRole") if "JobRole" in df else {},
        "rate_by_gender": rates("Gender") if "Gender" in df else {},
        "avg_age": round(float(df["Age"].mean()), 1) if "Age" in df else None,
        "avg_monthly_income": round(float(df["MonthlyIncome"].mean()), 0) if "MonthlyIncome" in df else None,
        "median_income_left_vs_stayed": {
            "left": float(df.loc[df[config.TARGET] == 1, "MonthlyIncome"].median()),
            "stayed": float(df.loc[df[config.TARGET] == 0, "MonthlyIncome"].median())} if "MonthlyIncome" in df else {},
    }
    (config.MODELS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = run_eda()
    print(json.dumps(s, indent=2)[:1500])
