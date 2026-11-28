"""Pure-pandas helpers for the dashboard (no Streamlit import -> unit-testable).
Every number comes from data/processed/scored_employees.csv (real data + out-of-fold model scores)."""
from __future__ import annotations

import pandas as pd

AGE_BINS = [17, 25, 35, 45, 55, 100]
AGE_LABELS = ["<=25", "26-35", "36-45", "46-55", "55+"]
INCOME_BINS = [0, 3000, 5000, 8000, 12000, 1e9]
INCOME_LABELS = ["<3k", "3-5k", "5-8k", "8-12k", "12k+"]
TENURE_BINS = [-1, 1, 3, 5, 10, 100]
TENURE_LABELS = ["0-1", "2-3", "4-5", "6-10", "10+"]


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["AgeGroup"] = pd.cut(d["Age"], AGE_BINS, labels=AGE_LABELS)
    d["IncomeBand"] = pd.cut(d["MonthlyIncome"], INCOME_BINS, labels=INCOME_LABELS)
    d["TenureBand"] = pd.cut(d["YearsAtCompany"], TENURE_BINS, labels=TENURE_LABELS)
    return d


def kpis(d: pd.DataFrame) -> dict:
    n = len(d)
    left = int(d["Attrition"].sum())
    return {
        "total": n, "attrition": left,
        "attrition_rate": left / n * 100 if n else 0.0,
        "retention_rate": (n - left) / n * 100 if n else 0.0,
        "high_risk": int((d["RiskCategory"] == "High").sum()),
        "avg_age": float(d["Age"].mean()) if n else 0.0,
    }


def rate_by(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d.groupby(col, observed=True)["Attrition"].agg(["mean", "sum", "count"]).reset_index()
    g.columns = [col, "AttritionRate", "Leavers", "Headcount"]
    g["AttritionRate"] *= 100
    return g


def risk_mix(d: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    order = ["Low", "Medium", "High"]
    if by is None:
        c = d["RiskCategory"].value_counts().reindex(order).fillna(0).astype(int).reset_index()
        c.columns = ["RiskCategory", "Employees"]
        return c
    c = d.groupby([by, "RiskCategory"], observed=True).size().reset_index(name="Employees")
    c["RiskCategory"] = pd.Categorical(c["RiskCategory"], order, ordered=True)
    return c


def avg_risk_by(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d.groupby(col, observed=True)["AttritionProbability"].mean().reset_index()
    g["AttritionProbability"] *= 100
    return g
