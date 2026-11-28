"""Data loading, cleaning and the sklearn preprocessing transformer.

The ColumnTransformer is built ONLY from scikit-learn classes and lives inside the
saved Pipeline, so training, API, dashboard and IBM Watson scoring all apply exactly
the same transformation and no train/test leakage is possible (fit on train only).
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def load_raw(path=None) -> pd.DataFrame:
    df = pd.read_csv(config.find_dataset(path))
    df.columns = [c.strip() for c in df.columns]
    return df


def data_quality_report(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values_total": int(df.isna().sum().sum()),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "constant_columns": [c for c in df.columns if df[c].nunique(dropna=False) <= 1],
    }


def clean(df: pd.DataFrame):
    """Return (full_clean_df_with_id, X, y). Target mapped Yes/No -> 1/0."""
    if config.TARGET not in df.columns:
        raise ValueError(f"Target column '{config.TARGET}' not found in dataset.")
    df = df.drop_duplicates().copy()
    df = df.dropna(subset=[config.TARGET])
    df[config.TARGET] = (
        df[config.TARGET].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})
    )
    if df[config.TARGET].isna().any():
        raise ValueError("Target column contains values other than Yes/No.")
    df[config.TARGET] = df[config.TARGET].astype(int)
    df = df.reset_index(drop=True)
    drop = [c for c in config.DROP_COLS if c in df.columns]
    X = df.drop(columns=drop + [config.TARGET])
    y = df[config.TARGET]
    return df, X, y


def load_clean(path=None):
    return clean(load_raw(path))


def column_types(X: pd.DataFrame):
    categorical = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype) in ("str", "string", "category")]
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)], remainder="drop")


def feature_metadata(X: pd.DataFrame) -> dict:
    """Column order, allowed categories, numeric ranges and defaults (median / mode)."""
    numeric, categorical = column_types(X)
    return {
        "feature_columns": list(X.columns),
        "numeric_cols": numeric,
        "categorical_cols": categorical,
        "categories": {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in categorical},
        "numeric_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in numeric},
        "defaults": {
            **{c: float(X[c].median()) for c in numeric},
            **{c: str(X[c].mode().iloc[0]) for c in categorical},
        },
    }
