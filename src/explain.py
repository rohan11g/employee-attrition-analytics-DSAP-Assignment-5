"""Global explainability: permutation importance (always) + SHAP (optional, if installed)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config


def permutation_table(pipe, X_test, y_test, n_repeats=10) -> pd.DataFrame:
    res = permutation_importance(pipe, X_test, y_test, scoring="roc_auc", n_repeats=n_repeats,
                                 random_state=config.RANDOM_STATE, n_jobs=1)
    df = pd.DataFrame({"feature": X_test.columns, "importance": res.importances_mean, "std": res.importances_std})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_importance(df: pd.DataFrame, top=15) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    d = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color="#1f4e79")
    ax.set_xlabel("Drop in ROC-AUC when feature is shuffled"); ax.set_title("Permutation feature importance (test set)")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=150); plt.close(fig)


def shap_summary(pipe, X_train, X_test, max_background=50, max_explain=100) -> bool:
    """Model-agnostic SHAP on raw input columns. Returns True if a figure was produced."""
    try:
        import shap
    except ImportError:
        return False
    try:
        bg = X_train.sample(min(max_background, len(X_train)), random_state=config.RANDOM_STATE)
        ex = X_test.sample(min(max_explain, len(X_test)), random_state=config.RANDOM_STATE)
        f = lambda d: pipe.predict_proba(pd.DataFrame(d, columns=X_train.columns).astype(X_train.dtypes.to_dict()))[:, 1]
        explainer = shap.Explainer(f, bg, algorithm="permutation")
        sv = explainer(ex, max_evals=2 * X_train.shape[1] + 1)
        plt.figure()
        shap.summary_plot(sv.values, ex, show=False, max_display=15)
        plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
        return True
    except Exception as e:  # SHAP is optional; never break training
        print(f"[warn] SHAP summary skipped: {e}")
        return False
