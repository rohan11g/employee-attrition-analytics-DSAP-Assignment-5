"""Metrics + evaluation plots. Run `python -m src.evaluate` to rebuild figures from models/metrics.json."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from . import config


def best_f2_threshold(y_true, proba) -> float:
    """Threshold maximising F2 (recall weighted 2x precision): missing a leaver is costlier than a false alarm."""
    grid = np.linspace(0.10, 0.90, 81)
    scores = [fbeta_score(y_true, proba >= t, beta=2, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics_at_threshold(y_true, proba, thr: float) -> dict:
    pred = (np.asarray(proba) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def roc_points(y_true, proba, max_points=60) -> dict:
    fpr, tpr, _ = roc_curve(y_true, proba)
    idx = np.linspace(0, len(fpr) - 1, min(max_points, len(fpr))).astype(int)
    return {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()}


def make_figures(metrics: dict) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    models = metrics["models"]
    names = list(models)

    # 1) comparison bars
    keys = ["precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.2
    for i, k in enumerate(keys):
        ax.bar(np.arange(len(names)) + i * w, [models[n]["test"][k] for n in names], w, label=k.upper() if k == "roc_auc" else k.capitalize())
    ax.set_xticks(np.arange(len(names)) + 1.5 * w)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0, 1); ax.set_title("Test-set model comparison"); ax.legend(ncol=4, loc="upper center")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "model_comparison.png", dpi=150); plt.close(fig)

    # 2) ROC overlay
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for n in names:
        r = models[n]["roc"]
        ax.plot(r["fpr"], r["tpr"], label=f'{n} (AUC={models[n]["test"]["roc_auc"]:.3f})')
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "roc_curves.png", dpi=150); plt.close(fig)

    # 3) confusion matrices
    cols = 4; rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3 * rows))
    for ax, n in zip(np.ravel(axes), names):
        cm = np.array(models[n]["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", color="black")
        ax.set_title(n, fontsize=9); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Stay", "Leave"]); ax.set_yticklabels(["Stay", "Leave"])
    for ax in np.ravel(axes)[len(names):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices (rows = actual, cols = predicted)"); fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "confusion_matrices.png", dpi=150); plt.close(fig)


def main():
    metrics = json.loads(config.METRICS_PATH.read_text())
    make_figures(metrics)
    print("Figures written to", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
