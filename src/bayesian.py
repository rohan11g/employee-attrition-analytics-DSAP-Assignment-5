"""Worked Bayesian-classification demonstration computed from the REAL training data.

Bayes:  P(Leave | x) = P(x | Leave) * P(Leave) / P(x)
        posterior    =  likelihood  *  prior   / evidence
Naive assumption: features are conditionally independent given the class, so
P(x1..xn | c) = prod_i P(xi | c). Laplace smoothing avoids zero probabilities.
"""
from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .preprocessing import load_clean


def _lik(mask_feature: pd.Series, mask_class: pd.Series, alpha=1.0) -> float:
    return float((mask_feature & mask_class).sum() + alpha) / float(mask_class.sum() + 2 * alpha)


def run_demo(data_path=None) -> dict:
    df, X, y = load_clean(data_path)
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    d = Xtr.assign(y=ytr.values)
    leave, stay = d["y"] == 1, d["y"] == 0
    prior_leave, prior_stay = float(leave.mean()), float(stay.mean())

    def analyse(conds: dict[str, pd.Series]) -> dict:
        lik_l = prior_l = 1.0
        lik_s = 1.0
        for m in conds.values():
            lik_l *= _lik(m, leave); lik_s *= _lik(m, stay)
        num_l, num_s = lik_l * prior_leave, lik_s * prior_stay
        evidence = num_l + num_s
        return {"conditions": list(conds), "prior_leave": prior_leave, "likelihood_given_leave": lik_l,
                "likelihood_given_stay": lik_s, "evidence": evidence, "posterior_leave": num_l / evidence}

    out = {"prior_leave": prior_leave, "prior_stay": prior_stay, "examples": []}
    if "OverTime" in d:
        ot = d["OverTime"] == "Yes"
        ex = analyse({"OverTime = Yes": ot})
        ex["empirical_check"] = float(d.loc[ot, "y"].mean())  # direct frequency, for comparison
        out["examples"].append(ex)
        if "JobSatisfaction" in d:
            low = d["JobSatisfaction"] <= 2
            out["examples"].append(analyse({"OverTime = Yes": ot, "JobSatisfaction <= 2": low}))
            if "MaritalStatus" in d:
                out["examples"].append(analyse({"OverTime = Yes": ot, "JobSatisfaction <= 2": low,
                                                "MaritalStatus = Single": d["MaritalStatus"] == "Single"}))
    (config.MODELS_DIR / "bayesian_demo.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
