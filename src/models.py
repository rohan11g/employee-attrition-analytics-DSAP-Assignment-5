"""Model zoo: classical ML, ANN, Naive Bayes, LDA, QDA (+ XGBoost when installed)."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config

try:  # optional dependency
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False

MODEL_FAMILY = {
    "Logistic Regression": "Classical ML",
    "Decision Tree": "Classical ML",
    "Random Forest": "Classical ML",
    "SVM (RBF)": "Classical ML",
    "KNN": "Classical ML",
    "XGBoost": "Classical ML",
    "ANN (MLP)": "Neural Network",
    "Naive Bayes": "Bayesian",
    "LDA": "Discriminant Analysis",
    "QDA": "Discriminant Analysis",
}


def get_models(scale_pos_weight: float = 1.0, quick: bool = False) -> dict:
    rs = config.RANDOM_STATE
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=rs),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=rs),
        "Random Forest": RandomForestClassifier(
            n_estimators=100 if quick else 300, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=rs),
        "SVM (RBF)": CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=rs),
                                           method="sigmoid", cv=3, ensemble=False),  # gives predict_proba
        "KNN": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        # ANN: input layer = one-hot/scaled features, 2 hidden ReLU layers (64, 32),
        # 1 sigmoid output unit; L2 penalty (alpha) + early stopping on a validation split.
        "ANN (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-2, solver="adam",
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
            max_iter=500, random_state=rs),
        "Naive Bayes": GaussianNB(),
        "LDA": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        # reg_param stabilises the per-class covariance on one-hot features
        "QDA": QuadraticDiscriminantAnalysis(reg_param=0.5),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200 if quick else 400, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            random_state=rs, n_jobs=-1)
    return models
