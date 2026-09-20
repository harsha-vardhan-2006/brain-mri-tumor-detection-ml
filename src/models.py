"""Model definitions: baselines, tuned models, ensembles, hierarchical wrapper."""
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import SEED
from .utils import set_seed


def _svm_member(seed: int):
    return Pipeline([("sc", StandardScaler()),
                     ("clf", SVC(C=10, gamma="scale", kernel="rbf",
                                 class_weight="balanced", probability=True,
                                 random_state=seed))])


def _rf_member(seed: int):
    return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)


def _xgb_member(seed: int):
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
                         reg_lambda=1.0, tree_method="hist", eval_metric="mlogloss",
                         random_state=seed)


def get_baseline_models(seed: int = SEED) -> dict:
    """Six classical baselines. SVMs/LR/KNN need scaling; trees do not."""
    set_seed(seed)
    return {
        "Logistic Regression": Pipeline([("sc", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed))]),
        "KNN": Pipeline([("sc", StandardScaler()),
                         ("clf", KNeighborsClassifier(n_neighbors=7))]),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=seed, n_jobs=-1),
        "Linear SVM": Pipeline([("sc", StandardScaler()),
                                ("clf", LinearSVC(class_weight="balanced", max_iter=5000, random_state=seed))]),
        "RBF SVM": _svm_member(seed),
    }


def get_tuned_models(seed: int = SEED) -> dict:
    """Compact tuned configurations (no massive searches, per time budget)."""
    set_seed(seed)
    return {
        "Random Forest (tuned)": RandomForestClassifier(
            n_estimators=500, min_samples_split=4, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=-1),
        "XGBoost (tuned)": _xgb_member(seed),
        "RBF SVM (tuned)": _svm_member(seed),
    }


def build_soft_ensemble(seed: int = SEED) -> VotingClassifier:
    """SVM + RF + XGBoost soft-voting ensemble (equal weights)."""
    set_seed(seed)
    return VotingClassifier(
        estimators=[("svm", _svm_member(seed)), ("rf", _rf_member(seed)),
                    ("xgb", _xgb_member(seed))],
        voting="soft", n_jobs=1)


def build_weighted_ensemble(weights: list[float], seed: int = SEED) -> VotingClassifier:
    """Soft voting with validation-derived weights, order [svm, rf, xgb]."""
    set_seed(seed)
    return VotingClassifier(
        estimators=[("svm", _svm_member(seed)), ("rf", _rf_member(seed)),
                    ("xgb", _xgb_member(seed))],
        weights=weights, voting="soft", n_jobs=1)


def evaluate_on(model, X, y) -> dict:
    y_pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
    }


def fit_and_time(model, X_train, y_train):
    t0 = time.time()
    model.fit(X_train, y_train)
    return model, time.time() - t0
