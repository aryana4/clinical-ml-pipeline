"""Model building and evaluation.

Design choices (explained in the README):
- A held-out test set (20%) is set aside first and touched only once, at the end.
- Model comparison uses repeated stratified 5-fold cross-validation on the training set.
- Scaling lives inside each Pipeline, so it is fitted on training folds only (no leakage).
- The decision threshold is chosen from out-of-fold training predictions to reach a target
  sensitivity, because missing a malignant tumour costs more than a false alarm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET_SENSITIVITY = 0.95


def split(df: pd.DataFrame, test_size: float = 0.2):
    X = df.drop(columns=["patient_id", "malignant", "n_measurements"])
    y = df["malignant"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def candidate_models() -> dict[str, Pipeline]:
    return {
        "baseline (most frequent)": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
        "logistic regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=5000, random_state=SEED)),
        ]),
        "random forest": Pipeline([
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
        ]),
    }


def compare_models(X_train, y_train) -> pd.DataFrame:
    """Repeated stratified 5-fold CV (5 x 5 = 25 fits per model). Returns mean and SD per metric."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    # zero_division=0: the baseline never predicts "malignant", so its precision is 0, not an error
    scoring = {"roc_auc": "roc_auc",
               "sensitivity": make_scorer(recall_score, zero_division=0),
               "precision": make_scorer(precision_score, zero_division=0),
               "f1": make_scorer(f1_score, zero_division=0),
               "brier": "neg_brier_score"}
    rows = []
    for name, pipe in candidate_models().items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name}
        for metric in scoring:
            scores = res[f"test_{metric}"]
            if metric == "brier":
                scores = -scores  # sklearn negates losses so "higher is better"; flip back
            row[f"{metric}_mean"] = scores.mean()
            row[f"{metric}_sd"] = scores.std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def threshold_for_sensitivity(y_true, proba, target: float = TARGET_SENSITIVITY) -> float:
    """Highest threshold whose sensitivity is at least `target` (fewest false alarms at that sensitivity)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    for thr in np.sort(np.unique(proba))[::-1]:
        if recall_score(y_true, (proba >= thr).astype(int), zero_division=0) >= target:
            return float(thr)
    return 0.0


def out_of_fold_proba(pipe: Pipeline, X_train, y_train) -> np.ndarray:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]


def evaluate(y_true, proba, threshold: float) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(threshold, 4),
        "roc_auc": roc_auc_score(y_true, proba),
        "sensitivity": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "brier": brier_score_loss(y_true, proba),
        "true_positives": int(tp), "false_negatives": int(fn),
        "true_negatives": int(tn), "false_positives": int(fp),
    }
