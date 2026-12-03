"""Run the whole pipeline: raw data -> SQLite -> SQL -> validation -> model comparison -> test evaluation.

Usage:  python run.py
Writes: data/clinical.db, reports/metrics.json, reports/cv_comparison.csv, reports/*.png, models/model.joblib
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).parent / "src"))
from clinical_ml import data, model, validate  # noqa: E402

ROOT = Path(__file__).parent
FINAL_MODEL = "logistic regression"


def main() -> None:
    for d in ("data", "reports", "models"):
        (ROOT / d).mkdir(exist_ok=True)

    # 1. Raw data -> SQLite (long, clinical-style format)
    patients, measurements = data.load_raw()
    db = ROOT / "data" / "clinical.db"
    data.build_database(db, patients, measurements)
    print(f"Loaded {len(patients)} patients and {len(measurements):,} measurements into {db.name}")

    # 2. SQL join + pivot -> one row per patient
    df = data.query_analysis_table(db)

    # 3. Validate before modelling
    problems = validate.check_validity(df)
    if problems:
        print("Validation failed:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    print(f"Validation passed: {df.shape[0]} patients x {df.shape[1] - 3} features, "
          f"{df['malignant'].mean():.1%} malignant")

    # 4. Hold out a test set, compare models with repeated stratified CV
    X_train, X_test, y_train, y_test = model.split(df)
    cv_table = model.compare_models(X_train, y_train)
    cv_table.round(4).to_csv(ROOT / "reports" / "cv_comparison.csv")
    print("\nCross-validation on the training set (5-fold x 5 repeats, mean):")
    print(cv_table[[c for c in cv_table.columns if c.endswith("_mean")]].round(3).to_string())

    # 5. Pick the threshold from out-of-fold training predictions (never from the test set)
    pipe = model.candidate_models()[FINAL_MODEL]
    oof = model.out_of_fold_proba(pipe, X_train, y_train)
    threshold = model.threshold_for_sensitivity(y_train, oof)

    # 6. Fit on all training data, evaluate once on the held-out test set
    pipe.fit(X_train, y_train)
    test_proba = pipe.predict_proba(X_test)[:, 1]
    test_metrics = model.evaluate(y_test, test_proba, threshold)
    default_metrics = model.evaluate(y_test, test_proba, 0.5)
    print(f"\nHeld-out test set ({len(y_test)} patients), {FINAL_MODEL}:")
    for k in ("threshold", "roc_auc", "sensitivity", "specificity", "precision", "brier"):
        print(f"  {k:<12} {test_metrics[k]:.3f}   (at 0.5 threshold: {default_metrics[k]:.3f})")

    # 7. Top coefficients (on standardized features, so they are comparable)
    coefs = pipe.named_steps["model"].coef_[0]
    top = sorted(zip(X_train.columns, coefs), key=lambda x: -abs(x[1]))[:8]

    (ROOT / "reports" / "metrics.json").write_text(json.dumps({
        "final_model": FINAL_MODEL,
        "n_train": len(y_train), "n_test": len(y_test),
        "target_sensitivity": model.TARGET_SENSITIVITY,
        "test_at_chosen_threshold": test_metrics,
        "test_at_0.5_threshold": default_metrics,
        "top_coefficients_standardized": {k: round(v, 3) for k, v in top},
    }, indent=2, default=float))

    # 8. Figures
    fig, ax = plt.subplots(figsize=(5, 4.5))
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    ax.plot(fpr, tpr, label=f"{FINAL_MODEL} (AUC = {test_metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="chance")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.legend(loc="lower right")
    ax.set_title("ROC curve, held-out test set")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "roc_curve.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    frac_pos, mean_pred = calibration_curve(y_test, test_proba, n_bins=5, strategy="quantile")
    ax.plot(mean_pred, frac_pos, "o-", label=FINAL_MODEL)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect calibration")
    ax.set_xlabel("Predicted probability of malignancy")
    ax.set_ylabel("Observed fraction malignant")
    ax.set_title("Calibration, held-out test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "calibration.png", dpi=150)

    joblib.dump({"pipeline": pipe, "threshold": threshold, "features": list(X_train.columns)},
                ROOT / "models" / "model.joblib")
    print("\nSaved reports/ and models/model.joblib")


if __name__ == "__main__":
    main()
