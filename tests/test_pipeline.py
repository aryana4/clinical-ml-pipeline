import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clinical_ml import data, model, validate  # noqa: E402


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    patients, measurements = data.load_raw()
    db = tmp_path_factory.mktemp("db") / "test.db"
    data.build_database(db, patients, measurements)
    return data.query_analysis_table(db)


# ---------- data / SQL ----------

def test_long_format_has_30_measurements_per_patient():
    patients, measurements = data.load_raw()
    assert len(patients) == 569
    assert len(measurements) == 569 * 30
    assert measurements.groupby("patient_id").size().eq(30).all()


def test_sql_round_trip_matches_source(table):
    """The SQL join + pivot must rebuild exactly the original values and labels."""
    src = load_breast_cancer(as_frame=True).frame
    assert table["malignant"].tolist() == (src["target"] == 0).astype(int).tolist()
    assert np.allclose(table["radius_mean"], src["mean radius"])
    assert np.allclose(table["concave_points_worst"], src["worst concave points"])
    assert np.allclose(table["texture_se"], src["texture error"])


def test_feature_name_parsing():
    assert data._split_feature_name("mean concave points") == ("concave_points", "mean")
    assert data._split_feature_name("radius error") == ("radius", "se")
    assert data._split_feature_name("worst fractal dimension") == ("fractal_dimension", "worst")


def test_pivot_rejects_unsafe_names():
    with pytest.raises(ValueError):
        data._pivot_sql(["radius; DROP TABLE patients"])


# ---------- validation ----------

def test_clean_data_passes(table):
    assert validate.check_validity(table) == []


def test_validation_catches_each_problem(table):
    bad = table.copy()
    bad.loc[0, "radius_mean"] = np.nan                          # missing value
    bad.loc[1, "area_mean"] = -5                                # impossible value
    bad.loc[2, "n_measurements"] = 29                           # incomplete record
    bad.loc[3, "texture_worst"] = bad.loc[3, "texture_mean"] - 1  # worst below mean
    bad = pd.concat([bad, bad.iloc[[4]]])                       # duplicated patient
    problems = " | ".join(validate.check_validity(bad))
    for expected in ("missing", "negative", "measurements", "below", "duplicated"):
        assert expected in problems, f"validation did not report: {expected}"


# ---------- modelling ----------

def test_split_is_stratified_and_reproducible(table):
    X_tr, X_te, y_tr, y_te = model.split(table)
    X_tr2, *_ = model.split(table)
    assert list(X_tr.index) == list(X_tr2.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.02
    assert "malignant" not in X_tr.columns and "patient_id" not in X_tr.columns


def test_scaler_is_inside_pipeline():
    """Scaling must be a pipeline step, so CV fits it on training folds only (no leakage)."""
    steps = dict(model.candidate_models()["logistic regression"].steps)
    assert "scale" in steps and list(steps)[0] == "scale"


def test_threshold_reaches_target_sensitivity():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.3, 0.1, 0.05])
    thr = model.threshold_for_sensitivity(y, p, target=0.75)
    assert thr == 0.4  # catches 3 of 4 positives with the fewest false alarms


def test_evaluate_counts_add_up():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.6, 0.3, 0.1])
    m = model.evaluate(y, p, threshold=0.5)
    assert (m["true_positives"], m["false_positives"], m["false_negatives"], m["true_negatives"]) == (1, 1, 1, 1)
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.5


def test_model_beats_baseline(table):
    X_tr, _, y_tr, _ = model.split(table)
    cv = model.compare_models(X_tr, y_tr)
    assert cv.loc["logistic regression", "roc_auc_mean"] > cv.loc["baseline (most frequent)", "roc_auc_mean"] + 0.3
