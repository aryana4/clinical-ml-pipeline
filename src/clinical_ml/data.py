"""Load the raw data into SQLite in a clinical-style long format, then rebuild
the analysis table with SQL.

Clinical systems rarely hand you one tidy table. Measurements usually arrive
in a "long" format (one row per patient, per measurement), with labels in a
separate table. This module mirrors that: it stores the Wisconsin Diagnostic
Breast Cancer data as two tables, then uses a SQL query (join + pivot +
aggregation) to build the wide table the model trains on.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

SQL_DIR = Path(__file__).parent / "sql"

# The 10 nuclear features, each reported as a mean, standard error and "worst" value.
STATISTICS = {"mean": "mean", "error": "se", "worst": "worst"}


def _split_feature_name(name: str) -> tuple[str, str]:
    """'mean concave points' -> ('concave_points', 'mean'); 'radius error' -> ('radius', 'se')."""
    if name.startswith("mean "):
        return name[5:].replace(" ", "_"), "mean"
    if name.startswith("worst "):
        return name[6:].replace(" ", "_"), "worst"
    if name.endswith(" error"):
        return name[:-6].replace(" ", "_"), "se"
    raise ValueError(f"Unexpected feature name: {name}")


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (patients, measurements) in long format.

    patients:     patient_id, diagnosis ('M' or 'B')
    measurements: patient_id, feature, statistic, value
    """
    data = load_breast_cancer(as_frame=True)
    frame = data.frame.copy()
    frame.insert(0, "patient_id", [f"P{i:04d}" for i in range(len(frame))])

    # In scikit-learn's copy, target 0 = malignant and 1 = benign.
    patients = pd.DataFrame({
        "patient_id": frame["patient_id"],
        "diagnosis": frame["target"].map({0: "M", 1: "B"}),
    })

    long = frame.drop(columns="target").melt(id_vars="patient_id", var_name="raw_name", value_name="value")
    parts = long["raw_name"].map(_split_feature_name)
    long["feature"] = parts.str[0]
    long["statistic"] = parts.str[1]
    measurements = long[["patient_id", "feature", "statistic", "value"]]
    return patients, measurements


def build_database(db_path: str | Path, patients: pd.DataFrame, measurements: pd.DataFrame) -> None:
    """Write both tables to a fresh SQLite database."""
    db_path = Path(db_path)
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as conn:
        patients.to_sql("patients", conn, index=False)
        measurements.to_sql("measurements", conn, index=False)
        conn.execute("CREATE INDEX idx_meas_patient ON measurements(patient_id)")


def _pivot_sql(features: list[str]) -> str:
    """Build the SELECT list that pivots long measurements into one column each."""
    cols = []
    for feat in features:
        if not re.fullmatch(r"[a-z_]+", feat):  # names go into SQL, so allow only safe characters
            raise ValueError(f"Unsafe feature name: {feat}")
        for stat in ("mean", "se", "worst"):
            cols.append(
                f"MAX(CASE WHEN m.feature = '{feat}' AND m.statistic = '{stat}' THEN m.value END) AS {feat}_{stat}"
            )
    return ",\n       ".join(cols)


def query_analysis_table(db_path: str | Path) -> pd.DataFrame:
    """Join labels to measurements and pivot to one row per patient.

    Also returns n_measurements per patient so validation can catch
    patients with missing or duplicated measurements.
    """
    with sqlite3.connect(db_path) as conn:
        features = [r[0] for r in conn.execute("SELECT DISTINCT feature FROM measurements ORDER BY feature")]
        template = (SQL_DIR / "analysis_table.sql").read_text()
        sql = template.replace("{{PIVOT_COLUMNS}}", _pivot_sql(features))
        return pd.read_sql_query(sql, conn)
