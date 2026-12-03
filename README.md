# Clinical ML Pipeline: Breast Tumour Classification

An end-to-end, reproducible pipeline that takes clinical measurements stored the way hospital systems often store them, rebuilds an analysis table with SQL, validates it, and trains and evaluates a classifier that flags malignant breast tumours.

The point of the project is the **process**, not a record-breaking score: leakage-safe preprocessing, honest evaluation on a held-out test set, a decision threshold chosen for the clinical cost of errors, and tests that check each step.

## Results

Logistic regression, evaluated once on a held-out test set of 114 patients (42 malignant):

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.996 |
| Sensitivity (malignant tumours caught) | 0.929 (39 of 42) |
| Specificity (benign tumours correctly cleared) | 0.986 (71 of 72) |
| Precision | 0.975 |
| Brier score (lower is better) | 0.021 |

Model comparison on the training set (repeated stratified 5-fold cross-validation, 25 fits per model, mean ± SD):

| Model | ROC-AUC | Sensitivity | Precision | Brier |
| --- | --- | --- | --- | --- |
| Baseline (always predicts benign) | 0.500 | 0.000 | 0.000 | 0.374 |
| Logistic regression | 0.995 ± 0.006 | 0.953 ± 0.029 | 0.979 ± 0.027 | 0.020 ± 0.009 |
| Random forest | 0.988 ± 0.008 | 0.926 ± 0.051 | 0.950 ± 0.037 | 0.036 ± 0.011 |

Logistic regression was chosen: it scored best on every metric, varied less between folds, and its coefficients can be explained to a clinician.

**One honest caveat:** the threshold was tuned to reach 95% sensitivity on training data, and test sensitivity came in at 92.9%. With only 42 malignant cases in the test set, each missed case moves sensitivity by about 2.4 points, so a gap this size is expected. A real deployment would need a larger, external validation set.

| ROC curve | Calibration |
| --- | --- |
| ![ROC curve](reports/roc_curve.png) | ![Calibration](reports/calibration.png) |

The calibration plot shows predicted probabilities close to observed rates, so a predicted 70% risk means roughly 70%, which matters if clinicians read the probability rather than just the yes/no flag.

## How it works

```
raw data ─► SQLite (long format) ─► SQL join + pivot ─► validation ─► CV model comparison ─► threshold ─► one test evaluation
```

1. **Load into a clinical-style database** (`src/clinical_ml/data.py`). Clinical systems usually store one row per patient per measurement, with diagnoses in a separate table. The data is stored that way: a `patients` table (569 rows) and a long `measurements` table (17,070 rows).
2. **Rebuild the analysis table with SQL** (`src/clinical_ml/sql/analysis_table.sql`). A `LEFT JOIN` plus `GROUP BY` and `MAX(CASE …)` pivots the long table back to one row per patient and counts each patient's measurements.
3. **Validate before modelling** (`src/clinical_ml/validate.py`). The run stops if it finds duplicate patients, invalid labels, incomplete records, missing values, impossible negative measurements, or a "worst" value smaller than its mean (which cannot happen in valid data).
4. **Hold out a test set first.** 20% of patients, stratified by diagnosis, are set aside and used exactly once, at the end.
5. **Compare models with cross-validation** (`src/clinical_ml/model.py`). Repeated stratified 5-fold CV on the training set, against a baseline that always predicts the majority class. Scaling sits inside each scikit-learn `Pipeline`, so it is fitted on training folds only and no test information leaks into training.
6. **Choose the decision threshold for the clinical cost.** Missing a malignant tumour is worse than a false alarm, so the threshold is the highest one that reaches 95% sensitivity on out-of-fold training predictions, never on the test set.
7. **Report and save.** Metrics, a CV comparison table, ROC and calibration plots, and the fitted model with its threshold (`models/model.joblib`).

## Run it

```bash
pip install -r requirements.txt
python run.py      # full pipeline, about 10 seconds
pytest -q          # 11 tests
```

Everything uses a fixed random seed, so a rerun gives the same numbers.

## Tests

`tests/test_pipeline.py` checks that:

- the SQL round trip rebuilds exactly the original values and labels
- validation catches each kind of bad data it is meant to catch (missing, negative, incomplete, duplicated, inconsistent)
- feature names that are not safe to put into SQL are rejected
- the train/test split is stratified and reproducible
- scaling lives inside the pipeline (no leakage)
- the threshold function and confusion-matrix counts are correct
- the model beats the baseline

## Data

[Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (Wolberg, Street & Mangasarian, UCI Machine Learning Repository), loaded through scikit-learn. 569 patients; 30 measurements of cell nuclei from digitized fine-needle aspirate images (mean, standard error and worst value of 10 features such as radius, texture and concavity); diagnosis malignant (212) or benign (357).

## Limitations

- A small, well-known, clean public dataset from one centre; real clinical data is messier and needs external validation.
- The long-format database is built from the original wide table, to reproduce how clinical systems store measurements; it is not a separate data source.
- For learning and demonstration only. Not a medical device and not for clinical use.

## Project structure

```
run.py                              end-to-end pipeline
src/clinical_ml/data.py             load data, build SQLite database, run SQL
src/clinical_ml/sql/analysis_table.sql
src/clinical_ml/validate.py         data checks
src/clinical_ml/model.py            models, cross-validation, threshold, metrics
tests/test_pipeline.py              11 pytest tests
reports/                            metrics.json, cv_comparison.csv, figures
```

## Author

Aryana Azodi · [github.com/aryana4](https://github.com/aryana4) · [linkedin.com/in/aryanaazodi](https://www.linkedin.com/in/aryanaazodi/)
