-- Build the modelling table: one row per patient, one column per measurement.
-- The pivot columns (one MAX(CASE ...) per feature and statistic) are filled in by data.py.
SELECT p.patient_id,
       CASE p.diagnosis WHEN 'M' THEN 1 ELSE 0 END AS malignant,
       COUNT(m.value) AS n_measurements,
       {{PIVOT_COLUMNS}}
FROM patients AS p
LEFT JOIN measurements AS m
       ON m.patient_id = p.patient_id
GROUP BY p.patient_id, p.diagnosis
ORDER BY p.patient_id;
