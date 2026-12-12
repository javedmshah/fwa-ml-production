-- M3 monitoring queries for the AI/BI dashboard and SQL Alerts.
-- Source tables are written by notebooks/m3_drift_monitoring.py and notebooks/m3_retrain_gate.py.

-- 1) Dashboard: drift status per monitoring run (line/bar over time)
SELECT run_at_utc, scenario, model_version, overall_status, n_alert, n_warn,
       ROUND(max_psi, 3) AS max_psi, ROUND(score_psi, 3) AS score_psi,
       ROUND(top20_jaccard, 2) AS top20_jaccard, retrain_recommended
FROM workspace.default.fwa_drift_runs
ORDER BY run_at_utc DESC;

-- 2) Dashboard: worst features in the latest run (bar chart of PSI)
SELECT feature, ROUND(psi, 3) AS psi, status, ROUND(mean_change_pct, 1) AS mean_change_pct,
       ROUND(cur_null_rate - ref_null_rate, 3) AS null_rate_change
FROM workspace.default.fwa_drift_metrics
WHERE run_id = (SELECT run_id FROM workspace.default.fwa_drift_runs ORDER BY run_at_utc DESC LIMIT 1)
ORDER BY psi DESC
LIMIT 15;

-- 3) SQL ALERT "fwa-feature-drift": trigger when drifted_features > 0
--    (condition column drifted_features, operator >, value 0; schedule the alert, M1 lesson)
SELECT COUNT(*) AS drifted_features, MAX(psi) AS max_psi
FROM workspace.default.fwa_drift_metrics
WHERE run_id = (SELECT run_id FROM workspace.default.fwa_drift_runs ORDER BY run_at_utc DESC LIMIT 1)
  AND status = 'alert';

-- 4) SQL ALERT "fwa-prediction-drift": trigger when prediction_alert = 1
SELECT CASE WHEN score_psi > 0.25 OR top20_jaccard < 0.8 THEN 1 ELSE 0 END AS prediction_alert,
       score_psi, top20_jaccard, run_at_utc
FROM workspace.default.fwa_drift_runs
ORDER BY run_at_utc DESC
LIMIT 1;

-- 5) Dashboard: model promotion and rollback history (automated model updates evidence)
SELECT at_utc, action, promote, from_version, to_version, candidate_algorithm, reasons, deploy, drift_run_id
FROM workspace.default.fwa_model_promotions
ORDER BY at_utc DESC;
