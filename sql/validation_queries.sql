-- SQLite checks used after the pipeline loads the selected MLPerf records.

-- Any returned row indicates a broken foreign-key relationship.
PRAGMA foreign_key_check;

-- Every submission should point to one workload and one system.
SELECT COUNT(*) AS joined_submission_count
FROM submission AS b
JOIN workload AS w ON w.workload_id = b.workload_id
JOIN system AS s ON s.system_id = b.system_id;

-- Confirm the one workload contains all 43 selected submissions.
SELECT w.model_name, w.scenario, w.accuracy_target, COUNT(*) AS submissions
FROM submission AS b
JOIN workload AS w ON w.workload_id = b.workload_id
GROUP BY w.model_name, w.scenario, w.accuracy_target;

-- Reconcile vendor counts and means with the Pandas output.
SELECT s.vendor,
       COUNT(*) AS submission_count,
       ROUND(AVG(b.throughput), 2) AS mean_throughput,
       MIN(b.throughput) AS min_throughput,
       MAX(b.throughput) AS max_throughput
FROM submission AS b
JOIN system AS s ON s.system_id = b.system_id
GROUP BY s.vendor
ORDER BY s.vendor;
