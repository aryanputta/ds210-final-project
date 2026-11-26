-- Compare the same workload by accelerator vendor.
SELECT s.vendor, COUNT(*) AS submission_count,
       AVG(b.throughput) AS average_throughput,
       MIN(b.throughput) AS minimum_throughput,
       MAX(b.throughput) AS maximum_throughput
FROM submission AS b
JOIN system AS s ON s.system_id = b.system_id
JOIN workload AS w ON w.workload_id = b.workload_id
WHERE w.model_name = 'Llama 2 70B'
  AND w.scenario = 'Server'
  AND w.accuracy_target = '99%'
GROUP BY s.vendor
ORDER BY s.vendor;

-- Trace each reported result to its workload and system description.
SELECT b.submission_id, b.submitter, w.model_name, w.scenario,
       w.accuracy_target, s.system_name, s.vendor,
       s.accelerator_description, b.throughput
FROM submission AS b
JOIN workload AS w ON w.workload_id = b.workload_id
JOIN system AS s ON s.system_id = b.system_id
ORDER BY b.submission_id;
