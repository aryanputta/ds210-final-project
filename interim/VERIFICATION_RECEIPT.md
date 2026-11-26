# Executed verification receipt

Command: `bash scripts/run_all_checks.sh`

Result: 12 pytest tests passed; PGlite PostgreSQL validation passed; independent evidence audit passed 22/22 checks.

## Official source verification

- Official MLCommons JSON: [https://github.com/mlcommons/inference_results_v5.1/blob/main/summary_results.json](https://github.com/mlcommons/inference_results_v5.1/blob/main/summary_results.json).
- Git blob SHA-1: `dec222fe778b3b607a2f827d323e258964159742`.
- SHA-256: `68c19b46cf5a87f535beae81154d61c3d981fe850ae3d09af530c769b6e0cc68`.
- Full source: 1448 records; selected source and checked-in snapshot: 43 rows each.
- All selected IDs, system names, submitters, accelerator descriptions, vendors, and throughput values agree. Two upstream names required trailing-space trimming.
- Every selected upstream record has `Performance_Units = Tokens/s`.
- `official_table_line` is local transcription metadata; the upstream JSON has no such field.

## Direct SQL execution

- Database counts: workload=1, system=41, submission=43.
- Analysis query results: two vendor groups and 43 fully joined trace rows.
- Validation queries: zero foreign-key violations, one full-join count of 43, one workload group, and two vendor groups.
- Database workload throughput unit: Tokens/s.

## Model evidence

- Fixed seed 42: 29 training and 8 test records shared by linear regression, decision tree, kNN, and the training-mean baseline.
- Repeated evaluation: 50 paired splits, 400 row-level predictions, 200 method scores recalculated in the independent audit.
- Hardware holdout: six folds with one distinct count/memory combination held out per fold; 37 pooled predictions.
- Lowest MSE across 50 repeats: decision tree 32, kNN 18, linear 0, training-mean baseline 0.
- All three regressors have higher pooled MSE than the baseline for unseen hardware combinations.
- All nine generated figure PNGs had identical SHA-256 hashes across two consecutive pipeline runs in this environment after fixing the vendor plot's dot positions. The hashes are in `outputs/summaries/figure_hashes.sha256`.

## Independent audit checks

- source_ids_unique: PASS
- source_line_values_unique: PASS
- official_source_blob_and_all_43_rows_match: PASS
- official_source_unit_tokens_per_second: PASS
- database_ids_equal_source: PASS
- all_database_fields_equal_source: PASS
- foreign_keys_valid: PASS
- full_join: PASS
- workload_filter: PASS
- database_unit_matches_official_source: PASS
- analysis_query_matches_independent_csv_summary: PASS
- trace_query_returns_every_source_id: PASS
- model_rows_are_source_subset: PASS
- split_partitions_model_rows: PASS
- linear_regression_metrics_recalculated: PASS
- decision_tree_metrics_recalculated: PASS
- training_mean_baseline_metrics_recalculated: PASS
- baseline_uses_training_mean: PASS
- source_hash_matches_brain_manifest: PASS
- fifty_shared_splits_and_all_200_scores_recalculated: PASS
- six_hardware_holdouts_and_scores_recalculated: PASS
- fixed_third_model_uses_same_test_ids: PASS

Source CSV SHA-256: `79c6b1565f943e1e24992054ba4e6f3e9936daa84574c85691effec6b42d7c68`.

Fresh ZIP extraction rebuilt the database and models, passed all 12 tests and all 22 audit checks, and passed PGlite validation after `npm ci --offline` installed its pinned package from the local cache. That fresh run used the machine's installed Python packages because pip could not reach its package index during a separate `setup.sh` attempt. The original workspace also passed the full check; its log is `interim/full_check.log`. One filter unit test uses three in-memory example records solely to check filter logic; those fixtures are not part of the real-data analysis.
