# CS 210 interim submission: requirement map

Project: Auditing AI Benchmark Data for System Comparisons  
Member named in the proposal: Aryan Putta

| Assignment item | Where to review it | Current evidence |
|---|---|---|
| Project objective | PDF section 1 | Audit whether MLPerf v5.1 Llama 2 70B Server, 99% records have enough hardware detail for comparison and throughput prediction. |
| Completed components | PDF section 1; `src/run_project.py`; `src/evaluate_models.py`; `outputs/` | Cleaning, SQLite load, SQL summaries, figures, clustering, three regressors, baseline, validation. |
| In-progress work | PDF sections 1 and 4 | Inspect additional official system or software fields to explain rates that differ despite matching count and memory. |
| Database schema | PDF section 2; `sql/schema_sqlite.sql`; `sql/schema.sql` | Workload, system, submission tables; primary keys, foreign keys, nullable hardware, vendor and throughput checks. |
| Tables and relationships | PDF section 2 and Figure 1; `outputs/figures/database_schema.png` | 1 workload, 41 systems, 43 submissions; each submission references one workload and one system. |
| SQL queries | PDF section 2 and appendix; `sql/analysis_queries.sql`; `sql/validation_queries.sql` | Vendor aggregate, result trace join, foreign key check, joined-row check, workload and vendor reconciliation. |
| Storage and management | PDF section 2; `data/raw/README.md`; `outputs/cs210_mlperf.sqlite` | Filtered source CSV, cleaned CSVs, rebuilt SQLite database, summary outputs, retained ambiguous hardware descriptions. |
| Python code | PDF section 3; `src/run_project.py`; `tests/test_project_outputs.py` | Cleaning, parsing, database build, analysis, model training, checks, plots. |
| Data collection and cleaning | PDF section 3; `data/raw/`; `data/processed/`; `outputs/summaries/cleaning_counts.json` | 43 local source and descriptive rows; 37 complete modeling rows; 2 mixed and 4 memory-unparseable exclusions. All 43 source rows and Tokens/s unit verified against the pinned official JSON. |
| Analysis and ML | PDF section 3 and Figures 2–5; `outputs/summaries/extended_model_evaluation.json`; repeated and held-out score CSVs | K-means groups are described separately. Linear regression, depth-3 tree, scaled kNN, and mean baseline use the same fixed eight rows and 50 paired splits. Tree wins 32 repeats, kNN 18. All three regressors lose to the mean baseline when hardware combinations are held out. |
| Changes and challenges | PDF section 4 | Added kNN and repeated/configuration-held-out evaluation; corrected training language to inference only; mixed/missing hardware, small test, uncontrolled system differences, small feature space and source table-line metadata absent from JSON. |
| Remaining plan | PDF section 4 | Inspect usable additional official fields, keep conclusions narrow if they are incomplete, and rerun source, SQL, and model checks after any change. |

## Verification performed

- `bash scripts/run_all_checks.sh`: twelve tests passed; PGlite PostgreSQL check passed.
- SQL and Pandas vendor counts and means agree. All 43 submissions join; no foreign-key violations.
- `scripts/audit_evidence.py` executed both SQL files and passed 22 checks against the local CSV, database, 50 paired splits, all 200 repeated model scores, and six hardware holdouts. Its receipt is `outputs/summaries/evidence_audit.json`.
- The pinned official JSON blob hash and all 43 selected rows match the local CSV after two system-name trailing-space normalizations. The upstream `Performance_Units` field confirms Tokens/s. `official_table_line` is local metadata and not present in the JSON.
- The ZIP passes `unzip -t`.

## Review before Canvas upload

The supplied course guideline says students may use writing tools but must not submit generated contents directly. Verify the source/results and rewrite report prose in your own words. The proposal names only Aryan Putta; add any omitted group members if applicable. Upload `INTERIM_REPORT.pdf` and `CS210_Interim_Submission.zip` to the interim assignment.
