# Auditing AI Benchmark Data for System Comparisons

CS 210 Data Management in Data Science project by Aryan Putta. I use SQL and Python to check what public MLPerf Inference v5.1 records reveal about system throughput. The study fixes the Llama 2 70B, Server, 99% accuracy workload and compares 43 submitted AMD and NVIDIA results. The official source reports throughput in Tokens/s.

## Start here

- [Interim report (PDF)](interim/INTERIM_REPORT.pdf): project progress, implemented SQL, cleaning, three-model comparison, findings, challenges, and remaining work.
- [Supporting submission (ZIP)](interim/CS210_Interim_Submission.zip): code, schemas, queries, data, database, figures, tests, and receipts in one download.
- [Requirement map](interim/REQUIREMENT_BY_REQUIREMENT.md) and [verification receipt](interim/VERIFICATION_RECEIPT.md): where each assignment item and executed check can be reviewed.
- [Submitted proposal](proposal/Submitted_Proposal.pdf): the earlier plan. Its samples-per-second wording was corrected after checking the official JSON, which says Tokens/s.

## Data and implementation

The pinned [official MLCommons v5.1 summary](data/raw/official/summary_results.json) contains 1,448 records. The project's [43-row filtered CSV](data/raw/mlperf_v5_1_llama2_70b_99_server.csv) matches all selected official IDs, submitters, accelerator descriptions, vendors, and rates. Two official system names contain trailing spaces; the local names match after trimming them. The independent [source receipt](data/raw/official/source_verification.json) records the Git blob hash, filter, and field comparison. The local `official_table_line` metadata is absent from the official JSON.

All 43 rows enter descriptive analysis and the SQLite database. Two mixed configurations and four rows without one parseable memory value are excluded from modeling, leaving 37 rows. Unclear hardware values remain blank. The database stores one `workload`, 41 `system` rows, and 43 `submission` rows with primary and foreign keys. See the [SQLite schema](sql/schema_sqlite.sql), [PostgreSQL schema](sql/schema.sql), [analysis queries](sql/analysis_queries.sql), and [validation queries](sql/validation_queries.sql).

The two commands are [run_project.py](src/run_project.py) and [evaluate_models.py](src/evaluate_models.py). Their work is divided into focused files:

| File | What it does |
| --- | --- |
| [data_prep.py](src/data_prep.py) | Parse hardware fields, keep source rows, and record cleaning counts. |
| [sqlite_store.py](src/sqlite_store.py) | Create and populate the three-table SQLite database. |
| [analysis.py](src/analysis.py) | Calculate vendor summaries, clusters, fixed-split models, and SQL checks. |
| [figures.py](src/figures.py), [schema_figure.py](src/schema_figure.py) | Draw data plots and the database relationship diagram. |
| [model_methods.py](src/model_methods.py) | Define the four matched estimators and score one train/test split. |
| [model_evaluation.py](src/model_evaluation.py) | Run the fixed split, 50 paired splits, and six hardware holdouts. |
| [evaluation_figures.py](src/evaluation_figures.py) | Draw repeated-score and feature-collision plots. |
| [paths.py](src/paths.py) | Keep shared input and output locations in one place. |

The pipeline saves cleaned CSVs, a rebuilt [SQLite database](outputs/cs210_mlperf.sqlite), model predictions, SQL summaries, and [figures](outputs/figures/).

## Measured model comparison

Linear regression, a depth-3 decision tree, and scaled 3-neighbor kNN predict Tokens/s from accelerator count and memory per accelerator. The training-mean baseline uses the same train/test rows. K-means groups the hardware without predicting throughput.

| Method | Fixed test MSE, 8 shared rows | Lowest MSE across 50 shared splits | Unseen-configuration pooled MSE |
| --- | ---: | ---: | ---: |
| Linear regression | 811,831,728 | 0 | 2,430,781,645 |
| Decision tree | 88,683,601 | 32 | 2,555,659,654 |
| kNN regression | 123,363,529 | 18 | 3,237,309,074 |
| Training-mean baseline | 718,904,134 | 0 | 1,736,782,628 |

The tree and kNN often fit familiar hardware combinations better on random splits. When an entire count/memory combination is held out, all three regressors have higher error than the mean baseline. These observational submissions do not support a causal vendor ranking. The [interim report](interim/INTERIM_REPORT.pdf) explains the tests and plots.

## Reproduce

Use Python 3.13 or later, Node.js 20 or later, and npm:

```bash
bash scripts/setup.sh
bash scripts/run_all_checks.sh
```

The full check verifies the official source, rebuilds the database and figures, runs the 50 paired splits and six hardware holdouts, executes 12 tests, validates PostgreSQL DDL with PGlite, and runs the 22-check independent audit. Run `python3 scripts/verify_upstream.py` or `python3 scripts/audit_evidence.py` separately to inspect their receipts. The database and analysis run offline from the pinned source and filtered CSV.
