# Auditing AI Benchmark Data for System Comparisons

**CS 210 interim project | Aryan Putta**

I used SQL and Python to examine 43 public MLPerf Inference v5.1 results for Llama 2 70B in the Server scenario. The official rate is Tokens/s. All 43 records are in the database and descriptive analysis; 37 have the hardware fields needed for modeling.

## Submission files

- [Interim report (PDF)](interim/INTERIM_REPORT.pdf) explains the progress, SQL design and queries, cleaning, model comparison, challenges, and remaining work.
- The supporting ZIP contains the code, data, SQL, database, plots, tests, and verification results. Its [contents list](interim/PACKAGE_CONTENTS.md) describes the files.

## Project files

- [Python source](src/) and [tests](tests/)
- [SQL schemas and queries](sql/)
- [Official source and filtered data](data/raw/), [cleaned data](data/processed/)
- [Generated figures and results](outputs/)
- [Verification receipt](interim/VERIFICATION_RECEIPT.md) and [rubric map](interim/REQUIREMENT_BY_REQUIREMENT.md)

The decision tree had the lowest error in 32 of 50 shared train/test splits; kNN led in 18. When I held out entire hardware configurations, all three regressors did worse than the training-mean baseline. The report explains why those tests answer different questions.

## Reproduce

```bash
bash scripts/setup.sh
bash scripts/run_all_checks.sh
```

The check rebuilds the database and figures, runs the models, executes 12 tests, validates the PostgreSQL schema, and runs a 22-check evidence audit.
