# Interim package contents

This archive contains the runnable project state for the CS 210 interim checkpoint.

- `src/`: separate modules for cleaning, SQLite loading, descriptive analysis, figures, model methods, repeated evaluation, and shared paths. The two command files are `run_project.py` and `evaluate_models.py`.
- `tests/`: twelve automated output, data integrity, and extended-evaluation checks.
- `scripts/`: dependency setup, official-source download, full validation, and PostgreSQL/PGlite validation.
- `scripts/audit_evidence.py`: independent CSV, SQLite, SQL-query, split, and metric reconciliation.
- `postgres_validation/`: PGlite validation source and dependency lockfile.
- `sql/`: SQLite and PostgreSQL schemas, analysis queries, and validation queries.
- `data/raw/`: selected 43-row MLPerf snapshot and its provenance notes.
- `data/processed/`: cleaned and model-ready tables.
- `outputs/cs210_mlperf.sqlite`: built SQLite database.
- `outputs/`: fixed and repeated model comparisons, held-out configuration scores, SQL/Pandas summaries, cleaning checks, and nine current figures.
- `outputs/summaries/evidence_audit.json`: executed 22-check audit receipt, including all 200 repeated model scores, and pinned official-source verification.
- `outputs/summaries/figure_hashes.sha256`: hashes of the nine figures, confirmed identical across two runs in this environment.
- `interim/INTERIM_REPORT.pdf`: final rendered status report with measured results and project changes.
- `interim/preview/`: eight PNG page images, official-source proof image, and assignment-to-evidence map for visual review.
- `proposal/Submitted_Proposal.pdf`: the submitted proposal for comparison with the interim changes.
- `README.md`, `requirements.txt`, `package.json`, and `Makefile`: setup and run instructions.
- `interim/zip_manifest.txt` and `scripts/build_interim_zip.py`: exact package contents and the command used to rebuild the ZIP.

The complete official v5.1 summary JSON is bundled under `data/raw/official/summary_results.json`. `scripts/verify_upstream.py` checks its Git blob hash, the 43 selected rows, and the verified Tokens/s unit. The duplicate raw downloader output is omitted from the archive to avoid carrying the same 2.2 MB file twice.

- `interim/REQUIREMENT_BY_REQUIREMENT.md`: assignment-item map to evidence.
- `interim/VERIFICATION_RECEIPT.md`: commands, actual query row counts, independent checks, and proof boundary.
