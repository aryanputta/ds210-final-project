# Source snapshot

`mlperf_v5_1_llama2_70b_99_server.csv` is a 43-row transcription of the official MLCommons comparison table for release v5.1. It keeps only the Llama 2 70B, Server scenario, 99 accuracy-target column. The source table lists each result's submission ID, system, submitter, accelerator description, and throughput. `official_table_line` records the line location in the readable comparison table when this snapshot was captured on November 13, 2026.

The complete official source is bundled as `official/summary_results.json` (SHA-256 `68c19b46cf5a87f535beae81154d61c3d981fe850ae3d09af530c769b6e0cc68`; Git blob SHA-1 `dec222fe778b3b607a2f827d323e258964159742`). `scripts/verify_upstream.py` checks the blob hash and all 43 selected records. The upstream JSON confirms `Performance_Units == Tokens/s`. Two upstream system names contain trailing whitespace; the local names match after trimming it. The local `official_table_line` values are absent from the JSON and are not authenticated by that check.

Source: [MLPerf Inference v5.1 comparison table](https://docs.mlcommons.org/inference_results_v5.1/). The public source archive is [MLCommons' v5.1 results repository](https://github.com/mlcommons/inference_results_v5.1), released under Apache 2.0. This is a small filtered snapshot for reproducible coursework analysis, not the complete archive. The official table is the source of record; do not treat this transcription as a vendor certification or controlled experiment.

The Hugging Face `ctuning/OpenMLPerf` dataset is public and Apache-2.0, but the inspected card contained older v4.1 and v5.0 data, so it is not mixed into this v5.1 sample.

## Filter and known exclusions

- Included: AMD and NVIDIA accelerator entries under the same model, scenario, and accuracy-target column.
- Kept for descriptive summaries: all 43 rows, including two submissions whose accelerator description lists a mixed configuration.
- Excluded from K-means and regression: six rows. Two descriptions list mixed accelerator configurations; four rows do not include a single per-accelerator memory value in the table description. The model uses only complete, unambiguous count/memory pairs rather than guessing.
- Hardware count and memory features are parsed from the official accelerator description. A trailing `x N` is interpreted as the listed accelerator count; the first `N GB` is interpreted as memory per accelerator. These are not claims about total system memory.
- There are 16 AMD and 27 NVIDIA descriptive records.
- After also excluding the four rows without a parseable memory value, 37 records are used for K-means and regression: 14 AMD and 23 NVIDIA.

## Re-fetching the upstream source

`scripts/download_dataset.py` downloads the complete `summary_results.json` from the official MLPerf v5.1 results repository, computes its SHA-256 digest, and writes the selected Llama 2 70B 99-target Server records to `data/raw/official/`. The manifest records the exact source URL, filter, download hash, selected row count, and a comparison of IDs and throughput with the checked-in project slice. The current checked-in 43-row CSV keeps the coursework pipeline reproducible offline; the complete upstream summary is not required to run the analysis.

The bundled source and 43-row slice allow the verification and analysis to run offline. A fresh download requires network access.
