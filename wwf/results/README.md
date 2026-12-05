# Saved validation evidence

`benchmark/` contains compact evidence from a completed run of four datasets, five seeds, random 10/20/30 percent holdouts, drug-wise 20 percent holdouts, and protein-wise 20 percent holdouts. It includes 100 split conditions and 800 final method evaluations.

The saved configuration, environment, input and source hashes describe the original experiment. Calendar timestamps are omitted from the distributed records and artifact path labels are normalized. Numerical results, seeds and original source hashes are preserved. Subsequent standalone packaging changed the default input location; the records do not claim that the benchmark was rerun with the later source version.

The compact copy contains run-level configuration, audits, environment, metrics, summary, status, and performance/efficiency figures. Full per-split masks, scores, candidate tables, tuning records, and curves remain in the local `output/benchmark/` directory and are excluded from the portable archive to avoid bundling approximately 900 MB of reproducible generated artifacts. Re-run the benchmark to regenerate them.

Tests exercise and regenerate NR split-level results, scoring, evaluation and plots in temporary directories. The test log records verification, not a guarantee of scientific validity.

`rwr_check/` contains compact NR-only extension evidence for the three holdout modes (six final evaluations), not a full four-dataset RWR benchmark.

Host-specific paths, executable locations, machine descriptions and Git identifiers are omitted from distributed metadata. Dependency versions, seeds, source/input hashes and computational durations are retained. See `SCOPE_AUDIT.md` for implementation and experiment boundaries.

`verification_final/` contains fixed-condition verification of the current improvements on all four datasets, including candidate explanations, subgroup outputs and cache diagnostics. `efficiency_comparison/` contains repeated same-rule loop/vectorized timings. The original full benchmark retains its original source hashes.
