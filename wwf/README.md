# WWF: Drug-Target Interaction Prediction

A command-line workflow for similarity-based link ranking and reproducible hidden-edge benchmarks. This is a standalone project directory: code, configuration, tests, the 16 original input TXT files, and compact saved benchmark evidence are included. No sibling directory or external reference prototype is required to run it. Run the commands below from inside `wwf/` (or the extracted project folder).

## Requirements

Python 3.10 or later, NumPy, and Matplotlib. Open a terminal in this directory and create an isolated environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
source .venv/bin/activate
```

After activation, `python` refers to this project's environment. Alternatively, replace `python` in every command below with `.venv/bin/python`. A dependency lock file records the tested dependency versions. Environment records retain Python and library versions, but omit machine identity, local paths and calendar timestamps. Installing the lock file requires a compatible Python version and platform.

## Quick start

Inspect all four datasets without creating experiment results:

```sh
python source/run.py --inspect --benchmark
```

Expected drug/protein/known-edge counts:

| Dataset | Drugs | Proteins | Known edges |
| --- | ---: | ---: | ---: |
| nr | 54 | 26 | 90 |
| gpcr | 223 | 95 | 635 |
| ic | 210 | 204 | 1476 |
| e | 445 | 664 | 2926 |

Run a complete NR experiment and plot its saved results:

```sh
python source/run.py --dataset nr --seed 42 --output output/nr_first
python source/plot_results.py --input output/nr_first --curves
```

The output directory must not already exist. Choose a new name for another run. If `--output` is omitted, a new directory with a random run identifier is created under `output/`.

Default input (`input/`) and configuration (`configs/experiments.json`) paths are resolved relative to the project scripts, so these defaults do not depend on the current working directory. Explicit relative `--input`, `--output`, or other CLI paths remain relative to the current working directory. Specify `--input PATH` for compatible alternative data, and `--dataset PREFIX` for a different filename prefix. Expected names are `PREFIX_admat_dgc.txt`, `PREFIX_simmat_dc.txt`, and `PREFIX_simmat_dg.txt`. A matching `bind_orfhsa_drug_PREFIX.txt` edge list is optional; its presence and verification are recorded.

## Modules

| File | Responsibility |
| --- | --- |
| `source/data.py` | Read labelled matrices, align identifiers, audit values, crosscheck edge lists, hash inputs |
| `source/split.py` | Random-edge, drug-wise, and protein-wise holdouts and candidate masks |
| `source/scoring.py` | Baselines, similarity voting, fusion, top-k, powers, loop/vectorized implementations |
| `source/evaluation.py` | Tie-aware AP/AUROC, per-drug top-N statistics, PR/ROC arrays |
| `source/run.py` | CLI, validation-only tuning, final evaluation, timing, and saved evidence |
| `source/summarize_results.py` | Independent-seed means, sample standard deviations, and valid counts |
| `source/benchmark_efficiency.py` | Verified loop/vectorized timing comparisons with repeated measurements |
| `source/plot_results.py` | Performance, efficiency, PR, and ROC figures as PNG and PDF |
| `source/rwr.py` | Restart walks on the heterogeneous visible graph with convergence diagnostics |
| `configs/experiments.json` | Experiment scope and parameter grids |
| `input/` | The 16 source TXT files and `INPUT_MANIFEST.json` with provenance and hashes |
| `results/` | Compact saved benchmark evidence; no full per-condition score arrays |
| `tools/package_submission.py` | Build a portable ZIP with the project, inputs, tests, configuration and compact evidence |
| `tests/` | Hand-calculated, edge-case, masking, alignment, equivalence, and integration checks |

## Input files and provenance

The bundled `input/` directory contains four files for each dataset prefix `nr`, `gpcr`, `ic`, and `e`:

- `PREFIX_admat_dgc.txt`: known binary drug-target interactions, with protein rows and drug columns in the original source.
- `PREFIX_simmat_dc.txt`: compound structure similarity.
- `PREFIX_simmat_dg.txt`: protein sequence similarity.
- `bind_orfhsa_drug_PREFIX.txt`: the same known interactions as protein/drug edge pairs, used for crosschecking.

These files come from the Yamanishi et al. (2008) supplement: <http://web.kuicr.kyoto-u.ac.jp/supp/yoshi/drugtarget/>. `input/INPUT_MANIFEST.json` records input provenance and SHA-256 values. Preserve the source TXT files unchanged. The paper's predicted-pair tables are not required and are not used as benchmark labels.

## Data and scoring

Internally, rows are drugs and columns are proteins. Identifiers are matched explicitly; input position alone never establishes correspondence. Input files are not modified. Similarity matrices are symmetrized, divided by their maximum if needed to bring values to at most one, and given zero diagonals. Raw and processed properties are recorded in `data_audit.json`.

For visible interactions `A`, neighbour weights `W_D` and `W_P` define:

```text
s_D(i,j) = sum_u W_D(i,u) A(u,j) / sum_u W_D(i,u)
s_P(i,j) = sum_v W_P(j,v) A(i,v) / sum_v W_P(j,v)
s_F(i,j) = alpha * s_D(i,j) + (1-alpha) * s_P(i,j)
```

Neighbour weights retain positive similarities, optionally select at most `top_k` neighbours, then apply power `q`. Self similarity is excluded. Neighbour ties use ascending identifier order. `top_k` changes the algorithm; `top_n` changes the evaluation cutoff.

Zero denominators return a zero component score. Fixed fusion always uses its declared weights. For adaptive fusion, drug-side evidence is unavailable if the query drug's weight sum is zero or the candidate protein has no visible edges. Protein-side evidence is unavailable if the candidate protein's weight sum is zero or the query drug has no visible edges. A sole available side receives full weight; neither available gives zero. An available side casting zero votes remains valid evidence.

The pure drug-only and protein-only baselines use all neighbours and `q=1`. The target-degree baseline uses only visible interactions. Random scores use a local seeded generator, independent of global random state.

## Benchmark protocol

This evaluates recovery of recorded interactions hidden from a visible graph. Fixed voting does not fit a machine-learning model; `train` names the currently visible interaction subset.

1. Random-edge test fractions are relative to all known edges. Validation takes 10% of the remaining known edges. With 1000 edges and a 10% test fraction, the counts are 810/90/100, rather than 800/100/100. Integer counts use floor rounding and are saved in `split_details.json`.
2. Entity holdout percentages use drug or protein counts. Default testing holds out 20% of entities; validation takes 10% of the remaining entities. All interactions of selected entities are hidden. Candidate domains are restricted to the relevant held-out drug rows or protein columns. Cold-start queries are retained.
3. Validation scoring uses only training edges. Candidates are validation positives plus originally unrecorded pairs in the query domain, excluding other recorded positives. Hyperparameters maximize validation AP; exact ties prefer the first declared setting. Test labels never select parameters.
4. Final testing uses training edges by default. `--restore-validation` explicitly restores validation edges after selection. This choice is recorded and different protocols are never combined in one summary group.
5. Test candidates are test positives plus originally unrecorded pairs, excluding training and validation positives. All methods share the same split and candidate set.
6. Unrecorded pairs are provisional background negatives, not experimentally verified biological negatives. Recovery metrics and candidate rankings do not validate novel interactions.
7. AP groups identical scores and weights threshold precision by recall increments. It is not trapezoidal PR area. AUROC uses threshold ROC points. Undefined metrics are left empty rather than replaced by zero.
8. Top-N ties use protein identifiers. Precision divides by `min(top_n, candidate_count)`. Macro precision and recall include only drugs with hidden positives. Coverage counts and per-drug rows expose no-positive and empty-candidate cases.

Partitions with no positive edge fail clearly rather than being silently repaired or filtered.

## Full experiments and extensions

```sh
# Four datasets, five seeds, three random fractions, and two entity modes.
python source/run.py --benchmark --output output/full_benchmark

# A single drug-wise holdout.
python source/run.py --dataset nr --mode drug --test-fraction 0.2 --output output/nr_drug

# Independent random-walk extensions, explicitly enabled.
python source/run.py --dataset nr --methods rwr rwr-topk --output output/nr_rwr
```

The default configuration has 100 split conditions and eight methods: random, target-degree, drug-only, protein-only, two-sided, two-sided-topk, two-sided-power, and adaptive. This gives 800 final evaluations plus validation-grid work. It does not enable RWR by default. Configure the grids in `configs/experiments.json`, or inspect `run.py --help` for CLI overrides.

RWR retains every visible DTI edge. Within-type similarity edges use top-k union symmetrization, so final degrees can exceed k. Isolated nodes receive self-loops. Each drug defines a restart distribution; iteration stops at the declared maximum L1 residual or iteration limit. Non-convergence emits a warning. Unconverged validation trials are ineligible for selection; unconverged final scoring records diagnostics and fails the run instead of reporting final metrics. RWR scores are evaluated separately from voting. Full-network RWR is considerably more expensive on the enzyme dataset; verify NR first.

## Output evidence

Each run saves `config.json`, `environment.json`, `input_manifest.json`, `data_audit.json`, `metrics.csv`, `summary.csv`, and `status.json` at its top level.

Each dataset/mode/fraction/seed directory saves `split.npz`, `split_details.json`, `scores.npz`, `curves.npz`, `metrics.csv`, `per_drug.csv`, `top_candidates.csv`, and `method_info.json`. `validation.csv` is present when multiple parameter candidates are compared. The split archive includes masks and identifier order. Complete status is written only after all requested conditions finish; failures preserve diagnostics and completed results.

Summaries group by dataset, protocol, input hashes, and source hashes. Duplicate seeds within the same condition are rejected. Sample standard deviation is empty with fewer than two repetitions; each metric has its own valid count.

```sh
python source/summarize_results.py --inputs output/run_a/metrics.csv output/run_b/metrics.csv --output output/combined_summary.csv
```

Runtime records separate data loading, splitting, tuning, final scoring, and evaluation. `score_peak_traced_mib` is the peak allocation traced during final scoring, excluding previously loaded inputs. It is not process RSS or total program memory. Final scoring timings include tracing overhead. Scores and curves are saved for independent inspection; complete runs can use substantial disk space.

`--implementation loop` and `--implementation vectorized` compute the same voting formulas. Verify equality before comparing time. The switch does not change RWR's block-matrix implementation.

## Tests

```sh
python -B -m unittest discover -s tests -v
```

Tests cover hand-calculated scores and metrics, ties, missing evidence, candidate counts below ten, no-positive cases, shuffled identifiers, split masks, cold start, loop/vectorized equivalence, and RWR convergence. Integration checks execute real NR experiments from a temporary directory, reload saved scores to recompute metrics, verify restoration of validation edges, reject output overwrites and duplicate seeds, and render figures.


## Saved evidence and portable packaging

`output/` is the workspace for newly generated runs. A full run includes per-condition splits, score matrices and curve arrays, which can use substantial disk space. `results/` contains the compact saved evidence selected for distribution, such as configurations, input/source hashes, environment and audit records, metrics, summaries and figures. It does not contain the complete per-condition score archives. Use the commands above to regenerate full arrays locally. The saved configuration and status files identify the exact scope of each completed benchmark; generated output is not evidence that unrequested extensions were run.

Create a portable archive from inside the project directory:

```sh
python tools/package_submission.py --output ../wwf_submission.zip
```

The archive includes source code, the 16 bundled inputs and their manifest, tests, configurations, compact `results/`, this README, dependency requirements, the supplied dependency lock file, and provenance records. It excludes `output/`, virtual environments, caches and operating-system metadata. The ZIP is self-contained for setup, tests and experiment reproduction; the archive filename does not certify compliance with a course's submission or authorship rules.

Calendar execution timestamps are omitted. Automatically named runs use random identifiers, PDF figures omit creation dates, and ZIP member times use a fixed neutral epoch rather than an execution time. Computational durations in seconds are retained for efficiency evaluation.

After extracting the archive, open a terminal in the extracted project directory, follow the environment setup above, run the tests, then inspect the data or launch an experiment. Existing output directories are never overwritten.


## Candidate explanations and cold-start groups

`top_candidates.csv` now includes matched drug/protein component scores, evidence-availability flags, adaptive fallback status, visible endpoint degrees and cold-start flags. Pure single-side methods export their applicable component. Inapplicable components for random, degree and RWR methods are left empty.

`per_drug.csv` includes visible drug degree and its cold-start flag. `subgroup_metrics.csv` reports four disjoint pair groups named warm, cold-drug-only, cold-protein-only and cold-both. Group membership is determined only by visible endpoint degrees. Top-N ranking is performed within each subgroup's candidate set. These are conditional rankings rather than a decomposition of the original global top-N list. Empty groups retain zero counts and undefined metrics. The top-level `subgroup_metrics.csv` and `subgroup_summary.csv` collect these results across conditions.

Voting and RWR support independent `k_drug` and `k_protein` sizes. An unspecified side uses shared `top_k`. CLI overrides apply to top-k families, while the all-neighbour baselines keep their definition:

```sh
python source/run.py --dataset nr --methods two-sided-topk --k-drug 5 --k-protein 10 --output output/nr_separate_k
```

## Validation caching and efficiency checks

Weight-identical validation trials reuse component matrices within one fixed training graph. Alpha and adaptive fusion do not change those components. `validation_cache.json` records hits, misses and component settings. Final scoring recomputes components separately. The protocol fingerprint includes ordered methods and cache policy because shared-cache tuning time depends on method order.

Final scoring timing includes component/evidence preparation and allocation tracing. Its traced allocation peak excludes input and validation-cache arrays that were allocated earlier. Subgroup evaluation has a separate `subgroup_evaluation_seconds` field.

Run a same-rule implementation comparison with:

```sh
python source/benchmark_efficiency.py --datasets nr gpcr ic e --repeats 5 --output output/efficiency_comparison
```

This verifies numerical equivalence before timing, warms up both implementations, and alternates execution order across repetitions. The saved records include individual durations, means, sample standard deviations, medians and the loop/vectorized median ratio. Timing covers scoring, including weight preparation and normalization, with allocation tracing disabled. Verification and file I/O are outside the timer. A speedup ratio below one is possible. Within-run results do not predict performance on other machines.
