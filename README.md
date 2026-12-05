# BMI3 Group 10: Drug–target interaction prediction

## Run the benchmark

The full benchmark was verified with Python 3.12.2, NumPy 1.26.4, Matplotlib 3.9.2
and SciPy 1.13.1. SciPy provides the t distribution for repeated-edge-split plots.
Run these commands from the repository root. Each experiment needs a new or empty
output directory. `--no-plots` runs the numerical benchmark with NumPy alone.

```bash
python -m pip install numpy matplotlib scipy
python source/check.py
python source/run.py --output output/final-edge
```

The default runs the enzyme (`e`), ion channel (`ic`), GPCR (`gpcr`) and nuclear
receptor (`nr`) datasets separately with seeds 42–51. Each dataset uses a known
interaction matrix, a drug similarity matrix and a protein similarity matrix.
The input files come from the [Yamanishi et al. data supplement](http://web.kuicr.kyoto-u.ac.jp/supp/yoshi/drugtarget/).
A recorded interaction is a 1 in the adjacency matrix. The original 0 entries
are unrecorded pairs and supply the ranking background.

```bash
# Quick check on one dataset
python source/run.py --dataset nr --seed 42 --output output/nr-seed42

# Change the test holdout fraction, or hide all edges of selected nodes
python source/run.py --test-fraction 0.2 --output output/edge-holdout20
python source/run.py --mode drug --seed 42 --output output/drug-holdout
python source/run.py --mode protein --seed 42 --output output/protein-holdout
```

## Reproduce the PyDTI comparison

`source/benchmark_pydti.py` compares Two-sided Top-k with NetLapRLS, WNN-GIP,
NRLMF and CMF. It imports the four models from a separate, pinned
[PyDTI checkout](https://github.com/stephenliu0423/PyDTI/tree/96b132d86f5f45e0520b9edbec4a8b87e31db107).
From the repository root, run the following after installing the dependencies above.
If you already ran the default benchmark into `output/final-edge`, reuse that directory.

```bash
git clone https://github.com/stephenliu0423/PyDTI.git ../PyDTI
git -C ../PyDTI checkout --detach 96b132d86f5f45e0520b9edbec4a8b87e31db107
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python source/run.py --no-plots --no-predictions --output output/final-edge
python source/benchmark_pydti.py --pydti ../PyDTI --published-run output/final-edge \
  --output output/pydti-comparison
```

The comparison verifies the saved splits and reproduces the saved Two-sided
Top-k metrics before comparing it with the four PyDTI models. All five methods
score the same test candidates using the same visible interactions and metric
code. Two-sided Top-k uses its validation-selected parameters. The PyDTI
models use their original command-line defaults and unit self-similarities.

The new output directory contains `metrics.csv` for each dataset, seed and
method, `summary.csv` for the across-seed summaries, and `pydti_defaults.json`
for the baseline settings. The timings cover fitting and scoring for PyDTI,
and scoring with the saved settings for Two-sided Top-k.

## From the graph to a ranking

1. `data.py` aligns drug and protein IDs and loads the bipartite adjacency
   matrix and the two similarity matrices.
2. `split.py` shuffles only recorded edges. Roughly 80% are visible for scoring,
   10% are hidden for validation and 10% are hidden for testing. Drug and
   protein holdouts instead split the active nodes on that side and hide all
   edges attached to the chosen nodes.
3. `scoring.py` gives each neighbour's adjacency row its similarity weight,
   adds the rows and divides by the total weight. Matrix multiplication batches
   the same sums. Transposing the adjacency matrix applies the same rule to
   protein neighbours. For the DTI path baseline, `A @ A.T @ A` counts three
   steps through known interactions. Removing immediate backtracks leaves
   the score for each drug–target pair.
4. `run.py` uses only the train graph and validation labels to select settings.
   Once they are fixed, the validation edges return to the visible graph. The
   test edges remain hidden while all seven methods score the same candidates.
   `evaluation.py` checks recovery of those edges.

We compare random ranking, visible target degree, three-step DTI paths,
drug-only voting, protein-only voting, full-neighbour two-sided voting and
Top-k two-sided voting. The default Top-k method selects one of two rules by
validation AP. The active-neighbour rule searches k = 5, 10, 20 or 50 and
similarity powers 1 and 2. The pair-fallback rule uses 10 structural neighbours
and linear weights. It gives full weight to the sole available side when the
other endpoint has no visible evidence. Both rules try fusion weights 0, 0.25, 0.50, 0.75 and 1. Ties follow the search order
0.50, 0.25, 0.75, 0, 1. `--topk-rule active` and `--topk-rule pair-fallback` run either
rule on its own. The neighbour count k controls voting, and the reported top
10 is taken from the final target ranking for each drug.

The file layout follows the [Hanyu-Shou implementation](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/tree/Hanyu-Shou/source).
The matrix scoring and path baseline draw from [PR #1](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/1).
The pair fallback and node holdouts draw from [PR #2](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/2).
[PR #3](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/3) informed the held-out label and cold-start checks. Implementation and integration were AI-assisted.

## Outputs

- `metrics.csv` contains each split's pooled AP, AUROC, mean per-drug top-ten
  precision and recall, and scoring time. Per-drug means use drugs with at
  least one hidden positive. `summary.csv` reports means and standard
  deviations across seeds. Scoring time is the median of repeated scoring
  calls, excluding data loading, parameter selection and metric computation.
- `benchmark.png` and `benchmark.pdf` visualize the five mean metrics. The
  time axis is logarithmic and reports milliseconds. Replot an experiment with
  `python source/plot_benchmark.py --output output/final-edge`.
- For repeated random edge splits, `pairwise_significance.csv` contains paired
  t-tests for the four ranking metrics. Differences are paired by seed, with
  standard error `SD * sqrt(1/n + test_edges/visible_edges)` using the mean edge
  ratio over paired splits. Holm adjustment covers all method pairs, datasets
  and ranking metrics (336 comparisons for the default run). Figure brackets
  mark adjusted p-values below 0.05 for Two-sided Top-k versus another method.
  These comparisons are exploratory because the splits share recorded edges.
- `splits.csv`, `parameters.csv` and `experiment.json` record the known edge
  partitions, validation choices, software versions and input hashes.
- `predictions.csv` ranks unrecorded targets using the full recorded graph and
  the first requested seed's validation settings. Use `--no-predictions` to
  skip this output.
- `--compare-backends` checks that the explicit loops and NumPy calculations
  agree and times both for runs that select the active-neighbour rule.

## Benchmark figure

The published [PNG](results/benchmark.png), [PDF](results/benchmark.pdf),
[summary](results/summary.csv) and [paired comparisons](results/pairwise_significance.csv)
use the default random edge splits for seeds 42–51 and single-threaded BLAS.

![Mean benchmark results for seeds 42–51](results/benchmark.png)

## Supplementary figures and parameter selection

[S1 PDF](results/supplementary_parameters.pdf) · [PNG](results/supplementary_parameters.png) · [validation curves](results/parameter_curves.csv) · [selected settings by seed](results/selected_parameters.csv)

[S2 selected k by seed (PDF)](results/supplementary_selected_k.pdf) · [PNG](results/supplementary_selected_k.png)

S1 uses validation edges only. At each plotted k or alpha, each split contributes
its best validation AP over the remaining allowed settings. The lines average
these values over seeds 42–51 for each dataset. The CSV also includes the validation AP profile over k for active neighbours.
S2 plots the active-rule k with highest validation AP per dataset and seed over
interior fusion weights (0.25, 0.50, 0.75 in the published run) and both powers.
The final benchmark also tests endpoint weights and structural fallback. The two alpha
panels cover full-neighbour and Top-k fusion. Alpha is the drug-side weight.
The winning joint setting is selected independently for each dataset, split
and method. Tied validation scores follow the search order. The per-seed table
records the rule as well as k, power and alpha. It distinguishes a selected
active k of ten from a structural rule that fixes k at ten.
Run the standard benchmark to generate these outputs, or redraw S1 from an
existing parameters.csv with
`python source/parameter_study.py --output output/final-edge`.

## Contributions to main

| Source | Submission and contribution used in the integrated version |
|---|---|
| Hanyu Shou (shwenyu), Hanyu-Shou branch and PRs #4–5 | Course-style source layout, hidden-edge workflow, original five-method comparison, evaluation and benchmark figure. Integrated the contributions below. The present AI-assisted update adds parameter profiles and per-seed selections. |
| [#1 Haroldyoung700](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/1) | Batched matrix voting, three-step interaction paths, and active-neighbour Top-k with similarity powers. These provide a query-specific topology baseline and a tunable neighbour scorer. |
| [#2 Sentao666](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/2) | Structural ten-neighbour voting, pair-specific fallback to the available side, and whole-drug or whole-protein holdouts. Validation compares this rule with active-neighbour voting. |
| [#3 WangWeifan666](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/3) | Independent workflow exploring cold start, leakage checks and propagation. Its checks informed the held-out-label separation and cold-start diagnostics. The main benchmark uses neighbour voting. |
| [#6 KangYizheng](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/6) | Benchmark profiling across holdout fractions and PR curves. The integrated split audit records the realised held-out fraction and positive prevalence among test candidates in experiment.json. The PR identifies its DTI package and tests as existing group work. |
