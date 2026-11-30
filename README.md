# BMI3 Group 10: Drug–target interaction prediction

## Run the benchmark

The full benchmark was verified with Python 3.12.2, NumPy 1.26.4 and Matplotlib 3.9.2.
Run these commands from the repository root. Each experiment needs a new or empty
output directory. `--no-plots` runs the numerical benchmark with NumPy alone.

```bash
python -m pip install numpy matplotlib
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
other endpoint has no visible evidence. Both rules try fusion weights 0.50,
0.25 and 0.75. `--topk-rule active` and `--topk-rule pair-fallback` run either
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
- `benchmark.png` and `benchmark.pdf` visualize all five metrics. Plotting is
  also available separately with `python source/plot_benchmark.py --output output/final-edge`.
- `splits.csv`, `parameters.csv` and `experiment.json` record the known edge
  partitions, validation choices, software versions and input hashes.
- `predictions.csv` ranks unrecorded targets using the full recorded graph and
  the first requested seed's validation settings. Use `--no-predictions` to
  skip this output.
- `--compare-backends` checks that the explicit loops and NumPy calculations
  agree and times both for runs that select the active-neighbour rule.
