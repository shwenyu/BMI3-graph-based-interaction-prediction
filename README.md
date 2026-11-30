# BMI3 Group 10 DTI benchmark

This candidate uses the benchmark and matrix implementation from
[PR #1](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/1),
with the pair-specific fallback and entity-holdout design from
[PR #2](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/2).
[PR #3](https://github.com/shwenyu/BMI3-graph-based-interaction-prediction/pull/3)
informed the review of cold-start evaluation and held-out labels.

## Run

Use Python 3.10+ with NumPy and Matplotlib. From this directory:

```bash
python -m pip install numpy matplotlib
python code/check.py
python code/benchmark.py --output output/final-edge
```

The default evaluates four datasets separately on seeds 42–51. Known edges are
split approximately 80/10/10. Validation chooses the settings using only the
training graph. Testing uses the training and validation edges as visible
evidence. Original unrecorded pairs supply the ranking background. Use
`--no-plots` to skip plotting and `--no-predictions` to skip full-graph rankings.
Each run needs a new or empty output directory.

For supplemental cold-start checks:

```bash
python code/benchmark.py --mode drug --seed 42 --output output/drug-holdout
python code/benchmark.py --mode protein --seed 42 --output output/protein-holdout
```

These modes split active entities, keep all their known edges together, restrict
evaluation candidates to the held-out entities, and retain external similarities.
The fractions in these modes refer to entities. Test entities remain hidden
after validation edges are restored.

## Methods and outputs

The seven methods are random, visible target degree, DTI three-hop paths,
drug-only voting, protein-only voting, full-neighbour two-sided voting and
Top-k two-sided voting.

The default Top-k method selects one rule using validation AP for each dataset
and seed. The PR #1 active-neighbour rule searches k = 5, 10, 20 or 50 and
similarity power = 1 or 2. The PR #2 pair-fallback rule uses k = 10, linear
weights and grants the sole available evidence side full weight. Both consider
the same three fusion weights (0.50, 0.25, 0.75). Ties keep the first grid entry.
Use `--topk-rule active` or `--topk-rule pair-fallback` to run either rule alone.
The optional `--study` reproduces the PR #1 component study. Backend timing
with `--compare-backends` applies to runs that select the active-neighbour rule.

`metrics.csv` and `summary.csv` contain AP, AUROC, macro top-ten precision and
recall, and scoring time. `splits.csv`, `parameters.csv` and `experiment.json`
record the evaluation data, selected rule and settings. The generated
`predictions.csv` ranks originally unrecorded pairs using the first requested
seed's validation settings on the full recorded graph.

The `input/` files come from the
[Yamanishi et al. (2008) gold-standard supplement](http://web.kuicr.kyoto-u.ac.jp/supp/yoshi/drugtarget/).
The four prefixes are `e`, `ic`, `gpcr` and `nr`. Unrecorded edges have unknown
interaction status. The held-out results measure recovery within these datasets.
