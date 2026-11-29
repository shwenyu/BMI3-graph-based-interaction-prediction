# Group 10 drug–target interaction benchmark

The command-line model ranks unobserved drug–target pairs using chemical and protein similarity. It tests whether recorded interactions hidden from the training graph are recovered. The DTI package and its tests are copied from the pre-existing Group 10 project. Scripts under `figures/` are AI-assisted benchmark analysis and plotting tools.

Run the following from this directory with Python 3.10 or newer.

```sh
python -m pip install -r requirements-plot.txt
python -m unittest discover -s tests -v
python -m dti --demo --out runs/demo
python -m dti --help
```

For the real-data benchmark, place the twelve Yamanishi matrices in `data/yamanishi/`. For each class (`e`, `ic`, `gpcr`, `nr`), the three suffixes are `_admat_dgc.txt`, `_simmat_dc.txt` and `_simmat_dg.txt`. The demo above generates its own inputs. The original benchmark inputs are documented in the [Yamanishi paper](https://doi.org/10.1093/bioinformatics/btn162) and available in the [pinned data mirror](https://github.com/stephenliu0423/PyDTI/tree/96b132d86f5f45e0520b9edbec4a8b87e31db107/datasets).

```sh
python figures/measure_for_figures.py --project . --out tables
python figures/summarize.py
python figures/prepare_profiles.py
python figures/plot_overview.py
python figures/plot_waterfall.py --data tables/pr_profiles.csv --out figures/generated
```

The overview shows AP, AUROC, scoring time and per-drug precision and recall at ten. The waterfall shows the precision–recall profile of each target class across five 80/10/10 edge splits. The measurement script also evaluates drug and protein holdouts and test fractions of 10%, 20% and 30%. Benchmark tables and plots are generated locally.
