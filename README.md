# Drug–Target Interaction Prediction

`dti_prediction.py` uses known drug–target interactions, drug structure
similarity, and protein sequence similarity to rank candidate interactions.
The benchmark compares two-sided voting with random ranking, target degree,
drug-only voting, and protein-only voting.

## Quick start

Open a terminal in the directory containing `dti_prediction.py`. Use Python
3.10 or later with NumPy.

```powershell
python -m pip install numpy
python dti_prediction.py --demo
```

The demo runs a synthetic dataset through the full pipeline. Expect a CSV header
and five result rows, ending with `two_sided`.

## Run a real-data test

Each run takes three whitespace-delimited matrices from the same target
family. Files have column IDs in the header and a row ID at the start of
each numeric row. Corresponding IDs must match across matrices. The
interaction matrix uses `1` for recorded interactions and `0` for
unrecorded pairs. The program aligns matrices by ID and handles the
protein-by-drug orientation of the original interaction matrices.

The example uses the nuclear receptor data in `data/yamanishi2008/`.
If the data directory is missing, download the adjacency matrix
(`nr_admat_dgc.txt`), compound structure similarity matrix
(`nr_simmat_dc.txt`), and protein sequence similarity matrix
(`nr_simmat_dg.txt`) from items 2–4 under **Gold standard datasets used in
this study**. [Yamanishi et al. data supplement](http://web.kuicr.kyoto-u.ac.jp/supp/yoshi/drugtarget/)

```powershell
python dti_prediction.py --interactions data/yamanishi2008/nr_admat_dgc.txt --drug-sim data/yamanishi2008/nr_simmat_dc.txt --protein-sim data/yamanishi2008/nr_simmat_dg.txt
```

Use the same three filename patterns with `e` for enzymes, `ic` for ion
channels, or `gpcr` for GPCRs. To save the benchmark table, append
`> nr_results.csv` to the command. To export the two-sided method's top
ten test candidates per drug with scores and hit labels, append
`--rankings nr_top10.csv` using a new output filename.

## How scoring and benchmarking work

1. **Hide recorded interactions.** By default, a random split with seed
   `42` reserves about 10% of known edges for validation and 10% for testing.
   The remaining edges form the graph visible to the scoring methods.
2. **Score from both sides.** Drug-side voting looks for similar drugs with a
   visible interaction with the candidate target. Protein-side voting looks
   for similar proteins that interact with the query drug. Each side uses
   normalized similarity weights. Fusion uses the validation set to select
   the drug-side weight by average precision. If only one side has evidence,
   its score is used.
3. **Compare on the same test candidates.** Each method ranks the hidden test
   positives alongside originally unrecorded pairs in the evaluation domain.
   Unrecorded pairs serve as negative labels for metric calculation, with their
   actual interaction status unknown.

| Output column | Meaning |
| --- | --- |
| `AP`, `AUROC` | Ranking performance across the pooled test candidates. |
| `precision_at_10` | Mean fraction of the top candidates that are hidden test positives. |
| `recall_at_10` | Mean fraction of each drug's hidden test positives recovered in the top ten. |
| `scoring_ms` | Time spent computing scores, in milliseconds. |

The top-ten metrics average over drugs with at least one hidden test positive.
With the default nuclear receptor run, expect **72 visible edges, 9 validation
edges, and 9 test edges**. The two-sided method should report AP of about
**0.0523** and Recall@10 of **0.875**. Timing varies by machine.

To run a broader benchmark, append
`--modes edge drug protein --fractions 0.1 0.2 0.3 --seeds 42 43 44`
to the real-data command. The modes hold out individual edges, all edges for
selected drugs, or all edges for selected proteins. In drug and protein mode,
the fractions apply to the selected type of entity. Use `--neighbors 10` to
limit voting to the most similar neighbors on each side.

```powershell
python dti_prediction.py --help
```
