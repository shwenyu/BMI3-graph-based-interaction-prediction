# Scope and verification boundaries

The implementation covers the core computational workflow and group comparison plan, but does not claim that every proposal detail or scientific deliverable is complete.

| Item | Current status |
| --- | --- |
| Four datasets, labelled inputs, orientation, ID alignment and edge-list checks | Implemented and exercised |
| Random, drug-wise and protein-wise holdouts; multiple fractions and five seeds | Default benchmark completed: 100 splits, 800 final evaluations |
| Random, visible target degree, drug-only, protein-only and fixed fusion | Implemented and benchmarked |
| Top-k, power weighting and availability-aware fusion | Implemented and benchmarked as separate comparisons |
| AP, AUROC, top-N precision/recall, PR/ROC data and repeated-seed summaries | Implemented and tested |
| Runtime and memory | Stage timings and scoring traced allocations recorded; memory is not process RSS |
| Loop/vectorized equivalence and timing | Tested; repeated same-rule comparisons for all four datasets are saved in efficiency_comparison |
| Full-network and top-k RWR | Implemented; saved checks cover NR and three holdout modes, not a full four-dataset extension benchmark |
| Separate drug and protein neighbour counts | Implemented in voting and RWR; CLI top-k families expose per-side overrides |
| Joint tuning of top-k, q and adaptive fusion | Available in the voting function, but not searched jointly by the CLI experiment families |
| RWR within-type multipliers | Configurable; fixed at 1 in the saved experiments rather than tuned |
| Per-pair component scores and availability flags | Exported for applicable voting methods, including fallback and visible degrees |
| Cold-start subgroup reporting | Four pair subgroups and per-drug flags are exported with their conditional ranking scope |
| Sparse computational optimization | Not implemented: top-k weights are stored and multiplied densely |
| Biological case interpretation and literature validation | Outside the completed coding evidence; candidate IDs alone are not biological validation |

The default split protocol follows the proposal's remaining-positive validation fraction and uses the training graph for final scoring. Validation restoration is an explicit alternative. This differs from an exact 8:1:1 split in the group note and is documented rather than treated as the same rule.

Macro top-N metrics include drugs with hidden positives; coverage counts and all per-drug rows make that convention explicit. Entity holdouts retain external chemical/sequence similarities, so this is a side-information benchmark rather than strict unseen-node inductive evaluation.

Hand calculations, analytical RWR references, real-data runs, saved-array metric recomputation and dynamic leakage checks support correctness of the implemented protocol. They do not constitute an exhaustive proof for every input, nor do they establish completion of biological interpretation, presentation or written reports.

The improved source was verified on all four datasets at a fixed random-edge condition. All 32 method/dataset score matrices and ranking metrics match the earlier corresponding verification. Explanations, subgroup exports and validation caching add functionality without changing that default scoring protocol. The earlier 100-condition benchmark remains historical evidence of its recorded source version.
