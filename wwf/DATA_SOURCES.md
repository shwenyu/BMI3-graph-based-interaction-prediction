# Input data provenance

The 16 files in `input/` are the gold-standard interaction lists, adjacency matrices, compound structure similarities, and protein sequence similarities from the supplement to:

Yamanishi Y., Araki M., Gutteridge A., Honda W., Kanehisa M. (2008). Prediction of drug-target interaction networks from the integration of chemical and genomic spaces. Bioinformatics 24(13), i232-i240. https://doi.org/10.1093/bioinformatics/btn162

Original source: http://web.kuicr.kyoto-u.ac.jp/supp/yoshi/drugtarget/

Each dataset prefix (`e`, `ic`, `gpcr`, `nr`) has four files:

- `bind_orfhsa_drug_PREFIX.txt`: known protein/drug interaction pairs.
- `PREFIX_admat_dgc.txt`: the same recorded interactions as a binary matrix.
- `PREFIX_simmat_dc.txt`: compound structure similarity using SIMCOMP.
- `PREFIX_simmat_dg.txt`: normalized Smith-Waterman protein sequence similarity.

`input/INPUT_MANIFEST.json` records each filename, original URL, byte count, and SHA-256 digest. The bytes of all 16 inputs were compared with the original URL files and matched. The standalone copy preserves those bytes; no new download or transformation was performed during packaging.

This is a fixed historical benchmark, not a current comprehensive interaction database. Unrecorded pairs are not verified negatives. Paper-predicted interaction lists are not used as ground-truth labels and are not included in this package.

Source attribution does not establish a new redistribution license; the original provider's terms remain applicable.
