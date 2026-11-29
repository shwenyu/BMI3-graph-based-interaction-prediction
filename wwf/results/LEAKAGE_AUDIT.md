# Model-data leakage checks

The current pipeline passed static and dynamic checks for held-out interaction-label leakage.

- Train, validation and test positives are disjoint and reconstruct the original known graph.
- Validation candidates exclude training and test positives. Test candidates exclude training and validation positives.
- Drug-wise and protein-wise holdouts remove all interactions of selected entities from the training graph.
- Every validation scoring call receives only the training graph. Optional restoration of validation edges occurs only after parameter selection; test edges remain hidden.
- Hyperparameters are selected using validation AP. Independent raw matrix products and a threshold-based AP calculation reproduce the selected fusion weight.
- All ten scoring methods execute with access to the complete interaction-label matrix explicitly forbidden.
- Changing only the evaluator's test-answer key leaves selected parameters, complete validation records and all score matrices unchanged.
- Target degrees, evidence-availability rules and RWR graph edges are computed only from the supplied visible graph.
- Similarity preprocessing uses the provided chemical and sequence matrices, not interactions-derived similarities. Tie rules use identifiers, not labels.

External similarities for held-out drugs or proteins remain available by design. This is a declared side-information protocol, not a claim of strict inductive prediction for completely unseen nodes. Manual selection of methods, grids, seeds or cases after inspecting test outcomes could introduce test-selection bias outside these checks.

Tests are implemented in `tests/test_leakage.py`, `tests/test_leakage_independence.py` and the existing masking/workflow tests. The test log records observed verification results rather than a guarantee that every possible future change is leakage-free.
