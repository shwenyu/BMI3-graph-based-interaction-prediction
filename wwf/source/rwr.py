"""Random walk with restart on the visible DTI and within-type similarity graph."""
from numbers import Integral

import numpy as np

from scoring import _visible_matrix, prepare_weights


def random_walk_scores(visible, sd, sp, drug_ids, protein_ids, top_k=None, q=1.0,
                       restart=0.5, eta_drug=1.0, eta_protein=1.0,
                       tolerance=1e-8, max_iterations=1000,
                       k_drug=None, k_protein=None):
    """Return protein visit probabilities for restart walks from each drug.

    Explicit k_drug/k_protein override shared top_k; None uses that fallback.
    Within-type similarities use top-k union symmetrisation: retain a weighted
    undirected edge if either endpoint selects the other. All visible DTI edges
    remain. Isolated nodes receive self-loops. Matrix rows hold one query's
    probability distribution, so the update is ``P_next=(1-r)*P*T+r*E``.

    Block products avoid building the full heterogeneous adjacency/transition
    matrix. Returned scores are not rescaled or fused with voting. Convergence
    is the maximum, across query drugs, L1 change of the full probability vector.
    """
    graph = _visible_matrix(visible)
    for name, value in (("restart", restart), ("eta_drug", eta_drug),
                        ("eta_protein", eta_protein), ("tolerance", tolerance)):
        if not np.isscalar(value) or not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not 0 < restart < 1:
        raise ValueError("restart must be strictly between zero and one")
    if eta_drug <= 0 or eta_protein <= 0 or tolerance <= 0:
        raise ValueError("eta_drug, eta_protein and tolerance must be positive")
    if not isinstance(max_iterations, Integral) or isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    nd, np_ = graph.shape
    kd = top_k if k_drug is None else k_drug
    kp = top_k if k_protein is None else k_protein
    wd = prepare_weights(sd, drug_ids, top_k=kd, q=q)
    wp = prepare_weights(sp, protein_ids, top_k=kp, q=q)
    if wd.shape != (nd, nd) or wp.shape != (np_, np_):
        raise ValueError("Similarity dimensions do not match visible interactions")
    # Input matrices are expected to have been symmetrised during loading.
    # Averaging also defines full-network edge weights for standalone callers;
    # use the union mask so one-sided top-k selection retains its edge weight.
    raw_d = prepare_weights(sd, drug_ids, top_k=None, q=q)
    raw_p = prepare_weights(sp, protein_ids, top_k=None, q=q)
    wd = ((raw_d + raw_d.T) / 2.0) * ((wd > 0) | (wd.T > 0)) * float(eta_drug)
    wp = ((raw_p + raw_p.T) / 2.0) * ((wp > 0) | (wp.T > 0)) * float(eta_protein)
    degree_d = wd.sum(axis=1) + graph.sum(axis=1)
    degree_p = wp.sum(axis=1) + graph.sum(axis=0)
    isolated_d, isolated_p = degree_d == 0, degree_p == 0
    degree_d = np.where(isolated_d, 1.0, degree_d)
    degree_p = np.where(isolated_p, 1.0, degree_p)
    if not np.isfinite(degree_d).all() or not np.isfinite(degree_p).all():
        raise ValueError("Heterogeneous edge weights overflow")
    # Add isolated self-loops to the within-type blocks before normalisation.
    wd[np.diag_indices(nd)] += isolated_d
    wp[np.diag_indices(np_)] += isolated_p
    start = np.eye(nd)
    pd, pp = start.copy(), np.zeros((nd, np_))
    residual = float("inf")
    converged = False
    for iteration in range(1, int(max_iterations) + 1):
        outgoing_d, outgoing_p = pd / degree_d, pp / degree_p
        next_d = (1.0 - restart) * (outgoing_d @ wd + outgoing_p @ graph.T) + restart * start
        next_p = (1.0 - restart) * (outgoing_d @ graph + outgoing_p @ wp)
        residual = float(np.max(np.abs(next_d - pd).sum(axis=1) + np.abs(next_p - pp).sum(axis=1)))
        pd, pp = next_d, next_p
        if residual < tolerance:
            converged = True
            break
    masses = pd.sum(axis=1) + pp.sum(axis=1)
    if not np.isfinite(pp).all() or not np.isfinite(pd).all():
        raise ValueError("Random walk produced nonfinite probabilities")
    info = {
        "converged": bool(converged),
        "iterations": int(iteration),
        "max_l1_residual": residual,
        "max_mass_error": float(np.max(np.abs(masses - 1.0))),
        "min_probability": float(min(pd.min(), pp.min())),
        "restart": float(restart),
        "tolerance": float(tolerance),
        "max_iterations": int(max_iterations),
        "top_k": None if top_k is None else int(top_k),
        "k_drug": None if kd is None else int(kd),
        "k_protein": None if kp is None else int(kp),
        "q": float(q),
        "eta_drug": float(eta_drug),
        "eta_protein": float(eta_protein),
        "isolated_drugs": int(isolated_d.sum()),
        "isolated_proteins": int(isolated_p.sum()),
        "similarity_union_edges_drug": int(np.count_nonzero(np.triu(wd, 1))),
        "similarity_union_edges_protein": int(np.count_nonzero(np.triu(wp, 1))),
    }
    return pp, info
