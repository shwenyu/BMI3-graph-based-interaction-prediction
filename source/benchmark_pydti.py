"""Compare the Group 10 scorer with four PyDTI baselines on saved edge splits.

Pass a separate checkout of stephenliu0423/PyDTI at commit
96b132d86f5f45e0520b9edbec4a8b87e31db107. Outputs include each test run and
the PyDTI parameter settings. The four models use PyDTI's CLI defaults.
Generate the input receipts with source/run.py using the default edge splits
and save them in --published-run before running this comparison.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from data import ROOT, load_dataset
from evaluation import evaluate
from run import aggregate, save_csv, timed, topk_scores
from split import candidate_masks, split_edges


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def external_models(checkout):
    expected = "96b132d86f5f45e0520b9edbec4a8b87e31db107"
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise ValueError(f"Expected PyDTI {expected}, found {actual}")
    sys.path.insert(0, str(checkout))
    import cmf
    import netlaprls
    import nrlmf
    import wnngip
    for module in (cmf, nrlmf, wnngip):
        module.xrange = range  # Python 2 compatibility for model modules.
    return {
        "NetLapRLS": (netlaprls.NetLapRLS, dict(gamma_d=10, gamma_t=10, beta_d=1e-5, beta_t=1e-5)),
        "WNN-GIP": (wnngip.WNNGIP, dict(T=.8, sigma=1., alpha=.8)),
        "NRLMF": (nrlmf.NRLMF, dict(cfix=5, K1=5, K2=5, num_factors=50,
            lambda_d=.125, lambda_t=.125, alpha=.25, beta=.125, theta=.5, max_iter=100)),
        "CMF": (cmf.CMF, dict(K=50, lambda_l=.5, lambda_d=.125, lambda_t=.125, max_iter=30)),
    }


def fit_and_score(kind, params, visible, similarities, candidates, seed):
    model = kind(**params)
    # Expose only the visible graph. Every unobserved pair has the same mask value.
    model.fix_model(np.ones(visible.shape), visible.astype(float), *similarities, seed)
    values = np.real_if_close(model.predict_scores(np.argwhere(candidates), 5))
    if np.iscomplexobj(values) or not np.isfinite(values).all():
        raise ValueError(f"{kind.__name__} produced non-real or non-finite scores")
    scores = np.zeros(visible.shape)
    scores[candidates] = values
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pydti", type=Path, required=True)
    parser.add_argument("--published-run", type=Path, default=ROOT / "output/alpha-endpoints")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", nargs="+", default=["e", "ic", "gpcr", "nr"])
    parser.add_argument("--seed", nargs="+", type=int, default=list(range(42, 52)))
    args = parser.parse_args()
    args.output = args.output.resolve()
    models = external_models(args.pydti.resolve())
    settings = {
        (r["dataset"], int(r["seed"])): dict(k=int(r["k"]), power=float(r["power"]),
            alpha=float(r["alpha"]), neighbor_rule=r["neighbor_rule"])
        for r in read_rows(args.published_run / "selected_parameters.csv")
        if r["method"] == "two-sided-topk"
    }
    published_splits = {}
    for r in read_rows(args.published_run / "splits.csv"):
        published_splits.setdefault((r["dataset"], int(r["seed"]), r["split"]), set()).add(
            (r["drug"], r["protein"]))
    prior = {(r["dataset"], int(r["seed"])): r for r in read_rows(args.published_run / "metrics.csv")
             if r["method"] == "two-sided-topk"}
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for code in args.dataset:
        data = load_dataset(ROOT / "input", code)
        similarities = [m.copy() for m in (data.drug_similarity, data.protein_similarity)]
        # Supply unit self-similarity to the external kernel/factorisation models.
        # The project loader clears it to prevent self-voting in our method.
        for matrix in similarities:
            np.fill_diagonal(matrix, 1)
        for seed in args.seed:
            train, val, test = split_edges(data.interactions, seed, .1, .1, mode="edge")
            for label, mask in (("train", train), ("validation", val), ("test", test)):
                edges = {(data.drugs[i], data.proteins[j]) for i, j in np.argwhere(mask)}
                if edges != published_splits[code, seed, label]:
                    raise ValueError(f"Split mismatch for {code}, seed {seed}, {label}")
            visible = train | val
            assert not np.any(visible & test)
            _, candidates = candidate_masks(data.interactions, val, test, mode="edge")
            local, duration = timed(lambda: topk_scores(visible, data, settings[code, seed]), 1)
            values, _ = evaluate(local, test, candidates, data.proteins, 10)
            for metric in ("ap", "auroc", "macro_top_precision", "macro_top_recall"):
                np.testing.assert_allclose(values[metric], float(prior[code, seed][metric]))
            rows.append(dict(dataset=code, seed=seed, method="Two-sided Top-k",
                             score_seconds=duration, **values))
            for name, (kind, params) in models.items():
                scores, duration = timed(
                    lambda: fit_and_score(kind, params, visible, similarities, candidates, seed), 1)
                values, _ = evaluate(scores, test, candidates, data.proteins, 10)
                rows.append(dict(dataset=code, seed=seed, method=name,
                                 score_seconds=duration, **values))
            save_csv(args.output / "metrics.csv", rows)
            print(f"{code} seed {seed}: complete", flush=True)
    save_csv(args.output / "summary.csv", aggregate(rows))
    (args.output / "pydti_defaults.json").write_text(json.dumps(
        {name: params for name, (_, params) in models.items()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
