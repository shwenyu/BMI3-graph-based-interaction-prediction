"""Run reproducible drug-target edge-recovery experiments from labelled TXT inputs."""
import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path
import time
import tracemalloc
import warnings
from uuid import uuid4

import numpy as np

from data import load_dataset
from split import make_split
from evaluation import evaluate, evaluate_subgroups, ranking_metrics
from scoring import (drug_only, protein_only, voting_components, fuse_components,
                     prepare_weights, random_scores, target_degree)
from rwr import random_walk_scores
from summarize_results import GROUP_FIELDS, MEASURES, read_csv, summarize, write_csv


PERSONAL_ROOT = Path(__file__).resolve().parents[1]
METHODS = ("random", "target-degree", "drug-only", "protein-only", "two-sided",
           "two-sided-topk", "two-sided-power", "adaptive", "rwr", "rwr-topk")


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    default=json_value, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, default=json_value).encode()
    return hashlib.sha256(raw).hexdigest()


def candidate_parameters(method, config):
    if method in ("random", "target-degree", "drug-only", "protein-only"):
        return [{}]
    uses_top_k = method in ("two-sided-topk", "rwr-topk")
    neighbors = config["top_k_grid"] if uses_top_k else [None]
    side_options = {}
    if uses_top_k:
        side_options = {name: config[name] for name in ("k_drug", "k_protein")
                        if config.get(name) is not None}
        if len(side_options) == 2:
            neighbors = [None]
    if method.startswith("rwr"):
        return [dict(restart=r, top_k=k, **side_options)
                for r, k in itertools.product(config["restart_grid"], neighbors)]
    powers = config["q_grid"] if method == "two-sided-power" else [1.0]
    return [dict(alpha=a, top_k=k, q=q, adaptive=method == "adaptive", **side_options)
            for a, k, q in itertools.product(config["alpha_grid"], neighbors, powers)]


class ValidationVotingCache:
    """Reuse weight-identical components within one fixed training graph."""

    def __init__(self, visible, data):
        self.visible = np.asarray(visible).copy()
        self.data = data
        self.entries = {}
        self.hits = 0
        self.misses = 0

    def get(self, visible, data, parameters, implementation):
        if data is not self.data or not np.array_equal(visible, self.visible):
            raise ValueError("Validation cache cannot be reused with another graph or dataset")
        key = tuple(parameters.get(name, default) for name, default in
                    (("top_k", None), ("q", 1.0), ("k_drug", None), ("k_protein", None))) + (implementation,)
        if key not in self.entries:
            self.entries[key] = voting_components(
                visible, data.drug_similarity, data.protein_similarity, data.drugs, data.proteins,
                top_k=key[0], q=key[1], k_drug=key[2], k_protein=key[3], implementation=implementation)
            self.misses += 1
        else:
            self.hits += 1
        return self.entries[key]


def compute_scores(method, visible, data, parameters, config, seed):
    implementation = config["implementation"]
    if method == "random":
        return random_scores(visible.shape, seed + 1), {}
    if method == "target-degree":
        return target_degree(visible), {}
    if method == "drug-only":
        scores = drug_only(visible, data.drug_similarity, ids=data.drugs, implementation=implementation)
        info = {}
        if config.get("_include_components"):
            weights = prepare_weights(data.drug_similarity, data.drugs)
            available = (weights.sum(axis=1) > 0)[:, None] & (np.asarray(visible).sum(axis=0) > 0)[None, :]
            info["_components"] = dict(drug_scores=scores, drug_available=available)
        return scores, info
    if method == "protein-only":
        scores = protein_only(visible, data.protein_similarity, ids=data.proteins, implementation=implementation)
        info = {}
        if config.get("_include_components"):
            weights = prepare_weights(data.protein_similarity, data.proteins)
            available = (np.asarray(visible).sum(axis=1) > 0)[:, None] & (weights.sum(axis=1) > 0)[None, :]
            info["_components"] = dict(protein_scores=scores, protein_available=available)
        return scores, info
    if method.startswith("rwr"):
        scores, info = random_walk_scores(
            visible, data.drug_similarity, data.protein_similarity, data.drugs, data.proteins,
            **parameters, tolerance=config["rwr_tolerance"],
            max_iterations=config["rwr_max_iterations"],
            eta_drug=config["eta_drug"], eta_protein=config["eta_protein"])
        if not info.get("converged", True):
            warnings.warn(f"{method}: RWR did not converge; inspect method_info.json", RuntimeWarning)
        return scores, info
    cache = config.get("_validation_cache")
    if cache is not None:
        components = cache.get(visible, data, parameters, implementation)
    else:
        options = {name: parameters[name] for name in ("top_k", "q", "k_drug", "k_protein") if name in parameters}
        components = voting_components(visible, data.drug_similarity, data.protein_similarity,
                                       data.drugs, data.proteins, **options, implementation=implementation)
    scores, info = fuse_components(components, alpha=parameters.get("alpha", .5),
                                  adaptive=parameters.get("adaptive", False))
    if config.get("_include_components"):
        info["_components"] = components
    return scores, info


def measured_score(*args):
    # This measures allocations traced during scoring, not process RSS or the
    # already-loaded input arrays. Timings include tracing overhead.
    tracemalloc.start()
    start = time.perf_counter()
    try:
        scores, info = compute_scores(*args)
        seconds = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return np.asarray(scores, dtype=float), info, seconds, peak / (1024 ** 2)


def top_candidates(scores, candidates, data, method, top_n, visible, components=None, adaptive=False):
    rows = []
    components = components or {}
    drug_degree = np.asarray(visible).sum(axis=1)
    protein_degree = np.asarray(visible).sum(axis=0)
    for i in range(len(data.drugs)):
        eligible = np.flatnonzero(candidates[i])
        ranked = sorted(eligible, key=lambda j: (-float(scores[i, j]), data.proteins[j]))[:top_n]
        for rank, j in enumerate(ranked, 1):
            da = bool(components["drug_available"][i, j]) if "drug_available" in components else None
            pa = bool(components["protein_available"][i, j]) if "protein_available" in components else None
            evidence = "both" if da and pa else "drug-only" if da else "protein-only" if pa else "none"
            if da is None and pa is None:
                evidence = "not-applicable"
            rows.append(dict(method=method, drug=data.drugs[i], protein=data.proteins[j], rank=rank,
                score=float(scores[i, j]),
                drug_score=float(components["drug_scores"][i, j]) if "drug_scores" in components else None,
                protein_score=float(components["protein_scores"][i, j]) if "protein_scores" in components else None,
                drug_evidence_available=da, protein_evidence_available=pa, evidence_status=evidence,
                adaptive_fallback=bool(adaptive and da != pa),
                visible_drug_degree=int(drug_degree[i]), visible_protein_degree=int(protein_degree[j]),
                cold_start_drug=bool(drug_degree[i] == 0), cold_start_protein=bool(protein_degree[j] == 0)))
    return rows


def run_condition(data, mode, fraction, seed, config, directory, identifiers):
    directory.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    split = make_split(data.interactions, mode=mode, test_fraction=fraction,
                       validation_fraction=config["validation_fraction"], seed=seed)
    split_seconds = time.perf_counter() - start
    np.savez_compressed(directory / "split.npz", train=split.train, validation=split.validation,
                        test=split.test, validation_candidates=split.validation_candidates,
                        test_candidates=split.test_candidates, drugs=np.asarray(data.drugs),
                        proteins=np.asarray(data.proteins))
    save_json(directory / "split_details.json", split.details)
    visible = split.train | split.validation if config["restore_validation"] else split.train
    tuning_rows, all_metrics, per_drug, candidates_rows = [], [], [], []
    score_arrays, curve_arrays, method_info, subgroup_rows = {}, {}, {}, []
    cache = ValidationVotingCache(split.train, data)
    validation_config = dict(config, _validation_cache=cache)
    final_config = dict(config, _include_components=True)
    for method in config["methods"]:
        begin = time.perf_counter()
        trials = candidate_parameters(method, config)
        best, best_ap = None, -np.inf
        if len(trials) == 1:
            best = trials[0]
        else:
            labels = split.validation[split.validation_candidates]
            for index, parameters in enumerate(trials):
                validation_scores, info = compute_scores(method, split.train, data, parameters, validation_config, seed)
                ap = ranking_metrics(labels, validation_scores[split.validation_candidates])["ap"]
                if ap is None:
                    raise ValueError("Validation AP is undefined; cannot choose hyperparameters")
                tuning_rows.append(dict(method=method, trial=index, parameters=json.dumps(parameters, sort_keys=True),
                                        validation_ap=ap, converged=info.get("converged", True)))
                # Exact ties prefer the first declared setting, never test labels.
                if info.get("converged", True) and ap > best_ap:
                    best, best_ap = parameters, ap
        if best is None:
            raise RuntimeError(f"No converged validation setting for {method}")
        tuning_seconds = time.perf_counter() - begin
        scores, info, score_seconds, peak = measured_score(method, visible, data, best, final_config, seed)
        components = info.pop("_components", None)
        if not info.get("converged", True):
            save_json(directory / "nonconvergence.json", dict(method=method, parameters=best, scoring=info))
            raise RuntimeError(f"Final {method} scoring did not converge; increase the iteration limit")
        begin = time.perf_counter()
        metrics, details, curves = evaluate(scores, split.test, split.test_candidates,
                                           data.proteins, top_n=config["top_n"], visible=visible)
        evaluation_seconds = time.perf_counter() - begin
        row = dict(dataset=data.audit["dataset"], mode=mode, test_fraction=fraction,
                   validation_fraction=config["validation_fraction"], restore_validation=config["restore_validation"],
                   method=method, seed=seed,
                   implementation=config["implementation"], **identifiers,
                   parameters=json.dumps(best, sort_keys=True), tuning_seconds=tuning_seconds,
                   score_seconds=score_seconds, evaluation_seconds=evaluation_seconds,
                   score_peak_traced_mib=peak, split_seconds=split_seconds, **metrics)
        all_metrics.append(row)
        group_metadata = {key: row[key] for key in (*GROUP_FIELDS, "seed")}
        group_start = time.perf_counter()
        for group in evaluate_subgroups(scores, split.test, split.test_candidates, data.proteins,
                                        visible, top_n=config["top_n"]):
            subgroup_rows.append(dict(group_metadata, **group, ranking_scope="within_subgroup_candidates"))
        row["subgroup_evaluation_seconds"] = time.perf_counter() - group_start
        for detail in details:
            per_drug.append(dict(method=method, drug=data.drugs[detail["drug_index"]], **detail))
        candidates_rows.extend(top_candidates(scores, split.test_candidates, data, method, config["top_n"],
                                             visible, components, adaptive=best.get("adaptive", False)))
        score_arrays[method] = scores
        for name, values in curves.items():
            curve_arrays[f"{method}__{name}"] = values
        method_info[method] = dict(parameters=best, scoring=info)
        print(f"  {method}: AP={metrics['ap']} AUROC={metrics['auroc']} score={score_seconds:.4f}s", flush=True)
    if tuning_rows:
        write_csv(directory / "validation.csv", tuning_rows)
    write_csv(directory / "metrics.csv", all_metrics)
    write_csv(directory / "per_drug.csv", per_drug)
    write_csv(directory / "top_candidates.csv", candidates_rows)
    write_csv(directory / "subgroup_metrics.csv", subgroup_rows)
    save_json(directory / "validation_cache.json", dict(hits=cache.hits, misses=cache.misses,
                                                       component_settings=len(cache.entries)))
    np.savez_compressed(directory / "scores.npz", **score_arrays)
    np.savez_compressed(directory / "curves.npz", **curve_arrays)
    save_json(directory / "method_info.json", method_info)
    return all_metrics


def validate_config(config):
    for name in ("k_drug", "k_protein"):
        value = config.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError(f"{name} must be a positive integer or null")
    for name in ("datasets", "seeds", "modes", "methods", "alpha_grid", "top_k_grid", "q_grid", "restart_grid"):
        values = config[name]
        if not isinstance(values, list) or not values or len({str(v) for v in values}) != len(values):
            raise ValueError(f"{name} must be a nonempty list without duplicates")
    if not set(config["methods"]).issubset(METHODS):
        raise ValueError(f"Supported methods: {METHODS}")
    if not set(config["modes"]).issubset({"random", "drug", "protein"}):
        raise ValueError("Modes must be random, drug, protein")
    if not all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s < 2**32 - 1 for s in config["seeds"]):
        raise ValueError("Seeds must be nonnegative 32-bit integers")
    if not all(isinstance(d, str) and d and Path(d).name == d and d not in (".", "..") for d in config["datasets"]):
        raise ValueError("Dataset codes must be filename prefixes, not paths")
    if not isinstance(config["restore_validation"], bool):
        raise ValueError("restore_validation must be true or false")
    if not isinstance(config["top_n"], int) or isinstance(config["top_n"], bool) or config["top_n"] < 1:
        raise ValueError("top_n must be a positive integer")
    if config["implementation"] not in ("loop", "vectorized"):
        raise ValueError("implementation must be loop or vectorized")
    if not 0 < config["validation_fraction"] < 1:
        raise ValueError("validation_fraction must lie strictly between zero and one")
    for mode in config["modes"]:
        values = config["test_fractions"][mode]
        if not values or len(set(values)) != len(values) or not all(0 < v < 1 for v in values):
            raise ValueError(f"Invalid test fractions for {mode}")
    if not all(0 <= a <= 1 for a in config["alpha_grid"]):
        raise ValueError("alpha_grid must be in [0, 1]")
    if not all(isinstance(k, int) and not isinstance(k, bool) and k > 0 for k in config["top_k_grid"]):
        raise ValueError("top_k_grid must contain positive integers")
    if not all(np.isfinite(q) and q > 0 for q in config["q_grid"]):
        raise ValueError("q_grid must be positive and finite")
    if not all(0 < r < 1 for r in config["restart_grid"]):
        raise ValueError("restart_grid must lie in (0, 1)")
    if not np.isfinite(config["rwr_tolerance"]) or config["rwr_tolerance"] <= 0:
        raise ValueError("rwr_tolerance must be positive and finite")
    if not isinstance(config["rwr_max_iterations"], int) or config["rwr_max_iterations"] < 1:
        raise ValueError("rwr_max_iterations must be a positive integer")
    if not all(np.isfinite(config[k]) and config[k] > 0 for k in ("eta_drug", "eta_protein")):
        raise ValueError("RWR edge weights must be positive and finite")


def environment():
    import importlib.metadata
    return dict(python=platform.python_version(),
                numpy=np.__version__, matplotlib=next((d.version for d in importlib.metadata.distributions()
                    if d.metadata["Name"].lower() == "matplotlib"), None),
                metadata_policy="Only dependency versions and measurement definitions are recorded; host identity, local paths and calendar timestamps are omitted.",
                memory_scope="peak tracemalloc allocations during final scoring, excludes loaded inputs; not RSS",
                timing_scope="wall seconds; scoring includes tracemalloc overhead; tuning excludes final scoring")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PERSONAL_ROOT / "configs/experiments.json")
    parser.add_argument("--input", type=Path, default=PERSONAL_ROOT / "input")
    parser.add_argument("--output", type=Path, help="New output directory; existing directories are rejected")
    parser.add_argument("--benchmark", action="store_true", help="Run all conditions declared in the configuration")
    parser.add_argument("--inspect", action="store_true", help="Inspect data only, without creating output files")
    parser.add_argument("--dataset", help="One dataset prefix; default for a single run: nr")
    parser.add_argument("--seed", type=int, help="One seed; default for a single run: 42")
    parser.add_argument("--mode", choices=("random", "drug", "protein"))
    parser.add_argument("--test-fraction", type=float)
    parser.add_argument("--validation-fraction", type=float)
    parser.add_argument("--top-n", type=int)
    parser.add_argument("--k-drug", type=int, help="Override drug neighbours in top-k method families")
    parser.add_argument("--k-protein", type=int, help="Override protein neighbours in top-k method families")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--implementation", choices=("loop", "vectorized"))
    parser.add_argument("--restore-validation", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dataset is not None:
        config["datasets"] = [args.dataset]
    elif not args.benchmark:
        config["datasets"] = ["nr"]
    if args.seed is not None:
        config["seeds"] = [args.seed]
    elif not args.benchmark:
        config["seeds"] = [42]
    if args.mode is not None:
        config["modes"] = [args.mode]
    elif not args.benchmark:
        config["modes"] = ["random"]
    if args.test_fraction is not None:
        config["test_fractions"] = {mode: [args.test_fraction] for mode in config["modes"]}
    elif not args.benchmark:
        config["test_fractions"] = {mode: [0.1 if mode == "random" else 0.2] for mode in config["modes"]}
    for field in ("validation_fraction", "top_n", "methods", "implementation", "restore_validation", "k_drug", "k_protein"):
        value = getattr(args, field)
        if value is not None:
            config[field] = value
    validate_config(config)
    loaded, audits, manifests, load_times = {}, {}, {}, {}
    for code in config["datasets"]:
        start = time.perf_counter()
        data = load_dataset(args.input.resolve(), code)
        loaded[code] = data
        load_times[code] = time.perf_counter() - start
        audits[code], manifests[code] = data.audit, data.manifest
    if args.inspect:
        print(json.dumps(audits, indent=2, ensure_ascii=False, default=json_value))
        return
    run_id = "run_" + uuid4().hex[:12]
    output = (args.output or PERSONAL_ROOT / "output" / run_id).resolve()
    output.mkdir(parents=True, exist_ok=False)
    code_manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(Path(__file__).parent.glob("*.py"))}
    # Exclude seed lists and input/output locations so independently run seeds
    # can be aggregated, while retaining every scoring and evaluation rule.
    protocol = {key: config[key] for key in ("validation_fraction", "restore_validation", "top_n", "implementation",
        "alpha_grid", "top_k_grid", "q_grid", "restart_grid", "rwr_tolerance", "rwr_max_iterations", "eta_drug", "eta_protein")}
    protocol.update(k_drug=config.get("k_drug"), k_protein=config.get("k_protein"),
                    method_order=config["methods"], validation_cache_policy="shared within one training condition")
    save_json(output / "config.json", dict(config, input="see input_manifest.json", output="current run directory",
              protocol=protocol, source_files=code_manifest, input_load_seconds=load_times))
    save_json(output / "environment.json", environment())
    save_json(output / "input_manifest.json", manifests)
    save_json(output / "data_audit.json", audits)
    metrics, subgroup_metrics = [], []
    try:
        for code, data in loaded.items():
            content_manifest = [{key: entry[key] for key in ("file", "bytes", "sha256")}
                                for entry in data.manifest]
            identifiers = dict(protocol_hash=fingerprint(protocol), input_digest=fingerprint(content_manifest),
                               code_digest=fingerprint(code_manifest))
            for mode in config["modes"]:
                for fraction in config["test_fractions"][mode]:
                    for seed in config["seeds"]:
                        print(f"{code} / {mode} / test={fraction} / seed={seed}", flush=True)
                        directory = output / code / mode / f"test_{fraction!r}" / f"seed_{seed}"
                        metrics.extend(run_condition(data, mode, fraction, seed, config, directory, identifiers))
                        subgroup_metrics.extend(read_csv(directory / "subgroup_metrics.csv"))
                        write_csv(output / "metrics.csv", metrics)
                        write_csv(output / "subgroup_metrics.csv", subgroup_metrics)
        write_csv(output / "summary.csv", summarize(metrics))
        write_csv(output / "subgroup_summary.csv", summarize(subgroup_metrics,
                  extra_group_fields=("subgroup",), measures=MEASURES[:4]))
        save_json(output / "status.json", dict(status="complete", conditions=len(metrics) // len(config["methods"]),
                                               evaluations=len(metrics)))
    except Exception as exc:
        save_json(output / "status.json", dict(status="failed", error=str(exc), completed_evaluations=len(metrics)))
        raise
    print("Results saved successfully.", flush=True)


if __name__ == "__main__":
    main()
