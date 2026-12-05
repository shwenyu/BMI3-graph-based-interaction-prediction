"""Compare numerically equivalent loop and vectorized voting implementations.

Timing covers complete scoring, including neighbour-weight preparation and
normalization, but excludes data loading, graph splitting, numerical checks and
file writing. Allocation tracing is disabled for these timing measurements.
"""
import argparse
import csv
import hashlib
import json
from numbers import Integral
from pathlib import Path
import statistics
import time
import tracemalloc
import uuid

import numpy as np

from data import load_dataset
from scoring import score_voting
from split import make_split


ROOT = Path(__file__).resolve().parents[1]
RTOL = 1e-10
ATOL = 1e-12
IMPLEMENTATIONS = ("loop", "vectorized")


def _checked_scores(result, shape):
    scores = np.asarray(result[0], dtype=float)
    if scores.shape != shape or not np.isfinite(scores).all():
        raise RuntimeError("Scoring returned an invalid score matrix")
    return scores


def compare_implementations(visible, data, alpha=.5, top_k=None, q=1.0,
                            adaptive=False, repeats=5, k_drug=None, k_protein=None):
    """Verify equal scores, warm up both paths and alternate timed-run order.

    Both implementations receive exactly the same visible graph, identifiers,
    similarity matrices and scoring parameters. No hidden labels or evaluation
    metrics are used. Speedup is loop median / vectorized median; it is a measured
    ratio and may be below one. Standard deviations use ddof=1 when available.
    """
    if isinstance(repeats, (bool, np.bool_)) or not isinstance(repeats, Integral) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if tracemalloc.is_tracing():
        raise RuntimeError("Stop tracemalloc before running an untraced timing comparison")
    graph = np.asarray(visible)
    if graph.ndim != 2 or not graph.size:
        raise ValueError("visible must be a nonempty two-dimensional graph")
    parameters = dict(alpha=alpha, top_k=top_k, q=q, adaptive=adaptive,
                      k_drug=k_drug, k_protein=k_protein)

    def score(implementation):
        return score_voting(graph, data.drug_similarity, data.protein_similarity,
                            data.drugs, data.proteins, **parameters,
                            implementation=implementation)

    # Warm up both paths; equivalence is established before recording durations.
    reference = _checked_scores(score("loop"), graph.shape)
    vectorized = _checked_scores(score("vectorized"), graph.shape)
    max_difference = float(np.max(np.abs(reference - vectorized)))
    if not np.allclose(reference, vectorized, rtol=RTOL, atol=ATOL):
        raise RuntimeError(f"Scoring implementations disagree: maximum absolute difference {max_difference}")
    timings = {name: [] for name in IMPLEMENTATIONS}
    repetitions = []
    for repetition in range(int(repeats)):
        order = IMPLEMENTATIONS if repetition % 2 == 0 else IMPLEMENTATIONS[::-1]
        for position, implementation in enumerate(order, 1):
            started = time.perf_counter()
            result = score(implementation)
            elapsed = time.perf_counter() - started
            scores = _checked_scores(result, graph.shape)
            difference = float(np.max(np.abs(reference - scores)))
            max_difference = max(max_difference, difference)
            if not np.allclose(reference, scores, rtol=RTOL, atol=ATOL):
                raise RuntimeError(f"Timed {implementation} result disagrees with the verified reference")
            if not np.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("The timing clock did not produce a positive finite duration")
            timings[implementation].append(elapsed)
            repetitions.append(dict(dataset=data.audit.get("dataset", "custom"),
                                    implementation=implementation, repetition=repetition + 1,
                                    order_in_repetition=position, elapsed_seconds=elapsed))
    medians = {name: statistics.median(values) for name, values in timings.items()}
    speedup = medians["loop"] / medians["vectorized"]
    shared = dict(dataset=data.audit.get("dataset", "custom"), drugs=graph.shape[0],
                  proteins=graph.shape[1], visible_edges=int(np.count_nonzero(graph)),
                  repeats=int(repeats), alpha=float(alpha), q=float(q), adaptive=bool(adaptive),
                  top_k=top_k, k_drug=k_drug, k_protein=k_protein,
                  max_abs_score_difference=max_difference, verified_allclose=True,
                  allclose_rtol=RTOL, allclose_atol=ATOL,
                  speedup_loop_over_vectorized=speedup)
    rows = []
    for implementation in IMPLEMENTATIONS:
        values = timings[implementation]
        rows.append(dict(shared, implementation=implementation,
                         mean_seconds=statistics.mean(values),
                         std_seconds=statistics.stdev(values) if repeats > 1 else None,
                         median_seconds=medians[implementation],
                         minimum_seconds=min(values), maximum_seconds=max(values)))
    return dict(shared, rows=rows, repetitions=repetitions, elapsed_seconds=timings)


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["nr", "gpcr", "ic", "e"])
    parser.add_argument("--input", type=Path, default=ROOT / "input")
    parser.add_argument("--output", type=Path, help="New output directory; existing paths are rejected")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=.1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--k-drug", type=int)
    parser.add_argument("--k-protein", type=int)
    parser.add_argument("--q", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=.5)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    if not args.datasets or len(set(args.datasets)) != len(args.datasets):
        parser.error("datasets must be nonempty and unique")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    datasets = [(code, load_dataset(args.input, code)) for code in args.datasets]
    parameters = dict(alpha=args.alpha, top_k=args.top_k, q=args.q, adaptive=args.adaptive,
                      k_drug=args.k_drug, k_protein=args.k_protein, repeats=args.repeats)
    config = dict(datasets=args.datasets, seed=args.seed, mode="random",
                  test_fraction=args.test_fraction, validation_fraction_of_remaining=.1,
                  visible_graph="training edges only; validation and test edges remain hidden",
                  parameters=parameters, warmups_per_implementation=1,
                  execution_order="loop/vectorized, then vectorized/loop, alternating each repetition",
                  timing_scope="complete scoring only; excludes loading, splitting, numerical verification and I/O",
                  memory_tracing=False, speedup_definition="loop median / vectorized median",
                  allclose=dict(rtol=RTOL, atol=ATOL),
                  input_files={code: [{key: entry[key] for key in ("file", "bytes", "sha256")}
                                      for entry in data.manifest] for code, data in datasets},
                  source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sorted(Path(__file__).parent.glob("*.py"))})
    output = args.output or ROOT / "output" / ("efficiency_" + uuid.uuid4().hex[:12])
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "config.json", config)
    rows, repetitions, summaries = [], [], []
    try:
        for code, data in datasets:
            split = make_split(data.interactions, mode="random", test_fraction=args.test_fraction,
                               validation_fraction=.1, seed=args.seed)
            result = compare_implementations(split.train, data, **parameters)
            rows.extend(result["rows"])
            repetitions.extend(result["repetitions"])
            summaries.append({key: value for key, value in result.items() if key not in {"rows", "repetitions", "elapsed_seconds"}})
            _write_csv(output / "metrics.csv", rows)
            _write_csv(output / "repetitions.csv", repetitions)
            _write_json(output / "summary.json", summaries)
            print(f"{code}: max difference={result['max_abs_score_difference']:.3g}; "
                  f"loop/vectorized median ratio={result['speedup_loop_over_vectorized']:.3f}", flush=True)
        _write_json(output / "status.json", dict(status="complete", datasets=len(datasets),
                                               timed_scores=len(repetitions)))
    except Exception as exc:
        _write_json(output / "status.json", dict(status="failed", error=str(exc),
                                               completed_datasets=len(summaries)))
        raise
    print("Efficiency comparison saved successfully.")


if __name__ == "__main__":
    main()
