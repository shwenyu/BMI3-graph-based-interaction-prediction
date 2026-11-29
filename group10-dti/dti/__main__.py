"""Run with python -m dti."""
import argparse
from pathlib import Path

import numpy as np

from .benchmark import benchmark
from .data import load_dataset, load_yamanishi, synthetic


def _k(value):
    if value.lower() == "all":
        return None
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("k must be positive or all")
    return result


def _positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description="Group 10 DTI positive-edge holdout benchmark")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Run on invented data")
    source.add_argument("--yamanishi-dir", type=Path)
    source.add_argument("--interactions", type=Path)
    parser.add_argument("--group", choices=["e", "ic", "gpcr", "nr", "all"])
    parser.add_argument("--drug-sim", type=Path)
    parser.add_argument("--target-sim", type=Path)
    parser.add_argument("--format", choices=["labeled", "numeric"], default="labeled")
    parser.add_argument("--orientation", choices=["auto", "drug-target", "target-drug"], default="auto")
    parser.add_argument("--name", default="custom")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", default=5, type=_positive)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--val-fraction", default=0.10, type=float)
    parser.add_argument("--test-fraction", default=[0.20], type=float, nargs="+")
    parser.add_argument("--k", nargs="+", type=_k, default=[5, 10, None])
    parser.add_argument("--q", nargs="+", type=float, default=[1.0])
    parser.add_argument("--alpha", nargs="+", type=float, default=[x / 10 for x in range(11)])
    parser.add_argument("--at", nargs="+", type=_positive, default=[10, 50, 100])
    parser.add_argument("--cases", type=int, default=3)
    args = parser.parse_args()
    if bool(args.yamanishi_dir) != bool(args.group):
        parser.error("--yamanishi-dir and --group must be used together")
    if args.interactions and not (args.drug_sim and args.target_sim):
        parser.error("--interactions needs --drug-sim and --target-sim")
    if not args.interactions and (args.drug_sim or args.target_sim or
                                  args.format != "labeled" or args.orientation != "auto"):
        parser.error("Similarity paths, format and orientation apply to custom input")
    if args.seed < 0 or args.cases < 0 or any(not np.isfinite(q) or q < 0 for q in args.q):
        parser.error("Seed, cases and q must be nonnegative, and q must be finite")
    if any(not 0 <= alpha <= 1 for alpha in args.alpha):
        parser.error("Alpha values must be between 0 and 1")
    if any(not (0 < args.val_fraction and 0 < fraction and args.val_fraction + fraction < 1)
           for fraction in args.test_fraction):
        parser.error("Validation and test fractions must be positive and sum to less than one")

    groups = ["e", "ic", "gpcr", "nr"] if args.group == "all" else [args.group]
    fractions = list(dict.fromkeys(args.test_fraction))
    try:
        for group in groups:
            if args.demo:
                data, name = synthetic(), "synthetic_demo"
            elif args.yamanishi_dir:
                data, name = load_yamanishi(args.yamanishi_dir, group), group
            else:
                data = load_dataset(args.interactions, args.drug_sim, args.target_sim,
                                    labeled=args.format == "labeled", orientation=args.orientation)
                name = args.name
            for fraction in fractions:
                out = args.out
                if len(groups) > 1:
                    out /= group
                if len(fractions) > 1:
                    out /= f"test_{fraction}"
                benchmark(data, out, name=name, synthetic=args.demo,
                          seeds=range(args.seed, args.seed + args.repeats),
                          val_fraction=args.val_fraction, test_fraction=fraction,
                          neighbors=list(dict.fromkeys(args.k)), powers=list(dict.fromkeys(args.q)),
                          alphas=list(dict.fromkeys(args.alpha)), cutoffs=list(dict.fromkeys(args.at)),
                          cases=args.cases)
                print(f"{name}, test={fraction}: {out}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
